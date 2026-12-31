import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from typing import Optional

# Avoid `preexec_fn=os.setpgrp` inside imageio-ffmpeg (`fork()` inside multi-threaded CUDA/dist
# processes can deadlock on Linux; setting this env var lets Python 3.12 use safe `posix_spawn`).
os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

import imageio
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core import load_state_dict
from diffsynth.core.data.operators import ImageCropAndResize
from diffsynth.core.loader.file import load_keys_dict
from diffsynth.diffusion.base_pipeline import PipelineUnit
from diffsynth.models.wan_video_vfi import (
    DEFAULT_VFI_FIXED_PROMPT,
    DEFAULT_VFI_NEGATIVE_PROMPT,
    VFI_ALL_SUPPORTED_IN_DIMS,
    VFI_COND_MODES,
    VFI_PRE_INTERP_MODES,
    VFI_RIFEPreInterpolator,
    VFI_STRIDE_POLICIES,
    VFI_SUPPORTED_IN_DIMS,
    VFI_TOKEN_ATTN_MODES,
    discover_local_wan_asset,
    expand_wan_dit_for_vfi,
    is_vfi_asymmetric_token_mode,
    is_vfi_token_cond_mode,
    load_cached_prompt_context,
    load_vfi_lora_and_patch_embedding,
    resolve_vfi_cond_config,
    resolve_vfi_rife_ckpt_paths,
    resolve_wan_vfi_exec_stride,
    validate_vfi_vae_compatibility,
)
from diffsynth.pipelines.wan_video import (
    ModelConfig,
    WanVideoPipeline,
    WanVideoUnit_PromptEmbedder,
    _sync_device_perf_counter,
)
from diffsynth.utils.data import save_video
from examples.wanvideo.vfi.video_io import (
    count_consecutive_near_duplicate_frames,
    read_video_frames_passthrough,
)

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv")
GENERATED_SUFFIXES = ("_vfi", "_input_low", "_gt", "_compare")
OUTPUT_SUBDIRS = ("vfi", "input_low", "gt", "compare", "metrics")
_GENERATED_STEP_PATTERN = re.compile(r"_(?:vfi|compare)_[A-Za-z0-9._-]+$")


def _is_generated_output_stem(stem: str) -> bool:
    return stem.endswith(GENERATED_SUFFIXES) or bool(_GENERATED_STEP_PATTERN.search(stem))


_GENERIC_CKPT_CONTAINER_DIRS = frozenset(
    {"train", "models", "checkpoints", "ckpt", "ckpts", "weights", "output", "outputs"}
)


def _sanitize_tag_component(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(name or "")).strip("-")


def extract_ckpt_step_tag(
    dit_checkpoint: Optional[str] = None,
    lora_checkpoint: Optional[str] = None,
    include_parent_dir: bool = True,
) -> str:
    """
    Extract a collision-resistant checkpoint tag from `--dit_checkpoint` or `--lora_checkpoint`
    for naming output files. Includes the parent experiment directory by default so checkpoints
    sharing the same step across experiments do not overwrite each other (e.g.
    `.../repeat/step-4000.safetensors` -> `repeat_step-4000`,
    `.../framewise/step-4000.safetensors` -> `framewise_step-4000`, no checkpoint -> `base`).
    """
    ckpt_path = lora_checkpoint if lora_checkpoint is not None else dit_checkpoint
    if not ckpt_path:
        return "base"

    abs_p = os.path.abspath(ckpt_path)
    stem = os.path.splitext(os.path.basename(abs_p))[0]
    parent_dir = os.path.dirname(abs_p)
    parent = os.path.basename(parent_dir)
    grandparent = os.path.basename(os.path.dirname(parent_dir))

    def _match_step_or_epoch(text: str) -> Optional[str]:
        m_step = re.search(r"(?:step|ckpt|checkpoint)[-_]?(\d+)", text, flags=re.IGNORECASE)
        if m_step:
            return f"step-{m_step.group(1)}"
        m_epoch = re.search(r"epoch[-_]?(\d+)", text, flags=re.IGNORECASE)
        if m_epoch:
            return f"epoch-{m_epoch.group(1)}"
        return None

    stem_tag = _match_step_or_epoch(stem)
    if stem_tag is None and stem.isdigit():
        stem_tag = f"step-{stem}"
    if stem_tag is not None:
        parent_clean = _sanitize_tag_component(parent) if include_parent_dir else ""
        if parent_clean and parent_clean not in (".", ".."):
            return f"{parent_clean}_{stem_tag}"
        return stem_tag

    parent_tag = _match_step_or_epoch(parent)
    if parent_tag is not None:
        gp_clean = _sanitize_tag_component(grandparent) if include_parent_dir else ""
        if gp_clean and gp_clean.lower() not in _GENERIC_CKPT_CONTAINER_DIRS:
            return f"{gp_clean}_{parent_tag}"
        return parent_tag

    generic_names = {"model", "diffusion_pytorch_model", "pytorch_model", "adapter_model"}
    parent_clean = _sanitize_tag_component(parent)
    stem_clean = _sanitize_tag_component(stem)
    if stem.lower() in generic_names and parent_clean:
        return parent_clean
    if include_parent_dir and parent_clean and stem_clean:
        return f"{parent_clean}_{stem_clean}"
    return stem_clean or parent_clean or "ckpt"


def _build_infer_file_fingerprint(path: Optional[str]) -> Optional[dict]:
    if not path:
        return None
    abs_p = os.path.abspath(str(path))
    if os.path.isfile(abs_p):
        st = os.stat(abs_p)
        return {"path": abs_p, "size_bytes": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    return {"path": abs_p}


def resolve_infer_prompt_cache_path(args) -> Optional[str]:
    """
    Resolve the effective `fixed_prompt_context.pt` path used under `cfg_scale == 1.0`
    (explicit `--cached_prompt_emb_path` or sibling auto-discovery next to the checkpoint).
    """
    if float(getattr(args, "cfg_scale", 1.0)) != 1.0:
        return None
    explicit = getattr(args, "cached_prompt_emb_path", None)
    if explicit is not None:
        return os.path.abspath(str(explicit))

    prompt_str = getattr(args, "prompt", DEFAULT_VFI_FIXED_PROMPT)
    for ckpt_arg in (getattr(args, "dit_checkpoint", None), getattr(args, "lora_checkpoint", None)):
        if ckpt_arg is not None:
            sibling = os.path.join(os.path.dirname(os.path.abspath(ckpt_arg)), "fixed_prompt_context.pt")
            if os.path.isfile(sibling):
                try:
                    saved_prompt, _ = load_cached_prompt_context(sibling, dtype=torch.bfloat16, device="cpu")
                except Exception:
                    continue
                if saved_prompt == prompt_str:
                    return sibling
    return None


def build_infer_run_config(args) -> dict:
    uses_rife = bool(
        getattr(args, "vfi_cond_mode", None) == "pre_interp"
        and getattr(args, "vfi_pre_interp_mode", None) == "rife"
    )
    rife_paths = (
        resolve_vfi_rife_ckpt_paths(
            repo_dir=getattr(args, "vfi_rife_repo_dir", None),
            ckpt_path=getattr(args, "vfi_rife_ckpt_path", None),
        )
        if uses_rife
        else None
    )
    is_gt_mode = getattr(args, "gt_video", None) is not None
    cfg_scale = float(getattr(args, "cfg_scale", 1.0))
    prompt_cache_path = resolve_infer_prompt_cache_path(args)
    target_stride = int(getattr(args, "vfi_stride", 4))
    stride_spec = resolve_wan_vfi_exec_stride(
        target_stride=target_stride,
        trained_stride=int(getattr(args, "vfi_trained_stride", 4) or 4),
        trained_strides=getattr(args, "vfi_trained_strides", None),
        policy=str(getattr(args, "vfi_stride_policy", "auto") or "auto"),
    )
    cfg = {
        "mode": "gt" if is_gt_mode else "low_fps",
        "dit_checkpoint": os.path.abspath(args.dit_checkpoint) if getattr(args, "dit_checkpoint", None) else None,
        "dit_checkpoint_fp": _build_infer_file_fingerprint(getattr(args, "dit_checkpoint", None)),
        "lora_checkpoint": os.path.abspath(args.lora_checkpoint) if getattr(args, "lora_checkpoint", None) else None,
        "lora_checkpoint_fp": _build_infer_file_fingerprint(getattr(args, "lora_checkpoint", None)),
        "lora_alpha": float(args.lora_alpha) if getattr(args, "lora_checkpoint", None) else None,
        "vfi_in_dim": getattr(args, "vfi_in_dim", None),
        "vfi_cond_mode": getattr(args, "vfi_cond_mode", None),
        "vfi_pre_interp_mode": (
            getattr(args, "vfi_pre_interp_mode", None)
            if getattr(args, "vfi_cond_mode", None) == "pre_interp"
            else None
        ),
        "vfi_use_mask": getattr(args, "vfi_use_mask", None),
        "vfi_channel_order": (
            None
            if is_vfi_token_cond_mode(getattr(args, "vfi_cond_mode", None))
            else getattr(args, "vfi_channel_order", None)
        ),
        "vfi_stride": target_stride,
        "vfi_rife_scale": float(getattr(args, "vfi_rife_scale", 1.0)) if uses_rife else None,
        "vfi_rife_ckpt_dir": rife_paths["ckpt_dir"] if rife_paths else None,
        "vfi_rife_flownet_fp": _build_infer_file_fingerprint(rife_paths["flownet_path"]) if rife_paths else None,
        "prompt": getattr(args, "prompt", DEFAULT_VFI_FIXED_PROMPT),
        "negative_prompt": (
            getattr(args, "negative_prompt", DEFAULT_VFI_NEGATIVE_PROMPT) if cfg_scale != 1.0 else None
        ),
        "prompt_cache_fp": _build_infer_file_fingerprint(prompt_cache_path) if prompt_cache_path else None,
        "spatial_mode": getattr(args, "spatial_mode", "resize_crop"),
        "height": int(getattr(args, "height", 480)) if getattr(args, "spatial_mode", "resize_crop") == "resize_crop" else None,
        "width": int(getattr(args, "width", 832)) if getattr(args, "spatial_mode", "resize_crop") == "resize_crop" else None,
        "first_clip_only": bool(getattr(args, "first_clip_only", False)),
        "num_low_frames": getattr(args, "num_low_frames", None),
        "num_gt_frames": getattr(args, "num_gt_frames", None),
        "chunk_low_frames": int(getattr(args, "chunk_low_frames", 17)),
        "cfg_scale": cfg_scale,
        "num_inference_steps": int(getattr(args, "num_inference_steps", 50)),
        "sigma_shift": float(getattr(args, "sigma_shift", 5.0)),
        "seed": getattr(args, "seed", 0),
        "replace_keyframes": bool(getattr(args, "replace_keyframes", False)),
        "tiled": bool(getattr(args, "tiled", False)),
    }
    if stride_spec["adapted"]:
        cfg["vfi_exec_stride"] = int(stride_spec["exec_stride"])
        cfg["vfi_output_subsample"] = int(stride_spec["subsample"])
    if is_vfi_asymmetric_token_mode(
        getattr(args, "vfi_cond_mode", None),
        getattr(args, "vfi_token_attn_mode", None),
    ):
        cfg["vfi_token_attn_mode"] = "asymmetric"
        cfg["vfi_use_kv_cache"] = bool(not getattr(args, "disable_vfi_kv_cache", False))
    return cfg


def compute_infer_run_config_hash(infer_cfg: dict) -> str:
    payload = json.dumps(infer_cfg, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def infer_task_meta_path(out_dir: str, rel_stem: str, ckpt_tag: str) -> str:
    norm_stem = os.path.normpath(rel_stem)
    return os.path.join(os.path.abspath(out_dir), ".infer_tasks", ckpt_tag, f"{norm_stem}.json")


def clear_video_task_meta(out_dir: str, rel_stem: str, ckpt_tag: str) -> None:
    p = infer_task_meta_path(out_dir, rel_stem, ckpt_tag)
    if os.path.isfile(p):
        try:
            os.remove(p)
        except OSError:
            pass


def commit_video_task_meta(
    out_dir: str,
    rel_stem: str,
    ckpt_tag: str,
    video_path: str,
    config_hash: str,
) -> str:
    p = infer_task_meta_path(out_dir, rel_stem, ckpt_tag)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp_p = f"{p}.tmp.{os.getpid()}"
    payload = {
        "rel_stem": rel_stem,
        "ckpt_tag": ckpt_tag,
        "config_hash": str(config_hash),
        "source_video_fp": _build_infer_file_fingerprint(video_path),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_p, p)
    return p


def _infer_cfg_values_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    return a == b


def infer_meta_path_for_tag(out_dir: str, ckpt_tag: str) -> str:
    return os.path.join(os.path.abspath(out_dir), f".infer_meta_{ckpt_tag}.json")


def write_infer_run_meta(out_dir: str, ckpt_tag: str, infer_cfg: dict) -> str:
    meta_path = infer_meta_path_for_tag(out_dir, ckpt_tag)
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    tmp_path = f"{meta_path}.tmp.{os.getpid()}"
    payload = {
        "ckpt_tag": ckpt_tag,
        "infer_config": infer_cfg,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, meta_path)
    return meta_path


def validate_infer_skip_existing_meta(
    out_dir: str,
    ckpt_tag: str,
    current_cfg: dict,
    all_tasks: list[tuple[str, str]],
) -> None:
    """
    Fail-fast guard for `infer_vfi.py --skip_existing`: verifies that existing outputs for
    `ckpt_tag` under `out_dir` match the current checkpoint & inference configuration.
    """
    meta_path = infer_meta_path_for_tag(out_dir, ckpt_tag)
    if not os.path.isfile(meta_path):
        has_existing_tag_outputs = any(
            _is_nonempty_file(build_output_paths(out_dir, rel_stem, ckpt_tag)["vfi"])
            or _is_nonempty_file(build_output_paths(out_dir, rel_stem, ckpt_tag)["metrics"])
            for _, rel_stem in all_tasks
        )
        if has_existing_tag_outputs:
            raise RuntimeError(
                f"Cannot use `--skip_existing` for tag `{ckpt_tag}` under `{os.path.abspath(out_dir)}`: "
                f"existing outputs were found without `{os.path.basename(meta_path)}`, so checkpoint/config "
                f"provenance cannot be verified. Pass a distinct `--ckpt_tag` / `--output_dir`, or re-run "
                f"without `--skip_existing` to overwrite cleanly."
            )
        return

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    except Exception as err:
        raise RuntimeError(
            f"Cannot use `--skip_existing` for tag `{ckpt_tag}`: failed to parse `{meta_path}` ({err})."
        ) from err

    existing_cfg = existing.get("infer_config") if isinstance(existing, dict) else None
    if not isinstance(existing_cfg, dict):
        raise RuntimeError(f"Invalid infer metadata format in `{meta_path}`.")

    diffs: list[str] = []
    for k in sorted(set(current_cfg.keys()) | set(existing_cfg.keys())):
        old_v = existing_cfg.get(k)
        new_v = current_cfg.get(k)
        if not _infer_cfg_values_equal(old_v, new_v):
            diffs.append(f"{k}: {old_v!r} -> {new_v!r}")
    if diffs:
        raise RuntimeError(
            f"Cannot reuse existing outputs for tag `{ckpt_tag}` under `{os.path.abspath(out_dir)}` with "
            f"`--skip_existing` because checkpoint/inference config changed ({'; '.join(diffs)}). "
            f"Use a distinct `--ckpt_tag` / `--output_dir`, or omit `--skip_existing` to overwrite."
        )


class WanVideoUnit_CachedPromptEmbedder(PipelineUnit):
    """
    Lightweight replacement for `WanVideoUnit_PromptEmbedder` during single-branch (`cfg_scale == 1.0`)
    inference when a pre-cached fixed prompt embedding `.pt` is available, skipping the 9.5GB UMT5 load.
    """

    def __init__(self, cached_context: torch.Tensor):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt", "positive": "positive"},
            input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
            output_params=("context",),
        )
        self.cached_context = cached_context

    def process(self, pipe: WanVideoPipeline, prompt, positive) -> dict:
        return {"context": self.cached_context.to(device=pipe.device, dtype=pipe.torch_dtype)}


def init_distributed_context(args) -> tuple[bool, int, int, int]:
    """
    Detect `torchrun` / `accelerate launch` environment variables and initialize process group
    for multi-GPU data-parallel video sharding.
    Returns `(is_distributed, rank, world_size, local_rank)`.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
        # Use `gloo` (CPU) rather than `nccl` because multi-GPU inference performs zero GPU tensor
        # collectives (only `barrier` and `all_gather_object` on tiny Python dicts). With `nccl`,
        # fast/skipping ranks waiting >480s for a slower rank on a long video trip PyTorch's
        # `ProcessGroupNCCL` heartbeat watchdog regardless of `timeout`.
        backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                timeout=datetime.timedelta(hours=12),
            )
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def discover_video_tasks(target_path: str, output_dir: str) -> list[tuple[str, str]]:
    """
    Accept either a single video file or a directory of videos (recursively scanned in sorted order).
    Returns a deterministic list of `(abs_input_video_path, relative_output_stem)`.
    """
    abs_target = os.path.abspath(target_path)
    abs_out_dir = os.path.abspath(output_dir)

    if os.path.isfile(abs_target):
        stem = os.path.splitext(os.path.basename(abs_target))[0]
        return [(abs_target, stem)]

    if not os.path.isdir(abs_target):
        raise FileNotFoundError(f"Input path does not exist: `{target_path}`")

    tasks: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(abs_target):
        dirs.sort()
        files.sort()
        abs_root = os.path.abspath(root)
        # Do not recurse into output_dir if it is nested inside target_path
        if abs_out_dir != abs_target and (
            abs_root == abs_out_dir or abs_root.startswith(abs_out_dir + os.sep)
        ):
            continue
        # If target_path == output_dir, skip reserved output subfolders (`vfi/`, `input_low/`, `gt/`, etc.)
        if abs_out_dir == abs_target and abs_root != abs_target:
            rel_top = os.path.relpath(abs_root, abs_target).split(os.sep)[0]
            if rel_top in OUTPUT_SUBDIRS:
                continue

        for fname in files:
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in VIDEO_EXTENSIONS:
                continue
            # Avoid re-ingesting previously saved outputs if input_dir == output_dir
            if abs_target == abs_out_dir and _is_generated_output_stem(stem):
                continue
            full_path = os.path.join(abs_root, fname)
            rel_dir = os.path.relpath(abs_root, abs_target)
            rel_stem = stem if rel_dir == "." else os.path.join(rel_dir, stem)
            tasks.append((full_path, rel_stem))

    if len(tasks) == 0:
        raise ValueError(f"No video files ({VIDEO_EXTENSIONS}) found in directory `{target_path}`.")
    return tasks


def resolve_output_dir_and_override_stem(args, is_single_file: bool) -> tuple[str, Optional[str]]:
    """
    Resolve output directory from `--output_dir` or legacy `--output_path`.
    If `--output_path` ends with a video extension (e.g. `.mp4`) in single-file mode,
    use its parent directory and file stem.
    """
    if args.output_path is not None:
        base, ext = os.path.splitext(args.output_path)
        if ext.lower() in VIDEO_EXTENSIONS and is_single_file:
            out_dir = os.path.dirname(os.path.abspath(args.output_path)) or "."
            stem_override = os.path.basename(base)
            return out_dir, stem_override
        return args.output_path, None
    return args.output_dir, None


def _is_nonempty_file(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def save_video_silent(frames: list[Image.Image], save_path: str, fps: float, quality: int = 7):
    abs_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    fps_val = float(fps) if (fps is not None and math.isfinite(float(fps))) else 16.0
    safe_fps = max(fps_val, 0.5)
    root, ext = os.path.splitext(abs_path)
    tmp_path = f"{root}.tmp.{os.getpid()}{ext or '.mp4'}"
    writer = imageio.get_writer(tmp_path, fps=safe_fps, quality=quality)
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame))
        writer.close()
        writer = None
        if not _is_nonempty_file(tmp_path):
            raise RuntimeError(f"FFmpeg produced an empty video file at `{tmp_path}`.")
        os.replace(tmp_path, abs_path)
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def build_side_by_side_frames(
    low_fps_frames: list[Image.Image],
    pred_frames: list[Image.Image],
    vfi_stride: int = 4,
    gt_frames: Optional[list[Image.Image]] = None,
) -> list[Image.Image]:
    """
    Horizontally concatenate `[Low-FPS Input (sample-and-hold) | VFI Output | (Optional GT)]`
    at exact matching frame count for side-by-side playback comparison.
    """
    n_total = len(pred_frames) if gt_frames is None else min(len(pred_frames), len(gt_frames))
    concat_frames: list[Image.Image] = []
    for t in range(n_total):
        low_idx = min(t // vfi_stride, len(low_fps_frames) - 1)
        panels = [np.asarray(low_fps_frames[low_idx]), np.asarray(pred_frames[t])]
        if gt_frames is not None:
            panels.append(np.asarray(gt_frames[t]))
        concat_frames.append(Image.fromarray(np.concatenate(panels, axis=1)))
    return concat_frames


def read_video_frames(video_path: str, max_frames: Optional[int] = None) -> tuple[list[Image.Image], float]:
    return read_video_frames_passthrough(video_path, max_frames=max_frames, default_fps=16.0)


def pad_frames_to_divisor(
    frames: list[Image.Image],
    divisor: int = 16,
) -> tuple[list[Image.Image], tuple[int, int, int, int]]:
    w, h = frames[0].size
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor
    if pad_h == 0 and pad_w == 0:
        return frames, (0, 0, 0, 0)

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    eff_mode = "reflect"
    if h <= max(pad_top, pad_bottom) or w <= max(pad_left, pad_right):
        eff_mode = "edge"

    padded = []
    for img in frames:
        arr = np.asarray(img)
        arr_pad = np.pad(
            arr,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode=eff_mode,
        )
        padded.append(Image.fromarray(arr_pad))
    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def pad_frames_to_multiple_of_16(frames: list[Image.Image]) -> tuple[list[Image.Image], tuple[int, int, int, int]]:
    return pad_frames_to_divisor(frames, divisor=16)


def unpad_frames(frames: list[Image.Image], pads: tuple[int, int, int, int]) -> list[Image.Image]:
    pad_top, pad_bottom, pad_left, pad_right = pads
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return frames
    w, h = frames[0].size
    return [
        img.crop((pad_left, pad_top, w - pad_right, h - pad_bottom))
        for img in frames
    ]


def preprocess_spatial_frames(
    frames: list[Image.Image],
    args,
) -> tuple[list[Image.Image], tuple[int, int, int, int]]:
    """
    Convert input frames to the inference spatial resolution:
      - `resize_crop` (default 480p: 480x832): center-crop & resize to `(args.height, args.width)`.
      - `pad`: reflect-pad native resolution to multiples of `spatial_divisor` (`16` for Wan2.1, `32` for Wan2.2-TI2V-5B),
        returning `pads` to crop back after decode.
    """
    spatial_divisor = int(getattr(args, "vfi_spatial_divisor", 16))
    if args.spatial_mode == "pad":
        return pad_frames_to_divisor(frames, divisor=spatial_divisor)
    cropper = ImageCropAndResize(
        height=args.height,
        width=args.width,
        max_pixels=args.height * args.width,
        height_division_factor=spatial_divisor,
        width_division_factor=spatial_divisor,
    )
    return [cropper(f) for f in frames], (0, 0, 0, 0)


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def _gaussian_kernel_2d(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device="cpu") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g).unsqueeze(0).unsqueeze(0)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(img1: np.ndarray, img2: np.ndarray, device: str = "cpu") -> float:
    x = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32, device=device)
    y = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32, device=device)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    window = _gaussian_kernel_2d(11, 1.5, channels=3, device=device)
    pad = 5

    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(x * x, window, padding=pad, groups=3) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, window, padding=pad, groups=3) - mu_y_sq
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_xy

    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return float(ssim_map.mean().item())


def evaluate_vfi_predictions(
    pred_frames: list[Image.Image],
    gt_frames: list[Image.Image],
    vfi_stride: int = 4,
    metric_device: str = "cpu",
) -> dict:
    n = min(len(pred_frames), len(gt_frames))
    psnr_all, ssim_all = [], []
    psnr_inter, ssim_inter = [], []
    psnr_key, ssim_key = [], []

    for i in range(n):
        pred_np = np.asarray(pred_frames[i])
        gt_np = np.asarray(gt_frames[i])
        p = compute_psnr(pred_np, gt_np)
        s = compute_ssim(pred_np, gt_np, device=metric_device)
        psnr_all.append(p)
        ssim_all.append(s)
        if i % vfi_stride == 0:
            psnr_key.append(p)
            ssim_key.append(s)
        else:
            psnr_inter.append(p)
            ssim_inter.append(s)

    return {
        "num_evaluated_frames": n,
        "psnr_all": float(np.mean(psnr_all)),
        "ssim_all": float(np.mean(ssim_all)),
        "psnr_interpolated": float(np.mean(psnr_inter)) if psnr_inter else None,
        "ssim_interpolated": float(np.mean(ssim_inter)) if ssim_inter else None,
        "psnr_keyframes": float(np.mean(psnr_key)) if psnr_key else None,
        "ssim_keyframes": float(np.mean(ssim_key)) if ssim_key else None,
    }


def _resolve_cached_prompt_context(args, rank: int = 0) -> Optional[torch.Tensor]:
    if args.cfg_scale != 1.0:
        if args.cached_prompt_emb_path is not None and rank == 0:
            print("[VFI] Note: `--cfg_scale != 1.0` requires negative prompt encoding; loading UMT5 text encoder.")
        return None

    cache_path = resolve_infer_prompt_cache_path(args)
    if cache_path is None:
        return None
    _, ctx = load_cached_prompt_context(cache_path, dtype=torch.bfloat16, device="cpu")
    if rank == 0:
        src = "Loaded cached prompt embedding from" if args.cached_prompt_emb_path is not None else "Auto-detected matching `fixed_prompt_context.pt` at"
        print(f"[VFI] {src} `{cache_path}` (skipping UMT5 load).")
    return ctx


def apply_resolved_vfi_config(args) -> dict:
    resolved = resolve_vfi_cond_config(
        dit_checkpoint=getattr(args, "dit_checkpoint", None),
        lora_checkpoint=getattr(args, "lora_checkpoint", None),
        vfi_cond_mode=getattr(args, "vfi_cond_mode", "auto"),
        vfi_pre_interp_mode=getattr(args, "vfi_pre_interp_mode", "auto"),
        vfi_use_mask=getattr(args, "vfi_use_mask", None),
        vfi_channel_order=getattr(args, "vfi_channel_order", "auto"),
        base_dit_path=getattr(args, "base_dit_path", None),
        base_model_id=getattr(args, "base_model_id", None),
        vae_path=getattr(args, "vae_path", None),
        vfi_token_attn_mode=getattr(args, "vfi_token_attn_mode", "auto"),
    )
    args.vfi_base_in_dim = resolved["base_in_dim"]
    args.vfi_in_dim = resolved["in_dim"]
    args.vfi_use_mask = resolved["vfi_use_mask"]
    args.vfi_cond_mode = resolved["vfi_cond_mode"]
    args.vfi_pre_interp_mode = resolved["vfi_pre_interp_mode"]
    args.vfi_channel_order = resolved["vfi_channel_order"]
    args.vfi_token_attn_mode = resolved["vfi_token_attn_mode"]
    explicit_trained_stride = getattr(args, "vfi_trained_stride", None)
    if explicit_trained_stride is not None:
        args.vfi_trained_stride = int(explicit_trained_stride)
        args.vfi_trained_strides = [int(explicit_trained_stride)]
    else:
        resolved_strides = list(resolved.get("vfi_trained_strides") or [int(resolved.get("vfi_stride", 4))])
        args.vfi_trained_strides = [int(s) for s in resolved_strides]
        args.vfi_trained_stride = int(args.vfi_trained_strides[0])
    args.vfi_spatial_divisor = resolved["spatial_divisor"]
    args.vfi_default_base_model_id = resolved["default_base_model_id"]
    args.vfi_default_vae_filename = resolved["default_vae_filename"]
    return resolved


def _prepare_model_configs_for_inference(args, cached_context: Optional[torch.Tensor]):
    vram_kwargs = {}
    if args.low_vram:
        vram_kwargs = {
            "offload_dtype": torch.float8_e4m3fn if args.fp8_offload else torch.bfloat16,
            "offload_device": "cpu",
            "onload_dtype": torch.float8_e4m3fn if args.fp8_offload else torch.bfloat16,
            "onload_device": "cpu",
            "preparing_dtype": torch.float8_e4m3fn if args.fp8_offload else torch.bfloat16,
            "preparing_device": args.device,
            "computation_dtype": torch.bfloat16,
            "computation_device": args.device,
        }

    base_in_dim = int(getattr(args, "vfi_base_in_dim", 16))
    default_base_model_id = getattr(args, "vfi_default_base_model_id", "Wan-AI/Wan2.1-T2V-1.3B")
    default_vae_filename = getattr(args, "vfi_default_vae_filename", "Wan2.1_VAE.pth")
    effective_base_model_id = (
        default_base_model_id
        if (args.base_model_id == "Wan-AI/Wan2.1-T2V-1.3B" and base_in_dim == 48)
        else args.base_model_id
    )

    direct_vfi_ckpt = False
    if args.dit_checkpoint is not None:
        keys_dict = load_keys_dict(args.dit_checkpoint)
        if (
            "patch_embedding.weight" in keys_dict
            and int(list(keys_dict["patch_embedding.weight"])[1]) in VFI_ALL_SUPPORTED_IN_DIMS
        ):
            direct_vfi_ckpt = True

    model_configs = []
    if direct_vfi_ckpt:
        model_configs.append(ModelConfig(path=args.dit_checkpoint, **vram_kwargs))
    else:
        effective_base_dit = args.base_dit_path or discover_local_wan_asset("base_dit", base_in_dim=base_in_dim)
        if effective_base_dit is not None:
            model_configs.append(ModelConfig(path=effective_base_dit, **vram_kwargs))
        else:
            model_configs.append(
                ModelConfig(
                    model_id=effective_base_model_id,
                    origin_file_pattern="diffusion_pytorch_model*.safetensors",
                    **vram_kwargs,
                )
            )

    if cached_context is None:
        effective_t5 = args.t5_path or discover_local_wan_asset("t5", base_in_dim=base_in_dim)
        if effective_t5 is not None:
            model_configs.append(ModelConfig(path=effective_t5, **vram_kwargs))
        else:
            model_configs.append(
                ModelConfig(
                    model_id=effective_base_model_id,
                    origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
                    **vram_kwargs,
                )
            )

    effective_vae = args.vae_path or discover_local_wan_asset("vae", base_in_dim=base_in_dim)
    if effective_vae is not None:
        model_configs.append(ModelConfig(path=effective_vae, **vram_kwargs))
    else:
        model_configs.append(
            ModelConfig(
                model_id=effective_base_model_id,
                origin_file_pattern=default_vae_filename,
                **vram_kwargs,
            )
        )

    if cached_context is not None:
        tokenizer_config = None
    else:
        effective_tok = args.tokenizer_path or discover_local_wan_asset("tokenizer", base_in_dim=base_in_dim)
        if effective_tok is not None:
            tokenizer_config = ModelConfig(path=effective_tok)
        else:
            tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")

    return model_configs, tokenizer_config, direct_vfi_ckpt


def predownload_on_main_rank_if_distributed(args, is_distributed: bool, rank: int):
    """
    Ensure Rank 0 downloads any missing ModelScope files before Ranks 1..N-1 load from local cache.
    """
    if not is_distributed:
        return
    if rank == 0:
        cached_ctx = _resolve_cached_prompt_context(args, rank=0)
        cfgs, tok_cfg, _ = _prepare_model_configs_for_inference(args, cached_ctx)
        redirect_dict = {
            "models_t5_umt5-xxl-enc-bf16.pth": (
                "DiffSynth-Studio/Wan-Series-Converted-Safetensors",
                "models_t5_umt5-xxl-enc-bf16.safetensors",
            ),
            "Wan2.1_VAE.pth": (
                "DiffSynth-Studio/Wan-Series-Converted-Safetensors",
                "Wan2.1_VAE.safetensors",
            ),
            "Wan2.2_VAE.pth": (
                "DiffSynth-Studio/Wan-Series-Converted-Safetensors",
                "Wan2.2_VAE.safetensors",
            ),
        }
        for c in cfgs:
            if c.origin_file_pattern in redirect_dict and c.model_id != redirect_dict[c.origin_file_pattern][0]:
                c.model_id, c.origin_file_pattern = redirect_dict[c.origin_file_pattern]
            c.download_if_necessary()
        if tok_cfg is not None:
            tok_cfg.download_if_necessary()
    dist.barrier()


def build_vfi_pipeline(args, rank: int = 0) -> WanVideoPipeline:
    if not hasattr(args, "vfi_in_dim"):
        apply_resolved_vfi_config(args)
    base_in_dim = int(getattr(args, "vfi_base_in_dim", 16))
    cached_context = _resolve_cached_prompt_context(args, rank=rank)
    model_configs, tokenizer_config, direct_vfi_ckpt = _prepare_model_configs_for_inference(args, cached_context)

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        vram_limit=args.vram_limit,
    )
    validate_vfi_vae_compatibility(pipe.vae, expected_base_in_dim=base_in_dim, vfi_in_dim=args.vfi_in_dim)

    if cached_context is not None:
        pipe.units = [
            WanVideoUnit_CachedPromptEmbedder(cached_context)
            if isinstance(u, WanVideoUnit_PromptEmbedder)
            else u
            for u in pipe.units
        ]

    expand_wan_dit_for_vfi(
        pipe.dit,
        in_dim=args.vfi_in_dim,
        base_in_dim=base_in_dim,
        vfi_cond_mode=args.vfi_cond_mode,
    )

    if args.dit_checkpoint is not None and not direct_vfi_ckpt:
        state_dict = load_state_dict(args.dit_checkpoint, torch_dtype=torch.bfloat16, device="cpu")
        cleaned = {
            (k[len("pipe.dit."):] if k.startswith("pipe.dit.") else k): v
            for k, v in state_dict.items()
        }
        pipe.dit.load_state_dict(cleaned, strict=True)
        if rank == 0:
            print(f"[VFI] Loaded full {args.vfi_in_dim}-channel DiT checkpoint from `{args.dit_checkpoint}`.")

    if args.lora_checkpoint is not None:
        load_vfi_lora_and_patch_embedding(
            pipe,
            checkpoint=args.lora_checkpoint,
            alpha=args.lora_alpha,
            in_dim=args.vfi_in_dim,
            vfi_cond_mode=args.vfi_cond_mode,
            verbose=(1 if rank == 0 else 0),
        )

    if args.vfi_cond_mode == "pre_interp" and args.vfi_pre_interp_mode == "rife":
        pipe.vfi_rife_interpolator = VFI_RIFEPreInterpolator(
            repo_dir=getattr(args, "vfi_rife_repo_dir", None),
            ckpt_path=getattr(args, "vfi_rife_ckpt_path", None),
            scale=getattr(args, "vfi_rife_scale", 1.0),
        )
    else:
        pipe.vfi_rife_interpolator = None

    if pipe.dit is not None:
        pipe.dit.eval()
    return pipe


def compute_num_vfi_chunks(num_low_frames: int, chunk_low_frames: Optional[int]) -> int:
    if num_low_frames <= 1 or chunk_low_frames is None or chunk_low_frames <= 0 or num_low_frames <= chunk_low_frames:
        return 1
    step = max(1, int(chunk_low_frames) - 1)
    return int(math.ceil((num_low_frames - 1) / step))


def run_vfi_inference_preprocessed(
    pipe: WanVideoPipeline,
    proc_frames: list[Image.Image],
    pads: tuple[int, int, int, int],
    args,
    show_progress: bool = True,
    timing_stats: Optional[dict] = None,
    log_prefix: str = "",
) -> list[Image.Image]:
    """
    Run VFI denoising & decoding on spatially preprocessed low-FPS frames `proc_frames`,
    supporting chunked sliding-window inference for long videos and stage-level timing in single-clip mode.
    """
    w_proc, h_proc = proc_frames[0].size
    chunk_size = args.chunk_low_frames
    pbar = tqdm if show_progress else (lambda x: x)
    vfi_cond_mode = getattr(args, "vfi_cond_mode", "repeat")
    vfi_pre_interp_mode = getattr(args, "vfi_pre_interp_mode", "linear")
    vfi_use_mask = getattr(args, "vfi_use_mask", True)
    vfi_token_attn_mode = getattr(args, "vfi_token_attn_mode", None)
    vfi_use_kv_cache = bool(not getattr(args, "disable_vfi_kv_cache", False))
    rife_interp = getattr(pipe, "vfi_rife_interpolator", None)
    stride_spec = resolve_wan_vfi_exec_stride(
        target_stride=int(args.vfi_stride),
        trained_stride=int(getattr(args, "vfi_trained_stride", 4) or 4),
        trained_strides=getattr(args, "vfi_trained_strides", None),
        policy=str(getattr(args, "vfi_stride_policy", "auto") or "auto"),
    )
    exec_stride = int(stride_spec["exec_stride"])
    subsample = int(stride_spec["subsample"])

    vfi_token_extra_kwargs = {}
    if is_vfi_asymmetric_token_mode(vfi_cond_mode, vfi_token_attn_mode):
        vfi_token_extra_kwargs["vfi_token_attn_mode"] = "asymmetric"
        vfi_token_extra_kwargs["vfi_use_kv_cache"] = vfi_use_kv_cache

    if chunk_size is None or chunk_size <= 0 or len(proc_frames) <= chunk_size:
        out_frames = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            vfi_video=proc_frames,
            vfi_stride=exec_stride,
            vfi_channel_order=args.vfi_channel_order,
            vfi_cond_mode=vfi_cond_mode,
            vfi_pre_interp_mode=vfi_pre_interp_mode,
            vfi_use_mask=vfi_use_mask,
            vfi_rife_interpolator=rife_interp,
            height=h_proc,
            width=w_proc,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            seed=args.seed,
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
            progress_bar_cmd=pbar,
            timing_stats=timing_stats,
            **vfi_token_extra_kwargs,
        )
        if subsample > 1:
            out_frames = out_frames[::subsample]
        return unpad_frames(out_frames, pads)

    if chunk_size < 2:
        raise ValueError(f"--chunk_low_frames must be >= 2, got {chunk_size}.")
    step = chunk_size - 1
    total_chunks = compute_num_vfi_chunks(len(proc_frames), chunk_size)
    merged_frames: list[Image.Image] = []
    agg_encoder_s = 0.0
    agg_dit_s = 0.0
    agg_decoder_s = 0.0
    agg_prefill_s = 0.0
    agg_denoise_s = 0.0
    has_prefill_stats = False
    agg_vram_max: dict[str, float] = {}
    agg_steps = 0
    start = 0
    chunk_idx = 0
    t_all_start = time.perf_counter()
    while start < len(proc_frames) - 1:
        end = min(start + chunk_size, len(proc_frames))
        sub_low = proc_frames[start:end]
        t_chunk_start = time.perf_counter()
        sub_stats: Optional[dict] = {} if timing_stats is not None else None
        sub_out = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            vfi_video=sub_low,
            vfi_stride=exec_stride,
            vfi_channel_order=args.vfi_channel_order,
            vfi_cond_mode=vfi_cond_mode,
            vfi_pre_interp_mode=vfi_pre_interp_mode,
            vfi_use_mask=vfi_use_mask,
            vfi_rife_interpolator=rife_interp,
            height=h_proc,
            width=w_proc,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            seed=(args.seed if args.seed is None else args.seed + chunk_idx),
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
            progress_bar_cmd=pbar,
            timing_stats=sub_stats,
            **vfi_token_extra_kwargs,
        )
        if subsample > 1:
            sub_out = sub_out[::subsample]
        if sub_stats is not None:
            agg_encoder_s += float(sub_stats.get("encoder_s", 0.0))
            agg_dit_s += float(sub_stats.get("dit_s", 0.0))
            agg_decoder_s += float(sub_stats.get("decoder_s", 0.0))
            if sub_stats.get("vfi_cond_prefill_s") is not None:
                has_prefill_stats = True
                agg_prefill_s += float(sub_stats["vfi_cond_prefill_s"])
                agg_denoise_s += float(
                    sub_stats.get(
                        "dit_denoise_s",
                        max(0.0, float(sub_stats.get("dit_s", 0.0)) - float(sub_stats["vfi_cond_prefill_s"])),
                    )
                )
            for vk in (
                "vram_alloc_post_prefill_gib",
                "vram_alloc_post_cache_free_gib",
                "vram_peak_post_prefill_gib",
                "vram_peak_post_denoise_gib",
                "vram_peak_post_decode_gib",
            ):
                if sub_stats.get(vk) is not None:
                    val = float(sub_stats[vk])
                    agg_vram_max[vk] = max(agg_vram_max.get(vk, val), val)
            agg_steps += int(sub_stats.get("num_inference_steps", args.num_inference_steps))
        sub_out = unpad_frames(sub_out, pads)
        if chunk_idx == 0:
            merged_frames.extend(sub_out)
        else:
            merged_frames.extend(sub_out[1:])
        chunk_s = time.perf_counter() - t_chunk_start
        elapsed_s = time.perf_counter() - t_all_start
        done_chunks = chunk_idx + 1
        eta_s = (elapsed_s / done_chunks) * max(0, total_chunks - done_chunks)
        if log_prefix:
            print(
                f"{log_prefix} Chunk {done_chunks}/{total_chunks} (low frames {start}..{end - 1}) "
                f"done in {chunk_s:.1f}s (elapsed {elapsed_s:.1f}s, ETA {eta_s:.1f}s)",
                flush=True,
            )
        if end == len(proc_frames):
            break
        start += step
        chunk_idx += 1

    if timing_stats is not None:
        timing_stats["encoder_s"] = agg_encoder_s
        timing_stats["dit_s"] = agg_dit_s
        timing_stats["decoder_s"] = agg_decoder_s
        timing_stats["num_inference_steps"] = agg_steps
        timing_stats["dit_per_step_s"] = agg_dit_s / max(1, agg_steps)
        timing_stats["num_chunks"] = chunk_idx + 1
        if has_prefill_stats:
            timing_stats["vfi_cond_prefill_s"] = agg_prefill_s
            timing_stats["dit_denoise_s"] = agg_denoise_s
            timing_stats["dit_denoise_per_step_s"] = agg_denoise_s / max(1, agg_steps)
        timing_stats.update(agg_vram_max)

    return merged_frames


def run_vfi_inference(
    pipe: WanVideoPipeline,
    low_fps_frames: list[Image.Image],
    args,
    show_progress: bool = True,
) -> list[Image.Image]:
    proc_frames, pads = preprocess_spatial_frames(low_fps_frames, args)
    return run_vfi_inference_preprocessed(pipe, proc_frames, pads, args, show_progress=show_progress)


def resolve_max_input_frames(args, is_gt_mode: bool) -> Optional[int]:
    """
    Determine max frames to read per video:
      - In `low-fps` mode: `args.num_low_frames` if > 0; else `17` when `--first_clip_only` is set; else `None` (full video).
      - In `gt` mode: `args.num_gt_frames` if > 0; else `16 * vfi_stride + 1` (65 for stride=4) when `--first_clip_only` is set; else `None` (full video).
    """
    if is_gt_mode:
        if args.num_gt_frames is not None and args.num_gt_frames > 0:
            return int(args.num_gt_frames)
        if args.first_clip_only:
            return 16 * int(args.vfi_stride) + 1  # 65 frames when vfi_stride == 4
        return None
    else:
        if args.num_low_frames is not None and args.num_low_frames > 0:
            return int(args.num_low_frames)
        if args.first_clip_only:
            return 17
        return None


def run_first_clip_timed_inference(
    pipe: WanVideoPipeline,
    raw_low_frames: list[Image.Image],
    args,
    show_progress: bool,
    need_warmup: bool = False,
) -> tuple[list[Image.Image], list[Image.Image], dict]:
    """
    Execute a single-clip (17f -> 65f) VFI inference with device-synchronized latency breakdown:
      - `e2e_s`: end-to-end inference latency (spatial preprocess + encoder + dit + decoder + postprocess,
        excluding disk video read/write and PSNR/SSIM metric computation).
      - `encoder_s`: VAE condition encoding + prompt/noise setup stage.
      - `dit_s` & `dit_per_step_s`: iterative DiT denoising stage.
      - `decoder_s`: VAE decoding + frame tensor-to-PIL conversion stage.
    Returns `(pred_frames, effective_low_frames, latency_dict)`.
    """
    if need_warmup and args.warmup_runs > 0:
        w_proc, w_pads = preprocess_spatial_frames(raw_low_frames, args)
        for _ in range(args.warmup_runs):
            _ = run_vfi_inference_preprocessed(
                pipe, w_proc, w_pads, args, show_progress=False, timing_stats=None
            )
        _sync_device_perf_counter(pipe.device)

    stage_stats: dict = {}
    t_e2e_start = _sync_device_perf_counter(pipe.device)

    proc_low_frames, pads = preprocess_spatial_frames(raw_low_frames, args)
    effective_low_frames = unpad_frames(proc_low_frames, pads)
    pred_frames = run_vfi_inference_preprocessed(
        pipe,
        proc_low_frames,
        pads,
        args,
        show_progress=show_progress,
        timing_stats=stage_stats,
    )
    if args.replace_keyframes:
        for k_idx, src_frame in enumerate(effective_low_frames):
            out_idx = k_idx * args.vfi_stride
            if out_idx < len(pred_frames) and src_frame.size == pred_frames[out_idx].size:
                pred_frames[out_idx] = src_frame

    t_e2e_end = _sync_device_perf_counter(pipe.device)
    e2e_s = float(t_e2e_end - t_e2e_start)
    encoder_s = float(stage_stats.get("encoder_s", 0.0))
    dit_s = float(stage_stats.get("dit_s", 0.0))
    decoder_s = float(stage_stats.get("decoder_s", 0.0))
    num_steps = int(stage_stats.get("num_inference_steps", args.num_inference_steps))
    dit_per_step_s = float(stage_stats.get("dit_per_step_s", dit_s / max(1, num_steps)))

    latency_record = {
        "e2e_s": e2e_s,
        "encoder_s": encoder_s,
        "dit_s": dit_s,
        "dit_per_step_s": dit_per_step_s,
        "decoder_s": decoder_s,
        "num_input_frames": len(effective_low_frames),
        "num_output_frames": len(pred_frames),
        "num_inference_steps": num_steps,
        "resolution": f"{pred_frames[0].size[0]}x{pred_frames[0].size[1]}",
    }
    for opt_k in (
        "vfi_cond_prefill_s",
        "dit_denoise_s",
        "dit_denoise_per_step_s",
        "vram_alloc_post_prefill_gib",
        "vram_alloc_post_cache_free_gib",
        "vram_peak_post_prefill_gib",
        "vram_peak_post_denoise_gib",
        "vram_peak_post_decode_gib",
    ):
        if stage_stats.get(opt_k) is not None:
            latency_record[opt_k] = float(stage_stats[opt_k])
    return pred_frames, effective_low_frames, latency_record


def format_latency_brief(lat: dict) -> str:
    extra = ""
    if lat.get("vfi_cond_prefill_s") is not None:
        den_ms = float(lat.get("dit_denoise_per_step_s", 0.0)) * 1000.0
        extra = f", prefill={lat['vfi_cond_prefill_s']:.3f}s, denoise={den_ms:.1f}ms/step"
    return (
        f"Latency E2E={lat['e2e_s']:.3f}s "
        f"(encoder={lat['encoder_s']:.3f}s, dit={lat['dit_s']:.3f}s [{lat['dit_per_step_s'] * 1000:.1f}ms/step{extra}], "
        f"decoder={lat['decoder_s']:.3f}s)"
    )


def summarize_latency_records(records: list[dict]) -> Optional[dict]:
    if len(records) == 0:
        return None

    keys = ("e2e_s", "encoder_s", "dit_s", "dit_per_step_s", "decoder_s")
    optional_timing_keys = ("vfi_cond_prefill_s", "dit_denoise_s", "dit_denoise_per_step_s")
    optional_vram_keys = (
        "vram_alloc_post_prefill_gib",
        "vram_alloc_post_cache_free_gib",
        "vram_peak_post_prefill_gib",
        "vram_peak_post_denoise_gib",
        "vram_peak_post_decode_gib",
    )

    def _agg(subset: list[dict]) -> dict:
        out = {"num_clips": len(subset)}
        for k in keys:
            arr = np.array([r[k] for r in subset], dtype=np.float64)
            out[f"mean_{k}"] = float(np.mean(arr))
            out[f"median_{k}"] = float(np.median(arr))
            out[f"std_{k}"] = float(np.std(arr))
        for k in optional_timing_keys:
            vals = [r[k] for r in subset if r.get(k) is not None]
            if vals:
                arr = np.array(vals, dtype=np.float64)
                out[f"mean_{k}"] = float(np.mean(arr))
                out[f"median_{k}"] = float(np.median(arr))
                out[f"std_{k}"] = float(np.std(arr))
        for vk in optional_vram_keys:
            vals = [r[vk] for r in subset if r.get(vk) is not None]
            if vals:
                out[f"max_{vk}"] = float(np.max(vals))
        mean_e2e = out["mean_e2e_s"]
        if mean_e2e > 0:
            mean_out_frames = float(np.mean([r["num_output_frames"] for r in subset]))
            out["effective_output_fps"] = float(mean_out_frames / mean_e2e)
            out["stage_share_pct"] = {
                "encoder_pct": round(100.0 * out["mean_encoder_s"] / mean_e2e, 2),
                "dit_pct": round(100.0 * out["mean_dit_s"] / mean_e2e, 2),
                "decoder_pct": round(100.0 * out["mean_decoder_s"] / mean_e2e, 2),
            }
        return out

    summary = {
        "resolution": records[0].get("resolution"),
        "num_input_frames": records[0].get("num_input_frames"),
        "num_output_frames": records[0].get("num_output_frames"),
        "num_inference_steps": records[0].get("num_inference_steps"),
        "all_clips": _agg(records),
    }
    steady = [r for r in records if r.get("is_steady_state", False)]
    if len(steady) > 0:
        summary["steady_state"] = _agg(steady)
    return summary


def build_output_paths(out_dir: str, rel_stem: str, ckpt_tag: str) -> dict[str, str]:
    """
    Place `vfi`, `input_low`, `gt` (plus optional `compare` and per-video `metrics`) into
    separate subdirectories under `out_dir`, preserving any nested `rel_stem` folder structure.
    """
    norm_stem = os.path.normpath(rel_stem)
    return {
        "vfi": os.path.join(out_dir, "vfi", f"{norm_stem}_vfi_{ckpt_tag}.mp4"),
        "input_low": os.path.join(out_dir, "input_low", f"{norm_stem}_input_low.mp4"),
        "gt": os.path.join(out_dir, "gt", f"{norm_stem}_gt.mp4"),
        "compare": os.path.join(out_dir, "compare", f"{norm_stem}_compare_{ckpt_tag}.mp4"),
        "metrics": os.path.join(out_dir, "metrics", f"{norm_stem}_metrics_{ckpt_tag}.json"),
    }


def is_video_task_complete(
    out_dir: str,
    rel_stem: str,
    ckpt_tag: str,
    args,
    video_path: Optional[str] = None,
    expected_config_hash: Optional[str] = None,
) -> bool:
    """
    Check whether all requested outputs for a video task already exist and are non-empty,
    and (when `expected_config_hash` is provided) verify the per-video atomic commit marker
    matches both `expected_config_hash` and the source video fingerprint so interrupted
    overwrites or same-name videos from different directories are never silently reused.
    """
    paths = build_output_paths(out_dir, rel_stem, ckpt_tag)
    if not _is_nonempty_file(paths["vfi"]):
        return False
    is_gt_mode = getattr(args, "gt_video", None) is not None
    if getattr(args, "save_inputs", True):
        if not _is_nonempty_file(paths["input_low"]):
            return False
        if is_gt_mode and not _is_nonempty_file(paths["gt"]):
            return False
    if getattr(args, "save_side_by_side", False) and not _is_nonempty_file(paths["compare"]):
        return False
    if is_gt_mode and not _is_nonempty_file(paths["metrics"]):
        return False
    if expected_config_hash is not None:
        task_meta_p = infer_task_meta_path(out_dir, rel_stem, ckpt_tag)
        if not os.path.isfile(task_meta_p):
            return False
        try:
            with open(task_meta_p, "r", encoding="utf-8") as f:
                tm = json.load(f)
        except Exception:
            return False
        if not isinstance(tm, dict):
            return False
        if str(tm.get("config_hash") or "") != str(expected_config_hash):
            return False
        if video_path is not None:
            cur_fp = _build_infer_file_fingerprint(video_path)
            if tm.get("source_video_fp") != cur_fp:
                return False
    return True


def process_single_low_fps_video(
    pipe: WanVideoPipeline,
    video_path: str,
    out_dir: str,
    rel_stem: str,
    ckpt_tag: str,
    args,
    rank_tag: str,
    show_progress: bool,
    exec_count_on_rank: int = 0,
    expected_config_hash: Optional[str] = None,
) -> Optional[dict]:
    paths = build_output_paths(out_dir, rel_stem, ckpt_tag)
    vfi_out_path = paths["vfi"]
    low_out_path = paths["input_low"]

    if args.skip_existing and is_video_task_complete(
        out_dir,
        rel_stem,
        ckpt_tag,
        args,
        video_path=video_path,
        expected_config_hash=expected_config_hash,
    ):
        print(f"{rank_tag} Skipping existing `{vfi_out_path}`.", flush=True)
        return None

    max_low_f = resolve_max_input_frames(args, is_gt_mode=False)
    raw_low_frames, in_fps = read_video_frames(video_path, max_frames=max_low_f)
    if len(raw_low_frames) < 2:
        raise ValueError(f"Video `{video_path}` has {len(raw_low_frames)} frames (< 2).")

    dup_pairs = count_consecutive_near_duplicate_frames(raw_low_frames)
    if dup_pairs > 0:
        print(
            f"{rank_tag} [Warn] `{os.path.basename(video_path)}` has {dup_pairs}/{len(raw_low_frames) - 1} "
            f"consecutive near-duplicate frame pairs in its raw bitstream (physically encoded duplicates, "
            f"not FFmpeg CFR padding).",
            flush=True,
        )

    num_chunks = compute_num_vfi_chunks(len(raw_low_frames), args.chunk_low_frames)
    print(
        f"{rank_tag} Start `{os.path.basename(video_path)}`: {len(raw_low_frames)} low-fps frames "
        f"@ {in_fps:.2f}fps -> {num_chunks} chunk(s) (chunk_low_frames={args.chunk_low_frames})",
        flush=True,
    )

    latency_record = None
    if args.first_clip_only:
        pred_frames, effective_low_frames, latency_record = run_first_clip_timed_inference(
            pipe=pipe,
            raw_low_frames=raw_low_frames,
            args=args,
            show_progress=show_progress,
            need_warmup=(exec_count_on_rank == 0),
        )
        latency_record["video"] = rel_stem
        latency_record["is_steady_state"] = bool(args.warmup_runs > 0 or exec_count_on_rank > 0)
    else:
        proc_low_frames, pads = preprocess_spatial_frames(raw_low_frames, args)
        effective_low_frames = unpad_frames(proc_low_frames, pads)
        pred_frames = run_vfi_inference_preprocessed(
            pipe,
            proc_low_frames,
            pads,
            args,
            show_progress=show_progress,
            log_prefix=rank_tag,
        )
        if args.replace_keyframes:
            for k_idx, src_frame in enumerate(effective_low_frames):
                out_idx = k_idx * args.vfi_stride
                if out_idx < len(pred_frames) and src_frame.size == pred_frames[out_idx].size:
                    pred_frames[out_idx] = src_frame

    out_fps = args.output_fps if args.output_fps is not None else in_fps * args.vfi_stride
    low_save_fps = out_fps / args.vfi_stride

    print(
        f"{rank_tag} Saving `{os.path.basename(video_path)}` "
        f"(vfi={len(pred_frames)}f@{out_fps:.2f}fps, input_low={len(effective_low_frames)}f@{low_save_fps:.2f}fps"
        f"{', compare' if args.save_side_by_side else ''})...",
        flush=True,
    )
    if expected_config_hash is not None:
        clear_video_task_meta(out_dir, rel_stem, ckpt_tag)
    save_video_silent(pred_frames, vfi_out_path, fps=out_fps, quality=args.video_quality)
    if args.save_inputs and (not args.skip_existing or not _is_nonempty_file(low_out_path)):
        save_video_silent(effective_low_frames, low_out_path, fps=low_save_fps, quality=args.video_quality)
    if args.save_side_by_side:
        cmp_frames = build_side_by_side_frames(effective_low_frames, pred_frames, vfi_stride=args.vfi_stride)
        save_video_silent(cmp_frames, paths["compare"], fps=out_fps, quality=args.video_quality)
    if expected_config_hash is not None:
        commit_video_task_meta(out_dir, rel_stem, ckpt_tag, video_path, expected_config_hash)

    lat_suffix = f" | {format_latency_brief(latency_record)}" if latency_record is not None else ""
    print(
        f"{rank_tag} Done `{os.path.basename(video_path)}` [{ckpt_tag}] -> "
        f"vfi: {len(pred_frames)}f@{out_fps:.2f}fps, input_low: {len(effective_low_frames)}f@{low_save_fps:.2f}fps, "
        f"size={pred_frames[0].size}{lat_suffix}",
        flush=True,
    )
    return latency_record


def process_single_gt_video(
    pipe: WanVideoPipeline,
    video_path: str,
    out_dir: str,
    rel_stem: str,
    ckpt_tag: str,
    args,
    rank_tag: str,
    show_progress: bool,
    exec_count_on_rank: int = 0,
    expected_config_hash: Optional[str] = None,
) -> tuple[Optional[dict], Optional[dict]]:
    paths = build_output_paths(out_dir, rel_stem, ckpt_tag)
    vfi_out_path = paths["vfi"]
    low_out_path = paths["input_low"]
    gt_out_path = paths["gt"]
    per_video_metric_path = paths["metrics"]

    if args.skip_existing and is_video_task_complete(
        out_dir,
        rel_stem,
        ckpt_tag,
        args,
        video_path=video_path,
        expected_config_hash=expected_config_hash,
    ):
        with open(per_video_metric_path, "r", encoding="utf-8") as f:
            cached_m = json.load(f)
        print(
            f"{rank_tag} Loaded existing metrics for `{rel_stem}` [{ckpt_tag}] (PSNR={cached_m['psnr_all']:.2f} dB).",
            flush=True,
        )
        return cached_m, None

    max_f = resolve_max_input_frames(args, is_gt_mode=True)
    raw_gt_frames, gt_fps = read_video_frames(video_path, max_frames=max_f)
    if len(raw_gt_frames) < args.vfi_stride + 1:
        raise ValueError(
            f"GT video `{video_path}` has {len(raw_gt_frames)} frames (< {args.vfi_stride + 1} required for stride={args.vfi_stride})."
        )

    valid_gt_len = ((len(raw_gt_frames) - 1) // args.vfi_stride) * args.vfi_stride + 1
    raw_gt_frames = raw_gt_frames[:valid_gt_len]
    raw_low_frames = raw_gt_frames[::args.vfi_stride]

    dup_pairs = count_consecutive_near_duplicate_frames(raw_low_frames)
    if dup_pairs > 0:
        print(
            f"{rank_tag} [Warn] GT `{rel_stem}` has {dup_pairs}/{len(raw_low_frames) - 1} "
            f"consecutive near-duplicate subsampled keyframe pairs in its raw bitstream.",
            flush=True,
        )

    num_chunks = compute_num_vfi_chunks(len(raw_low_frames), args.chunk_low_frames)
    print(
        f"{rank_tag} Start GT `{rel_stem}`: {len(raw_gt_frames)} GT frames ({len(raw_low_frames)} low-fps) "
        f"@ {gt_fps:.2f}fps -> {num_chunks} chunk(s)",
        flush=True,
    )

    # Spatially convert GT to target resolution (for PSNR/SSIM evaluation & `_gt.mp4` saving)
    spatial_divisor = int(getattr(args, "vfi_spatial_divisor", 16))
    if args.spatial_mode == "resize_crop":
        cropper = ImageCropAndResize(
            height=args.height,
            width=args.width,
            max_pixels=args.height * args.width,
            height_division_factor=spatial_divisor,
            width_division_factor=spatial_divisor,
        )
        gt_frames = [cropper(f) for f in raw_gt_frames]
    else:
        gt_frames = raw_gt_frames

    latency_record = None
    if args.first_clip_only:
        pred_frames, low_fps_frames, latency_record = run_first_clip_timed_inference(
            pipe=pipe,
            raw_low_frames=raw_low_frames,
            args=args,
            show_progress=show_progress,
            need_warmup=(exec_count_on_rank == 0),
        )
        latency_record["video"] = rel_stem
        latency_record["is_steady_state"] = bool(args.warmup_runs > 0 or exec_count_on_rank > 0)
    else:
        low_fps_frames = gt_frames[::args.vfi_stride]
        proc_low_frames, pads = (
            pad_frames_to_divisor(low_fps_frames, divisor=spatial_divisor)
            if args.spatial_mode == "pad"
            else (low_fps_frames, (0, 0, 0, 0))
        )
        pred_frames = run_vfi_inference_preprocessed(
            pipe,
            proc_low_frames,
            pads,
            args,
            show_progress=show_progress,
            log_prefix=rank_tag,
        )
        if args.replace_keyframes:
            for k_idx, src_frame in enumerate(low_fps_frames):
                out_idx = k_idx * args.vfi_stride
                if out_idx < len(pred_frames):
                    pred_frames[out_idx] = src_frame

    metrics = evaluate_vfi_predictions(
        pred_frames, gt_frames, vfi_stride=args.vfi_stride, metric_device=args.device
    )
    metrics["video"] = rel_stem
    metrics["video_path"] = video_path
    metrics["ckpt_tag"] = ckpt_tag
    if latency_record is not None:
        metrics["latency"] = latency_record

    out_fps = args.output_fps if args.output_fps is not None else gt_fps
    low_save_fps = out_fps / args.vfi_stride

    if expected_config_hash is not None:
        clear_video_task_meta(out_dir, rel_stem, ckpt_tag)
    save_video_silent(pred_frames, vfi_out_path, fps=out_fps, quality=args.video_quality)
    if args.save_inputs:
        if not args.skip_existing or not _is_nonempty_file(low_out_path):
            save_video_silent(low_fps_frames, low_out_path, fps=low_save_fps, quality=args.video_quality)
        if not args.skip_existing or not _is_nonempty_file(gt_out_path):
            save_video_silent(gt_frames, gt_out_path, fps=out_fps, quality=args.video_quality)
    if args.save_side_by_side:
        cmp_frames = build_side_by_side_frames(
            low_fps_frames, pred_frames, vfi_stride=args.vfi_stride, gt_frames=gt_frames
        )
        save_video_silent(cmp_frames, paths["compare"], fps=out_fps, quality=args.video_quality)

    os.makedirs(os.path.dirname(os.path.abspath(per_video_metric_path)), exist_ok=True)
    tmp_metric_p = f"{per_video_metric_path}.tmp.{os.getpid()}"
    with open(tmp_metric_p, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    os.replace(tmp_metric_p, per_video_metric_path)
    if expected_config_hash is not None:
        commit_video_task_meta(out_dir, rel_stem, ckpt_tag, video_path, expected_config_hash)

    lat_suffix = f" | {format_latency_brief(latency_record)}" if latency_record is not None else ""
    print(
        f"{rank_tag} Done `{rel_stem}` [{ckpt_tag}] ({gt_frames[0].size[0]}x{gt_frames[0].size[1]}) | "
        f"PSNR(all/inter/key): {metrics['psnr_all']:.2f} / {metrics['psnr_interpolated']:.2f} / {metrics['psnr_keyframes']:.2f} dB | "
        f"SSIM(all/inter): {metrics['ssim_all']:.4f} / {metrics['ssim_interpolated']:.4f}{lat_suffix}",
        flush=True,
    )
    return metrics, latency_record


def summarize_dataset_metrics(per_video_metrics: list[dict], failed_items: list[dict]) -> dict:
    if len(per_video_metrics) == 0:
        return {
            "num_succeeded_videos": 0,
            "num_failed_videos": len(failed_items),
            "failed_videos": failed_items,
        }

    def _mean(key: str) -> Optional[float]:
        vals = [m[key] for m in per_video_metrics if m.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    per_video_sorted = sorted(per_video_metrics, key=lambda d: d.get("video", ""))
    return {
        "num_succeeded_videos": len(per_video_sorted),
        "num_failed_videos": len(failed_items),
        "mean_psnr_all": _mean("psnr_all"),
        "mean_ssim_all": _mean("ssim_all"),
        "mean_psnr_interpolated": _mean("psnr_interpolated"),
        "mean_ssim_interpolated": _mean("ssim_interpolated"),
        "mean_psnr_keyframes": _mean("psnr_keyframes"),
        "mean_ssim_keyframes": _mean("ssim_keyframes"),
        "failed_videos": failed_items,
        "per_video": per_video_sorted,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Wan2.1-T2V-1.3B 480p Video Frame Interpolation (VFI) single-video / multi-GPU folder inference & evaluation."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input_video", "--input_path", dest="input_video", type=str,
        help="Path to a single low-FPS video OR a folder of low-FPS videos to interpolate.",
    )
    group.add_argument(
        "--gt_video", "--gt_path", dest="gt_video", type=str,
        help="Path to a single high-FPS GT video OR a folder of GT videos (subsamples [::vfi_stride], saves low-FPS/VFI/GT, and evaluates PSNR/SSIM).",
    )

    parser.add_argument("--output_dir", type=str, default="./outputs/vfi_480p", help="Output directory for generated & reference comparison videos.")
    parser.add_argument("--output_path", type=str, default=None, help="Optional legacy alias for `--output_dir` (or explicit `.mp4` path in single-video mode).")
    parser.add_argument(
        "--ckpt_tag",
        "--method_tag",
        dest="ckpt_tag",
        type=str,
        default=None,
        help="Optional explicit tag for output filenames (defaults to `<exp_dir>_<step>`, e.g. `repeat_step-4000`).",
    )
    parser.add_argument("--metrics_output", type=str, default=None, help="Optional JSON path for aggregated metrics in --gt_video mode (defaults to `<output_dir>/summary_metrics.json`).")
    parser.add_argument(
        "--first_clip_only", default=False, action="store_true",
        help="Only process the first single clip per video (first 17 frames in low-FPS mode, first 65 frames in GT mode) and profile E2E / encoder / DiT / decoder latency.",
    )
    parser.add_argument(
        "--warmup_runs", type=int, default=0,
        help="Optional untimed warmup runs per GPU on the first clip when --first_clip_only is enabled (e.g. 1 for single-video steady-state latency benchmark).",
    )
    parser.add_argument("--num_low_frames", type=int, default=None, help="Optional max frames per video in --input_video mode (defaults to 17 if --first_clip_only, else full video).")
    parser.add_argument("--num_gt_frames", type=int, default=None, help="Optional max GT frames per video in --gt_video mode (defaults to 65 if --first_clip_only, else full video).")
    parser.add_argument("--no_save_inputs", dest="save_inputs", action="store_false", default=True, help="Do not save `<stem>_input_low.mp4` and `<stem>_gt.mp4` reference videos.")
    parser.add_argument("--save_side_by_side", default=False, action="store_true", help="Also save a horizontally concatenated `<stem>_compare.mp4` comparison video.")
    parser.add_argument("--skip_existing", default=False, action="store_true", help="Skip videos whose output files already exist.")
    parser.add_argument("--video_quality", type=int, default=7, help="Output MP4 encoding quality (1-10, default: 7).")

    # Model & Checkpoint options
    parser.add_argument("--base_model_id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B", help="Base ModelScope/HF model ID.")
    parser.add_argument("--base_dit_path", type=str, default=None, help="Optional local path to base 16-ch DiT safetensors.")
    parser.add_argument("--t5_path", type=str, default=None, help="Optional local path to UMT5 weights.")
    parser.add_argument("--vae_path", type=str, default=None, help="Optional local path to Wan2.1 VAE weights.")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Optional local path to UMT5 tokenizer directory.")
    parser.add_argument("--dit_checkpoint", type=str, default=None, help="Path to full-finetuned 36-channel VFI DiT checkpoint (.safetensors).")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to VFI LoRA + patch_embedding checkpoint (.safetensors).")
    parser.add_argument("--lora_alpha", type=float, default=1.0, help="LoRA scaling factor.")
    parser.add_argument("--cached_prompt_emb_path", type=str, default=None, help="Optional path to `fixed_prompt_context.pt` to skip loading UMT5 when --cfg_scale=1.0.")

    # Generation & 480p VFI options
    parser.add_argument("--vfi_stride", type=int, default=4, help="Frame interpolation factor (default: 4).")
    parser.add_argument(
        "--vfi_trained_stride",
        type=int,
        default=None,
        help="Optional override for checkpoint's native trained stride (default: auto from `vfi_model_config.json`, else 4).",
    )
    parser.add_argument(
        "--vfi_stride_policy",
        choices=list(VFI_STRIDE_POLICIES),
        default="auto",
        help="`auto` (default) executes `< trained_stride` divisor factors (e.g. `2x`) via native `4x -> [::2]` subsampling; `direct` passes `--vfi_stride` directly.",
    )
    parser.add_argument(
        "--vfi_channel_order",
        choices=["auto", "mask_first", "latent_first"],
        default="auto",
        help="Channel order inside 20-ch `y` (`auto` reads sibling `vfi_model_config.json`, falling back to `latent_first`).",
    )
    parser.add_argument(
        "--vfi_cond_mode",
        choices=["auto", *VFI_COND_MODES],
        default="auto",
        help="Condition injection mode: `auto` (default, auto-detected from checkpoint metadata), `repeat`, `pre_interp`, or `framewise`.",
    )
    parser.add_argument(
        "--vfi_pre_interp_mode",
        choices=["auto", *VFI_PRE_INTERP_MODES],
        default="auto",
        help="Pre-interpolation operator when `--vfi_cond_mode pre_interp`: `auto` (default), `linear`, `nearest`, `zero`, or `rife`.",
    )
    parser.add_argument(
        "--vfi_token_attn_mode",
        choices=["auto", *VFI_TOKEN_ATTN_MODES],
        default="auto",
        help="Attention topology for `framewise_token`: `auto` (default, reads checkpoint metadata -> `bidirectional`), `bidirectional`, or `asymmetric`.",
    )
    parser.add_argument(
        "--disable_vfi_kv_cache",
        default=False,
        action="store_true",
        help="Disable inference Condition KV-Cache when running `framewise_token` with `asymmetric` attention (for numerical A/B diagnostics).",
    )
    mask_group = parser.add_mutually_exclusive_group()
    mask_group.add_argument(
        "--vfi_use_mask",
        dest="vfi_use_mask",
        action="store_true",
        default=None,
        help="Explicitly require 4-ch phase mask (36-ch DiT; default `None` auto-detects 36 vs 32 from checkpoint).",
    )
    mask_group.add_argument(
        "--no_vfi_mask",
        dest="vfi_use_mask",
        action="store_false",
        help="Explicitly disable 4-ch phase mask (32-ch DiT: `latents(16) + z_cond(16)`).",
    )
    parser.add_argument("--vfi_rife_repo_dir", type=str, default=None, help="Local `Practical-RIFE` repo path when using `pre_interp + rife`.")
    parser.add_argument("--vfi_rife_ckpt_path", type=str, default=None, help="Local RIFE `train_log` checkpoint path when using `pre_interp + rife`.")
    parser.add_argument("--vfi_rife_scale", type=float, default=1.0, help="RIFE optical-flow pyramid scale (default: 1.0).")
    parser.add_argument("--chunk_low_frames", type=int, default=17, help="Max low-FPS frames per inference window (default: 17 -> 65 output frames; set 0 to disable chunking).")
    parser.add_argument("--spatial_mode", choices=["resize_crop", "pad"], default="resize_crop", help="`resize_crop` (default): center-crop & resize input to 480p (--height 480 --width 832); `pad`: reflect-pad native resolution to multiple of 16.")
    parser.add_argument("--height", type=int, default=480, help="Target 480p height when --spatial_mode=resize_crop (default: 480).")
    parser.add_argument("--width", type=int, default=832, help="Target 480p width when --spatial_mode=resize_crop (default: 832).")
    parser.add_argument("--prompt", type=str, default=DEFAULT_VFI_FIXED_PROMPT, help="Text prompt (defaults to the fixed VFI prompt used in training).")
    parser.add_argument("--negative_prompt", type=str, default=DEFAULT_VFI_NEGATIVE_PROMPT, help="Negative prompt (used when --cfg_scale > 1.0).")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale (default: 1.0 to match fixed-prompt single-branch training).")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of Euler flow-matching denoising steps.")
    parser.add_argument("--sigma_shift", type=float, default=5.0, help="FlowMatchScheduler shift for Wan (default: 5.0).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--output_fps", type=float, default=None, help="Output video FPS (defaults to input_fps * vfi_stride, or gt_fps in --gt_video mode).")
    parser.add_argument("--replace_keyframes", default=False, action="store_true", help="Optional post-processing: replace keyframe indices (0, stride, ...) with exact input frames.")

    # Device & VRAM management
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--low_vram", default=False, action="store_true", help="Enable layer-level CPU offload for low-VRAM GPUs.")
    parser.add_argument("--fp8_offload", default=False, action="store_true", help="Combine --low_vram with FP8 weight storage.")
    parser.add_argument("--vram_limit", type=float, default=None, help="Optional VRAM budget in GB when --low_vram is enabled.")
    parser.add_argument("--tiled", default=False, action="store_true", help="Enable spatial tiled VAE encode/decode (not required on A100 @ 480p).")
    parser.add_argument("--tile_size_h", type=int, default=30)
    parser.add_argument("--tile_size_w", type=int, default=52)
    parser.add_argument("--tile_stride_h", type=int, default=15)
    parser.add_argument("--tile_stride_w", type=int, default=26)
    return parser.parse_args()


def main():
    args = parse_args()
    resolved_vfi_cfg = apply_resolved_vfi_config(args)
    is_distributed, rank, world_size, local_rank = init_distributed_context(args)

    target_path = args.input_video if args.input_video is not None else args.gt_video
    is_single_file = os.path.isfile(target_path)
    out_dir, stem_override = resolve_output_dir_and_override_stem(args, is_single_file=is_single_file)
    ckpt_tag = (
        _sanitize_tag_component(args.ckpt_tag)
        if getattr(args, "ckpt_tag", None)
        else extract_ckpt_step_tag(args.dit_checkpoint, args.lora_checkpoint)
    )
    all_tasks = discover_video_tasks(target_path, out_dir)
    if stem_override is not None and len(all_tasks) == 1:
        all_tasks = [(all_tasks[0][0], stem_override)]

    infer_cfg = build_infer_run_config(args)
    infer_cfg_hash = compute_infer_run_config_hash(infer_cfg)
    if args.skip_existing:
        validate_infer_skip_existing_meta(out_dir, ckpt_tag, infer_cfg, all_tasks)
    if rank == 0:
        meta_path = infer_meta_path_for_tag(out_dir, ckpt_tag)
        if (not args.skip_existing) or (not os.path.isfile(meta_path)):
            write_infer_run_meta(out_dir, ckpt_tag, infer_cfg)
    if is_distributed:
        dist.barrier()

    if args.skip_existing:
        completed_tasks = [
            t
            for t in all_tasks
            if is_video_task_complete(
                out_dir, t[1], ckpt_tag, args, video_path=t[0], expected_config_hash=infer_cfg_hash
            )
        ]
        pending_tasks = [
            t
            for t in all_tasks
            if not is_video_task_complete(
                out_dir, t[1], ckpt_tag, args, video_path=t[0], expected_config_hash=infer_cfg_hash
            )
        ]
        my_pending_tasks = pending_tasks[rank::world_size]
        my_tasks = (completed_tasks if rank == 0 else []) + my_pending_tasks
    else:
        completed_tasks = []
        pending_tasks = all_tasks
        my_pending_tasks = all_tasks[rank::world_size]
        my_tasks = my_pending_tasks

    if rank == 0:
        is_gt_mode = args.gt_video is not None
        mode_str = "GT Subsampling & Evaluation" if is_gt_mode else "Low-FPS Interpolation"
        max_f_info = resolve_max_input_frames(args, is_gt_mode=is_gt_mode)
        limit_str = f"first {max_f_info} frames" if max_f_info is not None else "full video"
        pre_str = f" ({args.vfi_pre_interp_mode})" if args.vfi_cond_mode == "pre_interp" else ""
        skip_str = (
            f" (skipping {len(completed_tasks)} done, {len(pending_tasks)} pending)"
            if args.skip_existing
            else ""
        )
        stride_spec = resolve_wan_vfi_exec_stride(
            target_stride=int(args.vfi_stride),
            trained_stride=int(getattr(args, "vfi_trained_stride", 4) or 4),
            policy=str(getattr(args, "vfi_stride_policy", "auto") or "auto"),
        )
        stride_str = (
            f" | Stride: {args.vfi_stride}x (via {stride_spec['exec_stride']}x[::"
            f"{stride_spec['subsample']}])"
            if stride_spec["adapted"]
            else f" | Stride: {args.vfi_stride}x"
        )
        print(
            f"[VFI] Mode: {mode_str} | Ckpt tag: {ckpt_tag} | Cond: {args.vfi_cond_mode}{pre_str} "
            f"(in_dim={args.vfi_in_dim}, mask={args.vfi_use_mask}){stride_str} | Frame limit: {limit_str} | "
            f"Total videos: {len(all_tasks)}{skip_str} | World size: {world_size} GPUs | Output dir: `{out_dir}`",
            flush=True,
        )

    if len(pending_tasks) > 0:
        predownload_on_main_rank_if_distributed(args, is_distributed=is_distributed, rank=rank)

    pipe = build_vfi_pipeline(args, rank=rank) if len(my_pending_tasks) > 0 else None
    show_pbar = (rank == 0)

    local_metrics: list[dict] = []
    local_latencies: list[dict] = []
    local_failures: list[dict] = []
    exec_count_on_rank = 0

    for local_idx, (video_path, rel_stem) in enumerate(my_tasks):
        rank_tag = f"[GPU {rank}/{world_size} | {local_idx + 1}/{len(my_tasks)}]"
        try:
            if args.input_video is not None:
                lat = process_single_low_fps_video(
                    pipe=pipe,
                    video_path=video_path,
                    out_dir=out_dir,
                    rel_stem=rel_stem,
                    ckpt_tag=ckpt_tag,
                    args=args,
                    rank_tag=rank_tag,
                    show_progress=show_pbar,
                    exec_count_on_rank=exec_count_on_rank,
                    expected_config_hash=infer_cfg_hash,
                )
                if lat is not None:
                    local_latencies.append(lat)
                    exec_count_on_rank += 1
            else:
                m, lat = process_single_gt_video(
                    pipe=pipe,
                    video_path=video_path,
                    out_dir=out_dir,
                    rel_stem=rel_stem,
                    ckpt_tag=ckpt_tag,
                    args=args,
                    rank_tag=rank_tag,
                    show_progress=show_pbar,
                    exec_count_on_rank=exec_count_on_rank,
                    expected_config_hash=infer_cfg_hash,
                )
                if m is not None:
                    local_metrics.append(m)
                if lat is not None:
                    local_latencies.append(lat)
                    exec_count_on_rank += 1
        except Exception as e:
            err_info = {"video": rel_stem, "video_path": video_path, "rank": rank, "error": str(e)}
            local_failures.append(err_info)
            print(f"{rank_tag} ERROR processing `{video_path}`: {e}\n{traceback.format_exc()}")

    if is_distributed:
        gathered_metrics = [None for _ in range(world_size)]
        gathered_latencies = [None for _ in range(world_size)]
        gathered_failures = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_metrics, local_metrics)
        dist.all_gather_object(gathered_latencies, local_latencies)
        dist.all_gather_object(gathered_failures, local_failures)
        all_metrics = [item for sublist in gathered_metrics for item in sublist]
        all_latencies = [item for sublist in gathered_latencies for item in sublist]
        all_failures = [item for sublist in gathered_failures for item in sublist]
    else:
        all_metrics = local_metrics
        all_latencies = local_latencies
        all_failures = local_failures

    if rank == 0:
        latency_summary = summarize_latency_records(all_latencies) if args.first_clip_only else None
        vfi_cfg_record = {
            "base_in_dim": getattr(args, "vfi_base_in_dim", 16),
            "in_dim": args.vfi_in_dim,
            "vfi_cond_mode": args.vfi_cond_mode,
            "vfi_pre_interp_mode": args.vfi_pre_interp_mode if args.vfi_cond_mode == "pre_interp" else None,
            "vfi_use_mask": args.vfi_use_mask,
            "vfi_channel_order": args.vfi_channel_order,
            "vfi_token_attn_mode": getattr(args, "vfi_token_attn_mode", None),
            "vfi_use_kv_cache": (
                bool(not getattr(args, "disable_vfi_kv_cache", False))
                if is_vfi_asymmetric_token_mode(args.vfi_cond_mode, getattr(args, "vfi_token_attn_mode", None))
                else None
            ),
            "metadata_source": resolved_vfi_cfg.get("metadata_source"),
        }
        if latency_summary is not None:
            latency_path = os.path.join(out_dir, f"latency_summary_{ckpt_tag}.json")
            os.makedirs(os.path.dirname(os.path.abspath(latency_path)), exist_ok=True)
            with open(latency_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "ckpt_tag": ckpt_tag,
                        "vfi_config": vfi_cfg_record,
                        "summary": latency_summary,
                        "per_video": all_latencies,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            print("\n[VFI] ==================== First-Clip Latency Summary ====================")
            print(json.dumps(latency_summary, indent=2, ensure_ascii=False))
            print(f"[VFI] Latency breakdown saved to `{latency_path}`.")

        if args.gt_video is not None:
            summary = summarize_dataset_metrics(all_metrics, all_failures)
            summary["ckpt_tag"] = ckpt_tag
            summary["vfi_config"] = vfi_cfg_record
            if latency_summary is not None:
                summary["latency_summary"] = latency_summary
            summary_path = (
                args.metrics_output
                if args.metrics_output is not None
                else os.path.join(out_dir, f"summary_metrics_{ckpt_tag}.json")
            )
            os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print("\n[VFI] ==================== Overall Evaluation Summary ====================")
            print(
                json.dumps(
                    {k: v for k, v in summary.items() if k != "per_video"},
                    indent=2,
                    ensure_ascii=False,
                )
            )
            print(f"[VFI] Detailed summary saved to `{summary_path}`.")
        else:
            succeeded = len(all_tasks) - len(all_failures)
            print(
                f"\n[VFI] Completed batch interpolation: {succeeded}/{len(all_tasks)} succeeded, "
                f"{len(all_failures)} failed. Outputs saved under `{out_dir}`."
            )

    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    if len(all_failures) > 0 and len(all_failures) == len(all_tasks):
        sys.exit(1)


if __name__ == "__main__":
    main()
