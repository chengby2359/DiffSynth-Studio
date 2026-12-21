from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import sys
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.video_io import (
    read_video_frames_passthrough,
    read_video_indices_passthrough,
    write_video_frames_mp4_silent,
)

SPATIAL_PROTOCOLS = ("resize_crop_480p", "native_pad", "scale_480p", "scale_1080p")
TASK_MODES = ("gt_subsample", "low_fps_input")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v")


def enable_offline_environment() -> None:
    """
    Enforce 100% pure-offline execution across DiffSynth, ModelScope, HuggingFace, and TorchHub.
    """
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["MODELSCOPE_OFFLINE"] = "1"


def is_offline_mode(explicit_offline: bool = False) -> bool:
    if explicit_offline:
        return True
    for env_key in ("DIFFSYNTH_SKIP_DOWNLOAD", "HF_HUB_OFFLINE", "MODELSCOPE_OFFLINE"):
        val = os.environ.get(env_key, "").strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
    return False


def build_uniform_positions(num_frames: int, interp_factor: int) -> tuple[list[int], list[int]]:
    """
    Construct observed `keyframe_positions` and unobserved `interp_positions` over `[0..num_frames-1]`
    such that `(num_frames - 1)` is divisible by `interp_factor` and both endpoints `0` and `num_frames - 1`
    are included in `keyframe_positions`.
    """
    if num_frames < 2:
        raise ValueError(f"`num_frames` must be >= 2, got {num_frames}.")
    if interp_factor < 2:
        raise ValueError(f"`interp_factor` must be >= 2, got {interp_factor}.")
    if (num_frames - 1) % interp_factor != 0:
        raise ValueError(
            f"(num_frames - 1) must be divisible by interp_factor, got num_frames={num_frames}, interp_factor={interp_factor}."
        )
    key_pos = list(range(0, num_frames, interp_factor))
    key_set = set(key_pos)
    interp_pos = [idx for idx in range(num_frames) if idx not in key_set]
    return key_pos, interp_pos


@dataclass
class BenchmarkClipTask:
    clip_id: str
    dataset: str
    subset: str
    interp_factor: int
    num_frames: int
    keyframe_positions: list[int]
    interp_positions: list[int]
    gt_frame_paths: list[str] = field(default_factory=list)
    source_video_path: Optional[str] = None
    gt_frame_indices: list[int] = field(default_factory=list)
    fps: float = 30.0
    metadata: dict = field(default_factory=dict)
    task_mode: str = "gt_subsample"
    input_frame_paths: list[str] = field(default_factory=list)
    input_frame_indices: list[int] = field(default_factory=list)

    @property
    def has_gt(self) -> bool:
        return self.task_mode == "gt_subsample"

    def __post_init__(self):
        self.clip_id = self.clip_id.replace("\\", "/").strip("/")
        if not self.clip_id:
            raise ValueError("`clip_id` cannot be empty.")
        if self.task_mode not in TASK_MODES:
            raise ValueError(f"Clip `{self.clip_id}` has unsupported task_mode={self.task_mode!r}. Expected {TASK_MODES}.")
        if self.num_frames < 2:
            raise ValueError(f"Clip `{self.clip_id}` has invalid num_frames={self.num_frames}.")
        key_set = set(self.keyframe_positions)
        interp_set = set(self.interp_positions)
        if key_set & interp_set:
            raise ValueError(f"Clip `{self.clip_id}` has overlapping keyframe_positions and interp_positions.")
        if sorted(key_set | interp_set) != list(range(self.num_frames)):
            raise ValueError(
                f"Clip `{self.clip_id}` keyframe + interp positions do not cover [0..{self.num_frames - 1}]."
            )
        if 0 not in key_set or (self.num_frames - 1) not in key_set:
            raise ValueError(
                f"Clip `{self.clip_id}` must include start (0) and end ({self.num_frames - 1}) in keyframe_positions."
            )

        if self.task_mode == "gt_subsample":
            has_frames = len(self.gt_frame_paths) > 0
            has_video = self.source_video_path is not None and len(self.source_video_path) > 0
            if has_frames == has_video:
                raise ValueError(
                    f"Clip `{self.clip_id}` must specify exactly one of `gt_frame_paths` or `source_video_path`."
                )
            if has_frames and len(self.gt_frame_paths) != self.num_frames:
                raise ValueError(
                    f"Clip `{self.clip_id}` gt_frame_paths length ({len(self.gt_frame_paths)}) != num_frames ({self.num_frames})."
                )
            if has_video:
                if not self.gt_frame_indices:
                    self.gt_frame_indices = list(range(self.num_frames))
                if len(self.gt_frame_indices) != self.num_frames:
                    raise ValueError(
                        f"Clip `{self.clip_id}` gt_frame_indices length ({len(self.gt_frame_indices)}) != num_frames ({self.num_frames})."
                    )
        else:
            # `low_fps_input` (no-GT custom low-FPS input videos / frame sequences)
            if self.gt_frame_paths or self.gt_frame_indices:
                raise ValueError(
                    f"Clip `{self.clip_id}` in `low_fps_input` mode must not specify `gt_frame_paths` or `gt_frame_indices`."
                )
            has_in_frames = len(self.input_frame_paths) > 0
            has_video = self.source_video_path is not None and len(self.source_video_path) > 0
            if has_in_frames == has_video:
                raise ValueError(
                    f"Clip `{self.clip_id}` in `low_fps_input` mode must specify exactly one of `input_frame_paths` or `source_video_path`."
                )
            expected_in_len = len(self.keyframe_positions)
            if has_in_frames and len(self.input_frame_paths) != expected_in_len:
                raise ValueError(
                    f"Clip `{self.clip_id}` input_frame_paths length ({len(self.input_frame_paths)}) != len(keyframe_positions) ({expected_in_len})."
                )
            if has_video:
                if not self.input_frame_indices:
                    self.input_frame_indices = list(range(expected_in_len))
                if len(self.input_frame_indices) != expected_in_len:
                    raise ValueError(
                        f"Clip `{self.clip_id}` input_frame_indices length ({len(self.input_frame_indices)}) != len(keyframe_positions) ({expected_in_len})."
                    )


def compute_manifest_hash(clips: list[BenchmarkClipTask]) -> str:
    hasher = hashlib.sha256()
    canonical = []
    for c in clips:
        if c.task_mode == "gt_subsample":
            # Preserve exact historical canonical schema for `gt_subsample` manifests so existing
            # benchmark directories keep identical `manifest_hash` values.
            canonical.append(
                {
                    "clip_id": c.clip_id,
                    "dataset": c.dataset,
                    "subset": c.subset,
                    "interp_factor": c.interp_factor,
                    "num_frames": c.num_frames,
                    "keyframe_positions": c.keyframe_positions,
                    "interp_positions": c.interp_positions,
                    "gt_frame_basenames": [os.path.basename(p) for p in c.gt_frame_paths],
                    "source_video_basename": os.path.basename(c.source_video_path) if c.source_video_path else None,
                    "gt_frame_indices": c.gt_frame_indices,
                }
            )
        else:
            canonical.append(
                {
                    "task_mode": c.task_mode,
                    "clip_id": c.clip_id,
                    "dataset": c.dataset,
                    "subset": c.subset,
                    "interp_factor": c.interp_factor,
                    "num_frames": c.num_frames,
                    "keyframe_positions": c.keyframe_positions,
                    "interp_positions": c.interp_positions,
                    "input_frame_basenames": [os.path.basename(p) for p in c.input_frame_paths],
                    "source_video_basename": os.path.basename(c.source_video_path) if c.source_video_path else None,
                    "input_frame_indices": c.input_frame_indices,
                }
            )
    payload = json.dumps(canonical, sort_keys=True, ensure_ascii=True).encode("utf-8")
    hasher.update(payload)
    return hasher.hexdigest()[:16]


@dataclass
class BenchmarkManifest:
    name: str
    dataset: str
    subset: str
    interp_factor: int
    clips: list[BenchmarkClipTask]
    created_at: str = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    manifest_hash: str = ""
    description: str = ""
    task_mode: str = "gt_subsample"

    @property
    def has_gt(self) -> bool:
        return self.task_mode == "gt_subsample"

    def __post_init__(self):
        if self.task_mode not in TASK_MODES:
            raise ValueError(f"Unsupported manifest task_mode={self.task_mode!r}. Expected {TASK_MODES}.")
        if self.clips:
            clip_modes = {c.task_mode for c in self.clips}
            if len(clip_modes) > 1:
                raise ValueError(f"Manifest `{self.name}` mixes incompatible clip task modes: {sorted(clip_modes)}.")
            only_mode = next(iter(clip_modes))
            if self.task_mode != only_mode:
                self.task_mode = only_mode
        if not self.manifest_hash:
            self.manifest_hash = compute_manifest_hash(self.clips)

    def to_dict(self) -> dict:
        out = {
            "name": self.name,
            "dataset": self.dataset,
            "subset": self.subset,
            "interp_factor": self.interp_factor,
            "num_clips": len(self.clips),
            "created_at": self.created_at,
            "manifest_hash": self.manifest_hash,
            "description": self.description,
        }
        if self.task_mode != "gt_subsample":
            out["task_mode"] = self.task_mode
        out["clips"] = [
            (
                {
                    k: v
                    for k, v in dataclasses.asdict(c).items()
                    if not (c.task_mode == "gt_subsample" and k in ("task_mode", "input_frame_paths", "input_frame_indices"))
                }
            )
            for c in self.clips
        ]
        return out

    def save(self, path: str) -> str:
        abs_path = os.path.abspath(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return abs_path

    @classmethod
    def load(cls, path: str) -> "BenchmarkManifest":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        manifest_task_mode = str(raw.get("task_mode", "gt_subsample") or "gt_subsample")
        clips: list[BenchmarkClipTask] = []
        for item in raw["clips"]:
            item_copy = dict(item)
            item_copy.setdefault("task_mode", manifest_task_mode)
            clips.append(BenchmarkClipTask(**item_copy))
        computed_hash = compute_manifest_hash(clips)
        stored_hash = str(raw.get("manifest_hash", "") or "")
        if stored_hash and stored_hash != computed_hash:
            warnings.warn(
                f"[Manifest] Content hash mismatch in `{path}`: stored `{stored_hash}` != "
                f"computed `{computed_hash}`. Using recomputed content hash `{computed_hash}`."
            )
        return cls(
            name=raw["name"],
            dataset=raw["dataset"],
            subset=raw["subset"],
            interp_factor=int(raw["interp_factor"]),
            clips=clips,
            created_at=raw.get("created_at", ""),
            manifest_hash=computed_hash,
            description=raw.get("description", ""),
            task_mode=manifest_task_mode,
        )


def is_first_window_manifest(manifest: BenchmarkManifest) -> bool:
    """Return True if a `low_fps_input` manifest represents single-window (e.g. 17->65f) clips."""
    if manifest.clips:
        wmodes = {str(c.metadata.get("window_mode", "")).lower() for c in manifest.clips if isinstance(c.metadata, dict)}
        if "first_window" in wmodes and "full_video" not in wmodes:
            return True
        if "full_video" in wmodes and "first_window" not in wmodes:
            return False
    return str(manifest.subset or "").lower().startswith("first")


def resolve_tri_state_bool(raw: Optional[str | bool], default_val: bool, arg_name: str = "flag") -> bool:
    if raw is None:
        return bool(default_val)
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in ("", "auto"):
        return bool(default_val)
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid value for `{arg_name}`: {raw!r}. Expected `auto`, `true`/`1`, or `false`/`0`.")


def load_task_raw_gt_frames(task: BenchmarkClipTask) -> tuple[list[Image.Image], float]:
    """
    Load raw RGB PIL ground-truth frames for a `BenchmarkClipTask` from either image files or a video file.
    """
    if not task.has_gt:
        raise ValueError(
            f"Clip `{task.clip_id}` has task_mode=`{task.task_mode}` (no ground-truth frames). "
            "Use `load_task_input_and_gt_frames(...)` instead of `load_task_raw_gt_frames(...)`."
        )
    if task.gt_frame_paths:
        frames: list[Image.Image] = []
        for p in task.gt_frame_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Missing GT frame `{p}` for clip `{task.clip_id}`.")
            with Image.open(p) as im:
                frames.append(im.convert("RGB"))
        return frames, float(task.fps)

    if not task.source_video_path or not os.path.isfile(task.source_video_path):
        raise FileNotFoundError(f"Missing source video `{task.source_video_path}` for clip `{task.clip_id}`.")

    try:
        return read_video_indices_passthrough(
            task.source_video_path,
            task.gt_frame_indices,
            default_fps=float(task.fps or 30.0),
        )
    except ValueError as err:
        raise ValueError(
            f"Source video `{task.source_video_path}` ended early for clip `{task.clip_id}`: {err}"
        ) from err


def load_task_raw_input_frames(task: BenchmarkClipTask) -> tuple[list[Image.Image], float, float]:
    """
    Load raw low-FPS input keyframes for a `low_fps_input` task (audio strictly discarded).
    Returns `(raw_keyframes, output_fps, input_fps)`.
    """
    meta = task.metadata if isinstance(task.metadata, dict) else {}
    default_in_fps = float(meta.get("input_fps") or (float(task.fps or 30.0) / max(1, int(task.interp_factor))))

    if task.input_frame_paths:
        frames: list[Image.Image] = []
        for p in task.input_frame_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Missing input frame `{p}` for clip `{task.clip_id}`.")
            with Image.open(p) as im:
                frames.append(im.convert("RGB"))
        out_fps = float(task.fps) if task.fps and task.fps > 0 else default_in_fps * float(task.interp_factor)
        return frames, out_fps, default_in_fps

    if not task.source_video_path or not os.path.isfile(task.source_video_path):
        raise FileNotFoundError(f"Missing source video `{task.source_video_path}` for clip `{task.clip_id}`.")

    try:
        frames, probed_in_fps = read_video_indices_passthrough(
            task.source_video_path,
            task.input_frame_indices,
            default_fps=default_in_fps,
        )
    except ValueError as err:
        raise ValueError(
            f"Source video `{task.source_video_path}` ended early for clip `{task.clip_id}`: {err}"
        ) from err
    in_fps = float(meta.get("input_fps") or probed_in_fps or default_in_fps)
    out_fps = float(task.fps) if task.fps and task.fps > 0 else in_fps * float(task.interp_factor)
    return frames, out_fps, in_fps


def format_spatial_target_size(spatial_protocol: str, width: int, height: int) -> str:
    if spatial_protocol == "resize_crop_480p":
        return f"{int(width)}x{int(height)}"
    if spatial_protocol == "native_pad":
        return "native"
    if spatial_protocol == "scale_480p":
        return "short_side_480"
    if spatial_protocol == "scale_1080p":
        return "short_side_1080"
    raise ValueError(f"Unsupported spatial_protocol `{spatial_protocol}`. Expected one of {SPATIAL_PROTOCOLS}.")


def _crop_and_resize_pil(image: Image.Image, target_height: int, target_width: int) -> Image.Image:
    """
    Pure-PIL bit-exact equivalent of `diffsynth.core.data.operators.ImageCropAndResize`
    (aspect-preserving bilinear resize + center crop), keeping `manifest_schema.py` free of
    `diffsynth` / `torchvision` imports so external Python 3.7+ adapter environments work seamlessly.
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    scale = max(float(target_width) / float(width), float(target_height) / float(height))
    resized_w = int(round(width * scale))
    resized_h = int(round(height * scale))
    resized = rgb.resize((resized_w, resized_h), Image.BILINEAR)
    crop_left = int(round((resized_w - target_width) / 2.0))
    crop_top = int(round((resized_h - target_height) / 2.0))
    return resized.crop((crop_left, crop_top, crop_left + target_width, crop_top + target_height))


def _scale_short_side_even_pil(image: Image.Image, target_short_side: int) -> Image.Image:
    """
    Aspect-preserving short-side scaling without cropping (landscape & portrait safe):
      - If `min(W, H) == target_short_side` and both `W` and `H` are even, returns `rgb` untouched
        (zero resampling loss, e.g. 1920x1080 under `scale_1080p` or 854x480 under `scale_480p`).
      - Otherwise sets short side to `target_short_side` and rounds long side to the nearest
        positive even integer (e.g. 16:9 -> 854x480 / 1920x1080; 9:16 -> 480x854 / 1080x1920).
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    short_side = min(w, h)
    if short_side == target_short_side and (w % 2 == 0) and (h % 2 == 0):
        return rgb

    scale = float(target_short_side) / float(short_side)
    if h <= w:
        new_h = int(target_short_side)
        new_w = max(2, int(round((float(w) * scale) / 2.0)) * 2)
    else:
        new_w = int(target_short_side)
        new_h = max(2, int(round((float(h) * scale) / 2.0)) * 2)

    if (new_w, new_h) == (w, h):
        return rgb
    resample = Image.LANCZOS if scale < 1.0 else Image.BICUBIC
    return rgb.resize((new_w, new_h), resample)


def scale_frames_short_side_even(
    frames: list[Image.Image],
    target_short_side: int,
) -> list[Image.Image]:
    if target_short_side <= 0 or target_short_side % 2 != 0:
        raise ValueError(f"`target_short_side` must be a positive even integer, got {target_short_side}.")
    return [_scale_short_side_even_pil(im, target_short_side=target_short_side) for im in frames]


def apply_eval_spatial_protocol(
    raw_frames: list[Image.Image],
    spatial_protocol: str = "resize_crop_480p",
    target_height: int = 480,
    target_width: int = 832,
) -> list[Image.Image]:
    """
    Produce canonical spatially aligned RGB PIL frames for a given spatial protocol:
      - `resize_crop_480p`: aspect-preserving center-crop + resize to `(target_height, target_width)`
        (matching `Wan2.1/2.2-VFI` training & `infer_vfi.py`).
      - `native_pad`: keep exact native resolution untouched (models pad internally to their divisor
        and crop back to exact native `(W, H)` before saving outputs).
      - `scale_480p`: aspect-preserving short-side scaling to 480 (long side rounded to even, no crop,
        zero-resize if already exact even 480p; models pad/unpad internally).
      - `scale_1080p`: aspect-preserving short-side scaling to 1080 (long side rounded to even, no crop,
        zero-resize if already exact even 1080p; models pad/unpad internally).
    """
    if spatial_protocol not in SPATIAL_PROTOCOLS:
        raise ValueError(f"Unsupported spatial_protocol `{spatial_protocol}`. Expected one of {SPATIAL_PROTOCOLS}.")
    if len(raw_frames) == 0:
        return []
    if spatial_protocol == "native_pad":
        return [im.convert("RGB") for im in raw_frames]
    if spatial_protocol == "scale_480p":
        return scale_frames_short_side_even(raw_frames, target_short_side=480)
    if spatial_protocol == "scale_1080p":
        return scale_frames_short_side_even(raw_frames, target_short_side=1080)

    if target_height % 16 != 0 or target_width % 16 != 0:
        raise ValueError(
            f"`resize_crop_480p` target dimensions must be divisible by 16, got ({target_height}, {target_width})."
        )
    return [_crop_and_resize_pil(im, target_height=target_height, target_width=target_width) for im in raw_frames]


def load_task_input_and_gt_frames(
    task: BenchmarkClipTask,
    spatial_protocol: str = "resize_crop_480p",
    target_height: int = 480,
    target_width: int = 832,
) -> tuple[list[Image.Image], Optional[list[Image.Image]], float, float]:
    """
    Unified frame loader supporting both `gt_subsample` (public benchmarks) and `low_fps_input`
    (custom low-FPS videos without GT).
    Returns `(keyframes, eval_gt_or_None, output_fps, input_fps)`.
    """
    if task.has_gt:
        raw_gt, fps = load_task_raw_gt_frames(task)
        eval_gt = apply_eval_spatial_protocol(
            raw_gt,
            spatial_protocol=spatial_protocol,
            target_height=target_height,
            target_width=target_width,
        )
        keyframes = extract_input_keyframes(eval_gt, task.keyframe_positions)
        out_fps = float(fps)
        in_fps = out_fps / float(max(1, int(task.interp_factor)))
        return keyframes, eval_gt, out_fps, in_fps

    raw_kf, out_fps, in_fps = load_task_raw_input_frames(task)
    keyframes = apply_eval_spatial_protocol(
        raw_kf,
        spatial_protocol=spatial_protocol,
        target_height=target_height,
        target_width=target_width,
    )
    return keyframes, None, float(out_fps), float(in_fps)


def extract_input_keyframes(eval_gt_frames: list[Image.Image], keyframe_positions: list[int]) -> list[Image.Image]:
    return [eval_gt_frames[pos] for pos in keyframe_positions]


def pad_frames_for_divisor(
    frames: list[Image.Image],
    divisor: int = 16,
    mode: str = "reflect",
) -> tuple[list[Image.Image], tuple[int, int, int, int]]:
    """
    Symmetrically pad a list of RGB PIL frames so `(height, width)` become multiples of `divisor`.
    Returns `(padded_frames, (pad_top, pad_bottom, pad_left, pad_right))`.
    """
    if len(frames) == 0:
        return [], (0, 0, 0, 0)
    w, h = frames[0].size
    pad_h = (divisor - (h % divisor)) % divisor
    pad_w = (divisor - (w % divisor)) % divisor
    if pad_h == 0 and pad_w == 0:
        return frames, (0, 0, 0, 0)

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    # Fallback to `edge` if image is smaller than pad width (rare tiny synthetic tests)
    eff_mode = mode
    if mode == "reflect" and (h <= max(pad_top, pad_bottom) or w <= max(pad_left, pad_right)):
        eff_mode = "edge"

    padded: list[Image.Image] = []
    for img in frames:
        arr = np.asarray(img.convert("RGB"))
        arr_pad = np.pad(
            arr,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode=eff_mode,
        )
        padded.append(Image.fromarray(arr_pad))
    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def unpad_frames(
    frames: list[Image.Image],
    pads: tuple[int, int, int, int],
) -> list[Image.Image]:
    pad_top, pad_bottom, pad_left, pad_right = pads
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return frames
    if len(frames) == 0:
        return []
    w, h = frames[0].size
    return [
        img.crop((pad_left, pad_top, w - pad_right, h - pad_bottom))
        for img in frames
    ]


CLIP_META_FILENAME = ".clip_meta.json"
CLIP_META_VERSION = 1


def clip_prediction_dir(method_out_dir: str, clip_id: str) -> str:
    rel_parts = [p for p in clip_id.replace("\\", "/").split("/") if p and p not in (".", "..")]
    return os.path.join(method_out_dir, "predictions", *rel_parts)


def clip_video_path(method_out_dir: str, clip_id: str) -> str:
    rel_parts = [p for p in clip_id.replace("\\", "/").split("/") if p and p not in (".", "..")]
    if not rel_parts:
        raise ValueError(f"Invalid clip_id `{clip_id}`.")
    return os.path.join(method_out_dir, "videos", *rel_parts[:-1], f"{rel_parts[-1]}.mp4")


def clip_input_low_video_path(input_low_dir: str, clip_id: str) -> str:
    rel_parts = [p for p in clip_id.replace("\\", "/").split("/") if p and p not in (".", "..")]
    if not rel_parts:
        raise ValueError(f"Invalid clip_id `{clip_id}`.")
    return os.path.join(input_low_dir, *rel_parts[:-1], f"{rel_parts[-1]}.mp4")


def save_input_low_video_if_needed(
    keyframes: list[Image.Image],
    input_low_dir: str,
    clip_id: str,
    input_fps: float,
    quality: int = 7,
    overwrite: bool = False,
) -> str:
    """
    Write the spatially preprocessed low-FPS input reference MP4 (audio discarded) atomically.
    Skips safely when already present (unless `overwrite=True`), so multiple methods sharing
    the same `--save_input_low_dir` avoid redundant encoding.
    """
    out_path = clip_input_low_video_path(input_low_dir, clip_id)
    if (not overwrite) and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
        return out_path
    return write_video_frames_mp4_silent(keyframes, out_path, fps=input_fps, quality=quality)


def save_clip_outputs(
    frames: list[Image.Image],
    method_out_dir: str,
    clip_id: str,
    fps: float = 30.0,
    save_pngs: bool = True,
    save_video: bool = False,
    video_quality: int = 7,
    config_hash: Optional[str] = None,
    efficiency_record: Optional[dict] = None,
) -> dict:
    """
    Atomically write per-clip outputs:
      - Lossless PNG frames under `<method_out_dir>/predictions/<clip_id>/0000.png..` when `save_pngs=True`;
      - Standalone audio-free MP4 under `<method_out_dir>/videos/<clip_id>.mp4` when `save_video=True`;
      - Commit marker `<method_out_dir>/predictions/<clip_id>/.clip_meta.json` (always written when
        `config_hash` is provided so `--skip_existing` and persisted latency recovery work identically
        for both PNG and video-only modes).
    """
    pred_dir = clip_prediction_dir(method_out_dir, clip_id)
    os.makedirs(pred_dir, exist_ok=True)
    meta_path = os.path.join(pred_dir, CLIP_META_FILENAME)
    if os.path.isfile(meta_path):
        try:
            os.remove(meta_path)
        except OSError:
            pass

    if save_pngs:
        for idx, img in enumerate(frames):
            img.convert("RGB").save(os.path.join(pred_dir, f"{idx:04d}.png"), format="PNG", compress_level=1)

    video_out_path: Optional[str] = None
    if save_video:
        video_out_path = clip_video_path(method_out_dir, clip_id)
        write_video_frames_mp4_silent(frames, video_out_path, fps=fps, quality=video_quality)

    if config_hash is not None:
        meta_payload = {
            "clip_id": clip_id,
            "num_frames": int(len(frames)),
            "config_hash": str(config_hash),
            "has_pngs": bool(save_pngs),
            "has_video": bool(save_video),
        }
        if isinstance(efficiency_record, dict):
            meta_payload["efficiency_record"] = efficiency_record
        write_json_atomic(meta_path, meta_payload)

    return {
        "prediction_dir": pred_dir if save_pngs else None,
        "video_path": video_out_path,
        "meta_path": meta_path if config_hash is not None else None,
    }


def has_complete_clip_outputs(
    method_out_dir: str,
    clip_id: str,
    expected_len: int,
    require_pngs: bool = True,
    require_video: bool = False,
    expected_config_hash: Optional[str] = None,
    allow_legacy_unmarked: bool = True,
) -> bool:
    if require_pngs:
        out_dir = clip_prediction_dir(method_out_dir, clip_id)
        if not os.path.isdir(out_dir):
            return False
        for idx in range(expected_len):
            fpath = os.path.join(out_dir, f"{idx:04d}.png")
            if not os.path.isfile(fpath) or os.path.getsize(fpath) == 0:
                return False

    if require_video:
        vpath = clip_video_path(method_out_dir, clip_id)
        if not os.path.isfile(vpath) or os.path.getsize(vpath) == 0:
            return False

    if not require_pngs and not require_video:
        return False

    if expected_config_hash is not None:
        meta_path = os.path.join(clip_prediction_dir(method_out_dir, clip_id), CLIP_META_FILENAME)
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    cm = json.load(f)
            except Exception:
                return False
            if not isinstance(cm, dict):
                return False
            if str(cm.get("config_hash") or "") != str(expected_config_hash):
                return False
            if int(cm.get("num_frames", -1)) != int(expected_len):
                return False
            return True
        return bool(allow_legacy_unmarked and require_pngs and not require_video)
    return True


def load_prediction_frames_auto(
    method_out_dir: str,
    clip_id: str,
    expected_len: int,
) -> list[Image.Image]:
    """
    Load predicted frames for `clip_id` from lossless PNGs if complete, otherwise fall back to
    decoding `<method_out_dir>/videos/<clip_id>.mp4` in 1:1 passthrough mode.
    """
    if has_complete_prediction_pngs(method_out_dir, clip_id, expected_len):
        return load_prediction_frames_png(method_out_dir, clip_id, expected_len)

    vpath = clip_video_path(method_out_dir, clip_id)
    if os.path.isfile(vpath) and os.path.getsize(vpath) > 0:
        frames, _ = read_video_frames_passthrough(vpath, max_frames=expected_len)
        if len(frames) != expected_len:
            raise RuntimeError(
                f"Predicted video `{vpath}` decoded {len(frames)} frames, expected {expected_len} for `{clip_id}`."
            )
        return frames

    raise FileNotFoundError(
        f"Neither complete PNGs under `{clip_prediction_dir(method_out_dir, clip_id)}` nor video `{vpath}` "
        f"were found for clip `{clip_id}`."
    )


def compute_infer_config_hash(infer_config: dict) -> str:
    """Deterministic short SHA-256 fingerprint of a normalized inference config dictionary."""
    normalized = {k: _normalize_compat_value(k, v) for k, v in infer_config.items()}
    payload = json.dumps(normalized, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def save_prediction_frames_png(
    frames: list[Image.Image],
    method_out_dir: str,
    clip_id: str,
    config_hash: Optional[str] = None,
    efficiency_record: Optional[dict] = None,
) -> str:
    out_dir = clip_prediction_dir(method_out_dir, clip_id)
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, CLIP_META_FILENAME)
    if os.path.isfile(meta_path):
        try:
            os.remove(meta_path)
        except OSError:
            pass
    for idx, img in enumerate(frames):
        img.convert("RGB").save(os.path.join(out_dir, f"{idx:04d}.png"), format="PNG", compress_level=1)
    if config_hash is not None:
        meta_payload = {
            "clip_id": clip_id,
            "num_frames": int(len(frames)),
            "config_hash": str(config_hash),
        }
        if isinstance(efficiency_record, dict):
            meta_payload["efficiency_record"] = efficiency_record
        write_json_atomic(meta_path, meta_payload)
    return out_dir


def load_persisted_clip_efficiency_records(
    method_out_dir: str,
    clip_ids: list[str],
    expected_config_hash: Optional[str] = None,
) -> list[dict]:
    """
    Recover per-clip efficiency records committed into `<clip_dir>/.clip_meta.json`
    so an interrupted run resumed with `--skip_existing` retains timings & VRAM from
    previously completed clips whose config hash matches the current run.
    """
    recovered: list[dict] = []
    for cid in clip_ids:
        meta_path = os.path.join(clip_prediction_dir(method_out_dir, cid), CLIP_META_FILENAME)
        if not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                cm = json.load(f)
        except Exception:
            continue
        if not isinstance(cm, dict):
            continue
        if expected_config_hash is not None and str(cm.get("config_hash") or "") != str(expected_config_hash):
            continue
        rec = cm.get("efficiency_record")
        if isinstance(rec, dict) and rec.get("clip_id"):
            recovered.append(rec)
    return recovered


def has_complete_prediction_pngs(
    method_out_dir: str,
    clip_id: str,
    expected_len: int,
    expected_config_hash: Optional[str] = None,
    allow_legacy_unmarked: bool = True,
) -> bool:
    out_dir = clip_prediction_dir(method_out_dir, clip_id)
    if not os.path.isdir(out_dir):
        return False
    for idx in range(expected_len):
        fpath = os.path.join(out_dir, f"{idx:04d}.png")
        if not os.path.isfile(fpath) or os.path.getsize(fpath) == 0:
            return False
    if expected_config_hash is not None:
        meta_path = os.path.join(out_dir, CLIP_META_FILENAME)
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    cm = json.load(f)
            except Exception:
                return False
            if not isinstance(cm, dict):
                return False
            if str(cm.get("config_hash") or "") != str(expected_config_hash):
                return False
            if int(cm.get("num_frames", -1)) != int(expected_len):
                return False
            return True
        return bool(allow_legacy_unmarked)
    return True


def prepare_fresh_overwrite_dir(method_out_dir: str) -> None:
    """
    Remove stale top-level summaries before a fresh overwrite run (`--skip_existing` disabled)
    so an interrupted overwrite followed by `--skip_existing` never merges old timings or
    retains stale evaluation reports from a prior configuration.
    """
    abs_out = os.path.abspath(method_out_dir)
    for fn in ("efficiency_summary.json", "eval_summary.json", "per_clip_metrics.jsonl"):
        fpath = os.path.join(abs_out, fn)
        if os.path.isfile(fpath):
            try:
                os.remove(fpath)
            except OSError:
                pass


def should_allow_legacy_unmarked_clips(existing_meta: Optional[dict]) -> bool:
    """
    Allow skipping clips without `.clip_meta.json` ONLY for untouched legacy completed
    directories created before per-clip config fingerprinting (`clip_meta_version`).
    Modern runs (and any interrupted overwrite writing `clip_meta_version=1`) strictly
    require matching per-clip `.clip_meta.json`.
    """
    if not isinstance(existing_meta, dict):
        return False
    if existing_meta.get("clip_meta_version") is not None:
        return False
    if str(existing_meta.get("status") or "").lower() == "running":
        return False
    return True


def load_prediction_frames_png(
    method_out_dir: str,
    clip_id: str,
    expected_len: int,
) -> list[Image.Image]:
    out_dir = clip_prediction_dir(method_out_dir, clip_id)
    if not os.path.isdir(out_dir):
        raise FileNotFoundError(f"Prediction directory missing for `{clip_id}`: `{out_dir}`")
    frames: list[Image.Image] = []
    for idx in range(expected_len):
        fpath = os.path.join(out_dir, f"{idx:04d}.png")
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"Missing predicted frame `{fpath}` for clip `{clip_id}`.")
        with Image.open(fpath) as im:
            frames.append(im.convert("RGB"))
    return frames


def write_json_atomic(path: str, payload: dict) -> None:
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, abs_path)


def build_path_fingerprint(path: Optional[str]) -> Optional[dict]:
    """
    Build a normalized fingerprint for a local checkpoint/file path so `--skip_existing`
    detects both path switches and in-place file overwrites.
    """
    if not path:
        return None
    abs_p = os.path.abspath(str(path))
    if os.path.isfile(abs_p):
        st = os.stat(abs_p)
        return {
            "path": abs_p,
            "size_bytes": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
    return {"path": abs_p}


def has_any_prediction_pngs(method_out_dir: str) -> bool:
    pred_root = os.path.join(os.path.abspath(method_out_dir), "predictions")
    if os.path.isdir(pred_root):
        for _, _, files in os.walk(pred_root):
            for fn in files:
                if fn.lower().endswith(".png"):
                    return True
    vid_root = os.path.join(os.path.abspath(method_out_dir), "videos")
    if os.path.isdir(vid_root):
        for _, _, files in os.walk(vid_root):
            for fn in files:
                if fn.lower().endswith(VIDEO_EXTENSIONS):
                    return True
    return False


_PATH_CONFIG_KEYS = frozenset(
    {
        "dit_checkpoint",
        "lora_checkpoint",
        "base_dit_path",
        "vae_path",
        "ckpt_path",
        "repo_dir",
        "vfi_rife_repo_dir",
        "vfi_rife_ckpt_dir",
    }
)

_LEGACY_DIFFUSION_ONLY_KEYS = frozenset(
    {
        "cfg_scale",
        "num_inference_steps",
        "sigma_shift",
        "seed",
        "prompt",
        "negative_prompt",
    }
)
_LEGACY_VAE_ONLY_KEYS = frozenset(
    {
        "tiled",
        "tile_size",
        "tile_stride",
        "replace_keyframes",
        "vae_path",
        "low_vram",
        "fp8_offload",
        "vram_limit",
    }
)
_LEGACY_WAN_VFI_ONLY_KEYS = frozenset(
    {
        "dit_checkpoint",
        "dit_checkpoint_fp",
        "lora_checkpoint",
        "lora_checkpoint_fp",
        "lora_alpha",
        "base_dit_path",
        "vfi_base_in_dim",
        "vfi_in_dim",
        "vfi_cond_mode",
        "vfi_pre_interp_mode",
        "vfi_use_mask",
        "vfi_channel_order",
        "vfi_rife_scale",
        "vfi_rife_repo_dir",
        "vfi_rife_ckpt_dir",
        "vfi_rife_flownet_fp",
        "vfi_rife_model_py_fp",
        "vfi_token_attn_mode",
        "vfi_use_kv_cache",
        "chunk_low_frames",
        "prompt_cache_fp",
    }
)

# Newly introduced `infer_config` keys that may be absent from older `run_meta.json` files
# generated before those fields existed. When the key is present in `existing_cfg` (including
# explicit `None`), strict comparison still applies.
_SCHEMA_UPGRADE_OPTIONAL_INFER_KEYS = frozenset({"prompt_cache_fp"})

# Non-default mode-extension keys that are ONLY emitted into `current_infer_config` when an
# explicit new execution mode is active (e.g. `asymmetric` token attention, KV-cache toggle,
# or `2x -> 4x[::2]` stride adaptation). Legacy `run_meta.json` files lacking these keys MUST
# NOT be silently reused for these non-default modes.
_LEGACY_NONDEFAULT_REQUIRED_INFER_KEYS = frozenset(
    {
        "vfi_token_attn_mode",
        "vfi_use_kv_cache",
        "vfi_exec_stride",
        "vfi_output_subsample",
    }
)


def _legacy_ignored_keys_for_method(method: Optional[str]) -> set[str]:
    ignored: set[str] = set()
    if method not in ("wan_vfi", "wan_fun_inp"):
        ignored |= _LEGACY_DIFFUSION_ONLY_KEYS
    if method in ("linear", "nearest"):
        ignored |= _LEGACY_VAE_ONLY_KEYS
    if method != "wan_vfi":
        ignored |= _LEGACY_WAN_VFI_ONLY_KEYS
    return ignored


def _normalize_compat_value(key: str, val):
    if key in _PATH_CONFIG_KEYS and isinstance(val, str) and val:
        return os.path.abspath(val)
    if isinstance(val, tuple):
        return list(val)
    return val


def _compat_values_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    return a == b


def validate_skip_existing_run_meta(method_out_dir: str, current_infer_config: dict) -> Optional[dict]:
    """
    Fail-fast compatibility guard for `--skip_existing`: verifies that existing outputs under
    `method_out_dir` were generated with an identical inference configuration (checkpoint,
    sampling parameters, spatial protocol, manifest hash, etc.). Raises `RuntimeError` with
    the exact list of mismatched fields instead of silently reusing stale predictions/timings.
    Returns the loaded `existing_meta` dict (or `None` when the output directory is fresh).
    """
    abs_out = os.path.abspath(method_out_dir)
    meta_path = os.path.join(abs_out, "run_meta.json")
    eff_path = os.path.join(abs_out, "efficiency_summary.json")

    if not os.path.isfile(meta_path):
        if has_any_prediction_pngs(abs_out) or os.path.isfile(eff_path):
            raise RuntimeError(
                f"Cannot use `--skip_existing` on `{abs_out}`: existing prediction PNGs or "
                f"`efficiency_summary.json` were found without `run_meta.json`, so configuration "
                f"provenance cannot be verified. Use a distinct `--output_dir` / `--method_tag`, "
                f"or re-run without `--skip_existing` to overwrite cleanly."
            )
        return None

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            existing_meta = json.load(f)
    except Exception as err:
        raise RuntimeError(
            f"Cannot use `--skip_existing` on `{abs_out}`: failed to parse existing `run_meta.json` ({err}). "
            f"Re-run without `--skip_existing` to overwrite cleanly."
        ) from err

    if not isinstance(existing_meta, dict):
        raise RuntimeError(
            f"Cannot use `--skip_existing` on `{abs_out}`: invalid `run_meta.json` format."
        )

    existing_cfg = existing_meta.get("infer_config")
    is_legacy = not isinstance(existing_cfg, dict)

    diffs: list[str] = []
    if not is_legacy:
        all_keys = sorted(set(current_infer_config.keys()) | set(existing_cfg.keys()))
        for key in all_keys:
            if key in _SCHEMA_UPGRADE_OPTIONAL_INFER_KEYS and key not in existing_cfg:
                continue
            old_v = _normalize_compat_value(key, existing_cfg.get(key))
            new_v = _normalize_compat_value(key, current_infer_config.get(key))
            if not _compat_values_equal(old_v, new_v):
                diffs.append(f"{key}: {old_v!r} -> {new_v!r}")
    else:
        # Backward-compatible check against legacy `run_meta.json` files that predate `infer_config`:
        # strip unused diffusion/VAE placeholder defaults recorded by older runners for non-diffusion methods.
        eff_method = current_infer_config.get("method") or existing_meta.get("method")
        ignored_keys = _legacy_ignored_keys_for_method(eff_method)
        for key, new_raw in sorted(current_infer_config.items()):
            if key in ignored_keys:
                continue
            if key not in existing_meta:
                if key in _LEGACY_NONDEFAULT_REQUIRED_INFER_KEYS:
                    diffs.append(f"{key}: None -> {_normalize_compat_value(key, new_raw)!r}")
                continue
            old_v = _normalize_compat_value(key, existing_meta.get(key))
            new_v = _normalize_compat_value(key, new_raw)
            if not _compat_values_equal(old_v, new_v):
                diffs.append(f"{key}: {old_v!r} -> {new_v!r}")

    if diffs:
        diff_str = "; ".join(diffs)
        raise RuntimeError(
            f"Cannot reuse existing outputs under `{abs_out}` with `--skip_existing` because the "
            f"inference configuration changed ({diff_str}). Use a distinct `--output_dir` / "
            f"`--method_tag`, or re-run without `--skip_existing` to overwrite cleanly."
        )
    return existing_meta
