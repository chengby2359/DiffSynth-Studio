import argparse
import csv
import datetime
import gc
import glob
import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
import warnings
from typing import Optional

import accelerate
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core import OffloadTrainingManager, load_state_dict
from diffsynth.core.vram.layers import AutoWrappedModule
from diffsynth.diffusion import (
    DiffusionTrainingModule,
    DirectDistillLoss,
    FlowMatchSFTLoss,
    ModelLogger,
    add_general_config,
    add_video_size_config,
    launch_data_process_task,
    launch_training_task,
)
from diffsynth.diffusion.runner import (
    exclude_quantized_params_from_ddp_sync,
    get_optimizer_class,
    initialize_deepspeed_gradient_checkpointing,
    save_training_args,
)
from diffsynth.models.model_loader import ModelPool
from diffsynth.models.wan_video_text_encoder import HuggingfaceTokenizer
from diffsynth.models.wan_video_vfi import (
    DEFAULT_VFI_FIXED_PROMPT,
    VFI_COND_MODES,
    VFI_PRE_INTERP_MODES,
    VFI_TOKEN_ATTN_MODES,
    VFI_RIFEPreInterpolator,
    compute_vfi_in_dim,
    discover_local_wan_asset,
    encode_wan_prompt_context,
    expand_wan_dit_for_vfi,
    extract_patch_embedding_state_dict,
    infer_wan_dit_base_in_dim,
    is_vfi_token_cond_mode,
    load_cached_prompt_context,
    normalize_vfi_token_attn_mode,
    normalize_vfi_trained_strides,
    save_cached_prompt_context,
    save_vfi_model_config,
    validate_vfi_vae_compatibility,
)
from diffsynth.pipelines.wan_video import (
    ModelConfig,
    WanVideoPipeline,
    WanVideoUnit_PromptEmbedder,
)

from dataset import OpenVidHDVFIDataset

try:
    from vfi_buckets import (
        DEFAULT_MAX_TOKENS,
        VFI_RES_SAMPLING_MODES,
        SynchronizedVFIBucketSampler,
        assign_entries_to_bucket_pools,
        build_vfi_bucket_specs,
        compute_bucket_config_fingerprint,
        format_bucket_schedule_summary,
    )
    from data_curation.enrich_manifest_resolution import (
        default_resolution_cache_path,
        format_resolution_audit_table,
        load_resolution_cache,
        probe_entries_native_resolutions,
    )
except ImportError:
    from examples.wanvideo.vfi.vfi_buckets import (
        DEFAULT_MAX_TOKENS,
        VFI_RES_SAMPLING_MODES,
        SynchronizedVFIBucketSampler,
        assign_entries_to_bucket_pools,
        build_vfi_bucket_specs,
        compute_bucket_config_fingerprint,
        format_bucket_schedule_summary,
    )
    from examples.wanvideo.vfi.data_curation.enrich_manifest_resolution import (
        default_resolution_cache_path,
        format_resolution_audit_table,
        load_resolution_cache,
        probe_entries_native_resolutions,
    )

try:
    from vfi_loss import (
        VFI_LOSS_METRIC_KEYS,
        VFI_LOSS_MODES,
        VFI_MOTION_MEAN_NORM_MODES,
        VFI_MOTION_WEIGHT_SOURCES,
        VFI_ROI_ENDPOINT_MODES,
        VFI_ROI_GRAD_METRIC_KEYS,
        VFI_ROI_JACOBIAN_MODES,
        VFI_ROI_LOSS_METRIC_KEYS,
        VFI_ROI_LPIPS_NETS,
        VFI_TIMESTEP_SAMPLING_MODES,
        VFILossConfig,
        VFILossEngine,
    )
except ImportError:
    from examples.wanvideo.vfi.vfi_loss import (
        VFI_LOSS_METRIC_KEYS,
        VFI_LOSS_MODES,
        VFI_MOTION_MEAN_NORM_MODES,
        VFI_MOTION_WEIGHT_SOURCES,
        VFI_ROI_ENDPOINT_MODES,
        VFI_ROI_GRAD_METRIC_KEYS,
        VFI_ROI_JACOBIAN_MODES,
        VFI_ROI_LOSS_METRIC_KEYS,
        VFI_ROI_LPIPS_NETS,
        VFI_TIMESTEP_SAMPLING_MODES,
        VFILossConfig,
        VFILossEngine,
    )

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _is_t5_entry(spec: str) -> bool:
    s = spec.lower()
    return ("umt5" in s) or ("models_t5" in s) or ("text_encoder" in s)


WAN_COMMON_REDIRECT_DICT = {
    "models_t5_umt5-xxl-enc-bf16.pth": (
        "DiffSynth-Studio/Wan-Series-Converted-Safetensors",
        "models_t5_umt5-xxl-enc-bf16.safetensors",
    ),
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": (
        "DiffSynth-Studio/Wan-Series-Converted-Safetensors",
        "models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors",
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


def _infer_base_in_dim_from_configs(model_configs: list[ModelConfig], default: int = 16) -> int:
    for cfg in model_configs:
        spec = f"{cfg.model_id or ''} {cfg.origin_file_pattern or ''} {cfg.path or ''}".lower()
        if "ti2v-5b" in spec or "wan2.2_vae" in spec or "wan2.2-ti2v" in spec:
            return 48
    return int(default)


def _match_local_model_files(base_root: str, model_id: Optional[str], pattern: Optional[str]) -> list[str]:
    if not base_root or not model_id:
        return []
    target_dir = os.path.normpath(os.path.join(base_root, model_id))
    if pattern in (None, "", "./"):
        return [target_dir] if os.path.exists(target_dir) else []
    matches = sorted(glob.glob(os.path.join(target_dir, pattern)))
    return [os.path.normpath(p) for p in matches if os.path.exists(p)]


def resolve_wan_vfi_model_configs(
    model_configs: list[ModelConfig],
    base_in_dim: Optional[int] = None,
    model_base_path: Optional[str] = None,
) -> list[ModelConfig]:
    """
    Offline-safe model resolution for Wan2.1 (1.3B) & Wan2.2 (TI2V-5B) training:
      1. If `cfg.path` is already set, keep as-is.
      2. If the original `(local_model_path, model_id, origin_file_pattern)` already exists locally
         (e.g. `/DATA/dgg/models/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth`), bind `cfg.path` directly
         so DiffSynth does NOT redirect it to a missing `Wan-Series-Converted-Safetensors` file.
      3. Otherwise, if `origin_file_pattern` is in `WAN_COMMON_REDIRECT_DICT`, prefer an existing
         local redirected safetensors file if present; if offline (`DIFFSYNTH_SKIP_DOWNLOAD=true`),
         fall back to `discover_local_wan_asset`; if online and absent locally, redirect as usual.
    """
    inferred_base = _infer_base_in_dim_from_configs(model_configs) if base_in_dim is None else int(base_in_dim)
    for cfg in model_configs:
        if cfg.path is not None:
            continue
        if model_base_path is not None:
            cfg.local_model_path = model_base_path
        else:
            cfg.reset_local_model_path()
        base_root = cfg.local_model_path

        orig_matches = _match_local_model_files(base_root, cfg.model_id, cfg.origin_file_pattern)
        if orig_matches:
            cfg.path = orig_matches[0] if len(orig_matches) == 1 else orig_matches
            continue

        pat_str = str(cfg.origin_file_pattern or "")
        is_offline = bool(cfg.parse_skip_download())
        if pat_str in WAN_COMMON_REDIRECT_DICT:
            redir_id, redir_pat = WAN_COMMON_REDIRECT_DICT[pat_str]
            redir_matches = _match_local_model_files(base_root, redir_id, redir_pat)
            if redir_matches:
                cfg.path = redir_matches[0] if len(redir_matches) == 1 else redir_matches
                continue
            if is_offline:
                asset_kind = "t5" if _is_t5_entry(pat_str) else ("vae" if "vae" in pat_str.lower() else None)
                if asset_kind is not None:
                    asset_dim = 48 if ("wan2.2" in pat_str.lower() or inferred_base == 48) else 16
                    discovered = discover_local_wan_asset(
                        asset_kind, base_in_dim=asset_dim, model_base_path=base_root
                    )
                    if discovered is not None:
                        cfg.path = discovered
                        continue
            elif cfg.model_id != redir_id:
                cfg.model_id, cfg.origin_file_pattern = redir_id, redir_pat
        elif is_offline and ("diffusion_pytorch_model" in pat_str.lower() or "dit" in pat_str.lower()):
            discovered = discover_local_wan_asset("base_dit", base_in_dim=inferred_base, model_base_path=base_root)
            if discovered is not None:
                cfg.path = discovered
    return model_configs


def resolve_wan_vfi_tokenizer_config(
    tokenizer_path: Optional[str] = None,
    model_base_path: Optional[str] = None,
) -> ModelConfig:
    if tokenizer_path is not None:
        return ModelConfig(tokenizer_path)
    local_tok = discover_local_wan_asset("tokenizer", model_base_path=model_base_path)
    if local_tok is not None:
        return ModelConfig(path=local_tok)
    return ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")


def _apply_wan_common_redirection(model_configs: list[ModelConfig]):
    """Backward-compatible alias delegating to offline-safe `resolve_wan_vfi_model_configs`."""
    return resolve_wan_vfi_model_configs(model_configs)


FINAL_CHECKPOINT_META_FILENAME = "final_checkpoint.json"
RESUME_STATE_POINTER_FILENAME = "latest_resume_state.json"
RESUME_STATES_SUBDIR = "resume_states"
TRAINER_STATE_FILENAME = "trainer_state.json"
SCHEDULER_STATE_FILENAME = "scheduler_state.pt"
DEFAULT_STOP_FILENAME = "STOP"


def _atomic_write_json(path: str, payload: dict) -> str:
    abs_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, abs_path)
    return abs_path


def compute_file_sha256(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_resume_state_pointer(output_path: str) -> Optional[dict]:
    ptr_path = os.path.join(os.path.abspath(output_path), RESUME_STATE_POINTER_FILENAME)
    if not os.path.isfile(ptr_path):
        return None
    with open(ptr_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else None


def read_trainer_state(state_dir: str) -> dict:
    ts_path = os.path.join(os.path.abspath(state_dir), TRAINER_STATE_FILENAME)
    if not os.path.isfile(ts_path):
        raise FileNotFoundError(f"Missing `{TRAINER_STATE_FILENAME}` inside resume state dir `{state_dir}`.")
    with open(ts_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Corrupt `{ts_path}`: expected JSON object.")
    return data


def resolve_resume_state_dir(
    output_path: str,
    auto_resume: bool = False,
    resume_state_dir: Optional[str] = None,
) -> Optional[str]:
    """
    Resolve a committed full-training resume state directory (containing DeepSpeed/Accelerate
    model+optimizer+RNG state, `scheduler_state.pt`, and `trainer_state.json`).

    - Explicit `--resume_state_dir <dir>` (other than `"auto"`): must exist and contain `trainer_state.json`.
    - `--auto_resume` or `--resume_state_dir auto`: reads `<output_path>/latest_resume_state.json`;
      returns `None` on a fresh output directory, or raises `FileNotFoundError` if the pointer exists
      but its target state directory is missing/corrupt (never silently resets from step 0).
    """
    explicit = str(resume_state_dir).strip() if resume_state_dir is not None else ""
    if explicit and explicit.lower() != "auto":
        abs_dir = os.path.abspath(explicit)
        if not os.path.isdir(abs_dir) or not os.path.isfile(os.path.join(abs_dir, TRAINER_STATE_FILENAME)):
            raise FileNotFoundError(
                f"Explicit `--resume_state_dir` is missing or incomplete (expected `{TRAINER_STATE_FILENAME}`): `{abs_dir}`."
            )
        return abs_dir

    if not auto_resume and explicit.lower() != "auto":
        return None

    abs_out = os.path.abspath(output_path)
    pointer = read_resume_state_pointer(abs_out)
    if pointer is None:
        return None

    rel_path = pointer.get("state_rel_path")
    dir_name = pointer.get("state_dir_name")
    candidates: list[str] = []
    if rel_path:
        candidates.append(os.path.join(abs_out, str(rel_path)))
    if dir_name:
        candidates.append(os.path.join(abs_out, RESUME_STATES_SUBDIR, str(dir_name)))
    for cand in candidates:
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, TRAINER_STATE_FILENAME)):
            return os.path.abspath(cand)
    raise FileNotFoundError(
        f"`{os.path.join(abs_out, RESUME_STATE_POINTER_FILENAME)}` points to missing or corrupt state "
        f"({candidates}); refusing to silently restart from step 0."
    )


def validate_resume_state_compatibility(
    trainer_state: dict,
    *,
    world_size: int,
    grad_accum: int,
    dataset_len: int,
    manifest_sha256: Optional[str],
    use_manifest_weights: bool,
    vfi_cond_mode: Optional[str],
    vfi_token_attn_mode: Optional[str],
    vfi_use_mask: Optional[bool],
    vfi_bucket_fingerprint: Optional[str] = None,
) -> None:
    mismatches: list[str] = []
    if int(trainer_state.get("world_size", world_size)) != int(world_size):
        mismatches.append(
            f"world_size (saved={trainer_state.get('world_size')} vs current={world_size}; "
            "DeepSpeed ZeRO-2 optimizer shards require matching GPU count)"
        )
    if int(trainer_state.get("gradient_accumulation_steps", grad_accum)) != int(grad_accum):
        mismatches.append(
            f"gradient_accumulation_steps (saved={trainer_state.get('gradient_accumulation_steps')} vs current={grad_accum})"
        )
    if int(trainer_state.get("dataset_len", dataset_len)) != int(dataset_len):
        mismatches.append(
            f"dataset_len (saved={trainer_state.get('dataset_len')} vs current={dataset_len})"
        )
    saved_sha = trainer_state.get("dataset_manifest_sha256")
    if saved_sha and manifest_sha256 and str(saved_sha) != str(manifest_sha256):
        mismatches.append(
            f"dataset_manifest_sha256 (saved={str(saved_sha)[:12]} vs current={str(manifest_sha256)[:12]})"
        )
    if bool(trainer_state.get("use_manifest_weights", False)) != bool(use_manifest_weights):
        mismatches.append(
            f"use_manifest_weights (saved={trainer_state.get('use_manifest_weights')} vs current={use_manifest_weights})"
        )
    saved_cond = trainer_state.get("vfi_cond_mode")
    if saved_cond is not None and vfi_cond_mode is not None and str(saved_cond) != str(vfi_cond_mode):
        mismatches.append(f"vfi_cond_mode (saved={saved_cond} vs current={vfi_cond_mode})")
    saved_attn = trainer_state.get("vfi_token_attn_mode")
    if saved_attn is not None and vfi_token_attn_mode is not None and str(saved_attn) != str(vfi_token_attn_mode):
        mismatches.append(f"vfi_token_attn_mode (saved={saved_attn} vs current={vfi_token_attn_mode})")
    saved_mask = trainer_state.get("vfi_use_mask")
    if saved_mask is not None and vfi_use_mask is not None and bool(saved_mask) != bool(vfi_use_mask):
        mismatches.append(f"vfi_use_mask (saved={saved_mask} vs current={vfi_use_mask})")
    saved_bfp = trainer_state.get("vfi_bucket_fingerprint")
    if (saved_bfp is not None) != (vfi_bucket_fingerprint is not None) or (
        saved_bfp is not None and str(saved_bfp) != str(vfi_bucket_fingerprint)
    ):
        mismatches.append(
            f"vfi_bucket_fingerprint (saved={saved_bfp} vs current={vfi_bucket_fingerprint})"
        )
    if mismatches:
        raise ValueError(
            "Incompatible resume state configuration detected; refusing to load mismatched state:\n  - "
            + "\n  - ".join(mismatches)
        )


def truncate_csv_log_after_step(csv_path: str, max_step: int) -> int:
    """
    Remove any trailing rows in `loss.csv` whose `step > max_step` (e.g. orphaned rows logged
    after the last committed state prior to an ungraceful crash), preserving strict monotonicity.
    """
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) <= 0:
        return 0
    kept_rows: list[dict] = []
    dropped = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or ["step", "key", "value"]
        for row in reader:
            try:
                step_val = int(float(row.get("step", "0")))
            except (TypeError, ValueError):
                dropped += 1
                continue
            if step_val <= int(max_step):
                kept_rows.append(row)
            else:
                dropped += 1
    if dropped == 0:
        return 0
    tmp_path = f"{csv_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept_rows)
        f.flush()
    os.replace(tmp_path, csv_path)
    return dropped


def inspect_stop_file(stop_file_path: Optional[str]) -> tuple[bool, bool]:
    """
    Check whether the graceful-stop sentinel file exists.
    Returns `(exists, wants_save_weights)` where `wants_save_weights` is True if the sentinel
    file contains `"save_weights"` or `"save-weights"` (case-insensitive).
    """
    if not stop_file_path or not os.path.exists(stop_file_path):
        return False, False
    wants_weights = False
    try:
        with open(stop_file_path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read(1024).lower()
        if "save_weights" in txt or "save-weights" in txt:
            wants_weights = True
    except OSError:
        pass
    return True, wants_weights


def save_vfi_resume_state(
    accelerator,
    scheduler,
    output_path: str,
    trainer_state: dict,
    status: str = "running",
) -> str:
    """
    Crash-safe rolling full-state checkpoint (model + DeepSpeed ZeRO-2 / AdamW optimizer +
    RNG states + LR scheduler + dataloader cursor + step counters).

    Protocol:
      1. Stage into `<output_path>/resume_states/state_step-<micro>.tmp` across all ranks.
      2. After barrier, Rank 0 writes `scheduler_state.pt` and `trainer_state.json`, renames
         `.tmp` -> `state_step-<micro>`, and atomically commits `latest_resume_state.json`.
      3. Only AFTER pointer commit does Rank 0 prune older `state_step-*` / `.tmp` folders so
         at most 1 rolling state stays on disk and crashes during saving never corrupt the prior state.
    """
    abs_out = os.path.abspath(output_path)
    state_root = os.path.join(abs_out, RESUME_STATES_SUBDIR)
    micro_steps = int(trainer_state["logger_micro_steps"])
    state_name = f"state_step-{micro_steps}"
    tmp_dir = os.path.join(state_root, f"{state_name}.tmp")
    final_dir = os.path.join(state_root, state_name)

    if accelerator.is_main_process:
        os.makedirs(state_root, exist_ok=True)
        for stale in (tmp_dir, final_dir):
            if os.path.exists(stale):
                shutil.rmtree(stale)
        os.makedirs(tmp_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    accelerator.save_state(tmp_dir, safe_serialization=False)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        sched_path = os.path.join(tmp_dir, SCHEDULER_STATE_FILENAME)
        torch.save(scheduler.state_dict(), sched_path)

        full_state = dict(trainer_state)
        full_state["format_version"] = 1
        full_state["status"] = str(status)
        full_state["saved_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        _atomic_write_json(os.path.join(tmp_dir, TRAINER_STATE_FILENAME), full_state)

        os.rename(tmp_dir, final_dir)

        pointer_payload = {
            "format_version": 1,
            "status": str(status),
            "state_dir_name": state_name,
            "state_rel_path": f"{RESUME_STATES_SUBDIR}/{state_name}",
            "completed_updates": int(full_state["completed_updates"]),
            "logger_micro_steps": micro_steps,
            "next_epoch_id": int(full_state["next_epoch_id"]),
            "next_epoch_micro_steps": int(full_state["next_epoch_micro_steps"]),
            "max_train_steps": full_state.get("max_train_steps"),
            "last_saved_weights_name": full_state.get("last_saved_weights_name"),
            "stop_reason": full_state.get("stop_reason"),
            "saved_at": full_state["saved_at"],
        }
        _atomic_write_json(os.path.join(abs_out, RESUME_STATE_POINTER_FILENAME), pointer_payload)

        # Prune older state directories and leftover `.tmp` dirs ONLY after pointer commit
        for entry in os.listdir(state_root):
            entry_path = os.path.join(state_root, entry)
            if os.path.abspath(entry_path) == os.path.abspath(final_dir):
                continue
            if entry.startswith("state_step-") or entry.endswith(".tmp"):
                try:
                    if os.path.isdir(entry_path):
                        shutil.rmtree(entry_path)
                    else:
                        os.remove(entry_path)
                except OSError as exc:
                    warnings.warn(f"[VFI Resume] Failed to prune old state `{entry_path}`: {exc}")
    accelerator.wait_for_everyone()
    return final_dir


def load_vfi_resume_state(
    accelerator,
    optimizer,
    scheduler,
    state_dir: str,
) -> dict:
    """
    Restore full model + DeepSpeed ZeRO-2 / AdamW optimizer + RNG + LR scheduler state from `state_dir`.
    """
    abs_dir = os.path.abspath(state_dir)
    trainer_state = read_trainer_state(abs_dir)
    accelerator.load_state(abs_dir)

    sched_path = os.path.join(abs_dir, SCHEDULER_STATE_FILENAME)
    if os.path.isfile(sched_path):
        try:
            sched_sd = torch.load(sched_path, map_location="cpu", weights_only=True)
        except TypeError:
            sched_sd = torch.load(sched_path, map_location="cpu")
        scheduler.load_state_dict(sched_sd)
        # Ensure active optimizer param_groups immediately reflect restored scheduler LR before the first step
        last_lrs = scheduler.get_last_lr() if hasattr(scheduler, "get_last_lr") else None
        if last_lrs:
            for opt_obj in (optimizer, getattr(optimizer, "optimizer", None), getattr(scheduler, "optimizer", None)):
                pgs = getattr(opt_obj, "param_groups", None)
                if isinstance(pgs, list) and len(pgs) == len(last_lrs):
                    for pg, lr_val in zip(pgs, last_lrs):
                        pg["lr"] = float(lr_val)
    accelerator.wait_for_everyone()
    return trainer_state


def write_final_checkpoint_metadata(
    output_path: str,
    final_checkpoint_name: str,
    completed_updates: Optional[int],
    logger_micro_steps: int,
    max_train_steps: Optional[int],
    gradient_accumulation_steps: int,
    save_steps: Optional[int],
    num_epochs: int,
    stopped_early: bool = False,
) -> str:
    """
    Atomically record the authoritative final checkpoint path & counters under
    `<output_path>/final_checkpoint.json` so downstream evaluation and curriculum stage-2
    scripts never guess `step-N.safetensors` from `max_train_steps * grad_accum`.
    """
    abs_out = os.path.abspath(output_path)
    ckpt_path = os.path.join(abs_out, final_checkpoint_name)
    if not os.path.isfile(ckpt_path) or os.path.getsize(ckpt_path) <= 0:
        raise FileNotFoundError(
            f"Cannot record final checkpoint metadata: `{ckpt_path}` is missing or empty."
        )
    payload = {
        "final_checkpoint_name": final_checkpoint_name,
        "final_checkpoint_path": ckpt_path,
        "checkpoint_tag": os.path.splitext(final_checkpoint_name)[0],
        "completed_updates": int(completed_updates) if completed_updates is not None else None,
        "logger_micro_steps": int(logger_micro_steps),
        "max_train_steps": int(max_train_steps) if max_train_steps is not None else None,
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "save_steps": int(save_steps) if save_steps is not None else None,
        "num_epochs": int(num_epochs),
        "stopped_early": bool(stopped_early),
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    meta_path = os.path.join(abs_out, FINAL_CHECKPOINT_META_FILENAME)
    tmp_path = f"{meta_path}.tmp.{os.getpid()}"
    os.makedirs(abs_out, exist_ok=True)
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, meta_path)
    return meta_path


def read_final_checkpoint_metadata(output_path: str) -> Optional[dict]:
    meta_path = os.path.join(os.path.abspath(output_path), FINAL_CHECKPOINT_META_FILENAME)
    if not os.path.isfile(meta_path):
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else None


def resolve_final_checkpoint_path(
    output_path: str,
    expected_max_train_steps: Optional[int] = None,
    exact_updates: bool = True,
) -> Optional[str]:
    """
    Resolve the authoritative final checkpoint `.safetensors` path from `final_checkpoint.json`.
    Returns `None` if metadata or checkpoint file is missing, or if `expected_max_train_steps`
    is specified and `completed_updates` is absent or does not match the target budget
    (`==` when `exact_updates=True`, `>=` when `exact_updates=False`).
    """
    meta = read_final_checkpoint_metadata(output_path)
    if meta is None:
        return None
    abs_out = os.path.abspath(output_path)
    candidates: list[str] = []
    if meta.get("final_checkpoint_name"):
        candidates.append(os.path.join(abs_out, str(meta["final_checkpoint_name"])))
    if meta.get("final_checkpoint_path"):
        candidates.append(os.path.abspath(str(meta["final_checkpoint_path"])))
    resolved = next((p for p in candidates if os.path.isfile(p) and os.path.getsize(p) > 0), None)
    if resolved is None:
        return None
    if expected_max_train_steps is not None:
        rec_updates = meta.get("completed_updates")
        if rec_updates is None:
            return None
        if exact_updates:
            if int(rec_updates) != int(expected_max_train_steps):
                return None
        elif int(rec_updates) < int(expected_max_train_steps):
            return None
    return resolved


def resolve_effective_gradient_accumulation_steps(
    accelerator,
    configured_grad_accum: int,
    model=None,
) -> int:
    """
    Determine the actual gradient accumulation steps enforced by Accelerate / DeepSpeed
    (after config & `accelerator.prepare`), falling back to `configured_grad_accum`.
    """
    eff = getattr(accelerator, "gradient_accumulation_steps", None)
    if isinstance(eff, (int, float)) and int(eff) > 0:
        resolved = int(eff)
    else:
        resolved = max(1, int(configured_grad_accum))

    for obj in (model, getattr(accelerator, "deepspeed_engine", None)):
        if obj is None:
            continue
        ds_ga = getattr(obj, "gradient_accumulation_steps", None)
        if callable(ds_ga):
            try:
                ds_ga = ds_ga()
            except Exception:
                ds_ga = None
        if isinstance(ds_ga, (int, float)) and int(ds_ga) > 0:
            resolved = int(ds_ga)
            break
    return resolved


def summarize_vfi_step_budget(
    dataset_len: int,
    num_epochs: int,
    max_train_steps: Optional[int],
    grad_accum: int,
    world_size: int,
) -> dict:
    """
    Compute exact optimizer-update vs ModelLogger micro-step vs clip-exposure budget.
    Note: `train_vfi.py --max_train_steps` counts optimizer updates, whereas `ModelLogger`
    checkpoint tags `step-N.safetensors` count per-rank micro-steps. Accounts for Accelerate's
    end-of-epoch gradient sync (`sync_with_dataloader=True`) when `micro_per_epoch % grad_accum != 0`.
    """
    ws = max(1, int(world_size))
    ga = max(1, int(grad_accum))
    epochs = max(1, int(num_epochs))
    ds_len = max(0, int(dataset_len))
    ebs = ws * ga
    micro_per_epoch = math.ceil(ds_len / ws) if ds_len > 0 else 0
    updates_per_epoch = math.ceil(micro_per_epoch / ga) if micro_per_epoch > 0 else 0
    max_total_micro = micro_per_epoch * epochs
    max_possible_updates = updates_per_epoch * epochs
    if max_train_steps is not None:
        target_updates = max(0, int(max_train_steps))
        truncated = max_possible_updates < target_updates
        actual_updates = min(target_updates, max_possible_updates)
    else:
        target_updates = max_possible_updates
        truncated = False
        actual_updates = max_possible_updates

    if actual_updates <= 0 or updates_per_epoch <= 0:
        expected_logger_step = 0
    else:
        full_epochs = (actual_updates - 1) // updates_per_epoch
        rem_updates = actual_updates - full_epochs * updates_per_epoch
        expected_logger_step = full_epochs * micro_per_epoch + min(rem_updates * ga, micro_per_epoch)

    total_exposures = expected_logger_step * ws
    effective_epochs = (float(total_exposures) / float(ds_len)) if ds_len > 0 else 0.0
    return {
        "dataset_len": ds_len,
        "num_epochs": epochs,
        "world_size": ws,
        "grad_accum": ga,
        "effective_batch_size": ebs,
        "micro_steps_per_epoch": micro_per_epoch,
        "updates_per_epoch": updates_per_epoch,
        "max_possible_updates": max_possible_updates,
        "target_updates": target_updates,
        "actual_updates": actual_updates,
        "expected_logger_step": expected_logger_step,
        "total_clip_exposures": total_exposures,
        "effective_epochs": effective_epochs,
        "truncated": truncated,
    }


def prepare_fixed_prompt_cache_distributed(
    accelerator: accelerate.Accelerator,
    args,
) -> tuple[Optional[torch.Tensor], Optional[str], Optional[str]]:
    """
    On an 8x A100 server, when `--use_fixed_prompt` is enabled (default):
      1. Rank 0 ensures model files are downloaded (preventing 8-rank download race conditions)
         and computes (or reuses) the fixed prompt UMT5 context tensor `(1, 512, 4096)` ONCE,
         saving it atomically to `output_path/fixed_prompt_context.pt`.
      2. After barrier, all 8 ranks load the 4MB cached prompt tensor directly and strip the
         ~9.5GB UMT5 text encoder from `model_paths` / `model_id_with_origin_paths`, saving
         ~76GB of redundant CPU/GPU memory and disk I/O across the 8 GPUs.
    Returns `(cached_prompt_context, filtered_model_paths, filtered_model_id_with_origin_paths)`.
    """
    if not args.use_fixed_prompt:
        # Still serialize downloads on Rank 0 first to avoid multi-process race conditions
        with accelerator.main_process_first():
            tmp_helper = DiffusionTrainingModule()
            cfgs = tmp_helper.parse_model_configs(args.model_paths, args.model_id_with_origin_paths, device="cpu")
            resolve_wan_vfi_model_configs(cfgs)
            for c in cfgs:
                c.download_if_necessary()
            tok_cfg = resolve_wan_vfi_tokenizer_config(args.tokenizer_path)
            tok_cfg.download_if_necessary()
        return None, args.model_paths, args.model_id_with_origin_paths

    cache_path = (
        args.cached_prompt_emb_path
        if args.cached_prompt_emb_path is not None
        else os.path.join(args.output_path, "fixed_prompt_context.pt")
    )

    if accelerator.is_main_process:
        tmp_helper = DiffusionTrainingModule()
        all_cfgs = tmp_helper.parse_model_configs(args.model_paths, args.model_id_with_origin_paths, device="cpu")
        resolve_wan_vfi_model_configs(all_cfgs)

        need_encode = True
        if os.path.isfile(cache_path):
            cached_prompt_str, _ = load_cached_prompt_context(cache_path)
            # Reuse existing cache if user explicitly specified --cached_prompt_emb_path or prompt matches
            if args.cached_prompt_emb_path is not None or cached_prompt_str == args.fixed_prompt:
                need_encode = False
                print(f"[VFI Prompt Cache] Reusing existing cached prompt embedding at `{cache_path}`.")

        # Download non-T5 models on Rank 0 first (and T5 only if encoding is needed)
        t5_cfg = None
        for cfg in all_cfgs:
            pattern_or_path = str(cfg.origin_file_pattern or cfg.path or "")
            if _is_t5_entry(pattern_or_path):
                t5_cfg = cfg
                if need_encode:
                    cfg.download_if_necessary()
            else:
                cfg.download_if_necessary()

        if need_encode:
            if t5_cfg is None:
                raise ValueError(
                    "Cannot compute fixed prompt cache because no UMT5 text encoder was provided in "
                    "`--model_id_with_origin_paths` or `--model_paths`, and `--cached_prompt_emb_path` does not exist."
                )

            tok_cfg = resolve_wan_vfi_tokenizer_config(args.tokenizer_path)
            tok_cfg.download_if_necessary()
            tokenizer = HuggingfaceTokenizer(name=tok_cfg.path, seq_len=512, clean="whitespace")

            encode_device = accelerator.device if torch.cuda.is_available() else "cpu"
            pool = ModelPool()
            vram_cfg = t5_cfg.vram_config()
            vram_cfg["computation_dtype"] = torch.bfloat16
            vram_cfg["computation_device"] = encode_device
            pool.auto_load_model(t5_cfg.path, vram_config=vram_cfg)
            text_encoder = pool.fetch_model("wan_video_text_encoder").to(dtype=torch.bfloat16, device=encode_device)

            context = encode_wan_prompt_context(
                tokenizer, text_encoder, args.fixed_prompt, out_dtype=torch.bfloat16, out_device="cpu"
            )
            tmp_save = cache_path + ".tmp"
            save_cached_prompt_context(tmp_save, args.fixed_prompt, context)
            os.replace(tmp_save, cache_path)
            print(
                f"[VFI Prompt Cache] Encoded fixed prompt ({len(args.fixed_prompt)} chars) -> shape {tuple(context.shape)} "
                f"and saved to `{cache_path}`. Releasing UMT5 text encoder."
            )
            del text_encoder, pool, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    accelerator.wait_for_everyone()
    _, cached_context = load_cached_prompt_context(cache_path, dtype=torch.bfloat16, device="cpu")

    # Strip T5 entries so none of the 8 ranks load the 9.5GB UMT5 checkpoint into WanVideoPipeline
    filtered_model_paths = args.model_paths
    if filtered_model_paths is not None:
        raw_paths = json.loads(filtered_model_paths)
        kept_paths = [p for p in raw_paths if not _is_t5_entry(json.dumps(p))]
        filtered_model_paths = json.dumps(kept_paths) if len(kept_paths) > 0 else None

    filtered_origin_paths = args.model_id_with_origin_paths
    if filtered_origin_paths is not None:
        kept_origins = [s for s in filtered_origin_paths.split(",") if s and not _is_t5_entry(s)]
        filtered_origin_paths = ",".join(kept_origins) if len(kept_origins) > 0 else None

    return cached_context, filtered_model_paths, filtered_origin_paths


class WanVFITrainingModule(DiffusionTrainingModule):
    """
    Training module for Wan2.1-T2V-1.3B Video Frame Interpolation (36-channel or 32-channel input, 16-channel output).
    """

    def __init__(
        self,
        model_paths=None,
        model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None,
        lora_target_modules="",
        lora_rank=32,
        lora_checkpoint=None,
        preset_lora_path=None,
        preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        quant_options=None,
        resume_from_checkpoint=None,
        remove_prefix_in_ckpt="pipe.dit.",
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        vfi_stride=4,
        vfi_trained_strides: Optional[list[int]] = None,
        vfi_channel_order="latent_first",
        vfi_cond_mode="repeat",
        vfi_pre_interp_mode="linear",
        vfi_use_mask=True,
        vfi_token_attn_mode="bidirectional",
        vfi_rife_repo_dir=None,
        vfi_rife_ckpt_path=None,
        vfi_rife_scale=1.0,
        vfi_rife_interpolator=None,
        tiled=False,
        vfi_tiled_min_pixels: int = 0,
        tile_size=(30, 52),
        tile_stride=(15, 26),
        use_fixed_prompt=True,
        fixed_prompt=DEFAULT_VFI_FIXED_PROMPT,
        cached_prompt_context: Optional[torch.Tensor] = None,
        vfi_loss_config: Optional[VFILossConfig] = None,
        vfi_loss_engine: Optional[VFILossEngine] = None,
    ):
        super().__init__()
        if not use_gradient_checkpointing:
            warnings.warn(
                "Gradient checkpointing is disabled. Forcibly enabling gradient checkpointing for 65-frame video training."
            )
            use_gradient_checkpointing = True

        model_configs = self.parse_model_configs(
            model_paths,
            model_id_with_origin_paths,
            fp8_models=fp8_models,
            offload_models=offload_models,
            quant_options=quant_options,
            device=device,
        )
        resolve_wan_vfi_model_configs(model_configs)
        # Skip loading tokenizer when fixed prompt context is already pre-cached
        if use_fixed_prompt and cached_prompt_context is not None:
            tokenizer_config = None
        else:
            tokenizer_config = resolve_wan_vfi_tokenizer_config(tokenizer_path)

        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            redirect_common_files=False,
        )

        # 1. Configure Wan DiT input embedding for VFI:
        #    - Channel-concat modes: expand `patch_embedding` from base_in_dim (16/48) to 36/32 or 100/96 channels
        #    - Token-concat mode (`framewise_token`): keep native 16/48-ch pretrained `patch_embedding` untouched
        if is_vfi_token_cond_mode(vfi_cond_mode):
            if bool(vfi_use_mask):
                print(
                    f"[WanVFITrainingModule] Mode `{vfi_cond_mode}` uses native pretrained `patch_embedding` "
                    "(no channel phase mask); normalizing `vfi_use_mask=False`."
                )
            self.vfi_use_mask = False
            self.vfi_token_attn_mode = normalize_vfi_token_attn_mode(vfi_token_attn_mode)
        else:
            eff_attn = normalize_vfi_token_attn_mode(vfi_token_attn_mode)
            if eff_attn == "asymmetric":
                raise ValueError(
                    f"`vfi_token_attn_mode='asymmetric'` is only supported for token-concat modes "
                    f"(`framewise_token`), got `vfi_cond_mode='{vfi_cond_mode}'`."
                )
            self.vfi_use_mask = bool(vfi_use_mask)
            self.vfi_token_attn_mode = "bidirectional"
        if self.pipe.dit is not None:
            self.vfi_base_in_dim = infer_wan_dit_base_in_dim(self.pipe.dit)
        elif self.pipe.vae is not None:
            self.vfi_base_in_dim = int(getattr(self.pipe.vae, "z_dim", 16))
        else:
            self.vfi_base_in_dim = 16
        self.vfi_in_dim = compute_vfi_in_dim(
            base_in_dim=self.vfi_base_in_dim,
            use_mask=self.vfi_use_mask,
            vfi_cond_mode=vfi_cond_mode,
        )
        if not task.endswith(":train"):
            if self.pipe.vae is None:
                raise RuntimeError(
                    "Failed to load Wan VAE for VFI training (`pipe.vae is None`). "
                    "Check `--model_id_with_origin_paths` / `--model_paths` and `DIFFSYNTH_MODEL_BASE_PATH`."
                )
            validate_vfi_vae_compatibility(
                self.pipe.vae, expected_base_in_dim=self.vfi_base_in_dim, vfi_in_dim=self.vfi_in_dim
            )
        if self.pipe.dit is not None:
            expand_wan_dit_for_vfi(
                self.pipe.dit,
                in_dim=self.vfi_in_dim,
                base_in_dim=self.vfi_base_in_dim,
                vfi_cond_mode=vfi_cond_mode,
            )

        # Optional frozen RIFE pre-interpolator (kept as plain Python object off nn.Module tree)
        if vfi_rife_interpolator is not None:
            self.pipe.vfi_rife_interpolator = vfi_rife_interpolator
        elif vfi_cond_mode == "pre_interp" and vfi_pre_interp_mode == "rife" and not task.endswith(":train"):
            self.pipe.vfi_rife_interpolator = VFI_RIFEPreInterpolator(
                repo_dir=vfi_rife_repo_dir,
                ckpt_path=vfi_rife_ckpt_path,
                scale=vfi_rife_scale,
            )
        else:
            self.pipe.vfi_rife_interpolator = None

        # 2. Fixed prompt embedding cache setup
        self.use_fixed_prompt = use_fixed_prompt
        self.fixed_prompt = fixed_prompt
        self.cached_prompt_context = cached_prompt_context

        if use_fixed_prompt:
            if self.cached_prompt_context is None:
                if self.pipe.text_encoder is None or self.pipe.tokenizer is None:
                    raise ValueError(
                        "`use_fixed_prompt=True` requires either `cached_prompt_context` or a loaded `text_encoder` + `tokenizer`."
                    )
                self.cached_prompt_context = encode_wan_prompt_context(
                    self.pipe.tokenizer,
                    self.pipe.text_encoder,
                    fixed_prompt,
                    out_dtype=torch.bfloat16,
                    out_device="cpu",
                )
            self.pipe.text_encoder = None
            self.pipe.units = [
                u for u in self.pipe.units if not isinstance(u, WanVideoUnit_PromptEmbedder)
            ]
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 3. Split units if running two-stage `sft:data_process` / `sft:train`
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)

        # 4. Resume full checkpoint (after 36/32-ch expansion so shapes match)
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt)

        # 5. Switch to training mode (Full or LoRA + unfrozen patch_embedding)
        self.switch_pipe_to_training_mode(
            self.pipe,
            trainable_models,
            lora_base_model,
            lora_target_modules,
            lora_rank,
            lora_checkpoint=None,
            preset_lora_path=preset_lora_path,
            preset_lora_model=preset_lora_model,
            task=task,
        )
        if lora_base_model == "dit" and not task.endswith(":data_process") and self.pipe.dit is not None:
            if self.vfi_in_dim != self.vfi_base_in_dim:
                # Critical for zero-initialized channel expansion: patch_embedding MUST be trainable
                self.pipe.dit.patch_embedding.requires_grad_(True)
                for p in self.pipe.dit.patch_embedding.parameters():
                    p.data = p.data.to(self.pipe.torch_dtype)
                print(
                    f"[WanVFITrainingModule] Unfroze `dit.patch_embedding` alongside LoRA adapters so all {self.vfi_in_dim} input channels receive gradients."
                )
            if lora_checkpoint is not None:
                self._load_lora_and_patch_checkpoint(lora_checkpoint)

        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.vfi_stride = int(vfi_stride)
        self.vfi_trained_strides = normalize_vfi_trained_strides(
            trained_stride=self.vfi_stride,
            trained_strides=vfi_trained_strides,
        )
        self.vfi_channel_order = vfi_channel_order
        self.vfi_cond_mode = vfi_cond_mode
        self.vfi_pre_interp_mode = vfi_pre_interp_mode
        self.tiled = bool(tiled)
        self.vfi_tiled_min_pixels = max(0, int(vfi_tiled_min_pixels))
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.last_loss_components: Optional[dict[str, torch.Tensor]] = None

        # 6. Stage-1 VFI motion-focused loss & reserved training timestep / shift interface
        self.vfi_loss_config = vfi_loss_config if vfi_loss_config is not None else VFILossConfig()
        if vfi_loss_engine is not None:
            self.vfi_loss_engine: Optional[VFILossEngine] = vfi_loss_engine
            self.vfi_loss_config = vfi_loss_engine.config
        elif self.vfi_loss_config.uses_custom_engine() and not task.endswith(":data_process"):
            self.vfi_loss_engine = VFILossEngine(self.vfi_loss_config)
        else:
            self.vfi_loss_engine = None

        if self.vfi_loss_config.train_sigma_shift is not None and not task.endswith(":data_process"):
            self.pipe.scheduler.set_timesteps(
                1000,
                training=True,
                shift=float(self.vfi_loss_config.train_sigma_shift),
            )
            print(
                f"[WanVFITrainingModule] Overrode training FlowMatchScheduler shift -> "
                f"{float(self.vfi_loss_config.train_sigma_shift):.4g}."
            )

        def _sft_loss_fn(pipe, inputs_shared, inputs_posi, inputs_nega):
            engine = getattr(self, "vfi_loss_engine", None)
            if engine is None:
                self.last_loss_components = None
                return FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi)
            loss_val, loss_metrics = engine.compute_loss(pipe, inputs_shared, inputs_posi, inputs_nega)
            self.last_loss_components = loss_metrics
            return loss_val

        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": _sft_loss_fn,
            "sft:train": _sft_loss_fn,
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(
                pipe, **inputs_shared, **inputs_posi
            ),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(
                pipe, **inputs_shared, **inputs_posi
            ),
        }

    def _load_lora_and_patch_checkpoint(self, lora_checkpoint):
        ckpt_label = lora_checkpoint if isinstance(lora_checkpoint, str) else "<in-memory state_dict>"
        raw_sd = load_state_dict(lora_checkpoint) if isinstance(lora_checkpoint, str) else lora_checkpoint
        patch_sd = extract_patch_embedding_state_dict(raw_sd)
        if len(patch_sd) > 0:
            target_conv = (
                self.pipe.dit.patch_embedding.module
                if isinstance(self.pipe.dit.patch_embedding, AutoWrappedModule)
                else self.pipe.dit.patch_embedding
            )
            patch_sd = {
                k: v.to(device=target_conv.weight.device, dtype=target_conv.weight.dtype)
                for k, v in patch_sd.items()
            }
            target_conv.load_state_dict(patch_sd, strict=False)
            print(f"[WanVFITrainingModule] Restored `patch_embedding` from `{ckpt_label}`.")

        lora_loader = self.pipe.lora_loader(torch_dtype=self.pipe.torch_dtype, device=self.pipe.device)
        lora_sd = lora_loader.convert_state_dict(raw_sd)
        lora_sd = self.mapping_lora_state_dict(lora_sd)
        load_result = self.pipe.dit.load_state_dict(lora_sd, strict=False)
        print(f"[WanVFITrainingModule] Loaded {len(lora_sd)} LoRA tensors from `{ckpt_label}`.")
        if len(load_result[1]) > 0:
            print(f"Warning: unexpected LoRA keys: {load_result[1]}")

    def get_pipeline_inputs(self, data: dict):
        gt_video = data["video"]
        eff_stride = int(data.get("vfi_stride", self.vfi_stride))
        vfi_video = data.get("vfi_video")
        if vfi_video is None:
            vfi_video = gt_video[::eff_stride]

        inputs_posi = {"prompt": data.get("prompt", self.fixed_prompt if self.use_fixed_prompt else "")}
        if "context" in data:
            inputs_posi["context"] = data["context"]
        elif self.cached_prompt_context is not None:
            inputs_posi["context"] = self.cached_prompt_context

        height = gt_video[0].size[1]
        width = gt_video[0].size[0]
        tiled_min_px = int(getattr(self, "vfi_tiled_min_pixels", 0) or 0)
        eff_tiled = bool(self.tiled) or (
            tiled_min_px > 0 and (int(height) * int(width)) >= tiled_min_px
        )

        inputs_nega = {}
        inputs_shared = {
            "input_video": gt_video,
            "vfi_video": vfi_video,
            "vfi_stride": eff_stride,
            "vfi_channel_order": self.vfi_channel_order,
            "vfi_cond_mode": self.vfi_cond_mode,
            "vfi_pre_interp_mode": self.vfi_pre_interp_mode,
            "vfi_use_mask": self.vfi_use_mask,
            "vfi_token_attn_mode": (
                getattr(self, "vfi_token_attn_mode", "bidirectional")
                if is_vfi_token_cond_mode(self.vfi_cond_mode)
                else None
            ),
            "height": height,
            "width": width,
            "num_frames": len(gt_video),
            "cfg_scale": 1,
            "tiled": eff_tiled,
            "tile_size": self.tile_size,
            "tile_stride": self.tile_stride,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)
        # Pre-unit fail-fast check: validate cached `inputs` (e.g. from `sft:data_process`) against
        # current training configuration so stale channel-concat caches can never silently degrade
        # into unconditional T2V training under `framewise_token`.
        if isinstance(inputs, (tuple, list)) and len(inputs) > 0 and isinstance(inputs[0], dict):
            pre_shared = inputs[0]
            cached_mode = pre_shared.get("vfi_cond_mode")
            if cached_mode is not None and str(cached_mode) != str(self.vfi_cond_mode):
                raise ValueError(
                    f"Input/cached `vfi_cond_mode='{cached_mode}'` conflicts with training module "
                    f"`vfi_cond_mode='{self.vfi_cond_mode}'. Rebuild cache with matching `--vfi_cond_mode`."
                )
            cached_stride = pre_shared.get("vfi_stride")
            allowed_strides = getattr(self, "vfi_trained_strides", None) or [int(self.vfi_stride)]
            if cached_stride is not None and int(cached_stride) not in allowed_strides:
                raise ValueError(
                    f"Input/cached `vfi_stride={cached_stride}` is not in configured training strides "
                    f"`{allowed_strides}`."
                )
            if "vfi_use_mask" in pre_shared and pre_shared["vfi_use_mask"] is not None:
                if bool(pre_shared["vfi_use_mask"]) != bool(self.vfi_use_mask):
                    raise ValueError(
                        f"Input/cached `vfi_use_mask={pre_shared['vfi_use_mask']}` conflicts with training module "
                        f"`vfi_use_mask={self.vfi_use_mask}`."
                    )
            pre_shared["vfi_cond_mode"] = self.vfi_cond_mode

        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)

        if (
            (not self.task.endswith(":data_process"))
            and isinstance(inputs, (tuple, list))
            and len(inputs) > 0
            and isinstance(inputs[0], dict)
        ):
            inputs_shared = inputs[0]
            inputs_shared["vfi_cond_mode"] = self.vfi_cond_mode
            if inputs_shared.get("vfi_cond_kv_cache") is not None:
                raise ValueError(
                    "`vfi_cond_kv_cache` is strictly inference-only and must never be supplied during training."
                )
            if is_vfi_token_cond_mode(self.vfi_cond_mode):
                inputs_shared["vfi_token_attn_mode"] = getattr(self, "vfi_token_attn_mode", "bidirectional")
                if inputs_shared.get("first_frame_latents") is not None:
                    raise ValueError(
                        "Token-concat VFI (`framewise_token`) must not contain `first_frame_latents`; "
                        "all target latent frames must be noised and supervised in FlowMatchSFTLoss."
                    )
                inputs_shared.pop("first_frame_latents", None)
                if inputs_shared.get("y") is not None:
                    raise ValueError(
                        "Token-concat VFI (`framewise_token`) received non-None channel-concat `y` "
                        "(e.g. from a stale channel-concat cache); expected `y=None`."
                    )
                if inputs_shared.get("vfi_cond_latents") is None or inputs_shared.get("vfi_cond_frame_indices") is None:
                    raise ValueError(
                        "Token-concat VFI (`framewise_token`) is missing `vfi_cond_latents` or "
                        "`vfi_cond_frame_indices` before loss computation; refusing unconditional T2V fallback."
                    )
            else:
                if inputs_shared.get("vfi_cond_latents") is not None or inputs_shared.get("vfi_cond_frame_indices") is not None:
                    raise ValueError(
                        f"Channel-concat VFI (`{self.vfi_cond_mode}`) unexpectedly received token-concat condition tensors."
                    )
                if inputs_shared.get("y") is None:
                    raise ValueError(
                        f"Channel-concat VFI (`{self.vfi_cond_mode}`) is missing required condition tensor `y`."
                    )

        loss_engine = getattr(self, "vfi_loss_engine", None)
        injected_gt_pixels = False
        if (
            (not self.task.endswith(":data_process"))
            and loss_engine is not None
            and loss_engine.config.requires_gt_pixels()
            and isinstance(inputs, (tuple, list))
            and len(inputs) > 0
            and isinstance(inputs[0], dict)
        ):
            inputs_shared = inputs[0]
            raw_input_video = inputs_shared.get("input_video")
            if raw_input_video is None or (isinstance(raw_input_video, (list, tuple)) and len(raw_input_video) == 0):
                raise ValueError(
                    f"`vfi_motion_weight_source='{loss_engine.config.motion_weight_source}'` requires raw GT "
                    "video pixels (`input_video`), which are unavailable in pre-encoded `.pth` (`sft:train`) caches. "
                    "Train from raw video (`--task sft`) or switch `--vfi_motion_weight_source ltd`."
                )
            src = loss_engine.config.motion_weight_source
            uses_motion_px = loss_engine.config.uses_motion_weights() and src in (
                "flow_pwc",
                "flow_sea_raft",
                "struct_residual",
            )
            # Always attach zero-copy raw video reference so Stage-2 decoded Motion-RoI can lazily
            # slice & preprocess ONLY the 4 frames of the selected high-motion slot k*.
            inputs_shared["vfi_raw_input_video"] = raw_input_video
            if uses_motion_px:
                if isinstance(raw_input_video, torch.Tensor):
                    gt_tensor = raw_input_video.to(device=self.pipe.device, dtype=torch.float32)
                    inputs_shared["vfi_gt_video_tensor"] = gt_tensor
                    inputs_shared["vfi_gt_keyframes_only"] = False
                elif src in ("flow_pwc", "flow_sea_raft"):
                    stride = max(1, int(inputs_shared.get("vfi_stride", self.vfi_stride)))
                    key_frames = raw_input_video[::stride]
                    gt_tensor = self.pipe.preprocess_video(
                        key_frames, torch_dtype=torch.float32, device=self.pipe.device
                    )
                    inputs_shared["vfi_gt_video_tensor"] = gt_tensor
                    inputs_shared["vfi_gt_keyframes_only"] = True
                else:
                    gt_tensor = self.pipe.preprocess_video(
                        raw_input_video, torch_dtype=torch.float32, device=self.pipe.device
                    )
                    inputs_shared["vfi_gt_video_tensor"] = gt_tensor
                    inputs_shared["vfi_gt_keyframes_only"] = False
            else:
                inputs_shared["vfi_gt_video_tensor"] = None
                inputs_shared["vfi_gt_keyframes_only"] = False
            injected_gt_pixels = True

        try:
            loss = self.task_to_loss[self.task](self.pipe, *inputs)
        finally:
            if injected_gt_pixels and isinstance(inputs, (tuple, list)) and len(inputs) > 0 and isinstance(inputs[0], dict):
                inputs[0].pop("vfi_gt_video_tensor", None)
                inputs[0].pop("vfi_gt_keyframes_only", None)
                inputs[0].pop("vfi_raw_input_video", None)
        return loss


def prepare_multi_bucket_dataset_distributed(
    accelerator: accelerate.Accelerator,
    dataset: OpenVidHDVFIDataset,
    args,
    spatial_divisor: int,
) -> dict:
    """
    Resolve native clip resolutions once on Rank 0 (using embedded manifest fields -> sidecar
    `.res_cache.json` -> parallel header probe), synchronize across ranks, assign clips into
    zero-upscale Token-Budget buckets, and attach buckets to `dataset`.
    """
    if dataset.load_from_cache:
        raise ValueError(
            "`--vfi_multi_bucket` requires raw video/frame_dir training (`--task sft`) and cannot be "
            "combined with pre-encoded fixed-shape `.pth` (`sft:train`) caches."
        )

    exist_w, exist_h = dataset.get_native_resolutions()
    missing_any = bool(np.any((exist_w <= 0) | (exist_h <= 0)))
    cache_path = getattr(args, "vfi_res_cache_path", None)
    if cache_path is None and args.dataset_metadata_path:
        cache_path = default_resolution_cache_path(args.dataset_metadata_path)
    probe_workers = max(1, int(getattr(args, "vfi_res_probe_workers", 32)))
    sources = dataset.get_source_names_per_entry()
    is_dirs = dataset.get_is_frame_dir_per_entry()

    if missing_any:
        if accelerator.is_main_process:
            widths, heights, _ = probe_entries_native_resolutions(
                video_paths=dataset.video_paths,
                source_names_per_entry=sources,
                is_frame_dir_per_entry=is_dirs,
                resolve_path_fn=dataset.resolve_entry_media_path,
                existing_widths=exist_w.tolist(),
                existing_heights=exist_h.tolist(),
                cache_path=cache_path,
                num_workers=probe_workers,
                verbose=True,
            )
            dataset.set_native_resolutions(widths, heights)
        accelerator.wait_for_everyone()
        if not accelerator.is_main_process:
            cache_map = load_resolution_cache(cache_path)
            w_arr = exist_w.copy()
            h_arr = exist_h.copy()
            for i in range(len(dataset.video_paths)):
                if w_arr[i] > 0 and h_arr[i] > 0:
                    continue
                k = f"{sources[i]}::{dataset.video_paths[i].replace(chr(92), '/')}"
                hit = cache_map.get(k)
                if hit is not None:
                    w_arr[i], h_arr[i] = hit
            dataset.set_native_resolutions(w_arr, h_arr)

    raw_buckets, tier_dims, _, pruned_notes = build_vfi_bucket_specs(
        res_buckets_str=getattr(args, "vfi_res_buckets", None),
        res_weights_str=getattr(args, "vfi_res_bucket_weights", None),
        strides_str=getattr(args, "vfi_strides", None),
        stride_weights_str=getattr(args, "vfi_stride_weights", None),
        length_schedule_str=getattr(args, "vfi_length_schedule", None),
        vfi_cond_mode=args.vfi_cond_mode,
        spatial_divisor=spatial_divisor,
        max_num_frames=int(args.num_frames),
        max_tokens=getattr(args, "vfi_max_tokens", DEFAULT_MAX_TOKENS),
    )

    orig_w, orig_h = dataset.get_native_resolutions()
    res_sampling_mode = str(getattr(args, "vfi_res_sampling_mode", "allow_downscale") or "allow_downscale")
    buckets, bucket_pools, audit = assign_entries_to_bucket_pools(
        buckets=raw_buckets,
        tier_dims=tier_dims,
        orig_widths=orig_w,
        orig_heights=orig_h,
        res_sampling_mode=res_sampling_mode,
        world_size=accelerator.num_processes,
        max_avail_frames=dataset.get_max_avail_frames(),
    )
    dataset.configure_buckets(buckets, bucket_pools)
    active_strides = sorted({b.vfi_stride for b in buckets})
    use_weights = bool(getattr(args, "use_manifest_weights", False)) and getattr(dataset, "sampling_weights", None) is not None
    bfp = compute_bucket_config_fingerprint(
        buckets=buckets,
        res_sampling_mode=res_sampling_mode,
        max_tokens=getattr(args, "vfi_max_tokens", DEFAULT_MAX_TOKENS),
        use_manifest_weights=use_weights,
    )

    if accelerator.is_main_process:
        print(
            format_resolution_audit_table(sources, orig_w.tolist(), orig_h.tolist(), tier_dims=tier_dims),
            flush=True,
        )
        print(
            format_bucket_schedule_summary(buckets, bucket_pools, audit, pruned_notes=pruned_notes),
            flush=True,
        )

    return {
        "buckets": buckets,
        "bucket_pools": bucket_pools,
        "tier_dims": tier_dims,
        "active_strides": active_strides,
        "res_sampling_mode": res_sampling_mode,
        "bucket_fingerprint": bfp,
        "audit": audit,
        "pruned_notes": pruned_notes,
    }


def launch_vfi_training_task(accelerator, dataset, model, model_logger, args, bucket_sampler_info: Optional[dict] = None):
    effective_grad_accum = resolve_effective_gradient_accumulation_steps(
        accelerator, args.gradient_accumulation_steps
    )
    if accelerator.is_main_process:
        if effective_grad_accum != int(args.gradient_accumulation_steps):
            warnings.warn(
                f"[VFI GradAccum WARNING] Requested `--gradient_accumulation_steps {args.gradient_accumulation_steps}`, "
                f"but Accelerate/DeepSpeed resolved effective `gradient_accumulation_steps={effective_grad_accum}`. "
                f"Using effective value `{effective_grad_accum}` for step budget and `final_checkpoint.json`."
            )
        budget = summarize_vfi_step_budget(
            dataset_len=len(dataset),
            num_epochs=args.num_epochs,
            max_train_steps=args.max_train_steps,
            grad_accum=effective_grad_accum,
            world_size=accelerator.num_processes,
        )
        print(
            f"[VFI Step Budget] dataset={budget['dataset_len']} | GPUs={budget['world_size']} | "
            f"grad_accum={budget['grad_accum']} | EBS={budget['effective_batch_size']} | "
            f"num_epochs={budget['num_epochs']} | target_updates={budget['target_updates']} -> "
            f"final_ckpt=step-{budget['expected_logger_step']}.safetensors "
            f"(~{budget['total_clip_exposures']} clips / {budget['effective_epochs']:.2f} epochs)"
        )
        if budget["truncated"]:
            warnings.warn(
                f"[VFI Step Budget WARNING] `--max_train_steps {args.max_train_steps}` requires more samples than "
                f"`dataset_len={budget['dataset_len']} x num_epochs={budget['num_epochs']}` provides on "
                f"{budget['world_size']} GPUs (max_possible_updates={budget['max_possible_updates']}, "
                f"stopping early at step-{budget['expected_logger_step']}.safetensors). "
                "Increase `--num_epochs` to avoid premature truncation!"
            )

    use_weights = bool(getattr(args, "use_manifest_weights", False)) and getattr(dataset, "sampling_weights", None) is not None
    log_train_stats = bool(getattr(args, "log_train_stats", False))
    train_seed = getattr(args, "seed", None)
    auto_resume = bool(getattr(args, "auto_resume", False))
    resume_state_dir_arg = getattr(args, "resume_state_dir", None)
    save_state_every_updates_raw = getattr(args, "save_state_every_updates", None)
    save_state_every_updates = int(save_state_every_updates_raw) if save_state_every_updates_raw is not None else None
    stop_file_arg = getattr(args, "stop_file", None)
    enable_graceful_stop = bool(getattr(args, "enable_graceful_stop", False))
    save_weights_on_stop = bool(getattr(args, "save_weights_on_stop", False))
    use_stateful_resume = (
        auto_resume
        or (resume_state_dir_arg is not None and str(resume_state_dir_arg).strip() != "")
        or (save_state_every_updates is not None and save_state_every_updates > 0)
        or (stop_file_arg is not None and str(stop_file_arg).strip() != "")
        or enable_graceful_stop
        or save_weights_on_stop
    )
    graceful_stop_enabled = use_stateful_resume
    stop_file_path: Optional[str] = None
    if graceful_stop_enabled:
        if stop_file_arg is not None and str(stop_file_arg).strip() != "":
            stop_file_path = os.path.abspath(str(stop_file_arg))
        else:
            stop_file_path = os.path.join(os.path.abspath(args.output_path), DEFAULT_STOP_FILENAME)

    has_custom_loss_or_ts = (
        (str(getattr(args, "vfi_loss_mode", "standard")) != "standard")
        or (getattr(args, "vfi_train_sigma_shift", None) is not None)
        or (str(getattr(args, "vfi_timestep_sampling", "uniform")) != "uniform")
        or bool(getattr(args, "vfi_disable_bell_weight", False))
        or (getattr(model, "vfi_loss_engine", None) is not None)
    )
    use_multi_bucket = bucket_sampler_info is not None
    bucket_fingerprint = bucket_sampler_info["bucket_fingerprint"] if use_multi_bucket else None
    if (
        args.max_train_steps is None
        and not use_weights
        and not log_train_stats
        and train_seed is None
        and not has_custom_loss_or_ts
        and not use_stateful_resume
        and not use_multi_bucket
    ):
        res = launch_training_task(accelerator, dataset, model, model_logger, args=args)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process and model_logger.num_steps > 0:
            final_name = (
                f"step-{model_logger.num_steps}.safetensors"
                if args.save_steps is not None
                else f"epoch-{args.num_epochs - 1}.safetensors"
            )
            post_grad_accum = resolve_effective_gradient_accumulation_steps(
                accelerator, args.gradient_accumulation_steps, model=model
            )
            meta_path = write_final_checkpoint_metadata(
                output_path=args.output_path,
                final_checkpoint_name=final_name,
                completed_updates=None,
                logger_micro_steps=model_logger.num_steps,
                max_train_steps=args.max_train_steps,
                gradient_accumulation_steps=post_grad_accum,
                save_steps=args.save_steps,
                num_epochs=args.num_epochs,
                stopped_early=False,
            )
            print(f"[VFI Checkpoint] Recorded final checkpoint `{final_name}` in `{meta_path}`.")
        return res

    if use_stateful_resume and getattr(args, "enable_model_cpu_offload", False):
        raise ValueError(
            "Stateful `--auto_resume` / `--resume_state_dir` / `--save_state_every_updates` is not supported "
            "with `--enable_model_cpu_offload` (use DeepSpeed ZeRO-2 or DDP)."
        )

    resolved_resume_state_dir = resolve_resume_state_dir(
        output_path=args.output_path,
        auto_resume=auto_resume,
        resume_state_dir=resume_state_dir_arg,
    )
    manifest_path_arg = getattr(args, "dataset_metadata_path", None)
    manifest_sha256 = compute_file_sha256(manifest_path_arg)
    resumed_trainer_state: Optional[dict] = None
    if resolved_resume_state_dir is not None:
        resumed_trainer_state = read_trainer_state(resolved_resume_state_dir)
        validate_resume_state_compatibility(
            resumed_trainer_state,
            world_size=accelerator.num_processes,
            grad_accum=effective_grad_accum,
            dataset_len=len(dataset),
            manifest_sha256=manifest_sha256,
            use_manifest_weights=use_weights,
            vfi_cond_mode=getattr(args, "vfi_cond_mode", None),
            vfi_token_attn_mode=getattr(args, "vfi_token_attn_mode", None),
            vfi_use_mask=getattr(args, "vfi_use_mask", None),
            vfi_bucket_fingerprint=bucket_fingerprint,
        )
        resumed_u = int(resumed_trainer_state.get("completed_updates", 0))
        resumed_next_ep = int(resumed_trainer_state.get("next_epoch_id", 0))
        if args.max_train_steps is not None and resumed_u >= int(args.max_train_steps):
            if accelerator.is_main_process:
                print(
                    f"[VFI Auto-Resume] Already completed {resumed_u} updates >= target "
                    f"`--max_train_steps {args.max_train_steps}` (state: `{resolved_resume_state_dir}`). "
                    "Increase `--max_train_steps` to continue training further."
                )
            return
        if resumed_next_ep >= int(args.num_epochs):
            if accelerator.is_main_process:
                print(
                    f"[VFI Auto-Resume] Already finished epoch {resumed_next_ep} >= `--num_epochs {args.num_epochs}` "
                    f"(state: `{resolved_resume_state_dir}`). Increase `--num_epochs` to continue training further."
                )
            return

    if accelerator.is_main_process:
        save_training_args(args)

    dataloader_seed: Optional[int] = None
    if resumed_trainer_state is not None and resumed_trainer_state.get("dataloader_seed") is not None:
        dataloader_seed = int(resumed_trainer_state["dataloader_seed"])
    elif train_seed is not None:
        dataloader_seed = int(train_seed)
    elif use_stateful_resume or use_multi_bucket:
        seed_local = int(torch.randint(0, 2 ** 31 - 1, (1,)).item()) if accelerator.is_main_process else 0
        if accelerator.num_processes > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
            seed_t = torch.tensor([seed_local], device=accelerator.device, dtype=torch.int64)
            torch.distributed.broadcast(seed_t, src=0)
            dataloader_seed = int(seed_t.item())
        else:
            dataloader_seed = seed_local

    dl_generator: Optional[torch.Generator] = None
    worker_init_fn = None
    if dataloader_seed is not None:
        dl_generator = torch.Generator()
        dl_generator.manual_seed(dataloader_seed)

    if train_seed is not None:
        base_seed = int(train_seed)
        rank_seed = base_seed + int(accelerator.process_index)
        random.seed(rank_seed)
        np.random.seed(rank_seed)
        torch.manual_seed(rank_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(rank_seed)

        def _make_worker_init_fn(seed_val: int, rank_idx: int):
            def _worker_init(worker_id: int):
                w_seed = (seed_val + rank_idx * 1000 + int(worker_id)) % (2 ** 32)
                random.seed(w_seed)
                np.random.seed(w_seed)
                torch.manual_seed(w_seed)
            return _worker_init

        worker_init_fn = _make_worker_init_fn(base_seed, int(accelerator.process_index))
        if accelerator.is_main_process:
            print(
                f"[VFI Seed] Deterministic training seed enabled: base_seed={base_seed} "
                f"(per-rank RNG = base_seed + rank, shared DataLoader shuffle generator seeded per epoch)."
            )

    optimizer_class = get_optimizer_class(args.customized_optimizer)
    optimizer = optimizer_class(
        model.trainable_modules(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / max(1, args.warm_up_steps))
    )
    bucket_sampler: Optional[SynchronizedVFIBucketSampler] = None
    if use_multi_bucket:
        bucket_sampler = SynchronizedVFIBucketSampler(
            buckets=bucket_sampler_info["buckets"],
            bucket_pools=bucket_sampler_info["bucket_pools"],
            dataset_len=len(dataset),
            world_size=accelerator.num_processes,
            base_seed=int(dataloader_seed),
            sampling_weights=dataset.sampling_weights if use_weights else None,
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            sampler=bucket_sampler,
            collate_fn=lambda x: x[0],
            num_workers=args.dataset_num_workers,
            worker_init_fn=worker_init_fn,
        )
    elif use_weights:
        base_weights = torch.as_tensor(dataset.sampling_weights, dtype=torch.double)
        if len(dataset) != len(base_weights):
            idx_mod = torch.arange(len(dataset), dtype=torch.long) % len(base_weights)
            sample_weights = base_weights[idx_mod]
        else:
            sample_weights = base_weights
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weights, num_samples=len(dataset), replacement=True, generator=dl_generator
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            sampler=sampler,
            collate_fn=lambda x: x[0],
            num_workers=args.dataset_num_workers,
            worker_init_fn=worker_init_fn,
        )
    else:
        dataloader = torch.utils.data.DataLoader(
            dataset,
            shuffle=True,
            collate_fn=lambda x: x[0],
            num_workers=args.dataset_num_workers,
            generator=dl_generator,
            worker_init_fn=worker_init_fn,
        )

    if args.enable_model_cpu_offload:
        optimizer, dataloader = accelerator.prepare(optimizer, dataloader)
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(
            model,
            accelerator.device,
            args.enable_optimizer_cpu_offload,
            args.cpu_offload_split_threshold,
        )
    else:
        model.to(device=accelerator.device)
        exclude_quantized_params_from_ddp_sync(accelerator, model)
        model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    initialize_deepspeed_gradient_checkpointing(accelerator)
    post_prepare_grad_accum = resolve_effective_gradient_accumulation_steps(
        accelerator, args.gradient_accumulation_steps, model=model
    )
    if accelerator.is_main_process and post_prepare_grad_accum != effective_grad_accum:
        warnings.warn(
            f"[VFI GradAccum WARNING] Post-prepare effective `gradient_accumulation_steps={post_prepare_grad_accum}` "
            f"differs from pre-prepare `{effective_grad_accum}` (CLI `{args.gradient_accumulation_steps}`). "
            "Recalculating step budget with post-prepare value."
        )
        post_budget = summarize_vfi_step_budget(
            dataset_len=len(dataset),
            num_epochs=args.num_epochs,
            max_train_steps=args.max_train_steps,
            grad_accum=post_prepare_grad_accum,
            world_size=accelerator.num_processes,
        )
        print(
            f"[VFI Step Budget (Post-Prepare)] grad_accum={post_budget['grad_accum']} | "
            f"EBS={post_budget['effective_batch_size']} | target_updates={post_budget['target_updates']} -> "
            f"final_ckpt=step-{post_budget['expected_logger_step']}.safetensors"
        )
    effective_grad_accum = post_prepare_grad_accum

    unwrapped_model = model if args.enable_model_cpu_offload else accelerator.unwrap_model(model)
    loss_engine_ref = getattr(unwrapped_model, "vfi_loss_engine", None)
    if loss_engine_ref is not None and hasattr(loss_engine_ref, "configure_runtime"):
        if dataloader_seed is not None:
            sync_gate_seed = int(dataloader_seed)
        else:
            s_local = int(torch.randint(0, 2 ** 31 - 1, (1,)).item()) if accelerator.is_main_process else 0
            if accelerator.num_processes > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
                s_t = torch.tensor([s_local], device=accelerator.device, dtype=torch.int64)
                torch.distributed.broadcast(s_t, src=0)
                sync_gate_seed = int(s_t.item())
            else:
                sync_gate_seed = s_local
        loss_engine_ref.configure_runtime(
            base_seed=sync_gate_seed,
            grad_accum=effective_grad_accum,
            is_main_process=accelerator.is_main_process,
        )

    start_epoch_id = 0
    resume_epoch_micro_steps = 0
    completed_updates = 0
    stopped_early = False
    paused_by_stop = False
    last_saved_name: Optional[str] = None
    last_saved_state_micro_step: Optional[int] = None
    resumed_from_updates: Optional[int] = None

    if resolved_resume_state_dir is not None:
        if resumed_trainer_state is not None:
            validate_resume_state_compatibility(
                resumed_trainer_state,
                world_size=accelerator.num_processes,
                grad_accum=effective_grad_accum,
                dataset_len=len(dataset),
                manifest_sha256=manifest_sha256,
                use_manifest_weights=use_weights,
                vfi_cond_mode=getattr(args, "vfi_cond_mode", None),
                vfi_token_attn_mode=getattr(args, "vfi_token_attn_mode", None),
                vfi_use_mask=getattr(args, "vfi_use_mask", None),
                vfi_bucket_fingerprint=bucket_fingerprint,
            )
        loaded_state = load_vfi_resume_state(accelerator, optimizer, scheduler, resolved_resume_state_dir)
        completed_updates = int(loaded_state.get("completed_updates", 0))
        resumed_from_updates = completed_updates
        resumed_micro_steps = int(loaded_state.get("logger_micro_steps", 0))
        start_epoch_id = int(loaded_state.get("next_epoch_id", 0))
        resume_epoch_micro_steps = int(loaded_state.get("next_epoch_micro_steps", 0))
        last_saved_name = loaded_state.get("last_saved_weights_name")
        last_saved_state_micro_step = resumed_micro_steps
        if loss_engine_ref is not None and loaded_state.get("vfi_roi_gate_state") is not None:
            loss_engine_ref.load_gate_state_dict(loaded_state["vfi_roi_gate_state"])

        model_logger.num_steps = resumed_micro_steps
        if resumed_micro_steps > 0:
            if hasattr(model_logger, "tensorboard_purge_step"):
                model_logger.tensorboard_purge_step = resumed_micro_steps + 1
            if accelerator.is_main_process and getattr(args, "enable_csv_log", False):
                pruned = truncate_csv_log_after_step(
                    os.path.join(os.path.abspath(args.output_path), "loss.csv"),
                    max_step=resumed_micro_steps,
                )
                if pruned > 0:
                    print(
                        f"[VFI Auto-Resume] Pruned {pruned} orphaned row(s) (> step {resumed_micro_steps}) from `loss.csv`."
                    )
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            cur_lr = (
                scheduler.get_last_lr()[0]
                if hasattr(scheduler, "get_last_lr") and scheduler.get_last_lr()
                else args.learning_rate
            )
            print(
                f"[VFI Auto-Resume] Restored full state from `{resolved_resume_state_dir}` | "
                f"updates={completed_updates} | micro_steps={resumed_micro_steps} | "
                f"next=epoch {start_epoch_id} batch {resume_epoch_micro_steps} | "
                f"lr={cur_lr:.6g} | tb_purge_step={getattr(model_logger, 'tensorboard_purge_step', None)}",
                flush=True,
            )

    def _build_trainer_state_payload(
        *,
        stop_reason: str,
        next_epoch_id: int,
        next_epoch_micro_steps: int,
    ) -> dict:
        return {
            "completed_updates": int(completed_updates),
            "logger_micro_steps": int(model_logger.num_steps),
            "next_epoch_id": int(next_epoch_id),
            "next_epoch_micro_steps": int(next_epoch_micro_steps),
            "dataloader_seed": int(dataloader_seed) if dataloader_seed is not None else None,
            "world_size": int(accelerator.num_processes),
            "gradient_accumulation_steps": int(effective_grad_accum),
            "dataset_len": int(len(dataset)),
            "dataset_metadata_path": str(manifest_path_arg) if manifest_path_arg is not None else None,
            "dataset_manifest_sha256": manifest_sha256,
            "use_manifest_weights": bool(use_weights),
            "vfi_cond_mode": getattr(args, "vfi_cond_mode", None),
            "vfi_token_attn_mode": getattr(args, "vfi_token_attn_mode", None),
            "vfi_use_mask": getattr(args, "vfi_use_mask", None),
            "vfi_bucket_fingerprint": bucket_fingerprint,
            "vfi_loss_mode": getattr(args, "vfi_loss_mode", "standard"),
            "vfi_roi_gate_state": (
                loss_engine_ref.gate_state_dict()
                if (loss_engine_ref is not None and hasattr(loss_engine_ref, "gate_state_dict"))
                else None
            ),
            "learning_rate": float(args.learning_rate),
            "warm_up_steps": int(args.warm_up_steps),
            "max_train_steps": int(args.max_train_steps) if args.max_train_steps is not None else None,
            "last_saved_weights_name": last_saved_name,
            "stop_reason": str(stop_reason),
        }

    def _sync_device(dev):
        if torch.cuda.is_available() and getattr(dev, "type", str(dev)) == "cuda":
            torch.cuda.synchronize(dev)

    def _query_peak_vram_gib(dev) -> tuple[float, float]:
        if torch.cuda.is_available() and getattr(dev, "type", str(dev)) == "cuda":
            alloc = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
            res = float(torch.cuda.max_memory_reserved(dev)) / (1024.0 ** 3)
            return alloc, res
        return 0.0, 0.0

    if log_train_stats and torch.cuda.is_available() and getattr(accelerator.device, "type", "") == "cuda":
        torch.cuda.reset_peak_memory_stats(accelerator.device)

    update_durations_s: list[float] = []
    update_mean_losses: list[float] = []
    checkpoint_save_durations_s: list[float] = []
    bucket_exposure_counts: dict[str, int] = {}
    window_bucket_names: list[str] = []
    total_micro_steps_local = 0
    update_micro_count = 0
    t_update_start: Optional[float] = None
    window_loss_sum_gpu = torch.zeros((), device=accelerator.device, dtype=torch.float32) if log_train_stats else None
    window_nonfinite_gpu = torch.zeros((), device=accelerator.device, dtype=torch.int64) if log_train_stats else None
    total_nonfinite_gpu = torch.zeros((), device=accelerator.device, dtype=torch.int64) if log_train_stats else None

    track_loss_components = loss_engine_ref is not None
    include_roi_log = bool(
        loss_engine_ref is not None and loss_engine_ref.config.uses_decoded_roi()
    )
    include_roi_grad_log = bool(
        include_roi_log and getattr(loss_engine_ref.config, "roi_log_grad_norms", False)
    )
    comp_raw_keys = list(VFI_LOSS_METRIC_KEYS)
    comp_log_name_map = {
        "fm": "loss/fm",
        "temp_lat": "loss/temp_lat",
        "temp_lat_2nd": "loss/temp_lat_2nd",
        "sigma": "stats/sigma",
        "motion_w_mean": "stats/motion_w_mean",
        "motion_w_p95": "stats/motion_w_p95",
        "motion_w_max": "stats/motion_w_max",
        "motion_top5_ratio": "stats/motion_top5_ratio",
    }
    if include_roi_log:
        comp_raw_keys.extend(VFI_ROI_LOSS_METRIC_KEYS)
        comp_log_name_map.update(
            {
                "roi_pix": "loss/roi_pix",
                "roi_lpips": "loss/roi_lpips",
                "roi_dino": "loss/roi_dino",
                "roi_total": "loss/roi_total",
                "roi_gate_hit": "stats/roi_gate_hit",
                "roi_jac_w": "stats/roi_jac_w",
            }
        )
    if include_roi_grad_log:
        comp_raw_keys.extend(VFI_ROI_GRAD_METRIC_KEYS)
        comp_log_name_map.update(
            {
                "roi_grad_ratio_pix": "stats/roi_grad_ratio_pix",
                "roi_grad_ratio_lpips": "stats/roi_grad_ratio_lpips",
                "roi_grad_ratio_dino": "stats/roi_grad_ratio_dino",
            }
        )
    include_temp_2nd_log = bool(
        loss_engine_ref is not None and float(loss_engine_ref.config.lambda_temp_lat_2nd) > 0.0
    )
    window_comp_sum_gpu = (
        torch.zeros((len(comp_raw_keys),), device=accelerator.device, dtype=torch.float32)
        if track_loss_components
        else None
    )
    zero_comp_gpu = torch.zeros((), device=accelerator.device, dtype=torch.float32) if track_loss_components else None
    window_comp_count = 0
    update_comp_history: list[dict[str, float]] = []

    signal_stop_flag = [False]
    signal_stop_name = [""]
    sigint_count = [0]
    prev_signal_handlers: dict[int, object] = {}

    if graceful_stop_enabled:
        def _on_term_or_usr1(signum, _frame):
            signal_stop_flag[0] = True
            try:
                signal_stop_name[0] = signal.Signals(signum).name
            except Exception:
                signal_stop_name[0] = str(signum)
            if accelerator.is_main_process:
                print(
                    f"\n[VFI Graceful Stop] Received {signal_stop_name[0]}; finishing current optimizer "
                    "update and saving full resume state...",
                    flush=True,
                )

        def _on_sigint(signum, _frame):
            sigint_count[0] += 1
            if sigint_count[0] == 1:
                signal_stop_flag[0] = True
                signal_stop_name[0] = "SIGINT"
                if accelerator.is_main_process:
                    print(
                        "\n[VFI Graceful Stop] Received SIGINT; finishing current optimizer update and "
                        "saving full resume state... (Press Ctrl+C again to force immediate abort)",
                        flush=True,
                    )
            else:
                prev_h = prev_signal_handlers.get(int(signal.SIGINT))
                signal.signal(signal.SIGINT, prev_h if prev_h is not None else signal.SIG_DFL)
                raise KeyboardInterrupt

        for sig_name in ("SIGTERM", "SIGUSR1"):
            sig_obj = getattr(signal, sig_name, None)
            if sig_obj is not None:
                try:
                    prev_signal_handlers[int(sig_obj)] = signal.getsignal(sig_obj)
                    signal.signal(sig_obj, _on_term_or_usr1)
                except (ValueError, OSError):
                    pass
        try:
            prev_signal_handlers[int(signal.SIGINT)] = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_sigint)
        except (ValueError, OSError):
            pass

        if accelerator.is_main_process:
            print(
                f"[VFI Graceful Stop] Armed: create `{stop_file_path}` (or send SIGTERM/SIGUSR1) "
                "to pause cleanly at the next optimizer update boundary with full optimizer state saved.",
                flush=True,
            )

    full_epoch_len = len(dataloader)
    last_next_epoch_id = start_epoch_id
    last_next_epoch_micro_steps = resume_epoch_micro_steps
    pending_state_save_after_ckpt = False

    try:
        for epoch_id in range(start_epoch_id, args.num_epochs):
            if bucket_sampler is not None:
                bucket_sampler.set_epoch(int(epoch_id))
            if dl_generator is not None and dataloader_seed is not None:
                dl_generator.manual_seed(int(dataloader_seed) + int(epoch_id))
            epoch_skip_batches = (
                resume_epoch_micro_steps
                if (epoch_id == start_epoch_id and resume_epoch_micro_steps > 0)
                else 0
            )
            if full_epoch_len > 0 and epoch_skip_batches >= full_epoch_len:
                last_next_epoch_id = epoch_id + 1
                last_next_epoch_micro_steps = 0
                continue
            epoch_dataloader = (
                accelerator.skip_first_batches(dataloader, num_batches=epoch_skip_batches)
                if epoch_skip_batches > 0
                else dataloader
            )
            pbar = tqdm(
                epoch_dataloader,
                desc=f"Epoch {epoch_id}",
                initial=epoch_skip_batches,
                total=full_epoch_len,
                disable=not accelerator.is_local_main_process,
            )
            for local_iter_idx, data in enumerate(pbar):
                if log_train_stats and update_micro_count == 0:
                    _sync_device(accelerator.device)
                    t_update_start = time.perf_counter()
                did_sync_gradients = False
                step_did_update = False
                will_save_step = False
                with accelerator.accumulate(model):
                    did_sync_gradients = bool(accelerator.sync_gradients)
                    if use_multi_bucket and isinstance(data, dict):
                        b_name = data.get("vfi_bucket_name")
                        if b_name:
                            bucket_exposure_counts[b_name] = bucket_exposure_counts.get(b_name, 0) + 1
                            if log_train_stats:
                                window_bucket_names.append(str(b_name))
                    loss = model({}, inputs=data) if dataset.load_from_cache else model(data)
                    if log_train_stats:
                        # Pure async GPU accumulation per micro-step (zero per-micro-step CPU sync!)
                        loss_det = loss.detach().float()
                        is_fin = torch.isfinite(loss_det)
                        window_nonfinite_gpu = window_nonfinite_gpu + (~is_fin).to(torch.int64)
                        total_nonfinite_gpu = total_nonfinite_gpu + (~is_fin).to(torch.int64)
                        window_loss_sum_gpu = window_loss_sum_gpu + torch.where(is_fin, loss_det, torch.zeros_like(loss_det))
                        total_micro_steps_local += 1
                        update_micro_count += 1
                    if track_loss_components:
                        comps = getattr(unwrapped_model, "last_loss_components", None)
                        if comps:
                            comp_vec = torch.stack(
                                [comps.get(k, zero_comp_gpu).detach().float().to(device=accelerator.device).reshape(()) for k in comp_raw_keys]
                            )
                            window_comp_sum_gpu = window_comp_sum_gpu + torch.where(
                                torch.isfinite(comp_vec), comp_vec, torch.zeros_like(comp_vec)
                            )
                            window_comp_count += 1

                    accelerator.backward(loss)
                    if args.enable_model_cpu_offload:
                        offload_manager.after_backward()
                    optimizer.step()
                    if did_sync_gradients and not getattr(optimizer, "step_was_skipped", False):
                        scheduler.step()
                        completed_updates += 1
                        step_did_update = True
                    optimizer.zero_grad()

                    pending_comp_log: Optional[dict[str, float]] = None
                    if track_loss_components and did_sync_gradients:
                        comp_mean_local = window_comp_sum_gpu / float(max(1, window_comp_count))
                        comp_gathered = accelerator.gather(comp_mean_local.unsqueeze(0)).detach().cpu()
                        pending_comp_log = {}
                        for idx_k, raw_k in enumerate(comp_raw_keys):
                            if raw_k == "temp_lat_2nd" and not include_temp_2nd_log:
                                continue
                            val_k = (
                                float(comp_gathered[:, idx_k].max().item())
                                if raw_k == "motion_w_max"
                                else float(comp_gathered[:, idx_k].mean().item())
                            )
                            pending_comp_log[comp_log_name_map[raw_k]] = val_k
                        if step_did_update:
                            update_comp_history.append(pending_comp_log)
                        window_comp_sum_gpu.zero_()
                        window_comp_count = 0

                    # Stop update timer BEFORE checkpoint saving so checkpoint I/O never contaminates update_s
                    if log_train_stats and did_sync_gradients:
                        _sync_device(accelerator.device)
                        upd_s = (time.perf_counter() - t_update_start) if t_update_start is not None else 0.0
                        alloc_gib, res_gib = _query_peak_vram_gib(accelerator.device)
                        win_nonfin = int(window_nonfinite_gpu.item())
                        tot_nonfin = int(total_nonfinite_gpu.item())
                        mean_loss_local = (
                            float(window_loss_sum_gpu.item()) / max(1, update_micro_count)
                            if win_nonfin == 0
                            else float("nan")
                        )
                        rank_vec = torch.tensor(
                            [
                                [
                                    1.0 if win_nonfin == 0 else 0.0,
                                    float(tot_nonfin),
                                    alloc_gib,
                                    res_gib,
                                    upd_s,
                                    mean_loss_local,
                                ]
                            ],
                            device=accelerator.device,
                            dtype=torch.float64,
                        )
                        gathered = accelerator.gather(rank_vec).detach().cpu()
                        if step_did_update:
                            max_upd_s = float(gathered[:, 4].max().item())
                            update_durations_s.append(max_upd_s)
                            update_mean_losses.append(float(gathered[:, 5].mean().item()))
                        if accelerator.is_main_process:
                            n_ranks = int(gathered.shape[0])
                            finite_flags = gathered[:, 0] > 0.5
                            bad_ranks = int((~finite_flags).sum().item())
                            max_alloc = float(gathered[:, 2].max().item())
                            max_res = float(gathered[:, 3].max().item())
                            max_u_s = float(gathered[:, 4].max().item())
                            mean_u_s = float(gathered[:, 4].mean().item())
                            mean_l = float(gathered[:, 5].mean().item())
                            target_str = str(args.max_train_steps) if args.max_train_steps is not None else "?"
                            comp_str = ""
                            if pending_comp_log is not None:
                                comp_str = (
                                    f" | fm={pending_comp_log.get('loss/fm', 0.0):.5f}"
                                    f" temp_lat={pending_comp_log.get('loss/temp_lat', 0.0):.5f}"
                                    f" sigma={pending_comp_log.get('stats/sigma', 0.0):.3f}"
                                    f" w_p95={pending_comp_log.get('stats/motion_w_p95', 1.0):.3f}"
                                    f" w_max={pending_comp_log.get('stats/motion_w_max', 1.0):.3f}"
                                    f" top5_ratio={pending_comp_log.get('stats/motion_top5_ratio', 1.0):.3f}"
                                )
                                if include_roi_log:
                                    comp_str += (
                                        f" | roi(tot={pending_comp_log.get('loss/roi_total', 0.0):.4f},"
                                        f" pix={pending_comp_log.get('loss/roi_pix', 0.0):.4f},"
                                        f" lpips={pending_comp_log.get('loss/roi_lpips', 0.0):.4f},"
                                        f" dino={pending_comp_log.get('loss/roi_dino', 0.0):.4f},"
                                        f" gate={pending_comp_log.get('stats/roi_gate_hit', 0.0):.2f})"
                                    )
                            b_str = f" | buckets={window_bucket_names}" if (use_multi_bucket and window_bucket_names) else ""
                            print(
                                f"[VFI Train Stats] update={completed_updates}/{target_str} | "
                                f"micro_step={model_logger.num_steps + 1} | loss={mean_l:.5f}{comp_str}{b_str} | "
                                f"update_s={max_u_s:.3f}s (rank_mean={mean_u_s:.3f}s) | "
                                f"peak_vram={max_alloc:.2f}GiB (reserved={max_res:.2f}GiB) | "
                                f"all_ranks_finite={bad_ranks == 0} (bad_ranks={bad_ranks}/{n_ranks})",
                                flush=True,
                            )
                        window_loss_sum_gpu.zero_()
                        window_nonfinite_gpu.zero_()
                        window_bucket_names.clear()
                        update_micro_count = 0
                        t_update_start = None

                    will_save_step = (
                        args.save_steps is not None
                        and (model_logger.num_steps + 1) % args.save_steps == 0
                    )
                    t_save_start = None
                    if log_train_stats and will_save_step:
                        _sync_device(accelerator.device)
                        t_save_start = time.perf_counter()
                    model_logger.on_step_end(accelerator, model, args.save_steps, loss=loss)
                    if pending_comp_log is not None and accelerator.is_main_process:
                        for logger in getattr(model_logger, "loggers", ()):
                            for log_k, log_v in pending_comp_log.items():
                                logger.log(log_k, log_v, model_logger.num_steps)
                    if will_save_step:
                        last_saved_name = f"step-{model_logger.num_steps}.safetensors"
                        if use_stateful_resume:
                            pending_state_save_after_ckpt = True
                        if t_save_start is not None:
                            _sync_device(accelerator.device)
                            save_s = time.perf_counter() - t_save_start
                            if t_update_start is not None:
                                t_update_start += save_s
                            checkpoint_save_durations_s.append(save_s)
                            if accelerator.is_main_process:
                                print(
                                    f"[VFI Train Stats] checkpoint `{last_saved_name}` saved in {save_s:.3f}s "
                                    "(excluded from update_s).",
                                    flush=True,
                                )

                # Advance deterministic dataloader cursor AFTER completing this micro-step
                cur_epoch_micro = epoch_skip_batches + local_iter_idx + 1
                if full_epoch_len > 0 and cur_epoch_micro >= full_epoch_len:
                    last_next_epoch_id = epoch_id + 1
                    last_next_epoch_micro_steps = 0
                else:
                    last_next_epoch_id = epoch_id
                    last_next_epoch_micro_steps = cur_epoch_micro

                reached_target_updates = (
                    args.max_train_steps is not None and completed_updates >= args.max_train_steps
                )

                should_graceful_stop = False
                stop_wants_weights = save_weights_on_stop
                if graceful_stop_enabled and did_sync_gradients and not reached_target_updates:
                    stop_file_hit, stop_file_wants_w = (
                        inspect_stop_file(stop_file_path) if accelerator.is_main_process else (False, False)
                    )
                    local_stop = 1 if (signal_stop_flag[0] or stop_file_hit) else 0
                    local_want_w = 1 if (stop_file_wants_w or save_weights_on_stop) else 0
                    if (
                        accelerator.num_processes > 1
                        and torch.distributed.is_available()
                        and torch.distributed.is_initialized()
                    ):
                        stop_vec = torch.tensor(
                            [local_stop, local_want_w], device=accelerator.device, dtype=torch.int32
                        )
                        torch.distributed.all_reduce(stop_vec, op=torch.distributed.ReduceOp.MAX)
                        should_graceful_stop = int(stop_vec[0].item()) > 0
                        stop_wants_weights = int(stop_vec[1].item()) > 0
                    else:
                        should_graceful_stop = local_stop > 0
                        stop_wants_weights = local_want_w > 0

                if use_stateful_resume and did_sync_gradients and not reached_target_updates:
                    periodic_state_due = (
                        save_state_every_updates is not None
                        and save_state_every_updates > 0
                        and step_did_update
                        and completed_updates % save_state_every_updates == 0
                    )
                    if should_graceful_stop and stop_wants_weights and not will_save_step:
                        t_ws = None
                        if log_train_stats:
                            _sync_device(accelerator.device)
                            t_ws = time.perf_counter()
                        pause_ckpt_name = f"step-{model_logger.num_steps}.safetensors"
                        model_logger.save_model(accelerator, model, pause_ckpt_name)
                        last_saved_name = pause_ckpt_name
                        if t_ws is not None:
                            _sync_device(accelerator.device)
                            checkpoint_save_durations_s.append(time.perf_counter() - t_ws)
                    if should_graceful_stop or pending_state_save_after_ckpt or periodic_state_due:
                        t_st = None
                        if log_train_stats:
                            _sync_device(accelerator.device)
                            t_st = time.perf_counter()
                        reason_str = (
                            f"signal:{signal_stop_name[0]}"
                            if (should_graceful_stop and signal_stop_flag[0])
                            else ("stop_file" if should_graceful_stop else "periodic")
                        )
                        state_payload = _build_trainer_state_payload(
                            stop_reason=reason_str,
                            next_epoch_id=last_next_epoch_id,
                            next_epoch_micro_steps=last_next_epoch_micro_steps,
                        )
                        saved_state_dir = save_vfi_resume_state(
                            accelerator=accelerator,
                            scheduler=scheduler,
                            output_path=args.output_path,
                            trainer_state=state_payload,
                            status="paused" if should_graceful_stop else "running",
                        )
                        pending_state_save_after_ckpt = False
                        last_saved_state_micro_step = model_logger.num_steps
                        if t_st is not None:
                            _sync_device(accelerator.device)
                            st_s = time.perf_counter() - t_st
                            checkpoint_save_durations_s.append(st_s)
                            if accelerator.is_main_process:
                                print(
                                    f"[VFI Resume State] Saved rolling full state `{os.path.basename(saved_state_dir)}` "
                                    f"in {st_s:.3f}s (excluded from update_s).",
                                    flush=True,
                                )
                        elif accelerator.is_main_process:
                            print(
                                f"[VFI Resume State] Saved rolling full state `{os.path.basename(saved_state_dir)}` "
                                f"(updates={completed_updates}, micro_step={model_logger.num_steps}).",
                                flush=True,
                            )

                if reached_target_updates:
                    stopped_early = True
                    break
                if should_graceful_stop:
                    paused_by_stop = True
                    if accelerator.is_main_process and stop_file_path and os.path.exists(stop_file_path):
                        try:
                            os.remove(stop_file_path)
                        except OSError:
                            pass
                    break
            if stopped_early or paused_by_stop:
                break
            if args.save_steps is None:
                model_logger.on_epoch_end(accelerator, model, epoch_id)
                last_saved_name = f"epoch-{epoch_id}.safetensors"
                if use_stateful_resume:
                    ep_state_payload = _build_trainer_state_payload(
                        stop_reason="epoch_end",
                        next_epoch_id=epoch_id + 1,
                        next_epoch_micro_steps=0,
                    )
                    save_vfi_resume_state(
                        accelerator=accelerator,
                        scheduler=scheduler,
                        output_path=args.output_path,
                        trainer_state=ep_state_payload,
                        status="running",
                    )
                    last_saved_state_micro_step = model_logger.num_steps
    finally:
        for sig_num, prev_h in prev_signal_handlers.items():
            try:
                signal.signal(sig_num, prev_h)
            except (ValueError, OSError):
                pass

    if log_train_stats:
        _sync_device(accelerator.device)
        alloc_gib, res_gib = _query_peak_vram_gib(accelerator.device)
        final_nonfin = int(total_nonfinite_gpu.item())
        final_vec = torch.tensor(
            [[float(final_nonfin), float(total_micro_steps_local), alloc_gib, res_gib]],
            device=accelerator.device,
            dtype=torch.float64,
        )
        final_gathered = accelerator.gather(final_vec).detach().cpu()
        if accelerator.is_main_process:
            per_rank_nonfinite = [int(x) for x in final_gathered[:, 0].tolist()]
            per_rank_micro = [int(x) for x in final_gathered[:, 1].tolist()]
            per_rank_alloc = [round(float(x), 4) for x in final_gathered[:, 2].tolist()]
            per_rank_res = [round(float(x), 4) for x in final_gathered[:, 3].tolist()]
            steady_durs = update_durations_s[1:] if len(update_durations_s) > 1 else update_durations_s
            mean_loss_components: Optional[dict[str, float]] = None
            if update_comp_history:
                all_keys = list(update_comp_history[0].keys())
                mean_loss_components = {
                    k: round(float(sum(d[k] for d in update_comp_history) / len(update_comp_history)), 6)
                    for k in all_keys
                }
            loss_cfg_summary = (
                loss_engine_ref.config.to_dict()
                if loss_engine_ref is not None
                else getattr(unwrapped_model, "vfi_loss_config", VFILossConfig()).to_dict()
            )
            summary = {
                "world_size": int(final_gathered.shape[0]),
                "seed": int(train_seed) if train_seed is not None else None,
                "vfi_cond_mode": getattr(args, "vfi_cond_mode", None),
                "vfi_token_attn_mode": getattr(args, "vfi_token_attn_mode", None),
                "vfi_multi_bucket": bool(use_multi_bucket),
                "vfi_bucket_fingerprint": bucket_fingerprint,
                "bucket_exposure_counts_rank0": dict(sorted(bucket_exposure_counts.items())) if use_multi_bucket else None,
                "vfi_loss_config": loss_cfg_summary,
                "mean_loss_components": mean_loss_components,
                "resumed_from_updates": resumed_from_updates,
                "paused_by_stop": bool(paused_by_stop),
                "completed_updates": int(completed_updates),
                "logger_micro_steps": int(model_logger.num_steps),
                "gradient_accumulation_steps": int(effective_grad_accum),
                "all_ranks_finite": all(c == 0 for c in per_rank_nonfinite),
                "per_rank_nonfinite_micro_steps": per_rank_nonfinite,
                "per_rank_total_micro_steps": per_rank_micro,
                "max_peak_vram_allocated_gib": round(float(final_gathered[:, 2].max().item()), 4),
                "max_peak_vram_reserved_gib": round(float(final_gathered[:, 3].max().item()), 4),
                "per_rank_peak_vram_allocated_gib": per_rank_alloc,
                "per_rank_peak_vram_reserved_gib": per_rank_res,
                "mean_update_s_all": round(float(sum(update_durations_s) / len(update_durations_s)), 4) if update_durations_s else None,
                "mean_update_s_steady": round(float(sum(steady_durs) / len(steady_durs)), 4) if steady_durs else None,
                "update_durations_s": [round(float(x), 4) for x in update_durations_s],
                "checkpoint_save_durations_s": [round(float(x), 4) for x in checkpoint_save_durations_s],
                "total_checkpoint_save_s": round(float(sum(checkpoint_save_durations_s)), 4),
            }
            stats_path = os.path.join(os.path.abspath(args.output_path), "train_stats_summary.json")
            os.makedirs(os.path.dirname(stats_path), exist_ok=True)
            tmp_stats = f"{stats_path}.tmp.{os.getpid()}"
            with open(tmp_stats, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            os.replace(tmp_stats, stats_path)
            print(
                f"[VFI Train Stats Summary] updates={completed_updates} | "
                f"mean_update_s(steady)={summary['mean_update_s_steady']}s | "
                f"max_peak_vram={summary['max_peak_vram_allocated_gib']:.2f}GiB "
                f"(reserved={summary['max_peak_vram_reserved_gib']:.2f}GiB) | "
                f"all_ranks_finite={summary['all_ranks_finite']} | saved `{stats_path}`",
                flush=True,
            )

    if paused_by_stop:
        if hasattr(model_logger, "close_loggers"):
            model_logger.close_loggers()
        else:
            for lg in getattr(model_logger, "loggers", ()):
                lg.close()
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            target_disp = str(args.max_train_steps) if args.max_train_steps is not None else f"{args.num_epochs}ep"
            print(
                f"[VFI Graceful Stop] Paused cleanly at update={completed_updates}/{target_disp} "
                f"(micro_step={model_logger.num_steps}, next=epoch {last_next_epoch_id} batch {last_next_epoch_micro_steps}). "
                f"Re-run with `--auto_resume` on `{os.path.abspath(args.output_path)}` to continue seamlessly.",
                flush=True,
            )
        return

    if args.save_steps is None:
        if model_logger.num_steps > 0 and (stopped_early or last_saved_name is None):
            final_name = f"step-{model_logger.num_steps}.safetensors"
            model_logger.save_model(accelerator, model, final_name)
            last_saved_name = final_name
        model_logger.on_training_end(accelerator, model, args.save_steps)
    else:
        # `ModelLogger.on_training_end` saves `step-{num_steps}.safetensors` once when
        # `num_steps % save_steps != 0`, avoiding duplicate saves on early stop.
        model_logger.on_training_end(accelerator, model, args.save_steps)
        if model_logger.num_steps > 0:
            last_saved_name = f"step-{model_logger.num_steps}.safetensors"

    if use_stateful_resume and model_logger.num_steps > 0:
        final_state_payload = _build_trainer_state_payload(
            stop_reason="completed",
            next_epoch_id=last_next_epoch_id,
            next_epoch_micro_steps=last_next_epoch_micro_steps,
        )
        save_vfi_resume_state(
            accelerator=accelerator,
            scheduler=scheduler,
            output_path=args.output_path,
            trainer_state=final_state_payload,
            status="completed",
        )
        if accelerator.is_main_process and stop_file_path and os.path.exists(stop_file_path):
            try:
                os.remove(stop_file_path)
            except OSError:
                pass

    accelerator.wait_for_everyone()
    if accelerator.is_main_process and last_saved_name is not None:
        meta_path = write_final_checkpoint_metadata(
            output_path=args.output_path,
            final_checkpoint_name=last_saved_name,
            completed_updates=completed_updates,
            logger_micro_steps=model_logger.num_steps,
            max_train_steps=args.max_train_steps,
            gradient_accumulation_steps=effective_grad_accum,
            save_steps=args.save_steps,
            num_epochs=args.num_epochs,
            stopped_early=stopped_early,
        )
        print(
            f"[VFI Checkpoint] Recorded final checkpoint `{last_saved_name}` "
            f"(updates={completed_updates}, micro_steps={model_logger.num_steps}) in `{meta_path}`."
        )


def wan_vfi_parser():
    parser = argparse.ArgumentParser(description="Wan2.1-T2V-1.3B Video Frame Interpolation (VFI) training script (480p, 8x A100 ready).")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    # Defaults tailored for 480p (480 x 832) 65-frame 4x VFI on 8x A100
    parser.set_defaults(
        height=480,
        width=832,
        num_frames=65,
        max_pixels=480 * 832,
        use_gradient_checkpointing=True,
        remove_prefix_in_ckpt="pipe.dit.",
    )
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Local path to UMT5 tokenizer.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary.")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Initialize models on CPU before moving to GPU.")

    # VFI & OpenVidHD arguments
    parser.add_argument("--vfi_stride", type=int, default=4, help="Temporal subsampling stride for low-FPS keyframes (default: 4 -> 65f GT / 17f input).")
    parser.add_argument("--vfi_channel_order", choices=["mask_first", "latent_first"], default="latent_first", help="Channel order inside 20-ch `y`: `latent_first` (default, [z_cond(16), mask(4)]) or `mask_first` ([mask(4), z_cond(16)]).")
    parser.add_argument("--vfi_cond_mode", choices=list(VFI_COND_MODES), default="repeat", help="Condition encoding mode: `repeat` (Baseline v1: 3D VAE -> repeat_interleave), `pre_interp` (17->65 pixel pre-interpolation -> 3D VAE), `framewise` (batched per-keyframe T=1 VAE encoding + channel concat), or `framewise_token` (per-keyframe T=1 VAE encoding + token-dimension concat with aligned 3D RoPE and t_cond=0).")
    parser.add_argument("--vfi_pre_interp_mode", choices=list(VFI_PRE_INTERP_MODES), default="linear", help="Pre-interpolation operator when `--vfi_cond_mode pre_interp`: `linear` (default), `nearest`, `zero`, or `rife`.")
    parser.add_argument(
        "--vfi_token_attn_mode",
        choices=list(VFI_TOKEN_ATTN_MODES),
        default="bidirectional",
        help="Attention topology for token-concat VFI (`framewise_token`): `bidirectional` (default, full joint self-attention) or `asymmetric` (Target -> [Target, Cond], Cond -> Cond, enabling exact inference Condition KV-Cache).",
    )
    parser.add_argument("--no_vfi_mask", dest="vfi_use_mask", action="store_false", default=True, help="Omit the 4-channel phase mask in channel-concat modes (for `framewise_token`, `vfi_use_mask` is automatically normalized to False).")
    parser.add_argument("--vfi_rife_repo_dir", type=str, default=None, help="Local path to `Practical-RIFE` repo when `--vfi_pre_interp_mode rife` (falls back to `VFI_RIFE_REPO_DIR` env var).")
    parser.add_argument("--vfi_rife_ckpt_path", type=str, default=None, help="Local path to RIFE `train_log` checkpoint directory (falls back to `VFI_RIFE_CKPT_PATH` env var or `<repo_dir>/train_log`).")
    parser.add_argument("--vfi_rife_scale", type=float, default=1.0, help="RIFE optical-flow pyramid scale when `--vfi_pre_interp_mode rife` (default: 1.0).")
    parser.add_argument("--video_key", type=str, default="video", help="Column/field name for video file path in metadata.")
    parser.add_argument("--prompt_key", type=str, default=None, help="Column/field name for text prompt/caption when `--use_dataset_caption` is enabled.")

    # Fixed prompt caching (enabled by default; saves ~9.5GB T5 VRAM per GPU and 8x startup overhead)
    parser.add_argument("--use_dataset_caption", dest="use_fixed_prompt", action="store_false", default=True, help="Disable fixed prompt caching and encode per-video captions from metadata with UMT5 online.")
    parser.add_argument("--fixed_prompt", type=str, default=DEFAULT_VFI_FIXED_PROMPT, help="Fixed text prompt whose UMT5 embedding is cached across all VFI training steps.")
    parser.add_argument("--cached_prompt_emb_path", type=str, default=None, help="Optional path to save/load pre-encoded fixed prompt embedding `.pt` (defaults to `<output_path>/fixed_prompt_context.pt`).")
    parser.add_argument("--prompt_drop_prob", type=float, default=0.1, help="Caption drop probability when `--use_dataset_caption` is used.")

    parser.add_argument("--disable_random_temporal_crop", default=False, action="store_true", help="Always sample from frame 0 instead of random temporal window.")
    parser.add_argument("--temporal_sample_stride", type=int, default=1, help="Raw video frame step when sampling GT clips (default: 1).")
    parser.add_argument("--decord_num_threads", type=int, default=1, help="Threads per Decord VideoReader worker (default: 1 to avoid CPU oversubscription across 8 GPUs).")
    parser.add_argument("--exclude_videos_txt", type=str, default=None, help="Optional path to held-out benchmark exclusion list (e.g. `openvidhd_val_exclude_filenames.txt`).")
    parser.add_argument("--use_manifest_weights", default=False, action="store_true", help="Sample training windows proportionally to `sampling_weight` in curated JSONL manifests.")
    parser.add_argument("--max_data_items", type=int, default=None, help="Optional cap on dataset length for debugging/pilot runs.")
    parser.add_argument("--max_train_steps", type=int, default=None, help="Optional max optimizer update steps before stopping.")
    parser.add_argument("--seed", type=int, default=None, help="Optional global training seed for reproducible DataLoader shuffling, per-rank RNG, and FlowMatchSFTLoss timestep/noise sampling.")
    parser.add_argument("--log_train_stats", default=False, action="store_true", help="Log CUDA-synced per-update latency, peak VRAM, and all-rank loss finiteness stats (and write `train_stats_summary.json`).")

    # Stateful Pause / Resume (Full DeepSpeed ZeRO-2 Optimizer + Scheduler + RNG + DataLoader Cursor) & Graceful Stop
    parser.add_argument(
        "--auto_resume",
        default=False,
        action="store_true",
        help="Automatically resume in-place from `<output_path>/latest_resume_state.json` (restoring full model, DeepSpeed ZeRO-2 optimizer, scheduler, RNG, step counters, TensorBoard continuity, and DataLoader cursor). Implies graceful stop and rolling state saves at checkpoint milestones.",
    )
    parser.add_argument(
        "--resume_state_dir",
        type=str,
        default=None,
        help="Optional explicit resume state directory (or `auto` for `--auto_resume`) to restore full optimizer + scheduler + cursor state.",
    )
    parser.add_argument(
        "--save_state_every_updates",
        type=int,
        default=None,
        help="Save a rolling crash-safe full training state (`resume_states/state_step-*`) every N optimizer updates (in addition to `save_steps` milestones and graceful stop).",
    )
    parser.add_argument(
        "--stop_file",
        type=str,
        default=None,
        help="Path to graceful-stop sentinel file (defaults to `<output_path>/STOP` when `--auto_resume` or `--enable_graceful_stop` is enabled). Creating this file pauses cleanly at the next optimizer update boundary.",
    )
    parser.add_argument(
        "--enable_graceful_stop",
        default=False,
        action="store_true",
        help="Enable graceful stop via `<output_path>/STOP` sentinel file and SIGTERM/SIGUSR1/SIGINT handlers with full resume state saving.",
    )
    parser.add_argument(
        "--save_weights_on_stop",
        default=False,
        action="store_true",
        help="Also export a standalone `step-<N>.safetensors` weight file when pausing via graceful stop (or write `save_weights` into the `STOP` file).",
    )

    # VAE tiling: disabled by default at 480p on A100 for fast single-pass GPU encoding (enable via --tiled if high-res)
    parser.add_argument("--tiled", default=False, action="store_true", help="Enable spatial tiled VAE encoding (not needed at 480p on A100; recommended only for >=1080p).")
    parser.add_argument("--vfi_tiled_min_pixels", type=int, default=0, help="Auto-enable tiled VAE encoding when sample `H * W >= vfi_tiled_min_pixels` (`0` disables auto-tiling; e.g. `1500000` enables tiling only on 1080p).")
    parser.add_argument("--tile_size_h", type=int, default=30, help="VAE tile height in latent space.")
    parser.add_argument("--tile_size_w", type=int, default=52, help="VAE tile width in latent space.")
    parser.add_argument("--tile_stride_h", type=int, default=15, help="VAE tile vertical stride in latent space.")
    parser.add_argument("--tile_stride_w", type=int, default=26, help="VAE tile horizontal stride in latent space.")

    # Synchronized Multi-Resolution / Multi-Stride / Variable-Length Token-Budget Bucketing
    parser.add_argument(
        "--vfi_multi_bucket",
        default=False,
        action="store_true",
        help="Enable 8-GPU synchronized Token-Budget bucketing across resolutions (480p/720p/1080p), strides (4x/8x/16x), and variable clip lengths (zero upscaling).",
    )
    parser.add_argument(
        "--vfi_res_buckets",
        type=str,
        default="480p,720p,1080p",
        help="Comma-separated resolution tiers under `--vfi_multi_bucket` (default: `480p,720p,1080p` -> `480x832, 704x1280, 1056x1920` on 5B).",
    )
    parser.add_argument(
        "--vfi_res_bucket_weights",
        type=str,
        default="480p:0.2,720p:0.4,1080p:0.4",
        help="Per-tier sampling probabilities under `--vfi_multi_bucket` (default: `480p:0.2,720p:0.4,1080p:0.4`).",
    )
    parser.add_argument(
        "--vfi_strides",
        type=str,
        default="4,8,16",
        help="Comma-separated interpolation strides under `--vfi_multi_bucket` (default: `4,8,16`).",
    )
    parser.add_argument(
        "--vfi_stride_weights",
        type=str,
        default="4:0.5,8:0.3,16:0.2",
        help="Per-stride sampling probabilities under `--vfi_multi_bucket` (default: `4:0.5,8:0.3,16:0.2`).",
    )
    parser.add_argument(
        "--vfi_length_schedule",
        type=str,
        default=None,
        help="Optional per-tier or global clip length schedule under `--vfi_multi_bucket` (default: Token-Budget schedule: 480p/720p up to 65f, 1080p biased to 17f/33f with 49f/65f tail).",
    )
    parser.add_argument(
        "--vfi_res_sampling_mode",
        choices=list(VFI_RES_SAMPLING_MODES),
        default="allow_downscale",
        help="Native-resolution routing policy: `allow_downscale` (default: zero-upscaling `max_tier >= tier` so 720p mixes native 720p + downscaled 1080p while 1080p stays strictly >=1080p) or `native_tier` (720p bucket uses native 720p clips only).",
    )
    parser.add_argument(
        "--vfi_max_tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Hard DiT token budget per micro-step under `--vfi_multi_bucket` (default: 40000 -> keeps 1080p up to 65f for `framewise` and up to 33f 4x / 49f 8x-16x for `framewise_token`; set 0 to disable).",
    )
    parser.add_argument(
        "--vfi_res_cache_path",
        type=str,
        default=None,
        help="Optional path to sidecar native resolution JSON cache (defaults to `<dataset_metadata_path>.res_cache.json`).",
    )
    parser.add_argument(
        "--vfi_res_probe_workers",
        type=int,
        default=32,
        help="Parallel header-probe workers on Rank 0 when building missing entries in the resolution cache (default: 32).",
    )

    # Stage-1 VFI Motion-Focused Loss & Optional Latent Temporal-Difference (default: `standard`, 100% backward compatible)
    parser.add_argument(
        "--vfi_loss_mode",
        choices=list(VFI_LOSS_MODES),
        default="standard",
        help="Training loss mode: `standard` (default, untouched FlowMatchSFTLoss) or `vfi_motion` (Stage-1 motion-focused FM + optional latent temporal diff).",
    )
    parser.add_argument(
        "--vfi_motion_weight_source",
        choices=list(VFI_MOTION_WEIGHT_SOURCES),
        default="flow_pwc",
        help="Motion weight source under `--vfi_loss_mode vfi_motion`: `flow_pwc` (default, offline PWC-Net + affine camera stripping), `flow_sea_raft`, `struct_residual` (illumination-invariant zero-weight proxy), `ltd` (pure latent, cache-compatible), or `none`.",
    )
    parser.add_argument("--vfi_motion_alpha", type=float, default=1.5, help="Motion weight focal gain `alpha` in `1 + alpha * M_tilde` (default: 1.5 -> range [1.0, 2.5]).")
    parser.add_argument("--vfi_motion_flow_fg_ratio", type=float, default=0.7, help="Foreground residual flow blend ratio after affine camera stripping (`0.7 * ||F_res|| + 0.3 * ||F_raw||`).")
    parser.add_argument("--vfi_motion_flow_occ_weight", type=float, default=0.3, help="Normalized occlusion/uncertainty additive weight in `[0, 1]` scale.")
    parser.add_argument("--vfi_motion_flow_scale_diag", type=float, default=0.015, help="Physical flow characteristic scale as fraction of frame diagonal (~14 px at 480p).")
    parser.add_argument("--vfi_motion_flow_cap_diag", type=float, default=0.08, help="Physical flow soft-cap scale as fraction of frame diagonal (~76 px at 480p).")
    parser.add_argument("--vfi_motion_flow_proxy_h", type=int, default=240, help="Proxy height for online frozen keyframe optical flow.")
    parser.add_argument("--vfi_motion_flow_proxy_w", type=int, default=416, help="Proxy width for online frozen keyframe optical flow.")
    parser.add_argument("--vfi_motion_dilate_kernel", type=int, default=3, help="Mild spatial max-dilation kernel in latent space (`0/1` disables, default: 3).")
    parser.add_argument(
        "--vfi_motion_mean_norm_mode",
        choices=list(VFI_MOTION_MEAN_NORM_MODES),
        default="bounded_upper",
        help="Weight mean normalization mode: `bounded_upper` (default, `W / max(mean(W), 1.0)`), `exact_mean`, or `none`.",
    )
    parser.add_argument("--vfi_struct_interp_ratio", type=float, default=0.7, help="Linear-interpolation residual blend weight for `struct_residual` mode (default: 0.7).")
    parser.add_argument("--vfi_struct_scale", type=float, default=0.15, help="Physical scale for `struct_residual` log1p normalization (default: 0.15).")
    parser.add_argument("--vfi_struct_cap", type=float, default=0.60, help="Physical cap for `struct_residual` log1p normalization (default: 0.60).")
    parser.add_argument("--vfi_ltd_window_size", type=int, default=3, help="Temporal sliding window width for `ltd` latent motion weights (default: 3).")
    parser.add_argument("--vfi_ltd_scale", type=float, default=0.35, help="Physical channel-RMS scale for `ltd` normalization (default: 0.35).")
    parser.add_argument("--vfi_ltd_cap", type=float, default=1.60, help="Physical channel-RMS cap for `ltd` normalization (default: 1.60).")
    parser.add_argument("--vfi_metric_weights_dir", type=str, default=None, help="Offline directory containing `flolpips/pwc_net.pth` (auto-discovers `METRIC_WEIGHTS_DIR` / `./vfi_metric_weights`).")
    parser.add_argument("--vfi_sea_raft_repo_dir", type=str, default=None, help="Offline local path to `SEA-RAFT` repo when `--vfi_motion_weight_source flow_sea_raft`.")
    parser.add_argument("--vfi_sea_raft_ckpt_path", type=str, default=None, help="Offline checkpoint path for `SEA-RAFT`.")
    parser.add_argument("--vfi_sea_raft_cfg", type=str, default=None, help="Optional config JSON path for `SEA-RAFT`.")
    parser.add_argument("--vfi_sea_raft_iters", type=int, default=4, help="SEA-RAFT GRU refinement iterations (default: 4).")
    parser.add_argument("--vfi_lambda_temp_lat", type=float, default=0.0, help="Weight for 1st-order latent velocity temporal-difference loss (default: 0.0; recommended single-factor ablation value: 0.15).")
    parser.add_argument("--vfi_lambda_temp_lat_2nd", type=float, default=0.0, help="Optional weight for 2nd-order latent velocity temporal-difference loss (default: 0.0).")

    # Reserved Training Timestep / Shift Ablation Interface (default: zero change vs native Wan shift=5.0 uniform)
    parser.add_argument("--vfi_train_sigma_shift", type=float, default=None, help="Reserved Phase-3 override for training FlowMatchScheduler shift (default: None -> native Wan 5.0).")
    parser.add_argument(
        "--vfi_timestep_sampling",
        choices=list(VFI_TIMESTEP_SAMPLING_MODES),
        default="uniform",
        help="Reserved Phase-3 training timestep sampler: `uniform` (default, native) or `logit_normal`.",
    )
    parser.add_argument("--vfi_logit_normal_mean", type=float, default=0.0, help="Mean for `--vfi_timestep_sampling logit_normal` (default: 0.0).")
    parser.add_argument("--vfi_logit_normal_std", type=float, default=1.0, help="Std for `--vfi_timestep_sampling logit_normal` (default: 1.0).")
    parser.add_argument("--vfi_disable_bell_weight", default=False, action="store_true", help="Reserved Phase-3 toggle to set scheduler bell `training_weight` to 1.0.")

    # Stage-2 Decoded Motion-RoI Perceptual & Semantic Supervision (`A1` Pilot & Shared Infrastructure; default all 0.0 -> off)
    parser.add_argument("--vfi_lambda_roi_pix", type=float, default=0.0, help="Weight for decoded Motion-RoI Pixel MSE on selected slot interpolated frames (default: 0.0).")
    parser.add_argument("--vfi_lambda_roi_lpips", type=float, default=0.0, help="Weight for decoded Motion-RoI spatially-aligned LPIPS (default: 0.0).")
    parser.add_argument("--vfi_lambda_roi_dino", type=float, default=0.0, help="Weight for decoded Motion-RoI spatially-aligned DINOv3 unit-L2 patch MSE (default: 0.0).")
    parser.add_argument(
        "--vfi_roi_lpips_net",
        choices=list(VFI_ROI_LPIPS_NETS),
        default="alex",
        help="Offline LPIPS backbone for decoded Motion-RoI LPIPS: `alex` (default) or `vgg`.",
    )
    parser.add_argument(
        "--vfi_dinov3_model_path",
        type=str,
        default=None,
        help="Local offline HuggingFace directory for `facebook/dinov3-vitb16-pretrain-lvd1689m`.",
    )
    parser.add_argument("--vfi_roi_gate_sigma", type=float, default=0.625, help="Upper sigma gate for decoded Motion-RoI supervision (default: 0.625 -> exact 25.0%% under Wan shift=5.0).")
    parser.add_argument("--vfi_roi_disable_sync_gate", default=False, action="store_true", help="Disable 8-GPU rank-synchronized stratified gating (not recommended; reintroduces straggler skew).")
    parser.add_argument(
        "--vfi_roi_endpoint_mode",
        choices=list(VFI_ROI_ENDPOINT_MODES),
        default="1step",
        help="Endpoint latent reconstruction mode for decoded RoI loss: `1step` (default) or `2step_midpoint` (analytic Wan midpoint 2-substep Rollout).",
    )
    parser.add_argument("--vfi_roi_vae_warmup_slots", type=int, default=3, help="Number of preceding causal slots warmed up under no_grad before single-slot VAE decode (default: 3).")
    parser.add_argument("--vfi_roi_disable_vae_grad_ckpt", default=False, action="store_true", help="Disable activation checkpointing during single-slot VAE decode.")
    parser.add_argument("--vfi_roi_supervise_keyframe", default=False, action="store_true", help="Supervise all 4 frames of causal slot k* instead of only the 3 pure interpolated frames [:3].")
    parser.add_argument("--vfi_roi_bg_floor", type=float, default=0.05, help="Anti-dilution background floor `eps_bg` in `r_k* = m_lat_eff + eps_bg` (default: 0.05).")
    parser.add_argument("--vfi_roi_tail_frac", type=float, default=0.05, help="Spatial upper-tail fraction for Top-1 high-motion slot selection (default: 0.05).")
    parser.add_argument(
        "--vfi_roi_jacobian_mode",
        choices=list(VFI_ROI_JACOBIAN_MODES),
        default="bounded_inv_sigma",
        help="Inverse-sigma Jacobian balancing mode for decoded RoI losses: `bounded_inv_sigma` (default, linear inverse-sigma up to 3.125x), `bounded_inv_sigma2`, or `none`.",
    )
    parser.add_argument("--vfi_roi_jacobian_sigma_floor", type=float, default=0.20, help="Lower sigma clamp for bounded inverse-sigma Jacobian balancing (default: 0.20 -> max weight 3.125x under `bounded_inv_sigma` or 9.77x under `bounded_inv_sigma2` at gate=0.625).")
    parser.add_argument("--vfi_roi_log_grad_norms", default=False, action="store_true", help="Smoke diagnostic: log exact per-term gradient norm ratios vs FM loss entering DiT output head.")
    parser.add_argument("--vfi_roi_debug_vis_dir", type=str, default=None, help="Optional directory (Rank-0 only) to save 4x4 visual comparison PNGs [GT | Decoded Pred | |Pred-GT|x3 | RoI Heatmap] during smoke runs.")
    parser.add_argument("--vfi_roi_debug_vis_max_saves", type=int, default=8, help="Maximum number of smoke visual comparison PNG grids saved to `--vfi_roi_debug_vis_dir` (default: 8).")
    return parser


def build_vfi_loss_config_from_args(args) -> VFILossConfig:
    return VFILossConfig(
        loss_mode=getattr(args, "vfi_loss_mode", "standard"),
        motion_weight_source=getattr(args, "vfi_motion_weight_source", "flow_pwc"),
        motion_alpha=float(getattr(args, "vfi_motion_alpha", 1.5)),
        motion_flow_fg_ratio=float(getattr(args, "vfi_motion_flow_fg_ratio", 0.7)),
        motion_flow_occ_weight=float(getattr(args, "vfi_motion_flow_occ_weight", 0.3)),
        motion_flow_scale_diag=float(getattr(args, "vfi_motion_flow_scale_diag", 0.015)),
        motion_flow_cap_diag=float(getattr(args, "vfi_motion_flow_cap_diag", 0.08)),
        motion_flow_proxy_size=(
            int(getattr(args, "vfi_motion_flow_proxy_h", 240)),
            int(getattr(args, "vfi_motion_flow_proxy_w", 416)),
        ),
        motion_dilate_kernel=int(getattr(args, "vfi_motion_dilate_kernel", 3)),
        motion_mean_norm_mode=getattr(args, "vfi_motion_mean_norm_mode", "bounded_upper"),
        struct_interp_ratio=float(getattr(args, "vfi_struct_interp_ratio", 0.7)),
        struct_scale=float(getattr(args, "vfi_struct_scale", 0.15)),
        struct_cap=float(getattr(args, "vfi_struct_cap", 0.60)),
        ltd_window_size=int(getattr(args, "vfi_ltd_window_size", 3)),
        ltd_scale=float(getattr(args, "vfi_ltd_scale", 0.35)),
        ltd_cap=float(getattr(args, "vfi_ltd_cap", 1.60)),
        metric_weights_dir=getattr(args, "vfi_metric_weights_dir", None),
        sea_raft_repo_dir=getattr(args, "vfi_sea_raft_repo_dir", None),
        sea_raft_ckpt_path=getattr(args, "vfi_sea_raft_ckpt_path", None),
        sea_raft_cfg=getattr(args, "vfi_sea_raft_cfg", None),
        sea_raft_iters=int(getattr(args, "vfi_sea_raft_iters", 4)),
        lambda_temp_lat=float(getattr(args, "vfi_lambda_temp_lat", 0.0)),
        lambda_temp_lat_2nd=float(getattr(args, "vfi_lambda_temp_lat_2nd", 0.0)),
        train_sigma_shift=getattr(args, "vfi_train_sigma_shift", None),
        timestep_sampling=getattr(args, "vfi_timestep_sampling", "uniform"),
        logit_normal_mean=float(getattr(args, "vfi_logit_normal_mean", 0.0)),
        logit_normal_std=float(getattr(args, "vfi_logit_normal_std", 1.0)),
        disable_bell_weight=bool(getattr(args, "vfi_disable_bell_weight", False)),
        lambda_roi_pix=float(getattr(args, "vfi_lambda_roi_pix", 0.0)),
        lambda_roi_lpips=float(getattr(args, "vfi_lambda_roi_lpips", 0.0)),
        lambda_roi_dino=float(getattr(args, "vfi_lambda_roi_dino", 0.0)),
        roi_lpips_net=getattr(args, "vfi_roi_lpips_net", "alex"),
        dinov3_model_path=getattr(args, "vfi_dinov3_model_path", None),
        roi_gate_sigma=float(getattr(args, "vfi_roi_gate_sigma", 0.625)),
        roi_sync_stratified_gate=not bool(getattr(args, "vfi_roi_disable_sync_gate", False)),
        roi_endpoint_mode=getattr(args, "vfi_roi_endpoint_mode", "1step"),
        roi_vae_warmup_slots=int(getattr(args, "vfi_roi_vae_warmup_slots", 3)),
        roi_vae_grad_checkpoint=not bool(getattr(args, "vfi_roi_disable_vae_grad_ckpt", False)),
        roi_supervise_keyframe=bool(getattr(args, "vfi_roi_supervise_keyframe", False)),
        roi_bg_floor=float(getattr(args, "vfi_roi_bg_floor", 0.05)),
        roi_tail_frac=float(getattr(args, "vfi_roi_tail_frac", 0.05)),
        roi_jacobian_mode=getattr(args, "vfi_roi_jacobian_mode", "bounded_inv_sigma"),
        roi_jacobian_sigma_floor=float(getattr(args, "vfi_roi_jacobian_sigma_floor", 0.20)),
        roi_log_grad_norms=bool(getattr(args, "vfi_roi_log_grad_norms", False)),
        roi_debug_vis_dir=getattr(args, "vfi_roi_debug_vis_dir", None),
        roi_debug_vis_max_saves=int(getattr(args, "vfi_roi_debug_vis_max_saves", 8)),
    )


if __name__ == "__main__":
    parser = wan_vfi_parser()
    args = parser.parse_args()

    if is_vfi_token_cond_mode(args.vfi_cond_mode) and bool(args.vfi_use_mask):
        args.vfi_use_mask = False
        print(
            f"[VFI Config] Mode `{args.vfi_cond_mode}` uses native pretrained `patch_embedding` "
            "(no channel phase mask); normalizing `vfi_use_mask=False`."
        )
    if (not is_vfi_token_cond_mode(args.vfi_cond_mode)) and args.vfi_token_attn_mode == "asymmetric":
        raise ValueError(
            f"`--vfi_token_attn_mode asymmetric` is only supported with `--vfi_cond_mode framewise_token`, "
            f"got `--vfi_cond_mode {args.vfi_cond_mode}`."
        )

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)
        ],
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(accelerator.local_process_index)

    cached_prompt_context, filtered_model_paths, filtered_origin_paths = prepare_fixed_prompt_cache_distributed(
        accelerator, args
    )

    vfi_loss_config = build_vfi_loss_config_from_args(args)

    pre_resume_state_dir = resolve_resume_state_dir(
        output_path=args.output_path,
        auto_resume=args.auto_resume,
        resume_state_dir=args.resume_state_dir,
    )
    if pre_resume_state_dir is not None:
        pre_state = read_trainer_state(pre_resume_state_dir)
        pre_done_u = int(pre_state.get("completed_updates", 0))
        pre_next_ep = int(pre_state.get("next_epoch_id", 0))
        if args.max_train_steps is not None and pre_done_u >= int(args.max_train_steps):
            if accelerator.is_main_process:
                print(
                    f"[VFI Auto-Resume] Already completed {pre_done_u} updates >= target "
                    f"`--max_train_steps {args.max_train_steps}` (state: `{pre_resume_state_dir}`). "
                    "Increase `--max_train_steps` to continue training further."
                )
            sys.exit(0)
        if pre_next_ep >= int(args.num_epochs):
            if accelerator.is_main_process:
                print(
                    f"[VFI Auto-Resume] Already finished epoch {pre_next_ep} >= `--num_epochs {args.num_epochs}` "
                    f"(state: `{pre_resume_state_dir}`). Increase `--num_epochs` to continue training further."
                )
            sys.exit(0)
        if accelerator.is_main_process:
            print(
                f"[VFI Auto-Resume] Found committed training state at `{pre_resume_state_dir}` "
                f"(updates={pre_done_u}, micro_steps={pre_state.get('logger_micro_steps')}); "
                "skipping initial `--resume_from_checkpoint` weights load and restoring full ZeRO-2 / optimizer state after prepare."
            )

    model = WanVFITrainingModule(
        model_paths=filtered_model_paths,
        model_id_with_origin_paths=filtered_origin_paths,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        quant_options=args.quant_options,
        resume_from_checkpoint=None if pre_resume_state_dir is not None else args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        vfi_stride=args.vfi_stride,
        vfi_channel_order=args.vfi_channel_order,
        vfi_cond_mode=args.vfi_cond_mode,
        vfi_pre_interp_mode=args.vfi_pre_interp_mode,
        vfi_use_mask=args.vfi_use_mask,
        vfi_token_attn_mode=args.vfi_token_attn_mode,
        vfi_rife_repo_dir=args.vfi_rife_repo_dir,
        vfi_rife_ckpt_path=args.vfi_rife_ckpt_path,
        vfi_rife_scale=args.vfi_rife_scale,
        tiled=args.tiled,
        vfi_tiled_min_pixels=args.vfi_tiled_min_pixels,
        tile_size=(args.tile_size_h, args.tile_size_w),
        tile_stride=(args.tile_stride_h, args.tile_stride_w),
        use_fixed_prompt=args.use_fixed_prompt,
        fixed_prompt=args.fixed_prompt,
        cached_prompt_context=cached_prompt_context,
        vfi_loss_config=vfi_loss_config,
    )

    # Persist vfi_model_config.json (and enrich training_args.json via `args`) strictly from the ACTUAL loaded model
    actual_base_in_dim = int(model.vfi_base_in_dim)
    actual_in_dim = int(model.vfi_in_dim)
    actual_use_mask = bool(model.vfi_use_mask)
    actual_spatial_divisor = 32 if actual_base_in_dim == 48 else 16
    args.vfi_use_mask = actual_use_mask
    args.base_in_dim = actual_base_in_dim
    args.in_dim = actual_in_dim

    dataset = OpenVidHDVFIDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        height=args.height,
        width=args.width,
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        video_key=args.video_key,
        prompt_key=args.prompt_key,
        random_temporal_crop=(not args.disable_random_temporal_crop) and (not args.task.endswith(":data_process")),
        temporal_sample_stride=args.temporal_sample_stride,
        use_fixed_prompt=args.use_fixed_prompt,
        fixed_prompt=args.fixed_prompt,
        prompt_drop_prob=args.prompt_drop_prob,
        max_data_items=args.max_data_items,
        decord_num_threads=args.decord_num_threads,
        exclude_list_path=args.exclude_videos_txt,
        spatial_divisor=actual_spatial_divisor,
        allow_variable_buckets=bool(args.vfi_multi_bucket),
        min_num_frames=5 if bool(args.vfi_multi_bucket) else int(args.num_frames),
    )

    bucket_sampler_info: Optional[dict] = None
    effective_trained_strides: Optional[list[int]] = None
    if args.vfi_multi_bucket:
        bucket_sampler_info = prepare_multi_bucket_dataset_distributed(
            accelerator=accelerator,
            dataset=dataset,
            args=args,
            spatial_divisor=actual_spatial_divisor,
        )
        effective_trained_strides = list(bucket_sampler_info["active_strides"])
        model.vfi_trained_strides = effective_trained_strides
        args.vfi_trained_strides = effective_trained_strides

    if accelerator.is_main_process:
        cfg_file = save_vfi_model_config(
            args.output_path,
            vfi_cond_mode=model.vfi_cond_mode,
            vfi_pre_interp_mode=model.vfi_pre_interp_mode,
            vfi_use_mask=actual_use_mask,
            vfi_channel_order=model.vfi_channel_order,
            vfi_stride=effective_trained_strides[0] if effective_trained_strides else model.vfi_stride,
            base_in_dim=actual_base_in_dim,
            vfi_token_attn_mode=model.vfi_token_attn_mode,
            vfi_trained_strides=effective_trained_strides,
        )
        pre_info = f" ({model.vfi_pre_interp_mode})" if model.vfi_cond_mode == "pre_interp" else ""
        attn_info = (
            f" | token_attn={model.vfi_token_attn_mode}"
            if is_vfi_token_cond_mode(model.vfi_cond_mode)
            else ""
        )
        ch_order_info = "N/A (token-concat)" if is_vfi_token_cond_mode(model.vfi_cond_mode) else model.vfi_channel_order
        strides_info = f" | trained_strides={effective_trained_strides}" if effective_trained_strides else ""
        print(
            f"[VFI Config] Saved `{cfg_file}` | cond_mode={model.vfi_cond_mode}{pre_info}{attn_info} | "
            f"base_in_dim={actual_base_in_dim} -> in_dim={actual_in_dim} (use_mask={actual_use_mask}) | "
            f"channel_order={ch_order_info}{strides_info}"
        )
        if vfi_loss_config.uses_custom_engine():
            print(
                f"[VFI Loss] mode={vfi_loss_config.loss_mode} | "
                f"motion_src={vfi_loss_config.motion_weight_source} (alpha={vfi_loss_config.motion_alpha}, "
                f"norm={vfi_loss_config.motion_mean_norm_mode}) | "
                f"lambda_temp_lat={vfi_loss_config.lambda_temp_lat} "
                f"(2nd={vfi_loss_config.lambda_temp_lat_2nd}) | "
                f"shift={vfi_loss_config.train_sigma_shift} | "
                f"ts_sampling={vfi_loss_config.timestep_sampling} | "
                f"disable_bell={vfi_loss_config.disable_bell_weight}"
            )
            if vfi_loss_config.uses_decoded_roi():
                print(
                    f"[VFI Decoded RoI] pix={vfi_loss_config.lambda_roi_pix} | "
                    f"lpips={vfi_loss_config.lambda_roi_lpips} ({vfi_loss_config.roi_lpips_net}) | "
                    f"dino={vfi_loss_config.lambda_roi_dino} (path={vfi_loss_config.dinov3_model_path}) | "
                    f"gate_sigma={vfi_loss_config.roi_gate_sigma} (sync={vfi_loss_config.roi_sync_stratified_gate}) | "
                    f"endpoint={vfi_loss_config.roi_endpoint_mode} | warmup_slots={vfi_loss_config.roi_vae_warmup_slots} | "
                    f"jac={vfi_loss_config.roi_jacobian_mode}(floor={vfi_loss_config.roi_jacobian_sigma_floor}) | "
                    f"bg_floor={vfi_loss_config.roi_bg_floor} | vis_dir={vfi_loss_config.roi_debug_vis_dir}"
                )

    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
        enable_csv_log=args.enable_csv_log,
    )
    if args.task in ("sft:data_process", "direct_distill:data_process"):
        launch_data_process_task(accelerator, dataset, model, model_logger, args=args)
    else:
        launch_vfi_training_task(
            accelerator,
            dataset,
            model,
            model_logger,
            args=args,
            bucket_sampler_info=bucket_sampler_info,
        )
