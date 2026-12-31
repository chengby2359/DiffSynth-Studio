import contextlib
import glob
import importlib
import json
import math
import os
import sys
import types
import warnings
from typing import Callable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wan_video_dit import (
    VFI_TOKEN_ATTN_MODES,
    VfiCondKVCache,
    WanModel,
    apply_vfi_token_cond_embeddings,
    build_vfi_aligned_3d_rope_freqs,
    build_vfi_cond_3d_rope_freqs,
    build_vfi_cond_t_mod,
    build_vfi_separated_t_mod_seq,
    build_vfi_target_3d_rope_freqs,
    normalize_vfi_token_attn_mode,
    prefill_vfi_cond_kv_cache,
    validate_vfi_cond_kv_cache,
    validate_vfi_token_cond_inputs,
)
from ..core.loader import load_state_dict
from ..core.loader.file import load_keys_dict
from ..core.vram.layers import AutoWrappedModule


# Affirmative, domain-neutral VFI prompt tailored for Wan2.1 UMT5-XXL pretraining distribution:
# avoids negative artifact tokens ("jitter", "ghosting") in positive cross-attention and avoids
# lighting biases ("volumetric lighting" god-rays) while reinforcing smooth trajectory & structural fidelity.
DEFAULT_VFI_FIXED_PROMPT = (
    "A high-quality video sequence featuring smooth, seamless, and continuous motion from start to finish. "
    "All movements follow a natural, physically accurate, and stable trajectory with uniform temporal pacing. "
    "Subjects and backgrounds maintain strict structural integrity, crisp edges, sharp fine textures, "
    "and consistent lighting across every frame with high temporal coherence."
)

DEFAULT_VFI_NEGATIVE_PROMPT = (
    "jitter, ghosting, motion blur, flickering, frame jumping, morphing, distortion, "
    "warping, inconsistent lighting, blurry details, low quality, compression artifacts"
)

VFI_COND_MODES = ("repeat", "pre_interp", "framewise", "framewise_token")
VFI_TOKEN_COND_MODES = ("framewise_token",)
VFI_PRE_INTERP_MODES = ("linear", "nearest", "zero", "rife")
VFI_CHANNEL_ORDERS = ("latent_first", "mask_first")
VFI_STRIDE_POLICIES = ("auto", "direct")
VFI_SUPPORTED_BASE_IN_DIMS = (16, 48)
VFI_SUPPORTED_IN_DIMS = (32, 36, 96, 100)
VFI_ALL_SUPPORTED_IN_DIMS = VFI_SUPPORTED_BASE_IN_DIMS + VFI_SUPPORTED_IN_DIMS
VFI_CHANNEL_SPEC_BY_IN_DIM = {
    32: (16, False),   # Wan2.1 (z_dim=16): [latents_noisy(16), z_cond(16)]
    36: (16, True),    # Wan2.1 (z_dim=16): [latents_noisy(16), z_cond(16), mask(4)]
    96: (48, False),   # Wan2.2-TI2V-5B (z_dim=48): [latents_noisy(48), z_cond(48)]
    100: (48, True),   # Wan2.2-TI2V-5B (z_dim=48): [latents_noisy(48), z_cond(48), mask(4)]
}
VFI_MODEL_CONFIG_FILENAME = "vfi_model_config.json"


def is_vfi_token_cond_mode(vfi_cond_mode: Optional[str]) -> bool:
    """Return True when `vfi_cond_mode` injects keyframes via token-dimension concatenation."""
    return str(vfi_cond_mode or "") in VFI_TOKEN_COND_MODES


def is_vfi_asymmetric_token_mode(
    vfi_cond_mode: Optional[str],
    vfi_token_attn_mode: Optional[str] = None,
) -> bool:
    """
    Return True ONLY when token-concat conditioning (`framewise_token`) is active AND
    attention topology is explicitly `asymmetric`. Always returns False for channel-concat
    modes (including when `vfi_token_attn_mode` is `None`) and for `bidirectional` token mode.
    """
    if not is_vfi_token_cond_mode(vfi_cond_mode):
        return False
    return normalize_vfi_token_attn_mode(vfi_token_attn_mode) == "asymmetric"


def infer_vfi_channel_spec(in_dim: int) -> tuple[int, bool]:
    """
    Map a VFI DiT `in_dim` to `(base_in_dim, use_mask)`:
      - `32`  -> `(16, False)` (Wan2.1 maskless)
      - `36`  -> `(16, True)`  (Wan2.1 with 4-ch phase mask)
      - `96`  -> `(48, False)` (Wan2.2-TI2V-5B maskless)
      - `100` -> `(48, True)`  (Wan2.2-TI2V-5B with 4-ch phase mask)
    """
    ch = int(in_dim)
    if ch not in VFI_CHANNEL_SPEC_BY_IN_DIM:
        raise ValueError(
            f"Unsupported VFI `in_dim={in_dim}`; expected one of {VFI_SUPPORTED_IN_DIMS}."
        )
    return VFI_CHANNEL_SPEC_BY_IN_DIM[ch]


def compute_vfi_in_dim(
    base_in_dim: int = 16,
    use_mask: bool = True,
    vfi_cond_mode: str = "repeat",
) -> int:
    """
    Compute VFI DiT input channel count from base VAE/DiT latent channel count:
      - Token-concat modes (`framewise_token`): preserves native `base_in_dim` (`16` or `48`).
      - Channel-concat modes (`repeat`/`pre_interp`/`framewise`): `2 * base_in_dim + (4 if use_mask else 0)`.
    """
    base_ch = int(base_in_dim)
    if base_ch not in VFI_SUPPORTED_BASE_IN_DIMS:
        raise ValueError(
            f"Unsupported `base_in_dim={base_in_dim}`; expected one of {VFI_SUPPORTED_BASE_IN_DIMS}."
        )
    if is_vfi_token_cond_mode(vfi_cond_mode):
        return base_ch
    return 2 * base_ch + (4 if use_mask else 0)


def normalize_vfi_trained_strides(
    trained_stride: int = 4,
    trained_strides: Optional[Sequence[int]] = None,
) -> list[int]:
    """Return sorted unique positive trained strides (e.g. `[4]` or `[4, 8, 16]`)."""
    if trained_strides is not None:
        raw = [int(s) for s in trained_strides]
        if not raw or any(s < 1 for s in raw):
            raise ValueError(f"`trained_strides` must contain positive integers, got {trained_strides!r}.")
        return sorted(set(raw))
    trn = int(trained_stride)
    if trn < 1:
        raise ValueError(f"`trained_stride` must be >= 1, got {trained_stride}.")
    return [trn]


def resolve_wan_vfi_exec_stride(
    target_stride: int,
    trained_stride: int = 4,
    policy: str = "auto",
    warn_on_exceed: bool = False,
    trained_strides: Optional[Sequence[int]] = None,
) -> dict:
    """
    Resolve how a `wan_vfi` model trained at `trained_stride` (default `4x`) or multi-stride
    `trained_strides` (e.g. `[4, 8, 16]`) should execute inference for a requested `target_stride`:

      - `target_stride` is natively in `trained_strides` (e.g. `4x`/`8x`/`16x` on a `[4, 8, 16]` model):
          native single-pass `exec_stride = target_stride, subsample = 1, adapted = False`.
      - `policy == "auto"` and a larger `s in trained_strides` is divisible by `target_stride`
        (specifically `2x` on a `4x` or `[4, 8, 16]` model, matching ArbInterp Sec. 4.3 / `wan_fun_inp`):
          run native in-distribution `exec_stride = min(s)` (`4x`) and uniformly subsample
          `[::subsample]` (`[::2]`), avoiding OOD `mask=[0,1,0,1]`, `framewise` `[:3]` phase truncation,
          and `pre_interp` frozen-tail `[I2, I2, I2]` conflicts with zero extra latent frames on triplets.
      - `policy == "auto"` and `1 < target_stride < max(trained_strides)` does not divide any larger trained stride (e.g. `3x`):
          raise `ValueError` instead of silently producing OOD phase-corrupted frames.
      - `target_stride > max(trained_strides)`:
          pass through single-pass `exec_stride = target_stride, subsample = 1`, optionally emitting
          a warning when run on a lower `trained_stride` checkpoint.
      - `policy == "direct"`:
          always execute `exec_stride = target_stride, subsample = 1, adapted = False`.
    """
    tgt = int(target_stride)
    strides_list = normalize_vfi_trained_strides(trained_stride=trained_stride, trained_strides=trained_strides)
    primary_trn = strides_list[0]
    max_trn = strides_list[-1]
    pol = str(policy or "auto")
    if tgt < 1:
        raise ValueError(f"`target_stride` must be >= 1, got {target_stride}.")
    if pol not in VFI_STRIDE_POLICIES:
        raise ValueError(
            f"Unsupported `vfi_stride_policy='{policy}'`. Expected one of {VFI_STRIDE_POLICIES}."
        )

    if pol == "direct" or tgt == 1 or tgt in strides_list:
        return {
            "target_stride": tgt,
            "trained_stride": tgt if tgt in strides_list else primary_trn,
            "trained_strides": strides_list,
            "exec_stride": tgt,
            "subsample": 1,
            "adapted": False,
            "policy": pol,
        }

    divisible_candidates = [s for s in strides_list if s > tgt and s % tgt == 0]
    if divisible_candidates:
        exec_s = divisible_candidates[0]
        return {
            "target_stride": tgt,
            "trained_stride": exec_s,
            "trained_strides": strides_list,
            "exec_stride": exec_s,
            "subsample": exec_s // tgt,
            "adapted": True,
            "policy": pol,
        }

    if tgt < max_trn:
        raise ValueError(
            f"Target VFI stride `{tgt}x` is smaller than checkpoint `trained_strides={strides_list}` and does not "
            f"divide any larger trained stride, so it cannot be cleanly covered by subsampling. Use a divisor "
            f"(e.g. `2x` for a `4x` model) or pass `--vfi_stride_policy direct` explicitly."
        )

    if warn_on_exceed:
        warnings.warn(
            f"Requested VFI stride `{tgt}x` exceeds checkpoint `trained_strides={strides_list}`; executing single-pass "
            f"`vfi_stride={tgt}` directly. Single-pass `>{max_trn}x` inference requires a checkpoint trained with "
            "native multi-stride sparse keyframe support.",
            UserWarning,
            stacklevel=2,
        )
    return {
        "target_stride": tgt,
        "trained_stride": primary_trn,
        "trained_strides": strides_list,
        "exec_stride": tgt,
        "subsample": 1,
        "adapted": False,
        "policy": pol,
    }


def infer_wan_dit_base_in_dim(dit: WanModel) -> int:
    """
    Infer the base latent channel count (`16` for Wan2.1, `48` for Wan2.2-TI2V-5B)
    of a `WanModel` instance, whether still unexpanded (`16`/`48`) or already expanded (`32`/`36`/`96`/`100`).
    """
    cur_in = int(getattr(dit, "in_dim", 0))
    if cur_in in VFI_SUPPORTED_BASE_IN_DIMS:
        return cur_in
    if cur_in in VFI_CHANNEL_SPEC_BY_IN_DIM:
        return VFI_CHANNEL_SPEC_BY_IN_DIM[cur_in][0]
    head = getattr(dit, "head", None)
    if head is not None:
        head_proj = getattr(head, "head", None)
        if head_proj is not None and hasattr(head_proj, "out_features"):
            patch_prod = math.prod(getattr(dit, "patch_size", (1, 2, 2)))
            out_dim = int(head_proj.out_features) // max(1, int(patch_prod))
            if out_dim in VFI_SUPPORTED_BASE_IN_DIMS:
                return out_dim
    return 16


def get_wan_vfi_backbone_defaults(base_in_dim: int) -> dict:
    """
    Return backbone-specific defaults for Wan2.1 (`base_in_dim=16`, `WanVideoVAE` 8x8)
    vs Wan2.2-TI2V-5B (`base_in_dim=48`, `WanVideoVAE38` 16x16).
    """
    base_ch = int(base_in_dim)
    if base_ch == 48:
        return {
            "base_in_dim": 48,
            "default_base_model_id": "Wan-AI/Wan2.2-TI2V-5B",
            "default_vae_filename": "Wan2.2_VAE.pth",
            "vae_upsampling_factor": 16,
            "spatial_divisor": 32,
        }
    if base_ch == 16:
        return {
            "base_in_dim": 16,
            "default_base_model_id": "Wan-AI/Wan2.1-T2V-1.3B",
            "default_vae_filename": "Wan2.1_VAE.pth",
            "vae_upsampling_factor": 8,
            "spatial_divisor": 16,
        }
    raise ValueError(
        f"Unsupported `base_in_dim={base_in_dim}`; expected one of {VFI_SUPPORTED_BASE_IN_DIMS}."
    )


def discover_local_wan_asset(
    kind: str,
    base_in_dim: int = 16,
    model_base_path: Optional[str] = None,
) -> Optional[Union[str, list[str]]]:
    """
    Search standard local model directories (`model_base_path`, `DIFFSYNTH_MODEL_BASE_PATH`,
    `/DATA/dgg/models`, `./models`) for an offline Wan asset (`vae`, `t5`, `tokenizer`, `base_dit`).
    Returns a matching local path (or sorted list of shard paths for `base_dit`) or `None`.
    """
    roots: list[str] = []
    for cand in (model_base_path, os.environ.get("DIFFSYNTH_MODEL_BASE_PATH"), "/DATA/dgg/models", "./models"):
        if cand and cand not in roots and os.path.isdir(cand):
            roots.append(cand)

    if kind == "vae":
        rel_candidates = (
            (
                os.path.join("Wan-AI", "Wan2.2-TI2V-5B", "Wan2.2_VAE.pth"),
                os.path.join("Wan-AI", "Wan2.2-TI2V-5B", "Wan2.2_VAE.safetensors"),
                os.path.join("DiffSynth-Studio", "Wan-Series-Converted-Safetensors", "Wan2.2_VAE.safetensors"),
                os.path.join("DiffSynth-Studio", "Wan-Series-Converted-Safetensors", "Wan2.2_VAE.pth"),
            )
            if int(base_in_dim) == 48
            else (
                os.path.join("Wan-AI", "Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth"),
                os.path.join("Wan-AI", "Wan2.1-T2V-1.3B", "Wan2.1_VAE.safetensors"),
                os.path.join("DiffSynth-Studio", "Wan-Series-Converted-Safetensors", "Wan2.1_VAE.safetensors"),
                os.path.join("DiffSynth-Studio", "Wan-Series-Converted-Safetensors", "Wan2.1_VAE.pth"),
            )
        )
        for root in roots:
            for rel in rel_candidates:
                p = os.path.join(root, rel)
                if os.path.isfile(p):
                    return p
        return None

    if kind == "t5":
        rel_candidates = (
            os.path.join("Wan-AI", "Wan2.2-TI2V-5B", "models_t5_umt5-xxl-enc-bf16.pth"),
            os.path.join("Wan-AI", "Wan2.1-T2V-1.3B", "models_t5_umt5-xxl-enc-bf16.pth"),
            os.path.join("DiffSynth-Studio", "Wan-Series-Converted-Safetensors", "models_t5_umt5-xxl-enc-bf16.safetensors"),
            os.path.join("Wan-AI", "Wan2.2-TI2V-5B", "models_t5_umt5-xxl-enc-bf16.safetensors"),
            os.path.join("Wan-AI", "Wan2.1-T2V-1.3B", "models_t5_umt5-xxl-enc-bf16.safetensors"),
        )
        for root in roots:
            for rel in rel_candidates:
                p = os.path.join(root, rel)
                if os.path.isfile(p):
                    return p
        return None

    if kind == "tokenizer":
        rel_candidates = (
            os.path.join("Wan-AI", "Wan2.1-T2V-1.3B", "google", "umt5-xxl"),
            os.path.join("Wan-AI", "Wan2.2-TI2V-5B", "google", "umt5-xxl"),
            os.path.join("google", "umt5-xxl"),
        )
        for root in roots:
            for rel in rel_candidates:
                p = os.path.join(root, rel)
                if os.path.isdir(p):
                    return p
        return None

    if kind == "base_dit":
        subdir = os.path.join("Wan-AI", "Wan2.2-TI2V-5B") if int(base_in_dim) == 48 else os.path.join("Wan-AI", "Wan2.1-T2V-1.3B")
        for root in roots:
            matches = sorted(glob.glob(os.path.join(root, subdir, "diffusion_pytorch_model*.safetensors")))
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                return matches
        return None

    raise ValueError(f"Unsupported Wan asset kind `{kind}`.")


def validate_vfi_vae_compatibility(vae, expected_base_in_dim: int, vfi_in_dim: int) -> None:
    """
    Ensure the loaded VAE's latent channel count (`z_dim=16` for Wan2.1 VAE vs `z_dim=48` for Wan2.2 VAE38)
    matches the VFI DiT checkpoint's base latent channels.
    """
    if vae is None:
        return
    actual_z = int(getattr(vae, "z_dim", getattr(getattr(vae, "model", None), "z_dim", 16)))
    if actual_z != int(expected_base_in_dim):
        expected_vae = (
            "Wan2.2_VAE.pth / Wan2.2_VAE.safetensors (z_dim=48)"
            if int(expected_base_in_dim) == 48
            else "Wan2.1_VAE.pth / Wan2.1_VAE.safetensors (z_dim=16)"
        )
        raise ValueError(
            f"VAE latent channel mismatch: loaded VAE has z_dim={actual_z}, "
            f"but the {vfi_in_dim}-channel VFI DiT expects z_dim={expected_base_in_dim}. "
            f"Please provide `{expected_vae}` via `--vae_path` / `VAE_PATH`."
        )


def build_vfi_phase_mask(
    batch_size: int,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    vfi_stride: int = 4,
    keyframe_positions: Optional[list[int]] = None,
) -> torch.Tensor:
    """
    Build the 4-channel keyframe phase mask of shape (B, 4, T, h, w) for Wan 3D VAE (temporal factor = 4).

    When `keyframe_positions is None` and `vfi_stride == 4` (keyframes at pixel indices 0, 4, 8, ..., 4*(T-1)):
      - t = 0 corresponds to frame 0 replicated 4x in Wan causal VAE mask convention -> [1, 1, 1, 1]
      - t >= 1 corresponds to 4-frame chunks [4t-3, 4t-2, 4t-1, 4t], where only the 4th frame (4t)
        is a keyframe -> [0, 0, 0, 1]
    For general `vfi_stride >= 1` or explicit `keyframe_positions`, constructs the exact pixel-level
    keyframe indicator of length `4*(T-1) + 1` and folds it into `(B, 4, T, h, w)` (empty latent slots
    become `[0, 0, 0, 0]`).
    """
    if latent_t < 1:
        raise ValueError(f"latent_t must be >= 1, got {latent_t}.")
    if keyframe_positions is None and vfi_stride == 4:
        mask = torch.zeros((batch_size, 4, latent_t, lat_h, lat_w), dtype=dtype, device=device)
        mask[:, :, 0, :, :] = 1.0
        if latent_t > 1:
            mask[:, 3, 1:, :, :] = 1.0
        return mask

    num_pixel_frames = (latent_t - 1) * 4 + 1
    frame_indicator = torch.zeros((batch_size, num_pixel_frames, lat_h, lat_w), dtype=dtype, device=device)
    if keyframe_positions is not None:
        for p in keyframe_positions:
            idx = int(p)
            if idx < 0 or idx >= num_pixel_frames:
                raise ValueError(
                    f"Keyframe position `{idx}` out of bounds for `num_pixel_frames={num_pixel_frames}` (latent_t={latent_t})."
                )
            frame_indicator[:, idx, :, :] = 1.0
    else:
        frame_indicator[:, 0::vfi_stride, :, :] = 1.0
    folded = torch.cat(
        [torch.repeat_interleave(frame_indicator[:, 0:1], repeats=4, dim=1), frame_indicator[:, 1:]],
        dim=1,
    )
    folded = folded.view(batch_size, latent_t, 4, lat_h, lat_w).transpose(1, 2).contiguous()
    return folded


def align_low_fps_latents(z_low: torch.Tensor, vfi_stride: int = 4) -> torch.Tensor:
    """
    Temporally align low-FPS VAE latents z_low of shape (B, C, T_low, h, w) with high-FPS target latents.

    - Keep the first temporal slice z_low[:, :, :1] unchanged (1 -> 1).
    - Repeat each of the remaining T_low - 1 slices `vfi_stride` times consecutively along T
      via repeat_interleave, producing T = 1 + vfi_stride * (T_low - 1).
      Example: T_low = 5, vfi_stride = 4 -> T = 1 + 4 * 4 = 17.
    """
    if z_low.ndim != 5:
        raise ValueError(f"Expected 5D latent tensor (B, C, T_low, H, W), got shape {tuple(z_low.shape)}.")
    if z_low.shape[2] <= 1:
        return z_low
    z_first = z_low[:, :, :1, :, :]
    z_rest = torch.repeat_interleave(z_low[:, :, 1:, :, :], repeats=vfi_stride, dim=2)
    return torch.cat([z_first, z_rest], dim=2)


def resolve_vfi_rife_ckpt_paths(
    repo_dir: Optional[str] = None,
    ckpt_path: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """
    Resolve effective Practical-RIFE repository, checkpoint directory, `flownet.pkl`, and
    model definition file using the same precedence as `VFI_RIFEPreInterpolator`:
    explicit arguments -> `VFI_RIFE_REPO_DIR` / `VFI_RIFE_CKPT_PATH` env vars -> `<repo_dir>/train_log`.
    """
    eff_repo = repo_dir or os.environ.get("VFI_RIFE_REPO_DIR")
    eff_ckpt = ckpt_path or os.environ.get("VFI_RIFE_CKPT_PATH")
    abs_repo = os.path.abspath(eff_repo) if eff_repo else None

    ckpt_raw = None
    if eff_ckpt:
        ckpt_raw = os.path.abspath(eff_ckpt)
    elif abs_repo:
        ckpt_raw = os.path.join(abs_repo, "train_log")

    explicit_file = None
    ckpt_dir = None
    if ckpt_raw:
        if os.path.isfile(ckpt_raw):
            if os.path.basename(ckpt_raw) != "flownet.pkl":
                raise ValueError(
                    f"Unsupported RIFE checkpoint file `{ckpt_raw}`: Practical-RIFE's `load_model(ckpt_dir, -1)` "
                    "always loads `flownet.pkl` from the checkpoint directory. Pass the directory containing "
                    "`flownet.pkl` or the `flownet.pkl` file path itself."
                )
            explicit_file = ckpt_raw
            ckpt_dir = os.path.dirname(ckpt_raw)
        else:
            ckpt_dir = ckpt_raw
            if os.path.isdir(ckpt_dir):
                has_direct = os.path.isfile(os.path.join(ckpt_dir, "RIFE_HDv3.py")) or os.path.isfile(
                    os.path.join(ckpt_dir, "flownet.pkl")
                )
                nested = os.path.join(ckpt_dir, "train_log")
                if not has_direct and os.path.isdir(nested):
                    if os.path.isfile(os.path.join(nested, "RIFE_HDv3.py")) or os.path.isfile(
                        os.path.join(nested, "flownet.pkl")
                    ):
                        ckpt_dir = nested

    flownet_path = None
    if explicit_file and os.path.isfile(explicit_file):
        flownet_path = explicit_file
    elif ckpt_dir:
        cand_flownet = os.path.join(ckpt_dir, "flownet.pkl")
        if os.path.isfile(cand_flownet):
            flownet_path = cand_flownet

    model_py_path = None
    if ckpt_dir and os.path.isfile(os.path.join(ckpt_dir, "RIFE_HDv3.py")):
        model_py_path = os.path.join(ckpt_dir, "RIFE_HDv3.py")
    elif abs_repo and os.path.isfile(os.path.join(abs_repo, "model", "RIFE.py")):
        model_py_path = os.path.join(abs_repo, "model", "RIFE.py")

    return {
        "repo_dir": abs_repo,
        "ckpt_dir": ckpt_dir,
        "flownet_path": flownet_path,
        "model_py_path": model_py_path,
    }


class VFI_RIFEPreInterpolator:
    """
    Non-parameterized inference wrapper around `Practical-RIFE` (or a custom pair interpolator callable)
    for pre-interpolating low-FPS keyframes `(B, 3, N_low, H, W)` in `[-1, 1]` to `(B, 3, T_out, H, W)`.

    Intentionally NOT a `torch.nn.Module` so DeepSpeed ZeRO-2 / DDP / `DiffusionTrainingModule`
    never wraps, shards, unfreezes, or exports RIFE weights into VFI DiT checkpoints.
    """

    def __init__(
        self,
        repo_dir: Optional[str] = None,
        ckpt_path: Optional[str] = None,
        scale: float = 1.0,
        pair_batch_size: int = 8,
        pair_interp_fn: Optional[Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]] = None,
    ):
        self.repo_dir = repo_dir or os.environ.get("VFI_RIFE_REPO_DIR")
        self.ckpt_path = ckpt_path or os.environ.get("VFI_RIFE_CKPT_PATH")
        self.scale = float(scale)
        self.pair_batch_size = max(1, int(pair_batch_size))
        self.pair_interp_fn = pair_interp_fn
        self._rife_model = None
        self._loaded_device: Optional[torch.device] = None

        if self.pair_interp_fn is None:
            if not self.repo_dir or not os.path.isdir(self.repo_dir):
                raise FileNotFoundError(
                    "RIFE pre-interpolation (`vfi_pre_interp_mode='rife'`) requires a valid `Practical-RIFE` "
                    f"repository path via `--vfi_rife_repo_dir` or `VFI_RIFE_REPO_DIR`, got `{self.repo_dir}`."
                )

    def _ensure_loaded(self, target_device: torch.device) -> None:
        if self.pair_interp_fn is not None:
            return
        if self._rife_model is None:
            resolved = resolve_vfi_rife_ckpt_paths(self.repo_dir, self.ckpt_path)
            abs_repo = resolved["repo_dir"]
            ckpt_dir = resolved["ckpt_dir"]
            if not ckpt_dir or not os.path.isdir(ckpt_dir):
                raise FileNotFoundError(f"RIFE checkpoint directory not found: `{ckpt_dir}`")

            for p in (ckpt_dir, abs_repo):
                if p in sys.path:
                    sys.path.remove(p)
                sys.path.insert(0, p)

            if os.path.isfile(os.path.join(ckpt_dir, "RIFE_HDv3.py")):
                for k in [k for k in sys.modules if k == "train_log" or k.startswith("train_log.")]:
                    del sys.modules[k]
                pkg = types.ModuleType("train_log")
                pkg.__path__ = [ckpt_dir]
                pkg.__package__ = "train_log"
                sys.modules["train_log"] = pkg
                Model = importlib.import_module("train_log.RIFE_HDv3").Model
            else:
                from model.RIFE import Model

            model = Model()
            orig_torch_load = torch.load

            def _compat_cpu_load(f, *args, **kwargs):
                if len(args) >= 1:
                    args = ("cpu",) + args[1:]
                    kwargs.pop("map_location", None)
                else:
                    kwargs["map_location"] = "cpu"
                if "weights_only" not in kwargs:
                    try:
                        return orig_torch_load(f, *args, weights_only=False, **kwargs)
                    except TypeError:
                        return orig_torch_load(f, *args, **kwargs)
                return orig_torch_load(f, *args, **kwargs)

            torch.load = _compat_cpu_load
            try:
                model.load_model(ckpt_dir, -1)
            finally:
                torch.load = orig_torch_load
            model.eval()
            self._rife_model = model

        if self._loaded_device != target_device:
            moved_any = False
            for attr in vars(self._rife_model).values():
                if isinstance(attr, nn.Module):
                    attr.to(device=target_device)
                    attr.eval()
                    attr.requires_grad_(False)
                    moved_any = True
            if isinstance(self._rife_model, nn.Module):
                self._rife_model.to(device=target_device)
                self._rife_model.eval()
                self._rife_model.requires_grad_(False)
                moved_any = True
            if not moved_any and hasattr(self._rife_model, "device"):
                self._rife_model.device()
            self._loaded_device = target_device

    def _infer_pair_timestep_chunked(
        self,
        i0: torch.Tensor,
        i1: torch.Tensor,
        timestep: float,
    ) -> torch.Tensor:
        if self.pair_interp_fn is not None:
            outs = []
            for s in range(0, i0.shape[0], self.pair_batch_size):
                outs.append(self.pair_interp_fn(i0[s : s + self.pair_batch_size], i1[s : s + self.pair_batch_size], timestep))
            return torch.cat(outs, dim=0)

        outs = []
        for s in range(0, i0.shape[0], self.pair_batch_size):
            b0 = i0[s : s + self.pair_batch_size]
            b1 = i1[s : s + self.pair_batch_size]
            try:
                pred = self._rife_model.inference(b0, b1, timestep=timestep, scale=self.scale)
            except RuntimeError:
                # Fallback for forks whose internal coordinate grid assumes batch_size == 1
                sub_preds = [
                    self._rife_model.inference(b0[k : k + 1], b1[k : k + 1], timestep=timestep, scale=self.scale)
                    for k in range(b0.shape[0])
                ]
                pred = torch.cat(sub_preds, dim=0)
            outs.append(pred)
        return torch.cat(outs, dim=0)

    def _infer_pair_midpoint_legacy(self, i0: torch.Tensor, i1: torch.Tensor) -> torch.Tensor:
        outs = []
        for k in range(i0.shape[0]):
            outs.append(self._rife_model.inference(i0[k : k + 1], i1[k : k + 1], scale=self.scale))
        return torch.cat(outs, dim=0)

    def _bisect_legacy_2x(self, i0: torch.Tensor, i1: torch.Tensor, depth: int) -> list[torch.Tensor]:
        mid = self._infer_pair_midpoint_legacy(i0, i1)
        if depth == 1:
            return [mid]
        left_mids = self._bisect_legacy_2x(i0, mid, depth - 1)
        right_mids = self._bisect_legacy_2x(mid, i1, depth - 1)
        return left_mids + [mid] + right_mids

    @torch.no_grad()
    def interpolate(self, vfi_pixel: torch.Tensor, vfi_stride: int = 4) -> torch.Tensor:
        if vfi_pixel.ndim != 5:
            raise ValueError(f"Expected 5D video tensor (B, 3, N_low, H, W), got {tuple(vfi_pixel.shape)}.")
        b, c, n_low, h, w = vfi_pixel.shape
        if n_low < 2 or vfi_stride <= 1:
            return vfi_pixel

        target_device = vfi_pixel.device
        orig_dtype = vfi_pixel.dtype
        self._ensure_loaded(target_device)

        x01 = ((vfi_pixel.detach().float() + 1.0) * 0.5).clamp_(0.0, 1.0)
        divisor = max(128, int(round(128.0 / max(self.scale, 0.125))))
        pad_h = (divisor - (h % divisor)) % divisor
        pad_w = (divisor - (w % divisor)) % divisor

        num_pairs = b * (n_low - 1)
        i0 = x01[:, :, :-1].permute(0, 2, 1, 3, 4).reshape(num_pairs, c, h, w)
        i1 = x01[:, :, 1:].permute(0, 2, 1, 3, 4).reshape(num_pairs, c, h, w)
        if pad_h > 0 or pad_w > 0:
            i0 = F.pad(i0, (0, pad_w, 0, pad_h), mode="replicate")
            i1 = F.pad(i1, (0, pad_w, 0, pad_h), mode="replicate")

        mids_list: list[torch.Tensor] = []
        try:
            for m in range(1, vfi_stride):
                t_val = float(m) / float(vfi_stride)
                pred_pad = self._infer_pair_timestep_chunked(i0, i1, t_val)
                mids_list.append(pred_pad[:, :, :h, :w])
        except TypeError:
            if (vfi_stride & (vfi_stride - 1)) != 0:
                raise ValueError(
                    f"Loaded RIFE model does not support arbitrary `timestep` and requires power-of-2 vfi_stride, got {vfi_stride}."
                )
            levels = int(round(math.log2(vfi_stride)))
            raw_mids = self._bisect_legacy_2x(i0, i1, levels)
            mids_list = [p[:, :, :h, :w] for p in raw_mids]

        # Stack intermediate frames: (B, N_low - 1, vfi_stride - 1, C, H, W) -> [-1, 1] in orig_dtype
        mids_01 = torch.stack(mids_list, dim=1).clamp_(0.0, 1.0)  # (num_pairs, S-1, C, H, W)
        mids_m11 = (mids_01 * 2.0 - 1.0).to(dtype=orig_dtype)
        mids_m11 = mids_m11.view(b, n_low - 1, vfi_stride - 1, c, h, w).permute(0, 3, 1, 2, 4, 5)

        # Interleave exact original keyframes at index 0 of each interval + RIFE intermediate frames
        kf_head = vfi_pixel[:, :, :-1].unsqueeze(3)  # (B, C, N_low - 1, 1, H, W)
        segs = torch.cat([kf_head, mids_m11], dim=3).reshape(b, c, (n_low - 1) * vfi_stride, h, w)
        return torch.cat([segs, vfi_pixel[:, :, -1:]], dim=2)


def pre_interpolate_vfi_pixel(
    vfi_pixel: torch.Tensor,
    vfi_stride: int = 4,
    mode: str = "linear",
    rife_interpolator: Optional[VFI_RIFEPreInterpolator] = None,
) -> torch.Tensor:
    """
    Pre-interpolate low-FPS video tensor `vfi_pixel` of shape `(B, 3, N_low, H, W)` in `[-1, 1]`
    to high-FPS length `T_out = (N_low - 1) * vfi_stride + 1` before 3D VAE encoding.

    All modes strictly preserve the exact original keyframes at `out[:, :, ::vfi_stride]`.
    Supported `mode`:
      - `"linear"` (default): GPU vectorized temporal linear blending.
      - `"nearest"`: GPU vectorized nearest-keyframe sample-and-hold (zero double-exposure ghosting).
      - `"zero"`: Keyframes preserved, intermediate frames filled with `0.0` (Wan2.1 I2V/FLF2V convention).
      - `"rife"`: Lightweight optical-flow pre-interpolation via `VFI_RIFEPreInterpolator`.
    """
    if vfi_pixel.ndim != 5:
        raise ValueError(f"Expected 5D pixel tensor (B, C, N_low, H, W), got shape {tuple(vfi_pixel.shape)}.")
    b, c, n_low, h, w = vfi_pixel.shape
    if n_low < 2:
        raise ValueError(f"`vfi_pixel` must have at least 2 frames along dim=2, got {n_low}.")
    if vfi_stride < 1:
        raise ValueError(f"`vfi_stride` must be >= 1, got {vfi_stride}.")
    if vfi_stride == 1:
        return vfi_pixel

    if mode == "linear":
        alphas = (
            torch.arange(1, vfi_stride, device=vfi_pixel.device, dtype=torch.float32).view(1, 1, 1, vfi_stride - 1, 1, 1)
            / float(vfi_stride)
        )
        left = vfi_pixel[:, :, :-1].float().unsqueeze(3)
        right = vfi_pixel[:, :, 1:].float().unsqueeze(3)
        mids = ((1.0 - alphas) * left + alphas * right).to(dtype=vfi_pixel.dtype)
        segs = torch.cat([vfi_pixel[:, :, :-1].unsqueeze(3), mids], dim=3).reshape(
            b, c, (n_low - 1) * vfi_stride, h, w
        )
        return torch.cat([segs, vfi_pixel[:, :, -1:]], dim=2)

    if mode == "nearest":
        left_kf = vfi_pixel[:, :, :-1]
        right_kf = vfi_pixel[:, :, 1:]
        slots = [left_kf]
        for m in range(1, vfi_stride):
            slots.append(left_kf if (float(m) / float(vfi_stride)) < 0.5 else right_kf)
        segs = torch.stack(slots, dim=3).reshape(b, c, (n_low - 1) * vfi_stride, h, w)
        return torch.cat([segs, vfi_pixel[:, :, -1:]], dim=2)

    if mode == "zero":
        total_t = (n_low - 1) * vfi_stride + 1
        out = torch.zeros((b, c, total_t, h, w), dtype=vfi_pixel.dtype, device=vfi_pixel.device)
        out[:, :, ::vfi_stride] = vfi_pixel
        return out

    if mode == "rife":
        if rife_interpolator is None:
            raise ValueError(
                "`vfi_pre_interp_mode='rife'` requires an initialized `VFI_RIFEPreInterpolator` "
                "(pass `--vfi_rife_repo_dir` / `VFI_RIFE_REPO_DIR`)."
            )
        return rife_interpolator.interpolate(vfi_pixel, vfi_stride=vfi_stride)

    raise ValueError(f"Unsupported `vfi_pre_interp_mode='{mode}'`. Expected one of {VFI_PRE_INTERP_MODES}.")


def encode_vfi_keyframes_framewise(
    vae,
    vfi_pixel: torch.Tensor,
    device: Union[str, torch.device],
    tiled: bool = False,
    tile_size: tuple[int, int] = (30, 52),
    tile_stride: tuple[int, int] = (15, 26),
    batch_chunk_size: int = 8,
    max_batch_pixels: int = 4_200_000,
) -> torch.Tensor:
    """
    Encode each keyframe of `vfi_pixel` `(B, 3, N_low, H, W)` independently (`T=1 -> 1`),
    returning `(B, z_dim, N_low, h, w)` that is strictly numerically equivalent to
    `WanVideoVAE.encode_framewise` while fixing four engineering bottlenecks:
      1) Batched parallel `single_encode` over `(B * N_low, 3, 1, H, W)` when `tiled=False`
         (avoiding 17x serial Python/kernel launch overhead), with resolution-aware pixel-budget
         chunking (`max_batch_pixels`) so 720p/1080p keyframes do not spike VAE VRAM.
      2) Full spatial tiling support when `tiled=True` (avoiding `WanVideoVAE.encode`'s loop
         `tile_size` mutation bug by calling `tiled_encode` with pre-scaled pixel tile sizes).
      3) Explicit `vae.model.clear_cache()` cleanup on exit so `_enc_feat_map` feature tensors
         do not leak GPU memory during DiT training/inference.
      4) Automatic `torch.no_grad()` when the VAE has no trainable parameters.
    """
    if vfi_pixel.ndim != 5:
        raise ValueError(f"Expected 5D pixel tensor (B, C, N_low, H, W), got shape {tuple(vfi_pixel.shape)}.")
    b, c, n_low, h, w = vfi_pixel.shape
    step = max(1, int(batch_chunk_size))
    if max_batch_pixels is not None and int(max_batch_pixels) > 0:
        px_per_frame = max(1, int(h) * int(w))
        step = max(1, min(step, int(max_batch_pixels) // px_per_frame))

    vae_has_grad = isinstance(vae, nn.Module) and any(p.requires_grad for p in vae.parameters())
    grad_ctx = contextlib.nullcontext() if vae_has_grad else torch.no_grad()

    try:
        with grad_ctx:
            if tiled:
                px_tile_size = (tile_size[0] * vae.upsampling_factor, tile_size[1] * vae.upsampling_factor)
                px_tile_stride = (tile_stride[0] * vae.upsampling_factor, tile_stride[1] * vae.upsampling_factor)
                batch_latents = []
                for bi in range(b):
                    frame_latents = []
                    for ti in range(n_low):
                        single_frame = vfi_pixel[bi : bi + 1, :, ti : ti + 1].to("cpu")
                        z_f = vae.tiled_encode(single_frame, device, px_tile_size, px_tile_stride)
                        frame_latents.append(z_f)
                    batch_latents.append(torch.cat(frame_latents, dim=2))
                return torch.cat(batch_latents, dim=0)
            else:
                frames_bt = vfi_pixel.permute(0, 2, 1, 3, 4).reshape(b * n_low, c, 1, h, w)
                chunks = []
                for s in range(0, b * n_low, step):
                    z_chunk = vae.single_encode(frames_bt[s : s + step], device)
                    chunks.append(z_chunk)
                z_bt = torch.cat(chunks, dim=0)  # (B * N_low, z_dim, 1, lat_h, lat_w)
                _, z_dim, _, lat_h, lat_w = z_bt.shape
                return z_bt.view(b, n_low, z_dim, lat_h, lat_w).permute(0, 2, 1, 3, 4).contiguous()
    finally:
        if hasattr(vae, "model") and hasattr(vae.model, "clear_cache"):
            vae.model.clear_cache()


def align_framewise_latents_to_target(
    z_fw: torch.Tensor,
    target_latent_t: int,
    vfi_stride: Optional[int] = None,
    keyframe_positions: Optional[list[int]] = None,
) -> torch.Tensor:
    """
    Place framewise-encoded keyframe latents `z_fw` of shape `(B, C, N_low, h, w)` into the
    target 3D-VAE latent timeline `(B, C, target_latent_t, h, w)` using **exact sparse slot
    placement + zero-filling empty slots** (matching Wan 3D VAE's zero-centered normalized latent
    space and Wan I2V/FLF2V zero-padding convention, avoiding latent-space linear double-exposure):

      - Standard 4x (`vfi_stride == 4`, `N_low == target_latent_t`, `keyframe_positions is None`):
        fast-path returns `z_fw` untouched without allocation or copy.
      - Arbitrary `>= 4x` (`8x`, `16x`, `5x/6x`, or explicit sparse `keyframe_positions` with
        inter-keyframe spacing >= 4): maps each pixel keyframe index `p` to its exact 3D-VAE
        latent slot `slot = 0 if p == 0 else (p - 1) // 4 + 1`, writes `z_fw[:, :, k]` into
        `z_out[:, :, slot]`, and leaves all non-keyframe slots strictly `0.0` (aligned with
        `mask = [0, 0, 0, 0]`).
      - Raises `ValueError` if two keyframes collide in the same 4-frame latent slot (e.g. `< 4x`
        such as `2x`/`3x`, where `2x` should be executed via `4x -> [::2]` subsampling instead).
    """
    if z_fw.ndim != 5:
        raise ValueError(f"Expected 5D latent tensor (B, C, N_low, h, w), got shape {tuple(z_fw.shape)}.")
    target_latent_t = int(target_latent_t)
    if target_latent_t < 1:
        raise ValueError(f"`target_latent_t` must be >= 1, got {target_latent_t}.")

    b, c, n_low, h, w = z_fw.shape
    if keyframe_positions is None and vfi_stride in (None, 4) and n_low == target_latent_t:
        return z_fw

    num_pixel_frames = (target_latent_t - 1) * 4 + 1
    if keyframe_positions is not None:
        positions = [int(p) for p in keyframe_positions]
        if len(positions) != n_low:
            raise ValueError(
                f"Length mismatch: `len(keyframe_positions)={len(positions)}` != `z_fw.shape[2]={n_low}`."
            )
    else:
        if vfi_stride is not None:
            stride = int(vfi_stride)
            if stride < 1:
                raise ValueError(f"`vfi_stride` must be >= 1, got {vfi_stride}.")
            positions = [k * stride for k in range(n_low)]
        elif n_low == 1:
            positions = [0]
        else:
            total_span = num_pixel_frames - 1
            if total_span % (n_low - 1) != 0:
                raise ValueError(
                    f"Cannot infer uniform `vfi_stride` for `n_low={n_low}` and `target_latent_t={target_latent_t}` "
                    f"(pixel span {total_span} is not divisible by {n_low - 1}); pass `vfi_stride` or `keyframe_positions`."
                )
            inferred_stride = total_span // (n_low - 1)
            positions = [k * inferred_stride for k in range(n_low)]

    slots: list[int] = []
    seen_slots: dict[int, int] = {}
    for p in positions:
        if p < 0 or p >= num_pixel_frames:
            raise ValueError(
                f"Keyframe pixel index `{p}` out of bounds for `target_latent_t={target_latent_t}` "
                f"(`num_pixel_frames={num_pixel_frames}`)."
            )
        slot = 0 if p == 0 else ((p - 1) // 4 + 1)
        if slot in seen_slots:
            raise ValueError(
                f"Framewise latent slot collision at `slot={slot}` between pixel keyframes `{seen_slots[slot]}` "
                f"and `{p}`: Wan 3D VAE compresses 4 frames per slot, so `framewise` channel-concat requires "
                "inter-keyframe spacing >= 4 (for `2x`, run `4x -> [::2]` via `--vfi_stride_policy auto`)."
            )
        seen_slots[slot] = p
        slots.append(slot)

    # Fast-path if all slots are exact identity `[0, 1, ..., target_latent_t - 1]`
    if len(slots) == target_latent_t and slots == list(range(target_latent_t)):
        return z_fw

    z_out = torch.zeros((b, c, target_latent_t, h, w), dtype=z_fw.dtype, device=z_fw.device)
    slot_idx = torch.tensor(slots, dtype=torch.long, device=z_fw.device)
    z_out[:, :, slot_idx, :, :] = z_fw
    return z_out


def compute_vfi_cond_frame_indices(
    num_cond_frames: int,
    target_latent_t: int,
    vfi_stride: Optional[int] = 4,
    keyframe_positions: Optional[list[int]] = None,
    require_slot_aligned: bool = True,
) -> torch.Tensor:
    """
    Compute the exact 3D-VAE target latent temporal slot index `t_k` for each framewise-encoded
    condition keyframe in `framewise_token` mode (`slot = 0 if p == 0 else (p - 1) // 4 + 1`).

    When `require_slot_aligned=True` (default for the maskless v1 `framewise_token` architecture):
      - Requires `vfi_stride >= 4` and `vfi_stride % 4 == 0` (e.g. `4x`, `8x`, `12x`, `16x`), or
        explicit `keyframe_positions` with every `p % 4 == 0`, strictly increasing, and collision-free.
      - Guarantees no two keyframes collide into the same 4-frame causal VAE slot and guarantees
        `vfi_stride * (num_cond_frames - 1)` is divisible by 4 (preventing duplicate tail frames
        from entering the condition sequence).
      - `2x` evaluation continues to run via `resolve_wan_vfi_exec_stride(..., policy="auto")`
        (`4x -> [::2]`), which is natively slot-aligned.
    """
    n_low = int(num_cond_frames)
    tgt_t = int(target_latent_t)
    if n_low < 1:
        raise ValueError(f"`num_cond_frames` must be >= 1, got {num_cond_frames}.")
    if tgt_t < 1:
        raise ValueError(f"`target_latent_t` must be >= 1, got {target_latent_t}.")

    num_pixel_frames = (tgt_t - 1) * 4 + 1
    if keyframe_positions is not None:
        positions: list[int] = []
        for p in keyframe_positions:
            if isinstance(p, bool) or not isinstance(p, int):
                raise ValueError(f"`keyframe_positions` entries must be integers, got {type(p).__name__}: {p!r}.")
            positions.append(int(p))
        if len(positions) != n_low:
            raise ValueError(
                f"Length mismatch: `len(keyframe_positions)={len(positions)}` != `num_cond_frames={n_low}`."
            )
    else:
        if vfi_stride is not None:
            stride = int(vfi_stride)
            if stride < 1:
                raise ValueError(f"`vfi_stride` must be >= 1, got {vfi_stride}.")
            if require_slot_aligned and (stride < 4 or stride % 4 != 0):
                raise ValueError(
                    f"Maskless `framewise_token` requires slot-aligned `vfi_stride` (>= 4 and divisible by 4, "
                    f"e.g. 4x/8x/16x), got `vfi_stride={stride}`. For `2x`, use `--vfi_stride_policy auto` "
                    "which runs native `4x -> [::2]` subsampling."
                )
            positions = [k * stride for k in range(n_low)]
        elif n_low == 1:
            positions = [0]
        else:
            total_span = num_pixel_frames - 1
            if total_span % (n_low - 1) != 0:
                raise ValueError(
                    f"Cannot infer uniform `vfi_stride` for `num_cond_frames={n_low}` and "
                    f"`target_latent_t={tgt_t}` (pixel span {total_span} is not divisible by {n_low - 1})."
                )
            inferred_stride = total_span // (n_low - 1)
            if require_slot_aligned and (inferred_stride < 4 or inferred_stride % 4 != 0):
                raise ValueError(
                    f"Inferred `vfi_stride={inferred_stride}` is not slot-aligned (requires >= 4 and divisible by 4)."
                )
            positions = [k * inferred_stride for k in range(n_low)]

    slots: list[int] = []
    seen_slots: dict[int, int] = {}
    for p in positions:
        if p < 0 or p >= num_pixel_frames:
            raise ValueError(
                f"Keyframe pixel index `{p}` out of bounds for `target_latent_t={tgt_t}` "
                f"(`num_pixel_frames={num_pixel_frames}`)."
            )
        if require_slot_aligned and (p % 4 != 0):
            raise ValueError(
                f"Keyframe pixel index `{p}` is not aligned to Wan 3D VAE 4-frame slot boundaries (`p % 4 == 0`); "
                "maskless `framewise_token` requires slot-aligned keyframe positions."
            )
        slot = 0 if p == 0 else ((p - 1) // 4 + 1)
        if slot in seen_slots:
            raise ValueError(
                f"Temporal slot collision at `slot={slot}` between pixel keyframes `{seen_slots[slot]}` and `{p}`: "
                "maskless `framewise_token` forbids multiple keyframes sharing the same 3D RoPE slot."
            )
        if slots and slot <= slots[-1]:
            raise ValueError(
                f"Keyframe slot indices must be strictly increasing, got `{slot}` after `{slots[-1]}` "
                f"(positions={positions})."
            )
        seen_slots[slot] = p
        slots.append(slot)

    return torch.tensor(slots, dtype=torch.long)


def assemble_vfi_condition_y(
    z_cond: torch.Tensor,
    vfi_stride: int = 4,
    channel_order: str = "latent_first",
    use_mask: bool = True,
    keyframe_positions: Optional[list[int]] = None,
) -> torch.Tensor:
    """
    Assemble condition tensor `y` from temporally aligned `z_cond` of shape `(B, C_z, T, h, w)`
    (`C_z=16` for Wan2.1 VAE or `C_z=48` for Wan2.2 VAE38):
      - When `use_mask=True` (default, DiT `in_dim=36` or `100`): concatenates `z_cond(C_z)` and `mask(4)` -> `(B, C_z + 4, T, h, w)`.
      - When `use_mask=False` (DiT `in_dim=32` or `96`): returns `z_cond(C_z)` directly -> `(B, C_z, T, h, w)`.
    """
    if z_cond.ndim != 5:
        raise ValueError(f"Expected 5D condition latent (B, C, T, h, w), got shape {tuple(z_cond.shape)}.")
    if not use_mask:
        return z_cond

    batch_size, _, latent_t, lat_h, lat_w = z_cond.shape
    mask = build_vfi_phase_mask(
        batch_size=batch_size,
        latent_t=latent_t,
        lat_h=lat_h,
        lat_w=lat_w,
        dtype=z_cond.dtype,
        device=z_cond.device,
        vfi_stride=vfi_stride,
        keyframe_positions=keyframe_positions,
    )
    if channel_order == "mask_first":
        return torch.cat([mask, z_cond], dim=1)
    elif channel_order == "latent_first":
        return torch.cat([z_cond, mask], dim=1)
    else:
        raise ValueError(f"Unsupported channel_order `{channel_order}`. Expected 'mask_first' or 'latent_first'.")


def build_vfi_condition_y(
    z_low: torch.Tensor,
    vfi_stride: int = 4,
    channel_order: str = "latent_first",
    use_mask: bool = True,
) -> torch.Tensor:
    """
    Build condition tensor `y` for the `repeat` baseline (`align_low_fps_latents` + optional 4-ch phase mask).
    """
    z_cond = align_low_fps_latents(z_low, vfi_stride=vfi_stride)
    return assemble_vfi_condition_y(
        z_cond,
        vfi_stride=vfi_stride,
        channel_order=channel_order,
        use_mask=use_mask,
    )


def expand_wan_dit_for_vfi(
    dit: WanModel,
    in_dim: Optional[int] = None,
    base_in_dim: Optional[int] = None,
    use_mask: bool = True,
    vfi_cond_mode: Optional[str] = None,
) -> WanModel:
    """
    Configure Wan DiT input embedding for VFI:
      - Channel-concat modes (`36`/`32` for Wan2.1, `100`/`96` for Wan2.2-TI2V-5B):
        expands `patch_embedding` from `base_in_dim` to `in_dim`, preserving pretrained weights in
        `[:, :base_in_dim]` and zero-initializing newly added channels `[:, base_in_dim:]`; sets
        `require_vae_embedding = True`, `require_clip_embedding = False`, `fuse_vae_embedding_in_latents = False`.
      - Token-concat mode (`framewise_token`, `in_dim == base_in_dim` = `16` or `48`):
        keeps pretrained `patch_embedding` completely untouched (zero new parameters); sets
        `require_vae_embedding = False`, `require_clip_embedding = False`, `fuse_vae_embedding_in_latents = False`.
      - Handles both raw `nn.Conv3d` and VRAM-managed `AutoWrappedModule(nn.Conv3d)`.
    """
    if base_in_dim is None:
        if in_dim is not None and int(in_dim) in VFI_CHANNEL_SPEC_BY_IN_DIM:
            base_in_dim = VFI_CHANNEL_SPEC_BY_IN_DIM[int(in_dim)][0]
        elif in_dim is not None and int(in_dim) in VFI_SUPPORTED_BASE_IN_DIMS:
            base_in_dim = int(in_dim)
        else:
            base_in_dim = infer_wan_dit_base_in_dim(dit)
    base_in_dim = int(base_in_dim)

    if in_dim is None:
        in_dim = compute_vfi_in_dim(
            base_in_dim=base_in_dim,
            use_mask=use_mask,
            vfi_cond_mode=vfi_cond_mode or "repeat",
        )
    in_dim = int(in_dim)

    is_token_mode = (in_dim == base_in_dim) or is_vfi_token_cond_mode(vfi_cond_mode)
    if is_token_mode:
        if in_dim != base_in_dim:
            raise ValueError(
                f"Token-concat VFI mode requires `in_dim == base_in_dim` ({base_in_dim}), got `in_dim={in_dim}`."
            )
        if int(dit.in_dim) != base_in_dim:
            raise ValueError(
                f"Cannot configure WanModel with `in_dim={dit.in_dim}` for token-concat VFI; "
                f"expected native base `in_dim={base_in_dim}`."
            )
        dit.require_vae_embedding = False
        dit.require_clip_embedding = False
        dit.fuse_vae_embedding_in_latents = False
        return dit

    dit.require_vae_embedding = True
    dit.require_clip_embedding = False
    dit.fuse_vae_embedding_in_latents = False

    if dit.in_dim == in_dim:
        return dit
    if dit.in_dim != base_in_dim:
        raise ValueError(
            f"Cannot expand WanModel with in_dim={dit.in_dim}; expected {base_in_dim} (base model) or {in_dim} (already expanded)."
        )

    is_wrapped = isinstance(dit.patch_embedding, AutoWrappedModule)
    old_conv: nn.Conv3d = dit.patch_embedding.module if is_wrapped else dit.patch_embedding

    new_conv = nn.Conv3d(
        in_channels=in_dim,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        device=old_conv.weight.device,
        dtype=old_conv.weight.dtype,
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :base_in_dim].copy_(old_conv.weight)
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)

    if is_wrapped:
        dit.patch_embedding.module = new_conv
        if getattr(dit.patch_embedding, "disk_offload", False):
            dit.patch_embedding.required_params = [name for name, _ in new_conv.named_parameters()]
    else:
        dit.patch_embedding = new_conv

    dit.in_dim = in_dim
    return dit


def extract_patch_embedding_state_dict(state_dict: dict, prefix: str = "pipe.dit.") -> dict:
    """
    Extract `patch_embedding.weight` and `patch_embedding.bias` from a checkpoint dictionary,
    supporting stripped, `pipe.dit.`-prefixed, and `AutoWrappedModule` (`patch_embedding.module.*`) keys.
    """
    patch_sd = {}
    for key, value in state_dict.items():
        clean_key = key[len(prefix):] if key.startswith(prefix) else key
        if clean_key in ("patch_embedding.weight", "patch_embedding.module.weight"):
            patch_sd["weight"] = value
        elif clean_key in ("patch_embedding.bias", "patch_embedding.module.bias"):
            patch_sd["bias"] = value
    return patch_sd


def load_vfi_lora_and_patch_embedding(
    pipe,
    checkpoint: Union[str, dict],
    alpha: float = 1.0,
    hotload: Optional[bool] = None,
    in_dim: Optional[int] = None,
    vfi_cond_mode: Optional[str] = None,
    verbose: int = 1,
):
    """
    Load a VFI LoRA checkpoint that stores:
      1) For channel-concat VFI (`36`/`32` ch Wan2.1, `100`/`96` ch Wan2.2-TI2V-5B):
         expanded `patch_embedding.{weight,bias}` + LoRA adapter weights (`lora_A` / `lora_B`).
      2) For token-concat VFI (`framewise_token`, native `16`/`48` ch):
         pure LoRA adapter weights on `pipe.dit` (leaving pretrained `patch_embedding` untouched).
    """
    state_dict = (
        load_state_dict(checkpoint, torch_dtype=pipe.torch_dtype, device=pipe.device)
        if isinstance(checkpoint, str)
        else checkpoint
    )
    patch_sd = extract_patch_embedding_state_dict(state_dict)
    base_in_dim = infer_wan_dit_base_in_dim(pipe.dit)
    if in_dim is None:
        if "weight" in patch_sd:
            in_dim = int(patch_sd["weight"].shape[1])
        elif is_vfi_token_cond_mode(vfi_cond_mode):
            in_dim = base_in_dim
        else:
            in_dim = compute_vfi_in_dim(base_in_dim=base_in_dim, use_mask=True)

    expand_wan_dit_for_vfi(
        pipe.dit,
        in_dim=in_dim,
        base_in_dim=base_in_dim,
        vfi_cond_mode=vfi_cond_mode,
    )
    if len(patch_sd) > 0:
        target_conv = (
            pipe.dit.patch_embedding.module
            if isinstance(pipe.dit.patch_embedding, AutoWrappedModule)
            else pipe.dit.patch_embedding
        )
        patch_sd = {
            k: v.to(device=target_conv.weight.device, dtype=target_conv.weight.dtype)
            for k, v in patch_sd.items()
        }
        target_conv.load_state_dict(patch_sd, strict=False)
        if verbose >= 1:
            print(f"[VFI] Loaded {in_dim}-channel `patch_embedding` ({list(patch_sd.keys())}) from checkpoint.")
    elif int(in_dim) != int(base_in_dim):
        if verbose >= 1:
            print(
                f"[VFI] Warning: No `patch_embedding` keys found in LoRA checkpoint; "
                f"channels {base_in_dim}:{in_dim} remain as initialized."
            )

    pipe.load_lora(pipe.dit, state_dict=state_dict, alpha=alpha, hotload=hotload, verbose=verbose)


def save_vfi_model_config(
    output_dir: str,
    vfi_cond_mode: str = "repeat",
    vfi_pre_interp_mode: str = "linear",
    vfi_use_mask: bool = True,
    vfi_channel_order: str = "latent_first",
    vfi_stride: int = 4,
    base_in_dim: int = 16,
    vfi_token_attn_mode: Optional[str] = "bidirectional",
    vfi_trained_strides: Optional[Sequence[int]] = None,
) -> str:
    """
    Persist VFI condition injection metadata to `<output_dir>/vfi_model_config.json` on Rank 0
    so `infer_vfi.py` and `benchmark/run_benchmark_infer.py` auto-match training configuration.
    """
    os.makedirs(os.path.abspath(output_dir), exist_ok=True)
    save_path = os.path.join(output_dir, VFI_MODEL_CONFIG_FILENAME)
    is_token = is_vfi_token_cond_mode(vfi_cond_mode)
    eff_token_attn_mode = normalize_vfi_token_attn_mode(vfi_token_attn_mode)
    if (not is_token) and eff_token_attn_mode == "asymmetric":
        raise ValueError(
            f"`vfi_token_attn_mode='asymmetric'` is only supported for token-concat modes "
            f"{VFI_TOKEN_COND_MODES}, got `vfi_cond_mode='{vfi_cond_mode}'`."
        )
    effective_use_mask = False if is_token else bool(vfi_use_mask)
    norm_strides = normalize_vfi_trained_strides(
        trained_stride=int(vfi_stride),
        trained_strides=vfi_trained_strides,
    )
    payload = {
        "base_in_dim": int(base_in_dim),
        "in_dim": compute_vfi_in_dim(
            base_in_dim=base_in_dim,
            use_mask=effective_use_mask,
            vfi_cond_mode=vfi_cond_mode,
        ),
        "vfi_cond_mode": vfi_cond_mode,
        "vfi_pre_interp_mode": vfi_pre_interp_mode,
        "vfi_use_mask": effective_use_mask,
        "vfi_channel_order": vfi_channel_order,
        "vfi_stride": int(norm_strides[0]),
    }
    if vfi_trained_strides is not None or len(norm_strides) > 1:
        payload["vfi_trained_strides"] = norm_strides
    if is_token:
        payload["vfi_token_attn_mode"] = eff_token_attn_mode
        # Reserved future ablation flags for token-level Phase Mask / Stream Embedding
        payload["vfi_token_use_mask"] = False
        payload["vfi_token_use_stream_emb"] = False
    tmp_path = save_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, save_path)
    return save_path


def detect_vfi_checkpoint_in_dim(
    dit_checkpoint: Optional[str] = None,
    lora_checkpoint: Optional[str] = None,
) -> tuple[Optional[int], bool]:
    """
    Inspect `patch_embedding.weight` shape from `dit_checkpoint` or `lora_checkpoint` header.
    Returns `(ckpt_in_dim, is_direct_vfi_dit_ckpt)` where `is_direct_vfi_dit_ckpt` is True when
    `dit_checkpoint` directly matches a registered unprefixed `WanModel` state_dict
    (`16`/`32`/`36` ch for Wan2.1, `48`/`96`/`100` ch for Wan2.2-TI2V-5B).
    """
    candidate_keys = (
        "patch_embedding.weight",
        "pipe.dit.patch_embedding.weight",
        "patch_embedding.module.weight",
        "pipe.dit.patch_embedding.module.weight",
    )
    if dit_checkpoint is not None and os.path.isfile(dit_checkpoint):
        kd = load_keys_dict(dit_checkpoint)
        for k in candidate_keys:
            if k in kd:
                ch = int(list(kd[k])[1])
                is_direct = (k == "patch_embedding.weight") and (ch in VFI_ALL_SUPPORTED_IN_DIMS)
                return ch, is_direct

    if lora_checkpoint is not None and os.path.isfile(lora_checkpoint):
        kd = load_keys_dict(lora_checkpoint)
        for k in candidate_keys:
            if k in kd:
                return int(list(kd[k])[1]), False

    return None, False


def _load_sibling_vfi_metadata(
    dit_checkpoint: Optional[str] = None,
    lora_checkpoint: Optional[str] = None,
) -> tuple[dict, Optional[str]]:
    for ckpt in (lora_checkpoint, dit_checkpoint):
        if not ckpt:
            continue
        ckpt_dir = os.path.dirname(os.path.abspath(ckpt))
        for fname in (VFI_MODEL_CONFIG_FILENAME, "training_args.json"):
            candidate = os.path.join(ckpt_dir, fname)
            if os.path.isfile(candidate):
                try:
                    with open(candidate, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception as exc:
                    raise ValueError(f"Corrupted VFI metadata JSON `{candidate}`: {exc}") from exc
                if not isinstance(data, dict):
                    raise ValueError(
                        f"Corrupted VFI metadata JSON `{candidate}`: expected a JSON object, got {type(data).__name__}."
                    )
                return data, candidate
    return {}, None


def _infer_base_in_dim_from_text(text: Optional[str]) -> Optional[int]:
    if not text:
        return None
    low = str(text).lower()
    has_5b = ("ti2v-5b" in low) or ("wan2.2_vae" in low) or ("wan2.2-ti2v" in low)
    has_13b = (
        ("t2v-1.3b" in low)
        or ("wan2.1_vae" in low)
        or ("wan2.1-t2v" in low)
        or ("wan2.1-i2v" in low)
        or ("wan2.1-flf2v" in low)
    )
    if has_5b and not has_13b:
        return 48
    if has_13b and not has_5b:
        return 16
    return None


def _infer_base_in_dim_from_hints_optional(
    base_dit_path: Optional[Union[str, list[str]]] = None,
    base_model_id: Optional[str] = None,
    vae_path: Optional[str] = None,
    sibling_meta: Optional[dict] = None,
    trust_default_13b_model_id: bool = True,
) -> Optional[int]:
    if base_dit_path is not None:
        paths = [base_dit_path] if isinstance(base_dit_path, str) else list(base_dit_path)
        existing = [p for p in paths if p and os.path.isfile(p)]
        if existing:
            try:
                kd = load_keys_dict(existing if len(existing) > 1 else existing[0])
                if "patch_embedding.weight" in kd:
                    ch = int(list(kd["patch_embedding.weight"])[1])
                    if ch in VFI_SUPPORTED_BASE_IN_DIMS:
                        return ch
                    if ch in VFI_CHANNEL_SPEC_BY_IN_DIM:
                        return VFI_CHANNEL_SPEC_BY_IN_DIM[ch][0]
            except Exception:
                pass
        for p in paths:
            inferred = _infer_base_in_dim_from_text(p)
            if inferred is not None:
                return inferred

    if sibling_meta:
        for key in ("model_id_with_origin_paths", "model_paths", "base_model_id", "vae_path"):
            raw_val = sibling_meta.get(key)
            if raw_val:
                inferred = _infer_base_in_dim_from_text(
                    json.dumps(raw_val) if not isinstance(raw_val, str) else raw_val
                )
                if inferred is not None:
                    return inferred

    if vae_path:
        inferred = _infer_base_in_dim_from_text(vae_path)
        if inferred is not None:
            return inferred

    if base_model_id:
        inferred = _infer_base_in_dim_from_text(base_model_id)
        if inferred == 48:
            return 48
        if inferred == 16 and (trust_default_13b_model_id or str(base_model_id) != "Wan-AI/Wan2.1-T2V-1.3B"):
            return 16

    return None


def _infer_base_in_dim_from_hints(
    base_dit_path: Optional[Union[str, list[str]]] = None,
    base_model_id: Optional[str] = None,
    vae_path: Optional[str] = None,
) -> int:
    inferred = _infer_base_in_dim_from_hints_optional(
        base_dit_path=base_dit_path,
        base_model_id=base_model_id,
        vae_path=vae_path,
        sibling_meta=None,
        trust_default_13b_model_id=True,
    )
    return 16 if inferred is None else inferred


def resolve_vfi_cond_config(
    dit_checkpoint: Optional[str] = None,
    lora_checkpoint: Optional[str] = None,
    vfi_cond_mode: Optional[str] = "auto",
    vfi_pre_interp_mode: Optional[str] = "auto",
    vfi_use_mask: Optional[bool] = None,
    vfi_channel_order: Optional[str] = "auto",
    base_dit_path: Optional[Union[str, list[str]]] = None,
    base_model_id: Optional[str] = None,
    vae_path: Optional[str] = None,
    vfi_token_attn_mode: Optional[str] = "auto",
) -> dict:
    """
    Resolve effective VFI condition & backbone configuration (`base_in_dim`, `in_dim`, `vfi_use_mask`,
    `vfi_cond_mode`, `vfi_pre_interp_mode`, `vfi_channel_order`, `is_direct_vfi_ckpt`,
    `spatial_divisor`, `vae_upsampling_factor`, `default_base_model_id`, `default_vae_filename`) by combining:
      1) Explicit CLI overrides (when not `"auto"` / `None`),
      2) Checkpoint `patch_embedding.weight` channel inspection (`36`/`32` for Wan2.1, `100`/`96` for Wan2.2-TI2V-5B),
      3) Sibling `vfi_model_config.json` / `training_args.json` in the checkpoint directory,
      4) Backbone hints (`base_dit_path` / `base_model_id` / `vae_path`) and Baseline v1 defaults.
    Raises `ValueError` if an explicit `vfi_use_mask` conflicts with the checkpoint's channel count.
    """
    ckpt_in_dim, is_direct_vfi_ckpt = detect_vfi_checkpoint_in_dim(dit_checkpoint, lora_checkpoint)
    sibling_meta, meta_source = _load_sibling_vfi_metadata(dit_checkpoint, lora_checkpoint)

    ckpt_base_in_dim: Optional[int] = None
    ckpt_use_mask: Optional[bool] = None
    ckpt_is_token_dim: Optional[bool] = None
    if ckpt_in_dim is not None:
        if ckpt_in_dim in VFI_CHANNEL_SPEC_BY_IN_DIM:
            ckpt_base_in_dim, ckpt_use_mask = VFI_CHANNEL_SPEC_BY_IN_DIM[ckpt_in_dim]
            ckpt_is_token_dim = False
        elif ckpt_in_dim in VFI_SUPPORTED_BASE_IN_DIMS:
            ckpt_base_in_dim = int(ckpt_in_dim)
            ckpt_use_mask = False
            ckpt_is_token_dim = True
        else:
            raise ValueError(
                f"Unsupported `patch_embedding` input channels `{ckpt_in_dim}` in checkpoint; "
                f"expected one of {VFI_ALL_SUPPORTED_IN_DIMS}."
            )

    meta_base_in_dim: Optional[int] = None
    if sibling_meta.get("base_in_dim") is not None:
        raw_mb = int(sibling_meta["base_in_dim"])
        if raw_mb not in VFI_SUPPORTED_BASE_IN_DIMS:
            raise ValueError(
                f"Invalid `base_in_dim={raw_mb}` in `{meta_source}`; expected one of {VFI_SUPPORTED_BASE_IN_DIMS}."
            )
        meta_base_in_dim = raw_mb
    if sibling_meta.get("in_dim") is not None:
        raw_mi = int(sibling_meta["in_dim"])
        if raw_mi in VFI_CHANNEL_SPEC_BY_IN_DIM:
            inferred_from_mi = VFI_CHANNEL_SPEC_BY_IN_DIM[raw_mi][0]
        elif raw_mi in VFI_SUPPORTED_BASE_IN_DIMS:
            inferred_from_mi = raw_mi
        else:
            raise ValueError(
                f"Invalid `in_dim={raw_mi}` in `{meta_source}`; expected one of {VFI_ALL_SUPPORTED_IN_DIMS}."
            )
        if meta_base_in_dim is not None and inferred_from_mi != meta_base_in_dim:
            raise ValueError(
                f"Corrupted metadata in `{meta_source}`: `base_in_dim={meta_base_in_dim}` conflicts with `in_dim={raw_mi}`."
            )
        if meta_base_in_dim is None:
            meta_base_in_dim = inferred_from_mi

    if ckpt_base_in_dim is not None and meta_base_in_dim is not None and ckpt_base_in_dim != meta_base_in_dim:
        raise ValueError(
            f"Checkpoint base latent channels (`{ckpt_base_in_dim}` from `{ckpt_in_dim}ch`) conflicts with "
            f"`base_in_dim={meta_base_in_dim}` in `{meta_source}`."
        )

    if ckpt_base_in_dim is not None:
        base_in_dim = ckpt_base_in_dim
    elif meta_base_in_dim is not None:
        base_in_dim = meta_base_in_dim
    else:
        is_pure_lora_ckpt = (ckpt_in_dim is None) and (lora_checkpoint is not None)
        inferred_opt = _infer_base_in_dim_from_hints_optional(
            base_dit_path=base_dit_path,
            base_model_id=base_model_id,
            vae_path=vae_path,
            sibling_meta=sibling_meta,
            trust_default_13b_model_id=(not is_pure_lora_ckpt),
        )
        if inferred_opt is not None:
            base_in_dim = inferred_opt
        elif is_pure_lora_ckpt:
            raise ValueError(
                f"Pure LoRA checkpoint `{lora_checkpoint}` contains no `patch_embedding.weight` and no reliable "
                "backbone channel indicator (`base_in_dim`/`in_dim`/`model_id_with_origin_paths` in metadata, "
                "`--base_dit_path`, or `--vae_path`); refusing to guess 16ch vs 48ch backbone."
            )
        else:
            base_in_dim = 16

    meta_cond_mode = sibling_meta.get("vfi_cond_mode")
    if meta_cond_mode is not None:
        meta_cond_mode = str(meta_cond_mode)
        if meta_cond_mode not in VFI_COND_MODES:
            raise ValueError(
                f"Invalid `vfi_cond_mode='{meta_cond_mode}'` in `{meta_source}`; expected one of {VFI_COND_MODES}."
            )

    # Always validate metadata internal self-consistency (regardless of explicit CLI override)
    meta_in_dim: Optional[int] = int(sibling_meta["in_dim"]) if sibling_meta.get("in_dim") is not None else None
    if meta_cond_mode is not None:
        meta_is_token = is_vfi_token_cond_mode(meta_cond_mode)
        if meta_in_dim is not None:
            if meta_is_token and meta_in_dim != base_in_dim:
                raise ValueError(
                    f"Corrupted metadata in `{meta_source}`: `vfi_cond_mode='{meta_cond_mode}'` expects "
                    f"`in_dim={base_in_dim}`, but found `in_dim={meta_in_dim}`."
                )
            if (not meta_is_token) and meta_in_dim not in VFI_CHANNEL_SPEC_BY_IN_DIM:
                raise ValueError(
                    f"Corrupted metadata in `{meta_source}`: channel-concat `vfi_cond_mode='{meta_cond_mode}'` "
                    f"cannot have `in_dim={meta_in_dim}`."
                )
        if meta_is_token and sibling_meta.get("vfi_use_mask") is True:
            raise ValueError(
                f"Corrupted metadata in `{meta_source}`: `vfi_cond_mode='{meta_cond_mode}'` cannot have "
                "`vfi_use_mask=True`."
            )

    explicit_cond_mode = None if vfi_cond_mode in (None, "auto") else str(vfi_cond_mode)
    if explicit_cond_mode is not None and explicit_cond_mode not in VFI_COND_MODES:
        raise ValueError(f"Unsupported `vfi_cond_mode='{explicit_cond_mode}'`. Expected one of {VFI_COND_MODES}.")

    if explicit_cond_mode is not None:
        resolved_cond_mode = explicit_cond_mode
    elif meta_cond_mode is not None:
        resolved_cond_mode = meta_cond_mode
    elif ckpt_is_token_dim is True:
        raise ValueError(
            f"Checkpoint has native base input channels (`{ckpt_in_dim}ch`), which shares the exact structure/model_hash "
            "with the pretrained base Wan DiT. Refusing to auto-infer `framewise_token` without sibling "
            f"`{VFI_MODEL_CONFIG_FILENAME}` metadata; pass `--vfi_cond_mode framewise_token` explicitly or provide "
            f"`{VFI_MODEL_CONFIG_FILENAME}`."
        )
    elif ckpt_in_dim is None and lora_checkpoint is not None:
        raise ValueError(
            f"Pure LoRA checkpoint `{lora_checkpoint}` contains no `patch_embedding.weight` and has no sibling "
            f"`{VFI_MODEL_CONFIG_FILENAME}` with `vfi_cond_mode`; refusing to guess VFI conditioning mode. "
            "Pass `--vfi_cond_mode framewise_token` explicitly or provide `vfi_model_config.json`."
        )
    else:
        resolved_cond_mode = "repeat"

    is_token_mode = is_vfi_token_cond_mode(resolved_cond_mode)

    if ckpt_is_token_dim is True and not is_token_mode:
        raise ValueError(
            f"Checkpoint has `{ckpt_in_dim}ch` native input channels, which is incompatible with channel-concat "
            f"`vfi_cond_mode='{resolved_cond_mode}'` (expected token-concat mode such as `framewise_token`)."
        )
    if ckpt_is_token_dim is False and is_token_mode:
        raise ValueError(
            f"Checkpoint has `{ckpt_in_dim}ch` channel-concat input channels, which is incompatible with "
            f"token-concat `vfi_cond_mode='{resolved_cond_mode}'` (expected native `{base_in_dim}ch`)."
        )

    # Unconditionally forbid cross-family (token-concat <-> channel-concat) overrides against sibling metadata
    # (critical for pure LoRA checkpoints that lack `patch_embedding.weight`).
    if meta_cond_mode is not None and is_vfi_token_cond_mode(meta_cond_mode) != is_token_mode:
        raise ValueError(
            f"Metadata in `{meta_source}` specifies `vfi_cond_mode='{meta_cond_mode}'` "
            f"({'token-concat' if is_vfi_token_cond_mode(meta_cond_mode) else 'channel-concat'}), "
            f"which is architecturally incompatible with requested `vfi_cond_mode='{resolved_cond_mode}'`."
        )
    if meta_in_dim is not None:
        meta_dim_is_token = meta_in_dim in VFI_SUPPORTED_BASE_IN_DIMS
        if meta_dim_is_token != is_token_mode:
            raise ValueError(
                f"Metadata in `{meta_source}` records `in_dim={meta_in_dim}` "
                f"({'token-concat' if meta_dim_is_token else 'channel-concat'}), "
                f"which is architecturally incompatible with `vfi_cond_mode='{resolved_cond_mode}'`."
            )

    if is_token_mode:
        if vfi_use_mask is True:
            raise ValueError(
                f"Token-concat `vfi_cond_mode='{resolved_cond_mode}'` uses native pretrained `{base_in_dim}ch` "
                "patch_embedding without channel phase mask (`vfi_use_mask=False`); cannot combine with `--vfi_use_mask`."
            )
        resolved_use_mask = False
    else:
        if vfi_use_mask is None:
            if ckpt_use_mask is not None:
                resolved_use_mask = ckpt_use_mask
            elif "vfi_use_mask" in sibling_meta:
                resolved_use_mask = bool(sibling_meta["vfi_use_mask"])
            elif sibling_meta.get("in_dim") in VFI_CHANNEL_SPEC_BY_IN_DIM:
                resolved_use_mask = VFI_CHANNEL_SPEC_BY_IN_DIM[int(sibling_meta["in_dim"])][1]
            else:
                resolved_use_mask = True
        else:
            resolved_use_mask = bool(vfi_use_mask)
            if ckpt_use_mask is not None and resolved_use_mask != ckpt_use_mask:
                raise ValueError(
                    f"Checkpoint `patch_embedding` has {ckpt_in_dim} channels (`vfi_use_mask={ckpt_use_mask}`), "
                    f"which conflicts with explicit `vfi_use_mask={resolved_use_mask}`."
                )

    in_dim = compute_vfi_in_dim(
        base_in_dim=base_in_dim,
        use_mask=resolved_use_mask,
        vfi_cond_mode=resolved_cond_mode,
    )
    backbone_defaults = get_wan_vfi_backbone_defaults(base_in_dim)

    if vfi_pre_interp_mode in (None, "auto"):
        resolved_pre_interp = str(sibling_meta.get("vfi_pre_interp_mode", "linear"))
    else:
        resolved_pre_interp = str(vfi_pre_interp_mode)
    if resolved_pre_interp not in VFI_PRE_INTERP_MODES:
        raise ValueError(
            f"Unsupported `vfi_pre_interp_mode='{resolved_pre_interp}'`. Expected one of {VFI_PRE_INTERP_MODES}."
        )

    if vfi_channel_order in (None, "auto"):
        resolved_order = str(sibling_meta.get("vfi_channel_order", "latent_first"))
    else:
        resolved_order = str(vfi_channel_order)
    if resolved_order not in VFI_CHANNEL_ORDERS:
        raise ValueError(
            f"Unsupported `vfi_channel_order='{resolved_order}'`. Expected one of {VFI_CHANNEL_ORDERS}."
        )

    raw_trained_stride = sibling_meta.get("vfi_stride", 4)
    try:
        resolved_trained_stride = int(raw_trained_stride)
        if resolved_trained_stride < 1:
            resolved_trained_stride = 4
    except (TypeError, ValueError):
        resolved_trained_stride = 4

    raw_trained_strides = sibling_meta.get("vfi_trained_strides")
    if raw_trained_strides is not None:
        if not isinstance(raw_trained_strides, (list, tuple)) or len(raw_trained_strides) == 0:
            raise ValueError(
                f"Invalid `vfi_trained_strides={raw_trained_strides!r}` in `{meta_source}`; expected non-empty list of positive ints."
            )
        resolved_trained_strides = normalize_vfi_trained_strides(
            trained_stride=resolved_trained_stride,
            trained_strides=raw_trained_strides,
        )
        resolved_trained_stride = int(resolved_trained_strides[0])
    else:
        resolved_trained_strides = [resolved_trained_stride]

    meta_token_attn_raw = sibling_meta.get("vfi_token_attn_mode")
    meta_token_attn: Optional[str] = None
    if meta_token_attn_raw is not None:
        meta_token_attn = str(meta_token_attn_raw)
        if meta_token_attn not in VFI_TOKEN_ATTN_MODES:
            raise ValueError(
                f"Invalid `vfi_token_attn_mode='{meta_token_attn}'` in `{meta_source}`; "
                f"expected one of {VFI_TOKEN_ATTN_MODES}."
            )

    explicit_token_attn = None if vfi_token_attn_mode in (None, "auto") else str(vfi_token_attn_mode)
    if explicit_token_attn is not None and explicit_token_attn not in VFI_TOKEN_ATTN_MODES:
        raise ValueError(
            f"Unsupported `vfi_token_attn_mode='{explicit_token_attn}'`. Expected 'auto' or one of {VFI_TOKEN_ATTN_MODES}."
        )

    if is_token_mode:
        default_meta_attn = meta_token_attn if meta_token_attn is not None else "bidirectional"
        if explicit_token_attn is not None:
            resolved_token_attn_mode: Optional[str] = explicit_token_attn
            if meta_source is not None and explicit_token_attn != default_meta_attn:
                warnings.warn(
                    f"[VFI Config] Explicit `--vfi_token_attn_mode {explicit_token_attn}` overrides checkpoint "
                    f"trained topology `{default_meta_attn}` (from `{meta_source}`). Proceeding as requested "
                    "(e.g. zero-shot attention topology diagnostic).",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            resolved_token_attn_mode = default_meta_attn
    else:
        if meta_token_attn == "asymmetric":
            raise ValueError(
                f"Corrupted metadata in `{meta_source}`: channel-concat `vfi_cond_mode='{resolved_cond_mode}'` "
                "cannot have `vfi_token_attn_mode='asymmetric'`."
            )
        if explicit_token_attn == "asymmetric":
            raise ValueError(
                f"`vfi_token_attn_mode='asymmetric'` is only valid for token-concat modes "
                f"{VFI_TOKEN_COND_MODES}, got channel-concat `vfi_cond_mode='{resolved_cond_mode}'`."
            )
        resolved_token_attn_mode = None

    return {
        "base_in_dim": base_in_dim,
        "in_dim": in_dim,
        "vfi_use_mask": resolved_use_mask,
        "vfi_cond_mode": resolved_cond_mode,
        "vfi_pre_interp_mode": resolved_pre_interp,
        "vfi_channel_order": resolved_order,
        "vfi_token_attn_mode": resolved_token_attn_mode,
        "vfi_stride": resolved_trained_stride,
        "vfi_trained_strides": resolved_trained_strides,
        "is_direct_vfi_ckpt": is_direct_vfi_ckpt,
        "metadata_source": meta_source,
        "spatial_divisor": backbone_defaults["spatial_divisor"],
        "vae_upsampling_factor": backbone_defaults["vae_upsampling_factor"],
        "default_base_model_id": backbone_defaults["default_base_model_id"],
        "default_vae_filename": backbone_defaults["default_vae_filename"],
    }


@torch.no_grad()
def encode_wan_prompt_context(
    tokenizer,
    text_encoder: nn.Module,
    prompt: str,
    out_dtype: torch.dtype = torch.bfloat16,
    out_device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """
    Encode a single text prompt into Wan2.1 UMT5 context tensor of shape (1, 512, 4096),
    zeroing out padded positions identically to `WanVideoUnit_PromptEmbedder.encode_prompt`.
    """
    te_device = next(text_encoder.parameters()).device
    ids, mask = tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids = ids.to(te_device)
    mask = mask.to(te_device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    prompt_emb = text_encoder(ids, mask)
    for i, v in enumerate(seq_lens):
        prompt_emb[:, v:] = 0
    return prompt_emb.detach().to(dtype=out_dtype, device=out_device)


def save_cached_prompt_context(path: str, prompt: str, context: torch.Tensor):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"prompt": prompt, "context": context.detach().cpu()}, path)


def load_cached_prompt_context(
    path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: Union[str, torch.device] = "cpu",
) -> tuple[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, torch.Tensor):
        return "", payload.to(dtype=dtype, device=device)
    prompt = payload.get("prompt", "")
    context = payload["context"].to(dtype=dtype, device=device)
    return prompt, context
