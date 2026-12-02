import importlib
import json
import math
import os
import sys
import types
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wan_video_dit import WanModel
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

VFI_COND_MODES = ("repeat", "pre_interp", "framewise")
VFI_PRE_INTERP_MODES = ("linear", "nearest", "zero", "rife")
VFI_CHANNEL_ORDERS = ("latent_first", "mask_first")
VFI_SUPPORTED_IN_DIMS = (32, 36)
VFI_MODEL_CONFIG_FILENAME = "vfi_model_config.json"


def build_vfi_phase_mask(
    batch_size: int,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    vfi_stride: int = 4,
) -> torch.Tensor:
    """
    Build the 4-channel keyframe phase mask of shape (B, 4, T, h, w) for Wan2.1 VAE (temporal factor = 4).

    When vfi_stride == 4 (keyframes at pixel indices 0, 4, 8, ..., 4*(T-1)):
      - t = 0 corresponds to frame 0 replicated 4x in Wan causal VAE mask convention -> [1, 1, 1, 1]
      - t >= 1 corresponds to 4-frame chunks [4t-3, 4t-2, 4t-1, 4t], where only the 4th frame (4t)
        is a keyframe -> [0, 0, 0, 1]
    For general vfi_stride >= 1, constructs the exact pixel-level keyframe indicator of length
    4*(T-1) + 1 and folds it into (B, 4, T, h, w).
    """
    if latent_t < 1:
        raise ValueError(f"latent_t must be >= 1, got {latent_t}.")
    if vfi_stride == 4:
        mask = torch.zeros((batch_size, 4, latent_t, lat_h, lat_w), dtype=dtype, device=device)
        mask[:, :, 0, :, :] = 1.0
        if latent_t > 1:
            mask[:, 3, 1:, :, :] = 1.0
        return mask

    num_pixel_frames = (latent_t - 1) * 4 + 1
    frame_indicator = torch.zeros((batch_size, num_pixel_frames, lat_h, lat_w), dtype=dtype, device=device)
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
            abs_repo = os.path.abspath(self.repo_dir)
            ckpt_raw = os.path.abspath(self.ckpt_path or os.path.join(abs_repo, "train_log"))
            ckpt_dir = os.path.dirname(ckpt_raw) if os.path.isfile(ckpt_raw) else ckpt_raw
            if not os.path.isdir(ckpt_dir):
                raise FileNotFoundError(f"RIFE checkpoint directory not found: `{ckpt_dir}`")
            has_direct = os.path.isfile(os.path.join(ckpt_dir, "RIFE_HDv3.py")) or os.path.isfile(
                os.path.join(ckpt_dir, "flownet.pkl")
            )
            nested = os.path.join(ckpt_dir, "train_log")
            if not has_direct and os.path.isdir(nested):
                if os.path.isfile(os.path.join(nested, "RIFE_HDv3.py")) or os.path.isfile(
                    os.path.join(nested, "flownet.pkl")
                ):
                    ckpt_dir = nested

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
) -> torch.Tensor:
    """
    Encode each keyframe of `vfi_pixel` `(B, 3, N_low, H, W)` independently (`T=1 -> 1`),
    returning `(B, z_dim, N_low, h, w)` that is strictly numerically equivalent to
    `WanVideoVAE.encode_framewise` while fixing three engineering bottlenecks:
      1) Batched parallel `single_encode` over `(B * N_low, 3, 1, H, W)` when `tiled=False`
         (avoiding 17x serial Python/kernel launch overhead).
      2) Full spatial tiling support when `tiled=True` (avoiding `WanVideoVAE.encode`'s loop
         `tile_size` mutation bug by calling `tiled_encode` with pre-scaled pixel tile sizes).
      3) Explicit `vae.model.clear_cache()` cleanup on exit so `_enc_feat_map` feature tensors
         do not leak GPU memory during DiT training/inference.
    """
    if vfi_pixel.ndim != 5:
        raise ValueError(f"Expected 5D pixel tensor (B, C, N_low, H, W), got shape {tuple(vfi_pixel.shape)}.")
    b, c, n_low, h, w = vfi_pixel.shape
    step = max(1, int(batch_chunk_size))

    try:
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


def align_framewise_latents_to_target(z_fw: torch.Tensor, target_latent_t: int) -> torch.Tensor:
    """
    For standard 4x VFI (`vfi_stride == 4`, e.g. `17 -> 65`), `z_fw.shape[2] == target_latent_t`
    holds identically and `z_fw` is returned untouched without any duplication or resampling.
    When evaluating non-4x manifests (e.g. 2x or 8x where `N_low != target_latent_t`),
    smoothly resamples along T to `target_latent_t`.
    """
    if z_fw.shape[2] == target_latent_t:
        return z_fw
    if target_latent_t == 1:
        return z_fw[:, :, :1]
    return F.interpolate(
        z_fw.float(),
        size=(target_latent_t, z_fw.shape[3], z_fw.shape[4]),
        mode="trilinear",
        align_corners=True,
    ).to(dtype=z_fw.dtype)


def assemble_vfi_condition_y(
    z_cond: torch.Tensor,
    vfi_stride: int = 4,
    channel_order: str = "latent_first",
    use_mask: bool = True,
) -> torch.Tensor:
    """
    Assemble condition tensor `y` from temporally aligned `z_cond` of shape `(B, 16, T, h, w)`:
      - When `use_mask=True` (default, DiT `in_dim=36`): concatenates `z_cond(16)` and `mask(4)` -> `(B, 20, T, h, w)`.
      - When `use_mask=False` (DiT `in_dim=32`): returns `z_cond(16)` directly -> `(B, 16, T, h, w)`.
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


def expand_wan_dit_for_vfi(dit: WanModel, in_dim: int = 36, base_in_dim: int = 16) -> WanModel:
    """
    Expand Wan2.1-T2V DiT `patch_embedding` from `base_in_dim` (16) to `in_dim` (36 with mask, or 32 without mask):
      - Preserves pretrained weights in `[:, :16]` and bias.
      - Zero-initializes newly added channels `[:, 16:]` so step-0 forward is identical to base T2V.
      - Handles both raw `nn.Conv3d` and VRAM-managed `AutoWrappedModule(nn.Conv3d)`.
      - Configures `require_vae_embedding = True` and `require_clip_embedding = False`.
    """
    dit.require_vae_embedding = True
    dit.require_clip_embedding = False
    if dit.in_dim == in_dim:
        return dit
    if dit.in_dim != base_in_dim:
        raise ValueError(
            f"Cannot expand WanModel with in_dim={dit.in_dim}; expected {base_in_dim} (base T2V) or {in_dim} (already expanded)."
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
    verbose: int = 1,
):
    """
    Load a VFI LoRA checkpoint that jointly stores:
      1) 36-channel or 32-channel `patch_embedding.{weight,bias}`
      2) LoRA adapter weights (`lora_A` / `lora_B`) on `pipe.dit`.
    """
    state_dict = (
        load_state_dict(checkpoint, torch_dtype=pipe.torch_dtype, device=pipe.device)
        if isinstance(checkpoint, str)
        else checkpoint
    )
    patch_sd = extract_patch_embedding_state_dict(state_dict)
    if in_dim is None:
        if "weight" in patch_sd:
            in_dim = int(patch_sd["weight"].shape[1])
        else:
            in_dim = 36

    expand_wan_dit_for_vfi(pipe.dit, in_dim=in_dim)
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
    else:
        if verbose >= 1:
            print(f"[VFI] Warning: No `patch_embedding` keys found in LoRA checkpoint; channels 16:{in_dim} remain as initialized.")

    pipe.load_lora(pipe.dit, state_dict=state_dict, alpha=alpha, hotload=hotload, verbose=verbose)


def save_vfi_model_config(
    output_dir: str,
    vfi_cond_mode: str = "repeat",
    vfi_pre_interp_mode: str = "linear",
    vfi_use_mask: bool = True,
    vfi_channel_order: str = "latent_first",
    vfi_stride: int = 4,
) -> str:
    """
    Persist VFI condition injection metadata to `<output_dir>/vfi_model_config.json` on Rank 0
    so `infer_vfi.py` and `benchmark/run_benchmark_infer.py` auto-match training configuration.
    """
    os.makedirs(os.path.abspath(output_dir), exist_ok=True)
    save_path = os.path.join(output_dir, VFI_MODEL_CONFIG_FILENAME)
    payload = {
        "in_dim": 36 if vfi_use_mask else 32,
        "vfi_cond_mode": vfi_cond_mode,
        "vfi_pre_interp_mode": vfi_pre_interp_mode,
        "vfi_use_mask": bool(vfi_use_mask),
        "vfi_channel_order": vfi_channel_order,
        "vfi_stride": int(vfi_stride),
    }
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
    `dit_checkpoint` directly matches a registered unprefixed 32-ch or 36-ch `WanModel` state_dict.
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
                is_direct = (k == "patch_embedding.weight") and (ch in VFI_SUPPORTED_IN_DIMS)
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
                    if isinstance(data, dict):
                        return data, candidate
                except Exception:
                    continue
    return {}, None


def resolve_vfi_cond_config(
    dit_checkpoint: Optional[str] = None,
    lora_checkpoint: Optional[str] = None,
    vfi_cond_mode: Optional[str] = "auto",
    vfi_pre_interp_mode: Optional[str] = "auto",
    vfi_use_mask: Optional[bool] = None,
    vfi_channel_order: Optional[str] = "auto",
) -> dict:
    """
    Resolve effective VFI condition configuration (`in_dim`, `vfi_use_mask`, `vfi_cond_mode`,
    `vfi_pre_interp_mode`, `vfi_channel_order`, `is_direct_vfi_ckpt`) by combining:
      1) Explicit CLI overrides (when not `"auto"` / `None`),
      2) Checkpoint `patch_embedding.weight` channel inspection (`36` vs `32`),
      3) Sibling `vfi_model_config.json` / `training_args.json` in the checkpoint directory,
      4) Backward-compatible Baseline v1 defaults (`repeat`, `linear`, `use_mask=True`, `latent_first`).
    Raises `ValueError` if an explicit `vfi_use_mask` conflicts with the checkpoint's channel count.
    """
    ckpt_in_dim, is_direct_vfi_ckpt = detect_vfi_checkpoint_in_dim(dit_checkpoint, lora_checkpoint)
    sibling_meta, meta_source = _load_sibling_vfi_metadata(dit_checkpoint, lora_checkpoint)

    ckpt_use_mask: Optional[bool] = None
    if ckpt_in_dim == 36:
        ckpt_use_mask = True
    elif ckpt_in_dim == 32:
        ckpt_use_mask = False
    elif ckpt_in_dim is not None:
        raise ValueError(
            f"Unsupported `patch_embedding` input channels `{ckpt_in_dim}` in checkpoint; expected one of {VFI_SUPPORTED_IN_DIMS}."
        )

    if vfi_use_mask is None:
        if ckpt_use_mask is not None:
            resolved_use_mask = ckpt_use_mask
        elif "vfi_use_mask" in sibling_meta:
            resolved_use_mask = bool(sibling_meta["vfi_use_mask"])
        elif sibling_meta.get("in_dim") == 32:
            resolved_use_mask = False
        else:
            resolved_use_mask = True
    else:
        resolved_use_mask = bool(vfi_use_mask)
        if ckpt_use_mask is not None and resolved_use_mask != ckpt_use_mask:
            raise ValueError(
                f"Checkpoint `patch_embedding` has {ckpt_in_dim} channels (`vfi_use_mask={ckpt_use_mask}`), "
                f"which conflicts with explicit `vfi_use_mask={resolved_use_mask}`."
            )

    in_dim = 36 if resolved_use_mask else 32

    if vfi_cond_mode in (None, "auto"):
        resolved_cond_mode = str(sibling_meta.get("vfi_cond_mode", "repeat"))
    else:
        resolved_cond_mode = str(vfi_cond_mode)
    if resolved_cond_mode not in VFI_COND_MODES:
        raise ValueError(f"Unsupported `vfi_cond_mode='{resolved_cond_mode}'`. Expected one of {VFI_COND_MODES}.")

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

    return {
        "in_dim": in_dim,
        "vfi_use_mask": resolved_use_mask,
        "vfi_cond_mode": resolved_cond_mode,
        "vfi_pre_interp_mode": resolved_pre_interp,
        "vfi_channel_order": resolved_order,
        "is_direct_vfi_ckpt": is_direct_vfi_ckpt,
        "metadata_source": meta_source,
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
