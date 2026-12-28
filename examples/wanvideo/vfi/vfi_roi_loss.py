"""
Stage-2 Decoded Motion-RoI Perceptual & Semantic Supervision Engine (`A1` Pilot & Shared Infrastructure).

All training-only decoded Motion-RoI logic lives strictly under `examples/wanvideo/vfi/` with:
  - ZERO modifications to `diffsynth/` core models/pipelines;
  - ZERO inference-time latency, parameter, or VRAM overhead;
  - 100% pure DiT `.safetensors` checkpoint `model_hash` compatibility (all frozen teachers live in
    non-`nn.Module` Python containers so DeepSpeed ZeRO-2 / DDP / `ModelLogger` never wrap or export them).

Core reusable components:
  1. `RankSynchronizedStratifiedGate`:
       8-GPU rank-synchronized stratified timestep gating (`sigma_t <= gate_sigma`, default `0.625`
       -> exact `250/1000 = 25.00%` under Wan `shift=5.0`). Eliminates 8-GPU straggler skew
       (`1 - 0.75^8 = 90%` per-microstep slow-path probability -> `57.1%` worst-rank trigger rate)
       while keeping each rank's marginal timestep distribution bit-exact to `Uniform{0..999}`.
  2. `decode_wan_vae_single_slot_functional`:
       State-machine-safe single-slot differentiable decoder for `WanVideoVAE38` (`4x16x16` causal VAE,
       48ch) and `WanVideoVAE` (`4x8x8`, 16ch). Never reads or mutates `vae.model._feat_map`; performs
       `W_pre = 3` causal warmup under `torch.no_grad()` so `Resample38('upsample3d')` transitions past
       the `'Rep'` sentinel and zero-padded `[0, x_1]` state into full real `CACHE_T=2` activations,
       then decodes target slot `k*` inside a pure functional cache-snapshot `checkpoint(..., use_reentrant=False)`
       closure with non-inplace `torch.clamp`.
  3. `VFIOfflineDifferentiableLPIPS` & `VFIOfflineDINOv3Teacher`:
       Non-`nn.Module` offline frozen teachers:
         - LPIPS (`alex` / `vgg` from `vfi_metric_weights/lpips/*.safetensors`) exposing exact
           differentiable per-layer spatial perceptual error maps weighted by Motion-RoI.
         - DINOv3 (`facebook/dinov3-vitb16-pretrain-lvd1689m` via offline `transformers.AutoModel`)
           with ImageNet normalization, dynamic `1 + num_register_tokens` stripping, exact
           `30x52` spatial grid assertion at `480x832`, and L2-normalized patch MSE (`1 - cos_sim`).
  4. `VFIAlignedMotionRoIAuxLoss`:
       Plug-in `aux_hook` for `VFILossEngine` implementing:
         - Anti-dilution Motion-RoI weighting `r_k*(p) = m_lat_eff(k*, p) + bg_floor` (`0.05`);
         - Motion-RoI Pixel MSE + Spatially-Aligned LPIPS + Spatially-Aligned DINOv3 MSE on the 3
           pure interpolated frames `[:3]` of the Top-1 high-motion causal slot `k*`;
         - Bounded inverse-sigma Jacobian scale balancing (`STREAMINGSWAP` Sec. 3.1 Eqs. 6-7);
         - Optional 1-step (`z_t - sigma_t v_theta`) or analytic Wan-midpoint 2-substep Rollout
           (`sigma_u = s * sigma_t / (2*s - (s - 1)*sigma_t)`);
         - Optional smoke gradient-norm ratio diagnostics (`roi_log_grad_norms=True`);
         - Optional Rank-0 visual comparison PNG exporter (`[GT | Decoded Pred | |Pred-GT|x3 | RoI Heatmap]`).
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core import ModelConfig
from diffsynth.metrics.lpips import LPIPSMetric
from diffsynth.models.lpips import LPIPSModel, _normalize_tensor
from diffsynth.models.wan_video_vae import VideoVAE38_, count_conv3d, unpatchify
from examples.wanvideo.vfi.benchmark.prepare_metric_weights import resolve_metric_weight_paths

VFI_ROI_ENDPOINT_MODES = ("1step", "2step_midpoint")
VFI_ROI_JACOBIAN_MODES = ("bounded_inv_sigma2", "bounded_inv_sigma", "none")
VFI_ROI_LPIPS_NETS = ("alex", "vgg")

VFI_ROI_LOSS_METRIC_KEYS = (
    "roi_pix",
    "roi_lpips",
    "roi_dino",
    "roi_total",
    "roi_gate_hit",
    "roi_jac_w",
)

VFI_ROI_GRAD_METRIC_KEYS = (
    "roi_grad_ratio_pix",
    "roi_grad_ratio_lpips",
    "roi_grad_ratio_dino",
)


def _clone_feat_cache(feat_cache: list[Any]) -> list[Any]:
    """Deep-clone tensor entries while preserving `None` and `'Rep'` string sentinels."""
    out: list[Any] = []
    for item in feat_cache:
        if isinstance(item, torch.Tensor):
            out.append(item.detach().clone())
        else:
            out.append(item)
    return out


def _detect_is_vae38(vae_model: nn.Module) -> bool:
    if isinstance(vae_model, VideoVAE38_):
        return True
    dec = getattr(vae_model, "decoder", None)
    if dec is None:
        return False
    ups = getattr(dec, "upsamples", None)
    if ups is not None and len(ups) > 0 and hasattr(ups[0], "avg_shortcut"):
        return True
    return False


def decode_wan_vae_single_slot_functional(
    vae,
    z_lat: torch.Tensor,
    target_slots: torch.Tensor,
    warmup_slots: int = 3,
    grad_ckpt: bool = True,
) -> torch.Tensor:
    """
    Differentiably decode a single causal latent slot `k*` (yielding 4 RGB frames `[4k*-3 .. 4k*]`)
    from `z_lat` `(B, z_dim, T_lat, h, w)` without ever mutating `vae.model._feat_map`.

    For `WanVideoVAE38` (`VideoVAE38_`):
      - `conv2` has kernel size `(1, 1, 1)`, so slicing `[s0 : k* + 1]` before `conv2` is exact.
      - `Resample38('upsample3d')` transitions `'Rep'` (chunk 0) -> `[0, x_1]` (chunk 1) ->
        `[x_1, x_2]` (chunk 2), so `warmup_slots = 3` guarantees full real `CACHE_T = 2` history
        for all `k* >= 3`, and is bit-exact to full-sequence decode for `k* in {1, 2, 3}`.
      - Target slot `k*` runs inside a pure functional closure that clones the warmed `feat_cache`
        snapshot on every forward & backward recomputation pass (`use_reentrant=False`).
      - Uses non-inplace `torch.clamp` to avoid Autograd inplace modification errors.

    Returns:
      `(B, 3, 4, H, W)` float32 tensor in `[-1, 1]` on `z_lat.device`.
    """
    if z_lat.ndim != 5:
        raise ValueError(f"Expected 5D `z_lat` (B, C, T, h, w), got shape={tuple(z_lat.shape)}.")
    b, c_dim, t_lat, _, _ = z_lat.shape
    if target_slots.ndim != 1 or target_slots.shape[0] != b:
        raise ValueError(f"Expected 1D `target_slots` of length {b}, got shape={tuple(target_slots.shape)}.")

    vae_model = vae.model
    is_vae38 = _detect_is_vae38(vae_model)
    n_conv = count_conv3d(vae_model.decoder)

    try:
        vae_param = next(vae_model.parameters())
        vae_device = vae_param.device
        vae_dtype = vae_param.dtype
    except StopIteration:
        vae_device = z_lat.device
        vae_dtype = z_lat.dtype

    raw_scale = vae.scale
    if isinstance(raw_scale, (list, tuple)) and isinstance(raw_scale[0], torch.Tensor):
        scale_mean = raw_scale[0].to(device=vae_device, dtype=vae_dtype).view(1, c_dim, 1, 1, 1)
        scale_inv_std = raw_scale[1].to(device=vae_device, dtype=vae_dtype).view(1, c_dim, 1, 1, 1)
    else:
        sc = torch.as_tensor(raw_scale, device=vae_device, dtype=vae_dtype)
        scale_mean = sc[0]
        scale_inv_std = sc[1]

    w_pre = max(1, int(warmup_slots))
    decoded_items: list[torch.Tensor] = []

    for bi in range(b):
        k_star = int(target_slots[bi].item())
        if not (1 <= k_star < t_lat):
            raise ValueError(
                f"Single-slot causal decoding expects `target_slots[{bi}]` in [1, {t_lat - 1}], got {k_star}."
            )
        s0 = max(0, k_star - w_pre)

        # 1) No-grad causal warmup over preceding slots `s0 .. k_star - 1` into a strictly local `feat_cache`
        feat_cache: list[Any] = [None] * n_conv
        with torch.no_grad():
            z_pre = z_lat[bi : bi + 1, :, s0:k_star].detach().to(device=vae_device, dtype=vae_dtype)
            z_pre_unnorm = z_pre / scale_inv_std + scale_mean
            x_pre = vae_model.conv2(z_pre_unnorm)
            for i_rel in range(k_star - s0):
                feat_idx = [0]
                x_chunk = x_pre[:, :, i_rel : i_rel + 1]
                if is_vae38:
                    _, feat_cache, _ = vae_model.decoder(
                        x_chunk,
                        feat_cache=feat_cache,
                        feat_idx=feat_idx,
                        first_chunk=(i_rel == 0),
                    )
                else:
                    _, feat_cache, _ = vae_model.decoder(
                        x_chunk,
                        feat_cache=feat_cache,
                        feat_idx=feat_idx,
                    )

        # Freeze detached cache snapshot so checkpoint recomputation sees the exact identical starting state
        warmup_cache_snapshot = _clone_feat_cache(feat_cache)
        z_target = z_lat[bi : bi + 1, :, k_star : k_star + 1].to(device=vae_device, dtype=vae_dtype)

        def _decode_target_slot(z_slot_in: torch.Tensor, _snap=warmup_cache_snapshot) -> torch.Tensor:
            local_cache = _clone_feat_cache(_snap)
            local_idx = [0]
            z_unnorm = z_slot_in / scale_inv_std + scale_mean
            x_slot = vae_model.conv2(z_unnorm)
            if is_vae38:
                out_raw, _, _ = vae_model.decoder(
                    x_slot,
                    feat_cache=local_cache,
                    feat_idx=local_idx,
                    first_chunk=False,
                )
                out_pix = unpatchify(out_raw, patch_size=2)
            else:
                out_pix, _, _ = vae_model.decoder(
                    x_slot,
                    feat_cache=local_cache,
                    feat_idx=local_idx,
                )
            return out_pix

        if grad_ckpt and z_target.requires_grad:
            out_b = torch.utils.checkpoint.checkpoint(_decode_target_slot, z_target, use_reentrant=False)
        else:
            out_b = _decode_target_slot(z_target)

        # Non-inplace clamp to preserve Autograd graph safety
        out_b = torch.clamp(out_b.to(device=z_lat.device, dtype=torch.float32), -1.0, 1.0)
        decoded_items.append(out_b)

    return torch.cat(decoded_items, dim=0)


class RankSynchronizedStratifiedGate:
    """
    8-GPU rank-synchronized stratified gate for mid/low-noise decoded RoI supervision.

    Guarantees:
      1. Every rank executes the exact same `gate_hit` boolean on every micro-step (zero multi-GPU
         straggler skew under `grad_accum=4`).
      2. Each rank independently samples `t_id` uniformly from the low-noise slice (`sigma <= gate_sigma`)
         when `gate_hit=True`, or from the high-noise slice (`sigma > gate_sigma`) when `gate_hit=False`,
         so the marginal timestep distribution per rank is 100% mathematically identical to `Uniform[min_id, max_id)`.
      3. Supports deterministic checkpoint/resume via `state_dict()` / `load_state_dict()`.
    """

    def __init__(
        self,
        gate_sigma: float = 0.625,
        base_seed: int = 42,
        grad_accum: int = 4,
    ):
        self.gate_sigma = float(gate_sigma)
        self.base_seed = int(base_seed)
        self.grad_accum = max(1, int(grad_accum))
        self.step_idx: int = 0
        self._cycle_cache_id: Optional[int] = None
        self._cycle_flags: list[bool] = []

    def configure(self, base_seed: int, grad_accum: int) -> None:
        self.base_seed = int(base_seed)
        self.grad_accum = max(1, int(grad_accum))
        self._cycle_cache_id = None
        self._cycle_flags = []

    def state_dict(self) -> dict[str, int]:
        return {
            "base_seed": int(self.base_seed),
            "grad_accum": int(self.grad_accum),
            "step_idx": int(self.step_idx),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state is None:
            return
        if state.get("base_seed") is not None:
            self.base_seed = int(state["base_seed"])
        if state.get("grad_accum") is not None:
            self.grad_accum = max(1, int(state["grad_accum"]))
        self.step_idx = max(0, int(state.get("step_idx", 0)))
        self._cycle_cache_id = None
        self._cycle_flags = []

    def _next_gate_flag(self, p_low: float) -> bool:
        step = self.step_idx
        self.step_idx += 1

        if p_low <= 0.0:
            return False
        if p_low >= 1.0:
            return True

        g_acc = self.grad_accum
        k_float = g_acc * p_low
        k_int = int(round(k_float))
        use_exact_cycle = (g_acc > 1) and (1 <= k_int < g_acc) and (abs(k_float - k_int) <= 1e-3)

        if use_exact_cycle:
            cycle_id = step // g_acc
            pos_in_cycle = step % g_acc
            if self._cycle_cache_id != cycle_id or len(self._cycle_flags) != g_acc:
                gen = torch.Generator(device="cpu")
                gen.manual_seed((self.base_seed * 1000003 + cycle_id * 9176 + 137) % (2 ** 63 - 1))
                perm = torch.randperm(g_acc, generator=gen).tolist()
                flags = [False] * g_acc
                for idx in perm[:k_int]:
                    flags[idx] = True
                self._cycle_cache_id = cycle_id
                self._cycle_flags = flags
            return bool(self._cycle_flags[pos_in_cycle])

        # General synchronized Bernoulli with identical per-step seed across all ranks
        gen = torch.Generator(device="cpu")
        gen.manual_seed((self.base_seed * 1000003 + step * 9176 + 541) % (2 ** 63 - 1))
        u = float(torch.rand((1,), generator=gen).item())
        return u < p_low

    def sample_timestep_id(
        self,
        scheduler,
        min_timestep_boundary: float = 0.0,
        max_timestep_boundary: float = 1.0,
        rank_generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, bool]:
        n_steps = len(scheduler.timesteps)
        min_id = int(float(min_timestep_boundary) * n_steps)
        max_id = int(float(max_timestep_boundary) * n_steps)
        if not (0 <= min_id < max_id <= n_steps):
            raise ValueError(
                f"Invalid timestep boundary slice [{min_id}, {max_id}) for len(timesteps)={n_steps}."
            )

        sigmas_slice = scheduler.sigmas[min_id:max_id].detach().cpu().to(dtype=torch.float32)
        low_rel = torch.nonzero(sigmas_slice <= (self.gate_sigma + 1e-6), as_tuple=False).reshape(-1)
        high_rel = torch.nonzero(sigmas_slice > (self.gate_sigma + 1e-6), as_tuple=False).reshape(-1)
        total = int(sigmas_slice.numel())
        p_low = float(low_rel.numel()) / float(max(1, total))

        gate_hit = self._next_gate_flag(p_low)
        pool = low_rel if (gate_hit and low_rel.numel() > 0) else high_rel
        if pool.numel() == 0:
            pool = low_rel if low_rel.numel() > 0 else torch.arange(total, dtype=torch.long)
            gate_hit = bool(low_rel.numel() > 0)

        pick_idx = int(torch.randint(0, int(pool.numel()), (1,), generator=rank_generator).item())
        t_id = (min_id + int(pool[pick_idx].item()))
        return torch.tensor([t_id], dtype=torch.long), bool(gate_hit)


class VFIOfflineDifferentiableLPIPS:
    """
    Non-`nn.Module` offline frozen differentiable spatial LPIPS teacher (`alex` or `vgg`).
    Reuses `vfi_metric_weights/lpips/{alexnet,vgg}.safetensors` without touching `diffsynth/`.
    """

    def __init__(
        self,
        net: str = "alex",
        metric_weights_dir: Optional[str] = None,
        allow_random_init_for_test: bool = False,
    ):
        net = str(net).strip().lower()
        if net not in VFI_ROI_LPIPS_NETS:
            raise ValueError(f"Unsupported `roi_lpips_net='{net}'`. Choose from {VFI_ROI_LPIPS_NETS}.")
        self.net = net
        self.metric_weights_dir = metric_weights_dir
        self.allow_random_init_for_test = bool(allow_random_init_for_test)
        self._model: Optional[LPIPSModel] = None
        self._device: Optional[torch.device] = None

    def _ensure_loaded(self, device: torch.device) -> LPIPSModel:
        if self._model is not None:
            if self._device != device:
                self._model.to(device=device, dtype=torch.float32)
                self._device = device
            return self._model

        weight_key = f"lpips_{self.net}"
        local_path: Optional[str] = None
        cand_dirs: list[Optional[str]] = [
            self.metric_weights_dir,
            os.environ.get("METRIC_WEIGHTS_DIR"),
            os.environ.get("VFI_METRIC_WEIGHTS_DIR"),
            os.path.join(os.getcwd(), "vfi_metric_weights"),
            os.path.join(REPO_ROOT, "vfi_metric_weights"),
            "/DATA/dgg/models/vfi_metric_weights",
        ]
        model_base = os.environ.get("DIFFSYNTH_MODEL_BASE_PATH")
        if model_base:
            cand_dirs.append(os.path.join(model_base, "vfi_metric_weights"))
        for d in cand_dirs:
            if not d:
                continue
            cand = resolve_metric_weight_paths(d).get(weight_key)
            if cand and os.path.isfile(cand):
                local_path = cand
                break

        if local_path is not None:
            metric = LPIPSMetric.from_pretrained(
                net=self.net,
                model_config=ModelConfig(path=local_path),
                device=str(device),
                batch_size=8,
            )
            model = metric.model.model  # underlying `LPIPSModel`
        elif self.allow_random_init_for_test:
            model = LPIPSModel(net=self.net, use_dropout=False)
            for i in range(model.num_layers):
                lin = getattr(model, f"lin{i}")
                for m in lin.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.constant_(m.weight, 1.0 / float(max(1, m.in_channels)))
        else:
            raise FileNotFoundError(
                f"Offline LPIPS weight `{weight_key}` not found under metric_weights_dir={self.metric_weights_dir!r}. "
                "Provide `--vfi_metric_weights_dir /path/to/vfi_metric_weights` containing `lpips/alexnet.safetensors`."
            )

        model = model.to(device=device, dtype=torch.float32).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self._model = model
        self._device = device
        return model

    def compute_roi_loss(
        self,
        pred_m11: torch.Tensor,  # (N, 3, H, W) in [-1, 1], differentiable
        gt_m11: torch.Tensor,    # (N, 3, H, W) in [-1, 1]
        roi_map_2d: torch.Tensor,  # (N, 1, h_r, w_r) positive unnormalized Motion-RoI weights
    ) -> torch.Tensor:
        model = self._ensure_loaded(pred_m11.device)
        in_pred = model.scaling_layer(pred_m11.float())
        feats_pred = model.net(in_pred)
        with torch.no_grad():
            in_gt = model.scaling_layer(gt_m11.detach().float())
            feats_gt = model.net(in_gt)

        total_per_frame: Optional[torch.Tensor] = None
        roi_src = roi_map_2d.detach().float()
        for i in range(model.num_layers):
            fp = _normalize_tensor(feats_pred[i])
            fg = _normalize_tensor(feats_gt[i])
            diff_sq = (fp - fg) ** 2
            lin = getattr(model, f"lin{i}")
            per_loc = lin(diff_sq)  # (N, 1, H_l, W_l)
            hl, wl = int(per_loc.shape[-2]), int(per_loc.shape[-1])
            w_l = F.interpolate(roi_src, size=(hl, wl), mode="bilinear", align_corners=False)
            w_l = w_l / w_l.sum(dim=(2, 3), keepdim=True).clamp(min=1e-8)
            layer_val = (per_loc * w_l).sum(dim=(1, 2, 3))  # (N,)
            total_per_frame = layer_val if total_per_frame is None else (total_per_frame + layer_val)

        assert total_per_frame is not None
        return total_per_frame.mean()


class _ToyDINOv3StubForTest(nn.Module):
    """Lightweight deterministic patch encoder (`patch_size=16`) strictly for offline unit tests."""

    def __init__(self, patch_size: int = 16, embed_dim: int = 64, num_registers: int = 4):
        super().__init__()
        self.patch_size = patch_size
        self.num_register_tokens = num_registers
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)
        self.mix = nn.Linear(embed_dim, embed_dim)
        self.config = type(
            "_StubCfg",
            (),
            {"patch_size": patch_size, "num_register_tokens": num_registers, "hidden_size": embed_dim},
        )()

    def forward(self, pixel_values: torch.Tensor):
        x = self.proj(pixel_values)  # (N, C, H_p, W_p)
        n, c, hp, wp = x.shape
        patches = self.mix(x.flatten(2).transpose(1, 2))  # (N, H_p*W_p, C)
        prefix = torch.zeros((n, 1 + self.num_register_tokens, c), device=patches.device, dtype=patches.dtype)
        last_hidden = torch.cat([prefix, patches], dim=1)
        return type("_StubOut", (), {"last_hidden_state": last_hidden})()


class VFIOfflineDINOv3Teacher:
    """
    Non-`nn.Module` offline frozen `DINOv3-ViT-B/16` dense patch feature teacher.

    Loads `facebook/dinov3-vitb16-pretrain-lvd1689m` strictly offline via `transformers.AutoModel`
    (verified native support on remote `transformers >= 4.56`, e.g. `5.24.1`), applies exact ImageNet
    normalization, dynamically strips `1 + num_register_tokens` prefix tokens, verifies spatial grid
    `(H // patch_size, W // patch_size)`, and computes L2-normalized patch MSE (`1 - cos_sim`).
    """

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model_path: Optional[str] = None,
        allow_random_init_for_test: bool = False,
    ):
        self.model_path = model_path
        self.allow_random_init_for_test = bool(allow_random_init_for_test)
        self._model: Optional[nn.Module] = None
        self._device: Optional[torch.device] = None
        self._dtype: torch.dtype = torch.float32
        self._patch_size: int = 16
        self._num_prefix_tokens: int = 5

    def _ensure_loaded(self, device: torch.device) -> nn.Module:
        if self._model is not None:
            if self._device != device:
                self._model.to(device=device, dtype=self._dtype)
                self._device = device
            return self._model

        resolved_path = self.model_path or os.environ.get("VFI_DINOV3_MODEL_PATH")
        use_bf16 = (device.type == "cuda")

        if resolved_path and os.path.isdir(resolved_path):
            from transformers import AutoModel

            target_dtype = torch.bfloat16 if use_bf16 else torch.float32
            try:
                model = AutoModel.from_pretrained(
                    resolved_path,
                    local_files_only=True,
                    dtype=target_dtype,
                )
            except TypeError:
                model = AutoModel.from_pretrained(
                    resolved_path,
                    local_files_only=True,
                    torch_dtype=target_dtype,
                )
            self._dtype = target_dtype
        elif self.allow_random_init_for_test:
            self._dtype = torch.float32
            model = _ToyDINOv3StubForTest(patch_size=16, embed_dim=64, num_registers=4)
        else:
            raise FileNotFoundError(
                f"Offline DINOv3 model directory not found: `{resolved_path}`. "
                "Provide `--vfi_dinov3_model_path /path/to/dinov3-vitb16-pretrain-lvd1689m`."
            )

        model = model.to(device=device, dtype=self._dtype).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        cfg = getattr(model, "config", None)
        self._patch_size = int(getattr(cfg, "patch_size", 16))
        num_reg = int(getattr(cfg, "num_register_tokens", 4))
        self._num_prefix_tokens = 1 + max(0, num_reg)
        self._model = model
        self._device = device
        return model

    def _extract_unit_patches(self, rgb_m11: torch.Tensor) -> torch.Tensor:
        """
        Args:
          rgb_m11: `(N, 3, H, W)` in `[-1, 1]`.
        Returns:
          Unit-L2-normalized patch grid `(N, H_p, W_p, C)` in float32.
        """
        model = self._ensure_loaded(rgb_m11.device)
        n, _, h, w = rgb_m11.shape
        ps = self._patch_size
        if h % ps != 0 or w % ps != 0:
            raise ValueError(
                f"DINOv3 input spatial dims ({h}, {w}) must be divisible by patch_size={ps}."
            )
        hp, wp = h // ps, w // ps

        mean = torch.tensor(self.IMAGENET_MEAN, device=rgb_m11.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(self.IMAGENET_STD, device=rgb_m11.device, dtype=torch.float32).view(1, 3, 1, 1)
        x_01 = (rgb_m11.float() + 1.0) * 0.5
        pixel_values = ((x_01 - mean) / std).to(dtype=self._dtype)

        out = model(pixel_values=pixel_values)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if hidden.ndim != 3:
            raise ValueError(f"Expected 3D DINOv3 hidden state (N, L, C), got shape={tuple(hidden.shape)}.")

        expected_patches = hp * wp
        if hidden.shape[1] == expected_patches + self._num_prefix_tokens:
            patch_tokens = hidden[:, self._num_prefix_tokens :, :]
        elif hidden.shape[1] == expected_patches + 1:
            patch_tokens = hidden[:, 1:, :]
        elif hidden.shape[1] == expected_patches:
            patch_tokens = hidden
        else:
            raise ValueError(
                f"DINOv3 token count mismatch: got L={hidden.shape[1]}, expected {expected_patches} patches "
                f"(+ {self._num_prefix_tokens} prefix tokens) for ({h}x{w}, patch_size={ps})."
            )

        patch_f32 = F.normalize(patch_tokens.float(), p=2, dim=-1, eps=1e-6)
        return patch_f32.reshape(n, hp, wp, patch_f32.shape[-1])

    def compute_roi_mse_loss(
        self,
        pred_m11: torch.Tensor,    # (N, 3, H, W) in [-1, 1], differentiable
        gt_m11: torch.Tensor,      # (N, 3, H, W) in [-1, 1]
        roi_map_2d: torch.Tensor,  # (N, 1, h_r, w_r) positive unnormalized Motion-RoI weights
    ) -> torch.Tensor:
        """
        Compute Motion-RoI weighted L2-normalized dense patch MSE:
          `0.5 * ||f_pred(p) - f_gt(p)||_2^2 = 1 - cos(f_pred(p), f_gt(p))` in `[0, 2]`.
        """
        f_pred = self._extract_unit_patches(pred_m11)
        with torch.no_grad():
            f_gt = self._extract_unit_patches(gt_m11.detach())

        hp, wp = int(f_pred.shape[1]), int(f_pred.shape[2])
        # Exact 0.5 * ||u - v||^2 for unit vectors = 1 - cos(u, v) >= 0
        patch_mse = 0.5 * ((f_pred - f_gt) ** 2).sum(dim=-1)  # (N, H_p, W_p)

        w_d = roi_map_2d.detach().float()
        if w_d.shape[-2] != hp or w_d.shape[-1] != wp:
            w_d = F.interpolate(w_d, size=(hp, wp), mode="bilinear", align_corners=False)
        w_d = w_d[:, 0]  # (N, H_p, W_p)
        w_d = w_d / w_d.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        return (patch_mse * w_d).sum(dim=(1, 2)).mean()


def _jet_colormap_rgb_uint8(val_01: np.ndarray) -> np.ndarray:
    """Pure-NumPy blue->cyan->yellow->red heatmap for `(H, W)` float array in `[0, 1]`."""
    v = np.clip(val_01.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


@torch.no_grad()
def save_roi_debug_comparison_grid(
    out_path: str,
    gt_slot_m11: torch.Tensor,    # (3, 4, H, W) in [-1, 1]
    pred_slot_m11: torch.Tensor,  # (3, 4, H, W) in [-1, 1]
    roi_map_2d: torch.Tensor,     # (1, h_r, w_r) in [0, 1] (pre-bg-floor motion intensity)
    *,
    header_text: str,
    slot_idx: int,
    vfi_stride: int = 4,
) -> str:
    """
    Atomically write a 4-row x 4-col visual comparison PNG for all 4 frames of causal slot `k*`:
      Columns: [ GT | Decoded Pred (z0_hat) | |Pred - GT| x3 | GT + Motion-RoI Heatmap ]
      Rows:    frames `4k*-3, 4k*-2, 4k*-1` ([INTERP]) and `4k*` ([KEY]).
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    gt_f = gt_slot_m11.detach().float().cpu()
    pr_f = pred_slot_m11.detach().float().cpu()
    t_len, h, w = int(gt_f.shape[1]), int(gt_f.shape[2]), int(gt_f.shape[3])

    roi_up = F.interpolate(
        roi_map_2d.detach().float().cpu().unsqueeze(0),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )[0, 0].clamp(0.0, 1.0).numpy()
    heat_rgb = _jet_colormap_rgb_uint8(roi_up)  # (H, W, 3) in [0, 1]

    banner_h = 34
    col_header_h = 24
    pad = 4
    grid_w = 4 * w + 3 * pad
    grid_h = banner_h + col_header_h + t_len * h + max(0, t_len - 1) * pad
    canvas = Image.new("RGB", (grid_w, grid_h), color=(20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    draw.text((8, 8), header_text, fill=(245, 245, 245))
    col_titles = ("GT (Target Slot)", "Decoded Pred (z0_hat)", "|Pred - GT| x3", "GT + Motion-RoI Heatmap")
    for ci, title in enumerate(col_titles):
        draw.text((ci * (w + pad) + 8, banner_h + 4), title, fill=(210, 230, 255))

    base_frame_idx = vfi_stride * int(slot_idx) - (vfi_stride - 1)
    for ti in range(t_len):
        gt_01 = ((gt_f[:, ti].clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).numpy()
        pr_01 = ((pr_f[:, ti].clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).numpy()
        diff_01 = np.clip(np.abs(pr_01 - gt_01) * 3.0, 0.0, 1.0)
        overlay_01 = np.clip(0.58 * gt_01 + 0.42 * heat_rgb, 0.0, 1.0)

        row_y = banner_h + col_header_h + ti * (h + pad)
        for ci, arr in enumerate((gt_01, pr_01, diff_01, overlay_01)):
            img_u8 = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
            canvas.paste(Image.fromarray(img_u8, mode="RGB"), (ci * (w + pad), row_y))

        tag = "KEY" if (ti == t_len - 1) else "INTERP"
        lbl = f"f{base_frame_idx + ti:02d} [{tag}]"
        draw.rectangle((4, row_y + 4, 96, row_y + 22), fill=(0, 0, 0))
        draw.text((8, row_y + 6), lbl, fill=(255, 230, 120) if tag == "INTERP" else (140, 255, 160))

    tmp_path = out_path + ".tmp.png"
    canvas.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)
    return out_path


def compute_wan_midpoint_sigma(sigma_t: torch.Tensor, shift: float = 5.0) -> torch.Tensor:
    """
    Exact analytic midpoint in Wan shifted Flow Matching schedule (`sigma(u) = s*u / (1 + (s-1)*u)`).
    For uniform progress `u_mid = 0.5 * u_t`:
        `sigma_u(sigma_t) = s * sigma_t / (2*s - (s - 1) * sigma_t)`
    At `s = 5.0`: `sigma_u = 5 * sigma_t / (10 - 4 * sigma_t)`, guaranteeing `sigma_u / sigma_t in [0.5, 2/3]`
    across all `sigma_t in (0, 0.625]` with zero grid-snapping degeneracy.
    """
    s = float(shift)
    denom = torch.clamp(2.0 * s - (s - 1.0) * sigma_t.float(), min=1e-6)
    return (s * sigma_t.float()) / denom


def compute_roi_jacobian_weight(
    sigma_t: torch.Tensor,
    *,
    mode: str = "bounded_inv_sigma2",
    gate_sigma: float = 0.625,
    sigma_floor: float = 0.20,
) -> torch.Tensor:
    """
    Bounded inverse-sigma Jacobian compensation balancing `dz0_hat / dv_theta = -sigma_t * I`
    against `v-pred` Flow Matching gradients (`STREAMINGSWAP` Sec. 3.1 Eqs. 6-7).
    """
    m = str(mode).strip().lower()
    if m == "none":
        return torch.ones((), device=sigma_t.device, dtype=torch.float32)
    eff_sig = torch.clamp(sigma_t.float().reshape(()), min=float(sigma_floor))
    ratio = float(gate_sigma) / eff_sig
    if m == "bounded_inv_sigma":
        return ratio
    if m == "bounded_inv_sigma2":
        return ratio * ratio
    raise ValueError(f"Unsupported `roi_jacobian_mode='{mode}'`. Choose from {VFI_ROI_JACOBIAN_MODES}.")


def _lazy_extract_slot_gt_rgb(
    pipe,
    raw_input_video: Any,
    gt_video_tensor: Optional[torch.Tensor],
    target_slots: torch.Tensor,
    vfi_stride: int,
    device: torch.device,
    gt_keyframes_only: bool = False,
) -> torch.Tensor:
    """
    Lazily convert ONLY the 4 target slot RGB frames `[4*k*-3 .. 4*k*]` per sample into
    `(B, 3, 4, H, W)` float32 in `[-1, 1]`, avoiding full 65-frame PIL->GPU conversion.
    """
    b = int(target_slots.shape[0])
    stride = max(1, int(vfi_stride))
    if stride != 4:
        raise ValueError(f"Single-slot causal decoding currently assumes `vfi_stride == 4`, got {stride}.")

    # Case 1: full (non-subsampled) GT tensor already on device (e.g. unit test or struct_residual mode).
    # CRITICAL: NEVER slice `gt_video_tensor` when `gt_keyframes_only=True` (17 keyframes != frames 0..16!).
    if (
        (not gt_keyframes_only)
        and gt_video_tensor is not None
        and gt_video_tensor.ndim == 5
        and gt_video_tensor.shape[2] >= int(target_slots.max().item()) * 4 + 1
    ):
        slices = []
        for bi in range(b):
            k_star = int(target_slots[bi].item())
            f_start = 4 * k_star - 3
            slices.append(gt_video_tensor[bi : bi + 1, :, f_start : f_start + 4].to(device=device, dtype=torch.float32))
        return torch.cat(slices, dim=0)

    # Case 2: raw PIL list (or batch of PIL lists) lazily sliced for just the 4 frames of slot k*
    if raw_input_video is None:
        raise ValueError(
            "Decoded Motion-RoI supervision requires raw 65-frame `input_video` (or full GT tensor), "
            "which is unavailable in pre-encoded `.pth` (`sft:train`) caches. Train from raw video (`--task sft`)."
        )

    if isinstance(raw_input_video, torch.Tensor):
        slices = []
        for bi in range(b):
            k_star = int(target_slots[bi].item())
            f_start = 4 * k_star - 3
            slices.append(raw_input_video[bi : bi + 1, :, f_start : f_start + 4].to(device=device, dtype=torch.float32))
        return torch.cat(slices, dim=0)

    if isinstance(raw_input_video, (list, tuple)) and len(raw_input_video) > 0:
        # Handle single sample `list[PIL]` (B=1) vs batched `list[list[PIL]]`
        is_batched_lists = isinstance(raw_input_video[0], (list, tuple))
        slices = []
        for bi in range(b):
            vid_b = raw_input_video[bi] if is_batched_lists else raw_input_video
            k_star = int(target_slots[bi].item())
            f_start = 4 * k_star - 3
            f_end = f_start + 4
            if len(vid_b) < f_end:
                raise ValueError(
                    f"Raw input video has only {len(vid_b)} frames, cannot slice causal slot k*={k_star} "
                    f"[{f_start}:{f_end}]."
                )
            slot_frames = vid_b[f_start:f_end]
            t_b = pipe.preprocess_video(slot_frames, torch_dtype=torch.float32, device=device)
            slices.append(t_b)
        return torch.cat(slices, dim=0)

    raise TypeError(f"Unsupported `raw_input_video` type for lazy slot extraction: {type(raw_input_video)}.")


class VFIAlignedMotionRoIAuxLoss:
    """
    Stage-2 `aux_hook` computing:
      - Motion-RoI Pixel MSE
      - Motion-RoI Spatially-Aligned LPIPS (`alex` / `vgg`)
      - Motion-RoI Spatially-Aligned DINOv3 MSE (L2-normalized patch space)
    on the 3 pure interpolated frames `[:3]` (or all 4 frames if `roi_supervise_keyframe=True`)
    of the Top-1 high-motion causal slot `k*`.

    Intentionally NOT a `torch.nn.Module`: holds frozen LPIPS and DINOv3 teachers as plain Python
    attributes so DeepSpeed / DDP / `ModelLogger` never track or serialize teacher weights.
    """

    def __init__(
        self,
        config,
        lpips_teacher: Optional[VFIOfflineDifferentiableLPIPS] = None,
        dinov3_teacher: Optional[VFIOfflineDINOv3Teacher] = None,
    ):
        self.config = config
        self.lpips_teacher: Optional[VFIOfflineDifferentiableLPIPS] = None
        self.dinov3_teacher: Optional[VFIOfflineDINOv3Teacher] = None

        if float(config.lambda_roi_lpips) > 0.0:
            self.lpips_teacher = lpips_teacher or VFIOfflineDifferentiableLPIPS(
                net=config.roi_lpips_net,
                metric_weights_dir=config.metric_weights_dir,
                allow_random_init_for_test=config.allow_random_roi_teachers_for_test,
            )
        if float(config.lambda_roi_dino) > 0.0:
            self.dinov3_teacher = dinov3_teacher or VFIOfflineDINOv3Teacher(
                model_path=config.dinov3_model_path,
                allow_random_init_for_test=config.allow_random_roi_teachers_for_test,
            )

        self.is_main_process: bool = True
        self._vis_save_count: int = 0
        self._call_counter: int = 0

    def configure_runtime(self, *, is_main_process: bool = True) -> None:
        self.is_main_process = bool(is_main_process)

    def _zero_metrics(self, device: torch.device) -> dict[str, torch.Tensor]:
        z = torch.zeros((), device=device, dtype=torch.float32)
        metrics = {k: z for k in VFI_ROI_LOSS_METRIC_KEYS}
        if bool(getattr(self.config, "roi_log_grad_norms", False)):
            for gk in VFI_ROI_GRAD_METRIC_KEYS:
                metrics[gk] = z
        return metrics

    def __call__(
        self,
        *,
        pipe,
        inputs: dict,
        noise_pred: torch.Tensor,
        training_target: torch.Tensor,
        timestep: torch.Tensor,
        sigma: torch.Tensor,
        w_sched: torch.Tensor,
        w_lat: Optional[torch.Tensor],
        m_lat_norm: Optional[torch.Tensor],
        gt_video_tensor: Optional[torch.Tensor],
        gate_hit: Optional[bool] = None,
        raw_input_video: Any = None,
        gt_keyframes_only: bool = False,
        has_first_frame: bool = False,
        loss_fm: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], dict[str, torch.Tensor]]:
        self._call_counter += 1
        dev = noise_pred.device
        cfg = self.config

        if gate_hit is None:
            gate_hit = bool(float(sigma.item()) <= float(cfg.roi_gate_sigma) + 1e-6)
        if not gate_hit:
            return None, self._zero_metrics(dev)

        # 1) Motion intensity map `m_eff` (B, 1, T_lat, h, w) in [0, 1]
        z_t_full = inputs["latents"]
        b, _, t_lat, h_lat, w_lat_dim = z_t_full.shape
        if m_lat_norm is not None:
            m_eff = torch.clamp(m_lat_norm.detach().to(device=dev, dtype=torch.float32), 0.0, 1.0)
        else:
            m_eff = torch.zeros((b, 1, t_lat, h_lat, w_lat_dim), device=dev, dtype=torch.float32)

        # Avoid importing circularly at top-level: import selector lazily from vfi_loss
        from examples.wanvideo.vfi.vfi_loss import select_top_tail_motion_window

        k_star, _ = select_top_tail_motion_window(
            m_eff,
            window_chunks=1,
            tail_frac=float(cfg.roi_tail_frac),
            min_start=1,
        )  # (B,) in [1, T_lat - 1]

        # 2) Lazily preprocess ONLY the 4 frames of target slot k*
        vfi_stride = int(inputs.get("vfi_stride", 4))
        gt_slot_rgb = _lazy_extract_slot_gt_rgb(
            pipe=pipe,
            raw_input_video=raw_input_video,
            gt_video_tensor=gt_video_tensor,
            target_slots=k_star,
            vfi_stride=vfi_stride,
            device=dev,
            gt_keyframes_only=gt_keyframes_only,
        )  # (B, 3, 4, H, W) float32 in [-1, 1]

        # 3) Reconstruct clean endpoint latent `z0_hat_full` (1-step or analytic Wan-midpoint 2-substep Rollout)
        sigma_f = sigma.to(device=dev, dtype=torch.float32).reshape(())
        sigma_u_val: Optional[float] = None

        if cfg.roi_endpoint_mode == "1step":
            if has_first_frame:
                z0_tail = z_t_full[:, :, 1:].float() - sigma_f * noise_pred.float()
                z0_hat_full = torch.cat([inputs["first_frame_latents"].float(), z0_tail], dim=2)
            else:
                z0_hat_full = z_t_full.float() - sigma_f * noise_pred.float()
        elif cfg.roi_endpoint_mode == "2step_midpoint":
            shift_val = float(getattr(cfg, "train_sigma_shift", None) or getattr(pipe.scheduler, "shift", 5.0))
            sigma_u = compute_wan_midpoint_sigma(sigma_f, shift=shift_val)
            sigma_u_val = float(sigma_u.item())
            num_train_ts = float(getattr(pipe.scheduler, "num_train_timesteps", 1000))
            t_u = (sigma_u * num_train_ts).reshape(1).to(device=dev, dtype=pipe.torch_dtype)

            if has_first_frame:
                zu_tail = z_t_full[:, :, 1:].float() + (sigma_u - sigma_f) * noise_pred.float()
                zu_full = torch.cat([inputs["first_frame_latents"].float(), zu_tail], dim=2)
            else:
                zu_full = z_t_full.float() + (sigma_u - sigma_f) * noise_pred.float()

            models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
            dit_kwargs = {
                k: v
                for k, v in inputs.items()
                if k not in ("latents", "timestep", "vfi_raw_input_video", "vfi_gt_video_tensor", "vfi_gt_keyframes_only")
            }
            vu1_raw = pipe.model_fn(
                **models,
                **dit_kwargs,
                latents=zu_full.to(dtype=pipe.torch_dtype),
                timestep=t_u,
            )
            vu1_eff = vu1_raw[:, :, 1:] if has_first_frame else vu1_raw
            if has_first_frame:
                z0_tail = zu_full[:, :, 1:].float() - sigma_u * vu1_eff.float()
                z0_hat_full = torch.cat([inputs["first_frame_latents"].float(), z0_tail], dim=2)
            else:
                z0_hat_full = zu_full.float() - sigma_u * vu1_eff.float()
        else:
            raise ValueError(f"Unsupported `roi_endpoint_mode='{cfg.roi_endpoint_mode}'`.")

        # 4) State-machine-safe single-slot causal VAE decode -> (B, 3, 4, H, W) float32 in [-1, 1]
        pred_slot_rgb = decode_wan_vae_single_slot_functional(
            vae=pipe.vae,
            z_lat=z0_hat_full,
            target_slots=k_star,
            warmup_slots=int(cfg.roi_vae_warmup_slots),
            grad_ckpt=bool(cfg.roi_vae_grad_checkpoint),
        )

        # 5) Slice supervised frames (default: 3 pure interpolated frames `[:3]`; optional all 4)
        n_sup = 4 if bool(cfg.roi_supervise_keyframe) else 3
        pred_sup = pred_slot_rgb[:, :, :n_sup]  # (B, 3, n_sup, H, W)
        gt_sup = gt_slot_rgb[:, :, :n_sup]      # (B, 3, n_sup, H, W)
        h_px, w_px = int(pred_sup.shape[-2]), int(pred_sup.shape[-1])

        # Flatten (B, n_sup) -> N for 2D perceptual/DINOv3 teachers
        pred_2d = pred_sup.permute(0, 2, 1, 3, 4).reshape(b * n_sup, 3, h_px, w_px)
        gt_2d = gt_sup.permute(0, 2, 1, 3, 4).reshape(b * n_sup, 3, h_px, w_px)

        # Gather per-sample 2D Motion-RoI map at slot k* and apply anti-dilution floor `eps_bg`
        roi_raw_list = []
        for bi in range(b):
            ki = int(k_star[bi].item())
            roi_raw_list.append(m_eff[bi : bi + 1, :, ki])  # (1, 1, h_lat, w_lat)
        roi_raw_b = torch.cat(roi_raw_list, dim=0)  # (B, 1, h_lat, w_lat) in [0, 1]
        roi_pos_b = roi_raw_b + float(cfg.roi_bg_floor)
        roi_pos_2d = (
            roi_pos_b.unsqueeze(1)
            .expand(b, n_sup, 1, h_lat, w_lat_dim)
            .reshape(b * n_sup, 1, h_lat, w_lat_dim)
        )

        zero = torch.zeros((), device=dev, dtype=torch.float32)

        # 6a) Motion-RoI Pixel MSE
        if float(cfg.lambda_roi_pix) > 0.0:
            w_pix = F.interpolate(roi_pos_2d.detach(), size=(h_px, w_px), mode="bilinear", align_corners=False)
            w_pix = w_pix / w_pix.sum(dim=(2, 3), keepdim=True).clamp(min=1e-8)
            pix_sq = ((pred_2d - gt_2d.detach()) ** 2).mean(dim=1, keepdim=True)  # (N, 1, H, W)
            loss_pix = (pix_sq * w_pix).sum(dim=(1, 2, 3)).mean()
        else:
            loss_pix = zero

        # 6b) Motion-RoI Spatially-Aligned LPIPS
        if float(cfg.lambda_roi_lpips) > 0.0 and self.lpips_teacher is not None:
            loss_lpips = self.lpips_teacher.compute_roi_loss(pred_2d, gt_2d, roi_pos_2d)
        else:
            loss_lpips = zero

        # 6c) Motion-RoI Spatially-Aligned DINOv3 MSE (unit-L2 patch space)
        if float(cfg.lambda_roi_dino) > 0.0 and self.dinov3_teacher is not None:
            loss_dino = self.dinov3_teacher.compute_roi_mse_loss(pred_2d, gt_2d, roi_pos_2d)
        else:
            loss_dino = zero

        # 7) Bounded inverse-sigma Jacobian scale balancing
        w_jac = compute_roi_jacobian_weight(
            sigma_f,
            mode=cfg.roi_jacobian_mode,
            gate_sigma=float(cfg.roi_gate_sigma),
            sigma_floor=float(cfg.roi_jacobian_sigma_floor),
        )
        weighted_pix = w_jac * float(cfg.lambda_roi_pix) * loss_pix
        weighted_lpips = w_jac * float(cfg.lambda_roi_lpips) * loss_lpips
        weighted_dino = w_jac * float(cfg.lambda_roi_dino) * loss_dino
        aux_total = weighted_pix + weighted_lpips + weighted_dino

        # 8) Optional smoke gradient-norm ratio diagnostic (zero DiT backward, DeepSpeed-checkpoint-safe!)
        #    Differentiates w.r.t. `z0_hat_full` (stopping strictly before DiT) and applies the exact
        #    chain-rule Jacobian scale (`sigma_t` for 1step; `sqrt(sigma_u^2 + (sigma_t - sigma_u)^2)`
        #    for 2step_midpoint direct DiT head entry).
        grad_metrics: dict[str, torch.Tensor] = {}
        if bool(getattr(cfg, "roi_log_grad_norms", False)):
            if loss_fm is not None and loss_fm.requires_grad and noise_pred.requires_grad and z0_hat_full.requires_grad:
                g_fm = torch.autograd.grad(loss_fm, noise_pred, retain_graph=True, allow_unused=True)[0]
                fm_norm = float(g_fm.detach().float().norm().item()) if g_fm is not None else 0.0
                sig_val_f = float(sigma_f.item())
                if sigma_u_val is None:
                    head_jac_scale = sig_val_f
                else:
                    head_jac_scale = math.hypot(sigma_u_val, sig_val_f - sigma_u_val)

                for key_g, term_g, lam_g in (
                    ("roi_grad_ratio_pix", weighted_pix, float(cfg.lambda_roi_pix)),
                    ("roi_grad_ratio_lpips", weighted_lpips, float(cfg.lambda_roi_lpips)),
                    ("roi_grad_ratio_dino", weighted_dino, float(cfg.lambda_roi_dino)),
                ):
                    if lam_g > 0.0 and term_g.requires_grad:
                        g_z0 = torch.autograd.grad(term_g, z0_hat_full, retain_graph=True, allow_unused=True)[0]
                        if g_z0 is not None:
                            g_eff = g_z0[:, :, 1:] if has_first_frame else g_z0
                            gn = head_jac_scale * float(g_eff.detach().float().norm().item())
                        else:
                            gn = 0.0
                        ratio_val = gn / max(fm_norm, 1e-12)
                        grad_metrics[key_g] = torch.tensor(ratio_val, device=dev, dtype=torch.float32)
                    else:
                        grad_metrics[key_g] = zero

                if self.is_main_process:
                    print(
                        f"[VFI RoI Smoke Grad] call={self._call_counter} | slot={int(k_star[0].item())} | "
                        f"sigma={float(sigma_f.item()):.3f} | jac_w={float(w_jac.item()):.2f} | "
                        f"raw(pix={float(loss_pix.item()):.4f}, lpips={float(loss_lpips.item()):.4f}, dino={float(loss_dino.item()):.4f}) | "
                        f"grad_ratio_vs_fm(pix={float(grad_metrics['roi_grad_ratio_pix'].item()):.3f}, "
                        f"lpips={float(grad_metrics['roi_grad_ratio_lpips'].item()):.3f}, "
                        f"dino={float(grad_metrics['roi_grad_ratio_dino'].item()):.3f})",
                        flush=True,
                    )
            else:
                for gk in VFI_ROI_GRAD_METRIC_KEYS:
                    grad_metrics[gk] = zero

        # 9) Optional Rank-0 smoke visual comparison export (all 4 frames of target slot k*)
        vis_dir = getattr(cfg, "roi_debug_vis_dir", None)
        max_saves = int(getattr(cfg, "roi_debug_vis_max_saves", 8))
        if vis_dir and self.is_main_process and self._vis_save_count < max_saves:
            self._vis_save_count += 1
            k0 = int(k_star[0].item())
            sig_val = float(sigma_f.item())
            fname = f"roi_vis_{self._vis_save_count:03d}_call{self._call_counter:04d}_slot{k0:02d}_sig{sig_val:.3f}.png"
            out_png = os.path.join(os.path.abspath(vis_dir), fname)
            hdr = (
                f"call={self._call_counter} | slot k*={k0} (f{4*k0-3:02d}..f{4*k0:02d}) | "
                f"sigma={sig_val:.3f} | {cfg.roi_endpoint_mode} | jac_w={float(w_jac.item()):.2f} | "
                f"pix={float(loss_pix.item()):.4f} lpips={float(loss_lpips.item()):.4f} dino={float(loss_dino.item()):.4f}"
            )
            save_roi_debug_comparison_grid(
                out_png,
                gt_slot_m11=gt_slot_rgb[0],
                pred_slot_m11=pred_slot_rgb[0],
                roi_map_2d=roi_raw_b[0],
                header_text=hdr,
                slot_idx=k0,
                vfi_stride=vfi_stride,
            )

        metrics: dict[str, torch.Tensor] = {
            "roi_pix": loss_pix.detach().float(),
            "roi_lpips": loss_lpips.detach().float(),
            "roi_dino": loss_dino.detach().float(),
            "roi_total": aux_total.detach().float(),
            "roi_gate_hit": torch.ones((), device=dev, dtype=torch.float32),
            "roi_jac_w": w_jac.detach().float(),
        }
        metrics.update(grad_metrics)
        return aux_total, metrics
