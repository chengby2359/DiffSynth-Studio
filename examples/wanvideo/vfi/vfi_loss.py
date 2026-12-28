"""
Stage-1 Modular Motion-Focused VFI Loss Engine & Reserved Timestep/Shift Interface.

All training-only loss logic for complex/fast-motion Video Frame Interpolation (VFI) lives
here under `examples/wanvideo/vfi/` with zero modifications to `diffsynth/` core and zero
inference-time overhead.

Core capabilities:
  1. `VFILossConfig`: Strictly validated configuration covering:
       - Motion weight sources:
           * `flow_pwc` (default in `vfi_motion`): Frozen PurePyTorchPWCNet over adjacent
             keyframe pairs + 2-pass trimmed affine camera stripping (`remove_affine_camera_flow`)
             + forward/backward occlusion + 3-point trajectory splatting onto latent grid.
           * `flow_sea_raft`: Frozen offline SEA-RAFT (`iters=4`) + affine camera stripping +
             Mixture-of-Laplace uncertainty + trajectory splatting.
           * `struct_residual`: Illumination-invariant zero-weight proxy using frame-mean-removed
             luminance + 3x3 Sobel spatial gradient residual vs linear keyframe interpolation and
             adjacent-frame structural difference.
           * `ltd`: Pure latent-space sliding-window temporal discrepancy (arXiv:2601.20504),
             compatible with `sft:train` pre-encoded `.pth` caches.
           * `none`: Unweighted FM (used for pure temporal-difference ablation `P1-2`).
       - Physical-scale `log1p` saturation normalization (invariant to 2%-area small fast targets
         and naturally `W = 1.0` on static clips) + `bounded_upper` mean normalization.
       - Optional latent velocity temporal-difference regularization (`lambda_temp_lat`,
         `lambda_temp_lat_2nd`), default `0.0` for strict single-factor ablations.
       - Reserved training timestep / sigma-shift interface (`train_sigma_shift`,
         `timestep_sampling`, `logit_normal_mean/std`, `disable_bell_weight`), default 100%
         bit-exact to native Wan `shift=5.0` uniform sampling.
  2. `VFIOfflineFlowMotionEstimator`: Non-`nn.Module` lazy wrapper around frozen optical flow
     models so DeepSpeed / DDP / `export_trainable_state_dict` never track or export flow weights.
  3. `select_top_tail_motion_window`: Top-5% spatial tail-mean window selector preventing small
     high-speed targets from being drowned out by mild global camera sway (ready for Stage 2).
  4. `VFILossEngine`: Unified loss execution returning `(loss_total, detached_gpu_metrics)`.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.models.wan_video_vfi import pre_interpolate_vfi_pixel
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    VFIMotionComplexityScorer,
    _sobel_3x3_valid,
    _warp_flow_field,
    extract_sea_raft_uncertainty_heatmap,
    remove_affine_camera_flow,
)
from examples.wanvideo.vfi.vfi_roi_loss import (
    VFI_ROI_ENDPOINT_MODES,
    VFI_ROI_GRAD_METRIC_KEYS,
    VFI_ROI_JACOBIAN_MODES,
    VFI_ROI_LOSS_METRIC_KEYS,
    VFI_ROI_LPIPS_NETS,
    RankSynchronizedStratifiedGate,
    VFIAlignedMotionRoIAuxLoss,
)

VFI_LOSS_MODES = ("standard", "vfi_motion")
VFI_MOTION_WEIGHT_SOURCES = ("none", "flow_pwc", "flow_sea_raft", "struct_residual", "ltd")
VFI_MOTION_MEAN_NORM_MODES = ("bounded_upper", "exact_mean", "none")
VFI_TIMESTEP_SAMPLING_MODES = ("uniform", "logit_normal")

VFI_LOSS_METRIC_KEYS = (
    "fm",
    "temp_lat",
    "temp_lat_2nd",
    "sigma",
    "motion_w_mean",
    "motion_w_p95",
    "motion_w_max",
    "motion_top5_ratio",
)


@dataclass
class VFILossConfig:
    """Validated Stage-1 VFI loss & reserved training timestep configuration."""

    loss_mode: str = "standard"

    # Motion weighting
    motion_weight_source: str = "flow_pwc"
    motion_alpha: float = 1.5
    motion_flow_fg_ratio: float = 0.7
    motion_flow_occ_weight: float = 0.3
    motion_flow_scale_diag: float = 0.015
    motion_flow_cap_diag: float = 0.08
    motion_flow_proxy_size: tuple[int, int] = (240, 416)
    motion_dilate_kernel: int = 3
    motion_mean_norm_mode: str = "bounded_upper"

    # Struct-residual & LTD proxy parameters
    struct_interp_ratio: float = 0.7
    struct_scale: float = 0.15
    struct_cap: float = 0.60
    ltd_window_size: int = 3
    ltd_scale: float = 0.35
    ltd_cap: float = 1.60

    # Offline flow weight resolution
    metric_weights_dir: Optional[str] = None
    sea_raft_repo_dir: Optional[str] = None
    sea_raft_ckpt_path: Optional[str] = None
    sea_raft_cfg: Optional[str] = None
    sea_raft_iters: int = 4
    allow_random_flow_init_for_test: bool = False

    # Optional latent velocity temporal-difference (default 0.0 -> strictly decoupled from motion weighting)
    lambda_temp_lat: float = 0.0
    lambda_temp_lat_2nd: float = 0.0

    # Reserved training timestep / shift interface (default zero change vs native Wan shift=5.0 uniform)
    train_sigma_shift: Optional[float] = None
    timestep_sampling: str = "uniform"
    logit_normal_mean: float = 0.0
    logit_normal_std: float = 1.0
    disable_bell_weight: bool = False

    # Stage-2 Decoded Motion-RoI Perceptual & Semantic Supervision (default all 0.0 -> strictly off)
    lambda_roi_pix: float = 0.0
    lambda_roi_lpips: float = 0.0
    lambda_roi_dino: float = 0.0
    roi_lpips_net: str = "alex"
    dinov3_model_path: Optional[str] = None
    allow_random_roi_teachers_for_test: bool = False
    roi_gate_sigma: float = 0.625
    roi_sync_stratified_gate: bool = True
    roi_endpoint_mode: str = "1step"
    roi_vae_warmup_slots: int = 3
    roi_vae_grad_checkpoint: bool = True
    roi_supervise_keyframe: bool = False
    roi_bg_floor: float = 0.05
    roi_tail_frac: float = 0.05
    roi_jacobian_mode: str = "bounded_inv_sigma2"
    roi_jacobian_sigma_floor: float = 0.20
    roi_log_grad_norms: bool = False
    roi_debug_vis_dir: Optional[str] = None
    roi_debug_vis_max_saves: int = 8

    def __post_init__(self) -> None:
        self.loss_mode = str(self.loss_mode).strip().lower()
        self.motion_weight_source = str(self.motion_weight_source).strip().lower()
        self.motion_mean_norm_mode = str(self.motion_mean_norm_mode).strip().lower()
        self.timestep_sampling = str(self.timestep_sampling).strip().lower()
        self.roi_lpips_net = str(self.roi_lpips_net).strip().lower()
        self.roi_endpoint_mode = str(self.roi_endpoint_mode).strip().lower()
        self.roi_jacobian_mode = str(self.roi_jacobian_mode).strip().lower()
        self.motion_flow_proxy_size = (
            int(self.motion_flow_proxy_size[0]),
            int(self.motion_flow_proxy_size[1]),
        )

        if self.loss_mode not in VFI_LOSS_MODES:
            raise ValueError(f"Unsupported `loss_mode='{self.loss_mode}'`. Choose from {VFI_LOSS_MODES}.")
        if self.motion_weight_source not in VFI_MOTION_WEIGHT_SOURCES:
            raise ValueError(
                f"Unsupported `motion_weight_source='{self.motion_weight_source}'`. "
                f"Choose from {VFI_MOTION_WEIGHT_SOURCES}."
            )
        if self.motion_mean_norm_mode not in VFI_MOTION_MEAN_NORM_MODES:
            raise ValueError(
                f"Unsupported `motion_mean_norm_mode='{self.motion_mean_norm_mode}'`. "
                f"Choose from {VFI_MOTION_MEAN_NORM_MODES}."
            )
        if self.timestep_sampling not in VFI_TIMESTEP_SAMPLING_MODES:
            raise ValueError(
                f"Unsupported `timestep_sampling='{self.timestep_sampling}'`. "
                f"Choose from {VFI_TIMESTEP_SAMPLING_MODES}."
            )
        if float(self.motion_alpha) < 0.0:
            raise ValueError(f"`motion_alpha` must be >= 0, got {self.motion_alpha}.")
        if not (0.0 <= float(self.motion_flow_fg_ratio) <= 1.0):
            raise ValueError(f"`motion_flow_fg_ratio` must be in [0, 1], got {self.motion_flow_fg_ratio}.")
        if float(self.motion_flow_occ_weight) < 0.0:
            raise ValueError(f"`motion_flow_occ_weight` must be >= 0, got {self.motion_flow_occ_weight}.")
        if float(self.motion_flow_scale_diag) <= 0.0 or float(self.motion_flow_cap_diag) <= float(self.motion_flow_scale_diag):
            raise ValueError(
                "`motion_flow_scale_diag` must be > 0 and `< motion_flow_cap_diag`, got "
                f"scale={self.motion_flow_scale_diag}, cap={self.motion_flow_cap_diag}."
            )
        if self.motion_flow_proxy_size[0] <= 0 or self.motion_flow_proxy_size[1] <= 0:
            raise ValueError(f"`motion_flow_proxy_size` must have positive dims, got {self.motion_flow_proxy_size}.")
        if int(self.motion_dilate_kernel) < 0 or (
            int(self.motion_dilate_kernel) > 1 and int(self.motion_dilate_kernel) % 2 == 0
        ):
            raise ValueError(
                f"`motion_dilate_kernel` must be 0, 1, or an odd integer >= 3, got {self.motion_dilate_kernel}."
            )
        if not (0.0 <= float(self.struct_interp_ratio) <= 1.0):
            raise ValueError(f"`struct_interp_ratio` must be in [0, 1], got {self.struct_interp_ratio}.")
        if float(self.struct_scale) <= 0.0 or float(self.struct_cap) <= float(self.struct_scale):
            raise ValueError(
                f"`struct_scale` must be > 0 and `< struct_cap`, got scale={self.struct_scale}, cap={self.struct_cap}."
            )
        if int(self.ltd_window_size) < 1:
            raise ValueError(f"`ltd_window_size` must be >= 1, got {self.ltd_window_size}.")
        if float(self.ltd_scale) <= 0.0 or float(self.ltd_cap) <= float(self.ltd_scale):
            raise ValueError(
                f"`ltd_scale` must be > 0 and `< ltd_cap`, got scale={self.ltd_scale}, cap={self.ltd_cap}."
            )
        if int(self.sea_raft_iters) < 1:
            raise ValueError(f"`sea_raft_iters` must be >= 1, got {self.sea_raft_iters}.")
        if float(self.lambda_temp_lat) < 0.0:
            raise ValueError(f"`lambda_temp_lat` must be >= 0, got {self.lambda_temp_lat}.")
        if float(self.lambda_temp_lat_2nd) < 0.0:
            raise ValueError(f"`lambda_temp_lat_2nd` must be >= 0, got {self.lambda_temp_lat_2nd}.")
        if self.train_sigma_shift is not None and float(self.train_sigma_shift) <= 0.0:
            raise ValueError(f"`train_sigma_shift` must be > 0 when specified, got {self.train_sigma_shift}.")
        if float(self.logit_normal_std) <= 0.0:
            raise ValueError(f"`logit_normal_std` must be > 0, got {self.logit_normal_std}.")
        if float(self.lambda_roi_pix) < 0.0 or float(self.lambda_roi_lpips) < 0.0 or float(self.lambda_roi_dino) < 0.0:
            raise ValueError(
                f"Decoded RoI lambdas must be >= 0, got pix={self.lambda_roi_pix}, "
                f"lpips={self.lambda_roi_lpips}, dino={self.lambda_roi_dino}."
            )
        if self.roi_lpips_net not in VFI_ROI_LPIPS_NETS:
            raise ValueError(f"Unsupported `roi_lpips_net='{self.roi_lpips_net}'`. Choose from {VFI_ROI_LPIPS_NETS}.")
        if self.roi_endpoint_mode not in VFI_ROI_ENDPOINT_MODES:
            raise ValueError(
                f"Unsupported `roi_endpoint_mode='{self.roi_endpoint_mode}'`. Choose from {VFI_ROI_ENDPOINT_MODES}."
            )
        if self.roi_jacobian_mode not in VFI_ROI_JACOBIAN_MODES:
            raise ValueError(
                f"Unsupported `roi_jacobian_mode='{self.roi_jacobian_mode}'`. Choose from {VFI_ROI_JACOBIAN_MODES}."
            )
        if not (0.0 < float(self.roi_gate_sigma) <= 1.0):
            raise ValueError(f"`roi_gate_sigma` must be in (0, 1], got {self.roi_gate_sigma}.")
        if int(self.roi_vae_warmup_slots) < 1:
            raise ValueError(f"`roi_vae_warmup_slots` must be >= 1, got {self.roi_vae_warmup_slots}.")
        if float(self.roi_bg_floor) <= 0.0:
            raise ValueError(f"`roi_bg_floor` must be > 0, got {self.roi_bg_floor}.")
        if not (0.0 < float(self.roi_tail_frac) <= 1.0):
            raise ValueError(f"`roi_tail_frac` must be in (0, 1], got {self.roi_tail_frac}.")
        if float(self.roi_jacobian_sigma_floor) <= 0.0:
            raise ValueError(f"`roi_jacobian_sigma_floor` must be > 0, got {self.roi_jacobian_sigma_floor}.")
        if int(self.roi_debug_vis_max_saves) < 0:
            raise ValueError(f"`roi_debug_vis_max_saves` must be >= 0, got {self.roi_debug_vis_max_saves}.")

    def uses_decoded_roi(self) -> bool:
        return (
            float(self.lambda_roi_pix) > 0.0
            or float(self.lambda_roi_lpips) > 0.0
            or float(self.lambda_roi_dino) > 0.0
        )

    def is_non_default_timestep_config(self) -> bool:
        return (
            (self.train_sigma_shift is not None)
            or (self.timestep_sampling != "uniform")
            or bool(self.disable_bell_weight)
        )

    def uses_custom_engine(self) -> bool:
        return (self.loss_mode != "standard") or self.is_non_default_timestep_config() or self.uses_decoded_roi()

    def uses_motion_weights(self) -> bool:
        return (
            self.loss_mode == "vfi_motion"
            and self.motion_weight_source != "none"
            and float(self.motion_alpha) > 0.0
        )

    def requires_gt_pixels(self) -> bool:
        return self.uses_decoded_roi() or (
            self.uses_motion_weights()
            and self.motion_weight_source in ("flow_pwc", "flow_sea_raft", "struct_residual")
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["motion_flow_proxy_size"] = list(self.motion_flow_proxy_size)
        return d


def resolve_offline_metric_weights_dir(metric_weights_dir: Optional[str] = None) -> Optional[str]:
    """
    Auto-discover local offline `vfi_metric_weights` directory containing `flolpips/pwc_net.pth`
    without performing any network access.
    """
    candidates: list[Optional[str]] = [
        metric_weights_dir,
        os.environ.get("METRIC_WEIGHTS_DIR"),
        os.environ.get("VFI_METRIC_WEIGHTS_DIR"),
        os.path.join(os.getcwd(), "vfi_metric_weights"),
        os.path.join(REPO_ROOT, "vfi_metric_weights"),
        "/DATA/dgg/models/vfi_metric_weights",
    ]
    model_base = os.environ.get("DIFFSYNTH_MODEL_BASE_PATH")
    if model_base:
        candidates.append(os.path.join(model_base, "vfi_metric_weights"))

    seen: set[str] = set()
    for cand in candidates:
        if not cand:
            continue
        norm = os.path.abspath(cand)
        if norm in seen:
            continue
        seen.add(norm)
        pwc_path = os.path.join(norm, "flolpips", "pwc_net.pth")
        if os.path.isfile(pwc_path):
            return norm
    return metric_weights_dir


def _log1p_physical_norm(x: torch.Tensor, scale: float, cap: float) -> torch.Tensor:
    """
    Resolution/area-invariant physical-scale log-saturation normalization mapping `[0, cap]` -> `[0, 1]`.
    Static clips (`x ≈ 0`) stay near `0`; small 2%-area high-speed targets saturate cleanly near `1`
    without per-clip quantile (`q95`) collapse.
    """
    s0 = max(float(scale), 1e-6)
    denom = math.log1p(max(float(cap), s0 * 1.01) / s0)
    return torch.clamp(torch.log1p(torch.clamp(x, min=0.0) / s0) / denom, 0.0, 1.0)


def _pool_spatial_mixed(x_2d: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """
    Downsample `(N, 1, H, W)` to `(N, 1, h, w)` via `0.5 * avg + 0.5 * max` so small high-speed
    targets are not washed out by pure average pooling while remaining smooth.
    """
    h, w = int(target_hw[0]), int(target_hw[1])
    if x_2d.shape[-2] == h and x_2d.shape[-1] == w:
        return x_2d
    if x_2d.shape[-2] >= h and x_2d.shape[-1] >= w:
        return 0.5 * F.adaptive_avg_pool2d(x_2d, (h, w)) + 0.5 * F.adaptive_max_pool2d(x_2d, (h, w))
    return F.interpolate(x_2d, size=(h, w), mode="bilinear", align_corners=False)


def _fold_pixel_frames_to_latent_slots(
    m_pix_lat: torch.Tensor,
    target_latent_t: int,
) -> torch.Tensor:
    """
    Fold per-frame motion scores `(B, 1, F, h, w)` (where `F = 1 + 4 * (T_lat - 1)`) into Wan VAE
    causal latent slots `(B, 1, T_lat, h, w)`:
      - Slots `1 .. T_lat - 1` cover pixel frames `[1..4], [5..8], ..., [F-4..F-1]` via
        `0.5 * max + 0.5 * mean` over each 4-frame causal block.
      - Slot `0` (first keyframe anchor) gets `0.5 * m_slot_1` (or frame 0 if `T_lat == 1`).
    """
    b, c, f_len, h, w = m_pix_lat.shape
    t_lat = int(target_latent_t)
    if t_lat <= 1 or f_len <= 1:
        return m_pix_lat[:, :, :1]

    needed_tail = 4 * (t_lat - 1)
    tail = m_pix_lat[:, :, 1:]  # (B, 1, F-1, h, w)
    if tail.shape[2] < needed_tail:
        pad_n = needed_tail - tail.shape[2]
        tail = torch.cat([tail, tail[:, :, -1:].expand(b, c, pad_n, h, w)], dim=2)
    elif tail.shape[2] > needed_tail:
        tail = tail[:, :, :needed_tail]

    chunks = tail.reshape(b, c, t_lat - 1, 4, h, w)
    slot_tail = 0.5 * chunks.amax(dim=3) + 0.5 * chunks.mean(dim=3)
    slot_zero = 0.5 * slot_tail[:, :, 0:1]
    return torch.cat([slot_zero, slot_tail], dim=2)


def _splat_trajectory_to_latent_grid(
    m_fwd_norm: torch.Tensor,
    flow_fwd: torch.Tensor,
    target_hw: tuple[int, int],
    taus: tuple[float, ...] = (0.25, 0.5, 0.75),
) -> torch.Tensor:
    """
    Forward-splat motion intensity `m_fwd_norm` `(N, 1, H_p, W_p)` along `flow_fwd` `(N, 2, H_p, W_p)`
    at intermediate trajectory instants `tau in taus` onto latent grid `(h, w)` using `amax`.

    Why: When a small fast object jumps more than its own width between keyframes `I_{4k}` and
    `I_{4k+4}`, neither `M_fwd` (start) nor `M_bwd` (end) covers the intermediate pixels traversed
    at `t + 1, t + 2, t + 3`. Splatting fills the entire intermediate trajectory at `< 0.5 ms` cost.
    """
    n, _, hp, wp = m_fwd_norm.shape
    h, w = int(target_hw[0]), int(target_hw[1])
    device = m_fwd_norm.device

    yy, xx = torch.meshgrid(
        torch.arange(hp, device=device, dtype=torch.float32),
        torch.arange(wp, device=device, dtype=torch.float32),
        indexing="ij",
    )
    xx = xx.unsqueeze(0)  # (1, H_p, W_p)
    yy = yy.unsqueeze(0)
    u = flow_fwd[:, 0].float()
    v = flow_fwd[:, 1].float()
    scale_x = float(w) / float(wp)
    scale_y = float(h) / float(hp)

    # Only splat genuinely moving pixels (>= 1.5 proxy px); subpixel stationary jitter stays
    # within its own cell (already covered by m_start_lat/m_end_lat) and should not be amax-amplified.
    disp_px = torch.sqrt(u * u + v * v + 1e-12)
    moving_mask = (disp_px >= 1.5).reshape(n, hp * wp)
    src = torch.where(moving_mask, m_fwd_norm.reshape(n, hp * wp).float(), torch.zeros((n, hp * wp), device=device, dtype=torch.float32))
    traj_flat = torch.zeros((n, h * w), device=device, dtype=torch.float32)

    for tau in taus:
        t_val = float(tau)
        ix = torch.floor((xx + t_val * u) * scale_x).to(torch.long).clamp_(0, w - 1)
        iy = torch.floor((yy + t_val * v) * scale_y).to(torch.long).clamp_(0, h - 1)
        flat_idx = (iy * w + ix).reshape(n, hp * wp)
        traj_flat.scatter_reduce_(dim=1, index=flat_idx, src=src, reduce="amax", include_self=True)

    return traj_flat.reshape(n, 1, h, w)


class VFIOfflineFlowMotionEstimator:
    """
    Non-`nn.Module` wrapper around frozen offline optical flow estimators (`pwcnet` / `sea_raft`)
    for computing bidirectional keyframe flows & occlusion/uncertainty maps during VFI training.

    Intentionally NOT a `torch.nn.Module` so DeepSpeed ZeRO-2 / DDP / `export_trainable_state_dict`
    never wrap, synchronize, unfreeze, or serialize optical-flow weights into DiT checkpoints.
    """

    def __init__(
        self,
        backend: str = "pwcnet",
        proxy_size: tuple[int, int] = (240, 416),
        metric_weights_dir: Optional[str] = None,
        sea_raft_repo_dir: Optional[str] = None,
        sea_raft_ckpt_path: Optional[str] = None,
        sea_raft_cfg: Optional[str] = None,
        sea_raft_iters: int = 4,
        batch_size: int = 32,
        allow_random_init_for_test: bool = False,
        custom_flow_fn: Optional[
            Callable[
                [torch.Tensor, torch.Tensor],
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
            ]
        ] = None,
    ):
        if backend not in ("pwcnet", "sea_raft"):
            raise ValueError(f"Unsupported flow motion backend `{backend}`. Expected `'pwcnet'` or `'sea_raft'`.")
        self.backend = backend
        self.proxy_size = (int(proxy_size[0]), int(proxy_size[1]))
        self.metric_weights_dir = (
            resolve_offline_metric_weights_dir(metric_weights_dir)
            if backend == "pwcnet"
            else metric_weights_dir
        )
        self.sea_raft_repo_dir = sea_raft_repo_dir
        self.sea_raft_ckpt_path = sea_raft_ckpt_path
        self.sea_raft_cfg = sea_raft_cfg
        self.sea_raft_iters = max(1, int(sea_raft_iters))
        self.batch_size = max(1, int(batch_size))
        self.allow_random_init_for_test = bool(allow_random_init_for_test)
        self.custom_flow_fn = custom_flow_fn

        self._scorer: Optional[VFIMotionComplexityScorer] = None
        self._loaded_device: Optional[torch.device] = None

        # Fail-fast weight initialization on CPU (moved lazily to GPU on first training step)
        if self.custom_flow_fn is None:
            self._scorer = VFIMotionComplexityScorer(
                backend=self.backend,
                device="cpu",
                proxy_size=self.proxy_size,
                target_size=(480, 832),
                sea_raft_repo_dir=self.sea_raft_repo_dir,
                sea_raft_cfg=self.sea_raft_cfg,
                sea_raft_ckpt_path=self.sea_raft_ckpt_path,
                sea_raft_iters=self.sea_raft_iters,
                metric_weights_dir=self.metric_weights_dir,
                batch_size=self.batch_size,
                use_amp=True,
                allow_random_init_for_test=self.allow_random_init_for_test,
            )
            if self._scorer.model is not None:
                self._scorer.model.eval()
                self._scorer.model.requires_grad_(False)
            self._loaded_device = torch.device("cpu")

    @property
    def proxy_hw(self) -> tuple[int, int]:
        if self._scorer is not None:
            return (self._scorer.proxy_h, self._scorer.proxy_w)
        return self.proxy_size

    def _ensure_device(self, target_device: torch.device) -> None:
        if self.custom_flow_fn is not None or self._scorer is None:
            return
        dev = torch.device(target_device)
        if self._loaded_device != dev:
            self._scorer.device = dev
            self._scorer.use_amp = (dev.type == "cuda")
            if self._scorer.model is not None:
                self._scorer.model.to(dev)
                self._scorer.model.eval()
                self._scorer.model.requires_grad_(False)
            self._loaded_device = dev

    @torch.no_grad()
    def predict_bidirectional_keyframe_flows(
        self,
        img_a_01: torch.Tensor,
        img_b_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Estimate bidirectional flows `(flow_fwd, flow_bwd, occ_fwd, occ_bwd)` for batched RGB frame
        pairs `(N, 3, H_p, W_p)` in `[0, 1]`.

        Returns:
          - `flow_fwd`, `flow_bwd`: `(N, 2, H_p, W_p)` float32 in proxy pixel units
          - `occ_fwd`, `occ_bwd`: `(N, 1, H_p, W_p)` float32 normalized occlusion/uncertainty in `[0, 1]`
        """
        if self.custom_flow_fn is not None:
            return self.custom_flow_fn(img_a_01, img_b_01)

        assert self._scorer is not None and self._scorer.model is not None
        self._ensure_device(img_a_01.device)
        dev = self._scorer.device
        n = int(img_a_01.shape[0])
        amp_enabled = bool(self._scorer.use_amp) and dev.type == "cuda"
        amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16

        f_fwd_list: list[torch.Tensor] = []
        f_bwd_list: list[torch.Tensor] = []
        o_fwd_list: list[torch.Tensor] = []
        o_bwd_list: list[torch.Tensor] = []

        chunk_bs = max(1, self.batch_size // 2) if self.backend == "sea_raft" else self.batch_size
        for i in range(0, n, chunk_bs):
            a01 = img_a_01[i : i + chunk_bs].to(device=dev, dtype=torch.float32)
            b01 = img_b_01[i : i + chunk_bs].to(device=dev, dtype=torch.float32)

            if self.backend == "pwcnet":
                fl_fwd = self._scorer.model(a01, b01).to(torch.float32)
                fl_bwd = self._scorer.model(b01, a01).to(torch.float32)

                warped_bwd = _warp_flow_field(fl_bwd, fl_fwd)
                fb_err_fwd = torch.norm(fl_fwd + warped_bwd, dim=1, keepdim=True)
                mag_fwd = torch.norm(fl_fwd, dim=1, keepdim=True)
                occ_fwd = (fb_err_fwd > (0.08 * mag_fwd + 1.0)).to(torch.float32)

                warped_fwd = _warp_flow_field(fl_fwd, fl_bwd)
                fb_err_bwd = torch.norm(fl_bwd + warped_fwd, dim=1, keepdim=True)
                mag_bwd = torch.norm(fl_bwd, dim=1, keepdim=True)
                occ_bwd = (fb_err_bwd > (0.08 * mag_bwd + 1.0)).to(torch.float32)
            else:
                # SEA-RAFT expects [0, 255] float images; run fwd + bwd in a single batched pass
                m = int(a01.shape[0])
                a255 = a01 * 255.0
                b255 = b01 * 255.0
                cat_1 = torch.cat([a255, b255], dim=0)
                cat_2 = torch.cat([b255, a255], dim=0)
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                    out = self._scorer.model(cat_1, cat_2, iters=self.sea_raft_iters, test_mode=True)
                fl_all = out["flow"][-1].to(torch.float32)
                inf_all = out["info"][-1].to(torch.float32)
                unc_all = extract_sea_raft_uncertainty_heatmap(
                    inf_all,
                    var_min=self._scorer.sea_raft_var_min,
                    var_max=self._scorer.sea_raft_var_max,
                )
                # Normalize SEA-RAFT log-scale uncertainty into [0, 1] with deadzone for confident static areas
                occ_all = torch.clamp((unc_all - 0.5) / 2.5, 0.0, 1.0)
                fl_fwd, fl_bwd = fl_all[:m], fl_all[m:]
                occ_fwd, occ_bwd = occ_all[:m], occ_all[m:]

            f_fwd_list.append(fl_fwd)
            f_bwd_list.append(fl_bwd)
            o_fwd_list.append(occ_fwd)
            o_bwd_list.append(occ_bwd)

        return (
            torch.cat(f_fwd_list, dim=0),
            torch.cat(f_bwd_list, dim=0),
            torch.cat(o_fwd_list, dim=0),
            torch.cat(o_bwd_list, dim=0),
        )


@torch.no_grad()
def compute_flow_motion_map_from_bidirectional_flows(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    occ_fwd: Optional[torch.Tensor],
    occ_bwd: Optional[torch.Tensor],
    batch_size: int,
    num_intervals: int,
    target_latent_t: int,
    target_hw: tuple[int, int],
    vfi_stride: int = 4,
    fg_ratio: float = 0.7,
    occ_weight: float = 0.3,
    scale_diag: float = 0.015,
    cap_diag: float = 0.08,
) -> torch.Tensor:
    """
    Convert batched bidirectional keyframe flows `(B*K, 2, H_p, W_p)` into normalized latent-grid
    motion map `m_lat_norm` of shape `(B, 1, T_lat, h, w)` in `[0, 1]`.

    Pipeline:
      1. 2-pass trimmed OLS `remove_affine_camera_flow` on both `flow_fwd` and `flow_bwd`.
      2. Foreground-prioritized hybrid magnitude in diagonal-fraction units:
         `M_diag = (fg_ratio * ||F_res||_2 + (1 - fg_ratio) * ||F_raw||_2) / diag_proxy`.
      3. Physical-scale `log1p` saturation into `[0, 1]` + bounded occlusion boost `occ_weight * occ`.
      4. Start (`M_fwd`), end (`M_bwd`), and intermediate trajectory (`tau in {0.25, 0.5, 0.75}`)
         coverage on the latent grid `(h, w)` via `0.5*avg + 0.5*max` pooling + `amax` splatting.
      5. Causal temporal mapping onto Wan VAE latent slots `(1 + 4*(T_lat - 1))`.
    """
    n_pairs, _, hp, wp = flow_fwd.shape
    diag_proxy = max(math.hypot(float(hp), float(wp)), 1e-6)
    fg_r = float(fg_ratio)
    bg_r = 1.0 - fg_r
    occ_w = float(occ_weight)

    res_fwd = remove_affine_camera_flow(flow_fwd, trim_quantile=0.75)
    res_bwd = remove_affine_camera_flow(flow_bwd, trim_quantile=0.75)

    mag_fwd_diag = (
        fg_r * torch.norm(res_fwd, dim=1, keepdim=True)
        + bg_r * torch.norm(flow_fwd, dim=1, keepdim=True)
    ) / diag_proxy
    mag_bwd_diag = (
        fg_r * torch.norm(res_bwd, dim=1, keepdim=True)
        + bg_r * torch.norm(flow_bwd, dim=1, keepdim=True)
    ) / diag_proxy

    m_fwd_norm = _log1p_physical_norm(mag_fwd_diag, scale=scale_diag, cap=cap_diag)
    m_bwd_norm = _log1p_physical_norm(mag_bwd_diag, scale=scale_diag, cap=cap_diag)

    if occ_w > 0.0:
        if occ_fwd is not None:
            m_fwd_norm = torch.clamp(m_fwd_norm + occ_w * torch.clamp(occ_fwd.float(), 0.0, 1.0), 0.0, 1.0)
        if occ_bwd is not None:
            m_bwd_norm = torch.clamp(m_bwd_norm + occ_w * torch.clamp(occ_bwd.float(), 0.0, 1.0), 0.0, 1.0)

    m_start_lat = _pool_spatial_mixed(m_fwd_norm, target_hw)
    m_end_lat = _pool_spatial_mixed(m_bwd_norm, target_hw)
    m_traj_lat = _splat_trajectory_to_latent_grid(m_fwd_norm, flow_fwd, target_hw)

    m_interval_lat = torch.maximum(torch.maximum(m_start_lat, m_end_lat), m_traj_lat)
    h, w = int(target_hw[0]), int(target_hw[1])
    m_interval_lat = m_interval_lat.reshape(batch_size, num_intervals, 1, h, w).permute(0, 2, 1, 3, 4)

    if int(vfi_stride) == 4 and num_intervals == int(target_latent_t) - 1:
        slot_zero = 0.5 * m_interval_lat[:, :, 0:1]
        return torch.cat([slot_zero, m_interval_lat], dim=2)

    # General stride fallback: expand each keyframe interval over its `vfi_stride` frames and causally fold
    tail_pix = m_interval_lat.repeat_interleave(max(1, int(vfi_stride)), dim=2)
    pix_full = torch.cat([m_interval_lat[:, :, 0:1], tail_pix], dim=2)
    return _fold_pixel_frames_to_latent_slots(pix_full, target_latent_t=target_latent_t)


@torch.no_grad()
def compute_flow_motion_map(
    gt_video_m11: torch.Tensor,
    flow_estimator: VFIOfflineFlowMotionEstimator,
    target_latent_t: int,
    target_hw: tuple[int, int],
    vfi_stride: int = 4,
    fg_ratio: float = 0.7,
    occ_weight: float = 0.3,
    scale_diag: float = 0.015,
    cap_diag: float = 0.08,
    keyframes_already_subsampled: bool = False,
) -> torch.Tensor:
    """
    Extract keyframes `0, s, 2s, ...` from `gt_video_m11` `(B, 3, F, H, W)` in `[-1, 1]`
    (or consume pre-subsampled keyframes directly when `keyframes_already_subsampled=True`),
    estimate bidirectional proxy-resolution flows in a single batched pass, and construct
    normalized latent motion map `(B, 1, T_lat, h, w)` in `[0, 1]`.
    """
    b, c, f_len, h_in, w_in = gt_video_m11.shape
    stride = max(1, int(vfi_stride))
    keys = gt_video_m11 if keyframes_already_subsampled else gt_video_m11[:, :, 0::stride]  # (B, 3, K+1, H, W)
    n_keys = int(keys.shape[2])
    if n_keys < 2:
        return torch.zeros((b, 1, int(target_latent_t), int(target_hw[0]), int(target_hw[1])), device=gt_video_m11.device, dtype=torch.float32)

    keys_01 = ((keys.float() + 1.0) * 0.5).clamp_(0.0, 1.0)
    keys_flat = keys_01.permute(0, 2, 1, 3, 4).reshape(b * n_keys, c, h_in, w_in)
    proxy_h, proxy_w = flow_estimator.proxy_hw
    if (h_in, w_in) != (proxy_h, proxy_w):
        keys_flat = F.interpolate(keys_flat, size=(proxy_h, proxy_w), mode="bilinear", align_corners=False)
    keys_proxy = keys_flat.reshape(b, n_keys, c, proxy_h, proxy_w)

    num_intervals = n_keys - 1
    img_a = keys_proxy[:, :-1].reshape(b * num_intervals, c, proxy_h, proxy_w)
    img_b = keys_proxy[:, 1:].reshape(b * num_intervals, c, proxy_h, proxy_w)

    flow_fwd, flow_bwd, occ_fwd, occ_bwd = flow_estimator.predict_bidirectional_keyframe_flows(img_a, img_b)
    return compute_flow_motion_map_from_bidirectional_flows(
        flow_fwd=flow_fwd,
        flow_bwd=flow_bwd,
        occ_fwd=occ_fwd,
        occ_bwd=occ_bwd,
        batch_size=b,
        num_intervals=num_intervals,
        target_latent_t=target_latent_t,
        target_hw=target_hw,
        vfi_stride=stride,
        fg_ratio=fg_ratio,
        occ_weight=occ_weight,
        scale_diag=scale_diag,
        cap_diag=cap_diag,
    ).to(device=gt_video_m11.device, dtype=torch.float32)


@torch.no_grad()
def compute_struct_residual_motion_map(
    gt_video_m11: torch.Tensor,
    target_latent_t: int,
    target_hw: tuple[int, int],
    vfi_stride: int = 4,
    interp_ratio: float = 0.7,
    struct_scale: float = 0.15,
    struct_cap: float = 0.60,
) -> torch.Tensor:
    """
    Illumination-invariant zero-external-weight structural motion proxy:
      1. Convert GT video `(B, 3, F, H, W)` in `[-1, 1]` to `[0, 1]` BT.601 luminance and subtract
         per-frame spatial mean (`luma_zm`), making the representation invariant to global exposure
         drift and additive brightness flicker.
      2. Compute linear keyframe interpolation `luma_lin` directly on `luma_zm[:, :, ::vfi_stride]`.
      3. Combine mean-centered luminance residual and pure-slicing 3x3 Sobel gradient residual
         (`_sobel_3x3_valid`, immune to A100 cuDNN 1-channel FP32 hangs) for both linear-blend error
         (`interp_ratio`) and symmetric adjacent-frame difference (`1 - interp_ratio`).
      4. Map via physical `log1p` scale, pool with `0.5*avg + 0.5*max` to `(h, w)`, and causally
         fold into Wan VAE latent slots `(B, 1, T_lat, h, w)`.
    """
    b, _, f_len, h_in, w_in = gt_video_m11.shape
    gt_01 = ((gt_video_m11.float() + 1.0) * 0.5).clamp_(0.0, 1.0)
    luma = 0.299 * gt_01[:, 0:1] + 0.587 * gt_01[:, 1:2] + 0.114 * gt_01[:, 2:3]  # (B, 1, F, H, W)
    luma_zm = luma - luma.mean(dim=(-2, -1), keepdim=True)

    # Spatial Sobel gradient on mean-centered luma (normalized by 1/8 to keep [0, 1] scale)
    luma_2d = luma_zm.permute(0, 2, 1, 3, 4).reshape(b * f_len, 1, h_in, w_in)
    gx_gt, gy_gt = _sobel_3x3_valid(F.pad(luma_2d, (1, 1, 1, 1), mode="replicate"))
    gx_gt = (gx_gt / 8.0).reshape(b, f_len, 1, h_in, w_in).permute(0, 2, 1, 3, 4)
    gy_gt = (gy_gt / 8.0).reshape(b, f_len, 1, h_in, w_in).permute(0, 2, 1, 3, 4)

    stride = max(1, int(vfi_stride))
    keys_zm = luma_zm[:, :, 0::stride]
    if keys_zm.shape[2] >= 2 and stride > 1:
        luma_lin = pre_interpolate_vfi_pixel(keys_zm, vfi_stride=stride, mode="linear")
        if luma_lin.shape[2] < f_len:
            pad_n = f_len - luma_lin.shape[2]
            luma_lin = torch.cat([luma_lin, luma_lin[:, :, -1:].expand(b, 1, pad_n, h_in, w_in)], dim=2)
        elif luma_lin.shape[2] > f_len:
            luma_lin = luma_lin[:, :, :f_len]

        lin_2d = luma_lin.permute(0, 2, 1, 3, 4).reshape(b * f_len, 1, h_in, w_in)
        gx_lin, gy_lin = _sobel_3x3_valid(F.pad(lin_2d, (1, 1, 1, 1), mode="replicate"))
        gx_lin = (gx_lin / 8.0).reshape(b, f_len, 1, h_in, w_in).permute(0, 2, 1, 3, 4)
        gy_lin = (gy_lin / 8.0).reshape(b, f_len, 1, h_in, w_in).permute(0, 2, 1, 3, 4)

        interp_luma_err = (luma_zm - luma_lin).abs()
        interp_grad_err = 0.5 * ((gx_gt - gx_lin).abs() + (gy_gt - gy_lin).abs())
        m_interp = 0.5 * interp_luma_err + 0.5 * interp_grad_err
    else:
        m_interp = torch.zeros_like(luma_zm)

    if f_len >= 2:
        adj_luma = (luma_zm[:, :, 1:] - luma_zm[:, :, :-1]).abs()
        adj_grad = 0.5 * (
            (gx_gt[:, :, 1:] - gx_gt[:, :, :-1]).abs()
            + (gy_gt[:, :, 1:] - gy_gt[:, :, :-1]).abs()
        )
        adj_step = 0.5 * adj_luma + 0.5 * adj_grad
        # Symmetric per-frame adjacent difference
        adj_left = F.pad(adj_step, (0, 0, 0, 0, 1, 0), mode="replicate")
        adj_right = F.pad(adj_step, (0, 0, 0, 0, 0, 1), mode="replicate")
        m_adj = 0.5 * (adj_left + adj_right)
    else:
        m_adj = torch.zeros_like(luma_zm)

    r = float(interp_ratio)
    m_raw = r * m_interp + (1.0 - r) * m_adj
    m_norm_pix = _log1p_physical_norm(m_raw, scale=struct_scale, cap=struct_cap)

    m_2d = m_norm_pix.permute(0, 2, 1, 3, 4).reshape(b * f_len, 1, h_in, w_in)
    m_lat_pix = _pool_spatial_mixed(m_2d, target_hw).reshape(b, f_len, 1, int(target_hw[0]), int(target_hw[1])).permute(0, 2, 1, 3, 4)
    return _fold_pixel_frames_to_latent_slots(m_lat_pix, target_latent_t=target_latent_t)


@torch.no_grad()
def compute_ltd_latent_motion_map(
    input_latents: torch.Tensor,
    window_size: int = 3,
    ltd_scale: float = 0.35,
    ltd_cap: float = 1.60,
) -> torch.Tensor:
    """
    Pure latent-space sliding-window temporal discrepancy (LTD, arXiv:2601.20504).
    Uses channel-RMS discrepancy `sqrt(mean_c((z_{t+1} - z_t)^2))` so the physical scale is
    invariant to Wan2.1 (`C=16`) vs Wan2.2-TI2V-5B (`C=48`), and requires zero GT pixels
    (fully compatible with `sft:train` `.pth` latent caches).
    """
    z = input_latents.float()
    b, _, t_lat, h, w = z.shape
    if t_lat <= 1:
        return torch.zeros((b, 1, t_lat, h, w), device=z.device, dtype=torch.float32)

    diff = z[:, :, 1:] - z[:, :, :-1]
    d_step = torch.sqrt(torch.mean(diff * diff, dim=1, keepdim=True) + 1e-12)  # (B, 1, T-1, h, w)

    d_left = F.pad(d_step, (0, 0, 0, 0, 1, 0), mode="replicate")
    d_right = F.pad(d_step, (0, 0, 0, 0, 0, 1), mode="replicate")
    d_vert = 0.5 * (d_left + d_right)  # (B, 1, T, h, w)

    win = max(1, int(window_size))
    if win > 1 and t_lat >= 2:
        pad_l = (win - 1) // 2
        pad_r = win - 1 - pad_l
        d_flat = d_vert.permute(0, 1, 3, 4, 2).reshape(b * h * w, 1, t_lat)
        d_pad = F.pad(d_flat, (pad_l, pad_r), mode="replicate")
        d_smooth = F.avg_pool1d(d_pad, kernel_size=win, stride=1).reshape(b, 1, h, w, t_lat).permute(0, 1, 4, 2, 3)
    else:
        d_smooth = d_vert

    return _log1p_physical_norm(d_smooth, scale=ltd_scale, cap=ltd_cap)


@torch.no_grad()
def build_vfi_motion_weights(
    m_lat_norm: torch.Tensor,
    alpha: float = 1.5,
    dilate_kernel: int = 3,
    mean_norm_mode: str = "bounded_upper",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """
    Convert normalized latent motion map `m_lat_norm` `(B, 1, T, h, w)` in `[0, 1]` into:
      - `w_lat`: `(B, 1, T, h, w)` float32 loss weights
      - `m_lat_eff`: `(B, 1, T, h, w)` post-dilation motion map in `[0, 1]`
      - `stats`: detached GPU scalar diagnostic tensors (`motion_w_mean`, `motion_w_p95`,
        `motion_w_max`, `motion_top5_ratio`)
    """
    m_eff = torch.clamp(m_lat_norm.float(), 0.0, 1.0)
    b, _, t_lat, h, w = m_eff.shape

    k = int(dilate_kernel)
    if k > 1:
        m_2d = m_eff.permute(0, 2, 1, 3, 4).reshape(b * t_lat, 1, h, w)
        m_dil = F.max_pool2d(m_2d, kernel_size=k, stride=1, padding=k // 2)
        m_dil = m_dil.reshape(b, t_lat, 1, h, w).permute(0, 2, 1, 3, 4)
        m_eff = 0.5 * m_eff + 0.5 * m_dil

    w_raw = 1.0 + float(alpha) * m_eff
    if mean_norm_mode == "bounded_upper":
        denom = w_raw.mean(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1.0)
        w_lat = w_raw / denom
    elif mean_norm_mode == "exact_mean":
        denom = w_raw.mean(dim=(1, 2, 3, 4), keepdim=True).clamp(min=1e-6)
        w_lat = w_raw / denom
    elif mean_norm_mode == "none":
        w_lat = w_raw
    else:
        raise ValueError(f"Unsupported `mean_norm_mode='{mean_norm_mode}'`.")

    flat_w = w_lat.reshape(-1)
    n_el = flat_w.numel()
    w_mean = flat_w.mean()
    w_max = flat_w.amax()
    w_p95 = torch.quantile(flat_w, 0.95)
    k_top5 = max(1, int(math.ceil(0.05 * n_el)))
    top5_mean = torch.topk(flat_w, k=k_top5, sorted=False).values.mean()
    top5_ratio = top5_mean / w_mean.clamp(min=1e-6)

    stats = {
        "motion_w_mean": w_mean.detach(),
        "motion_w_p95": w_p95.detach(),
        "motion_w_max": w_max.detach(),
        "motion_top5_ratio": top5_ratio.detach(),
    }
    return w_lat, m_eff, stats


@torch.no_grad()
def select_top_tail_motion_window(
    motion_lat: torch.Tensor,
    window_chunks: int = 1,
    tail_frac: float = 0.05,
    min_start: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Small-target-sensitive temporal window selection using spatial top-`tail_frac` (default 5%)
    tail mean instead of global spatial mean. Prevents a 2%-5% high-speed small object from being
    outvoted by mild full-frame camera sway.

    Args:
      motion_lat: `(B, 1, T, h, w)` or `(B, T, h, w)` motion intensity map in `[0, 1]`.
      window_chunks: Number of consecutive latent slots `K` in the selected window.
      tail_frac: Spatial upper-tail fraction `(0, 1]` used to score each latent slot.
      min_start: Earliest candidate latent index (default `1` to skip the 1-frame initial anchor).

    Returns:
      - `best_starts`: `(B,)` int64 starting latent slot indices in `[eff_min_start, T - K]`.
      - `window_scores`: `(B, num_candidates)` float32 candidate window scores.
    """
    if motion_lat.ndim == 5:
        m = motion_lat[:, 0].float()  # (B, T, h, w)
    elif motion_lat.ndim == 4:
        m = motion_lat.float()
    else:
        raise ValueError(f"Expected 4D or 5D `motion_lat`, got shape={tuple(motion_lat.shape)}.")

    b, t_lat, h, w = m.shape
    k_win = max(1, int(window_chunks))
    if k_win > t_lat:
        raise ValueError(f"`window_chunks={k_win}` exceeds latent length `T={t_lat}`.")

    eff_min = max(0, min(int(min_start), t_lat - k_win))
    frac = min(1.0, max(1e-4, float(tail_frac)))
    k_pix = max(1, int(math.ceil(frac * h * w)))

    flat = m.reshape(b, t_lat, h * w)
    slot_scores = torch.topk(flat, k=k_pix, dim=-1, sorted=False).values.mean(dim=-1)  # (B, T)

    cand_scores = []
    for s in range(eff_min, t_lat - k_win + 1):
        cand_scores.append(slot_scores[:, s : s + k_win].mean(dim=-1))
    window_scores = torch.stack(cand_scores, dim=1)  # (B, num_candidates)
    best_rel = torch.argmax(window_scores, dim=1)
    best_starts = best_rel + eff_min
    return best_starts, window_scores


def sample_vfi_timestep_id(
    scheduler,
    min_timestep_boundary: float = 0.0,
    max_timestep_boundary: float = 1.0,
    sampling_mode: str = "uniform",
    logit_normal_mean: float = 0.0,
    logit_normal_std: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Sample a training timestep index `(1,)` from `scheduler.timesteps`.
      - `sampling_mode="uniform"` (default): Bit-exact match to `FlowMatchSFTLoss`.
      - `sampling_mode="logit_normal"`: Sample `sigma ~ sigmoid(N(mean, std^2))` and map to
        the nearest grid point in `scheduler.sigmas[min_id:max_id]`.
    """
    n_steps = len(scheduler.timesteps)
    min_id = int(float(min_timestep_boundary) * n_steps)
    max_id = int(float(max_timestep_boundary) * n_steps)
    if not (0 <= min_id < max_id <= n_steps):
        raise ValueError(
            f"Invalid timestep boundary slice [{min_id}, {max_id}) for len(timesteps)={n_steps} "
            f"(min_boundary={min_timestep_boundary}, max_boundary={max_timestep_boundary})."
        )

    if sampling_mode == "uniform":
        return torch.randint(min_id, max_id, (1,), generator=generator)

    if sampling_mode == "logit_normal":
        z = torch.randn((1,), generator=generator, dtype=torch.float32) * float(logit_normal_std) + float(
            logit_normal_mean
        )
        sigma_target = torch.sigmoid(z)
        sigmas_slice = scheduler.sigmas[min_id:max_id].to(dtype=torch.float32)
        rel_id = torch.argmin((sigmas_slice - sigma_target.to(sigmas_slice.device)).abs())
        return (min_id + rel_id).reshape(1).to(dtype=torch.long, device="cpu")

    raise ValueError(f"Unsupported `sampling_mode='{sampling_mode}'`. Choose from {VFI_TIMESTEP_SAMPLING_MODES}.")


class VFILossEngine:
    """
    Stage-1 modular VFI loss engine combining:
      - Motion-focused Flow Matching weighting (`flow_pwc` / `flow_sea_raft` / `struct_residual` / `ltd` / `none`)
      - Optional latent velocity temporal-difference regularization (`lambda_temp_lat`, `lambda_temp_lat_2nd`)
      - Reserved timestep sampling (`uniform` / `logit_normal`) and bell-weight toggle
      - Clean `aux_hook` slot for future Stage-2 decoded Motion-RoI supervision

    Intentionally NOT a `torch.nn.Module`: holds `VFIOfflineFlowMotionEstimator` as a plain Python
    attribute so DeepSpeed / DDP / checkpoint export remain 100% DiT-only.
    """

    def __init__(
        self,
        config: VFILossConfig,
        flow_estimator: Optional[VFIOfflineFlowMotionEstimator] = None,
        aux_hook: Optional[Callable[..., tuple[Optional[torch.Tensor], dict[str, torch.Tensor]]]] = None,
    ):
        self.config = config
        self.aux_hook = aux_hook
        self.flow_estimator: Optional[VFIOfflineFlowMotionEstimator] = None
        self.sync_gate: Optional[RankSynchronizedStratifiedGate] = None

        if self.config.uses_motion_weights() and self.config.motion_weight_source in ("flow_pwc", "flow_sea_raft"):
            if flow_estimator is not None:
                self.flow_estimator = flow_estimator
            else:
                backend = "pwcnet" if self.config.motion_weight_source == "flow_pwc" else "sea_raft"
                self.flow_estimator = VFIOfflineFlowMotionEstimator(
                    backend=backend,
                    proxy_size=self.config.motion_flow_proxy_size,
                    metric_weights_dir=self.config.metric_weights_dir,
                    sea_raft_repo_dir=self.config.sea_raft_repo_dir,
                    sea_raft_ckpt_path=self.config.sea_raft_ckpt_path,
                    sea_raft_cfg=self.config.sea_raft_cfg,
                    sea_raft_iters=self.config.sea_raft_iters,
                    allow_random_init_for_test=self.config.allow_random_flow_init_for_test,
                )

        if self.config.uses_decoded_roi():
            if self.aux_hook is None:
                self.aux_hook = VFIAlignedMotionRoIAuxLoss(self.config)
            if self.config.roi_sync_stratified_gate and self.config.timestep_sampling == "uniform":
                self.sync_gate = RankSynchronizedStratifiedGate(gate_sigma=self.config.roi_gate_sigma)

    def configure_runtime(
        self,
        *,
        base_seed: Optional[int] = None,
        grad_accum: Optional[int] = None,
        is_main_process: bool = True,
    ) -> None:
        if self.sync_gate is not None:
            eff_seed = int(base_seed) if base_seed is not None else self.sync_gate.base_seed
            eff_ga = int(grad_accum) if grad_accum is not None else self.sync_gate.grad_accum
            self.sync_gate.configure(base_seed=eff_seed, grad_accum=eff_ga)
        if self.aux_hook is not None and hasattr(self.aux_hook, "configure_runtime"):
            self.aux_hook.configure_runtime(is_main_process=is_main_process)

    def gate_state_dict(self) -> Optional[dict[str, int]]:
        if self.sync_gate is None:
            return None
        return self.sync_gate.state_dict()

    def load_gate_state_dict(self, state: Optional[dict]) -> None:
        if self.sync_gate is not None and state is not None:
            self.sync_gate.load_state_dict(state)

    @torch.no_grad()
    def compute_motion_weights(
        self,
        input_latents: torch.Tensor,
        gt_video_tensor: Optional[torch.Tensor] = None,
        vfi_stride: int = 4,
        keyframes_already_subsampled: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute latent motion weights `w_lat` `(B, 1, T, h, w)`, post-dilation motion map
        `m_lat_eff` `(B, 1, T, h, w)`, and diagnostic stats dict.
        """
        b, _, t_lat, h, w = input_latents.shape
        src = self.config.motion_weight_source

        if src in ("flow_pwc", "flow_sea_raft"):
            if gt_video_tensor is None:
                raise ValueError(
                    f"`motion_weight_source='{src}'` requires raw GT video pixels (`input_video`), "
                    "which are unavailable in pre-encoded `.pth` (`sft:train`) caches. "
                    "Train from raw video (`--task sft`) or switch `--vfi_motion_weight_source ltd`."
                )
            assert self.flow_estimator is not None
            m_lat_norm = compute_flow_motion_map(
                gt_video_m11=gt_video_tensor,
                flow_estimator=self.flow_estimator,
                target_latent_t=t_lat,
                target_hw=(h, w),
                vfi_stride=vfi_stride,
                fg_ratio=self.config.motion_flow_fg_ratio,
                occ_weight=self.config.motion_flow_occ_weight,
                scale_diag=self.config.motion_flow_scale_diag,
                cap_diag=self.config.motion_flow_cap_diag,
                keyframes_already_subsampled=keyframes_already_subsampled,
            )
        elif src == "struct_residual":
            if gt_video_tensor is None:
                raise ValueError(
                    "`motion_weight_source='struct_residual'` requires raw GT video pixels (`input_video`), "
                    "which are unavailable in pre-encoded `.pth` (`sft:train`) caches. "
                    "Train from raw video (`--task sft`) or switch `--vfi_motion_weight_source ltd`."
                )
            m_lat_norm = compute_struct_residual_motion_map(
                gt_video_m11=gt_video_tensor,
                target_latent_t=t_lat,
                target_hw=(h, w),
                vfi_stride=vfi_stride,
                interp_ratio=self.config.struct_interp_ratio,
                struct_scale=self.config.struct_scale,
                struct_cap=self.config.struct_cap,
            )
        elif src == "ltd":
            m_lat_norm = compute_ltd_latent_motion_map(
                input_latents=input_latents,
                window_size=self.config.ltd_window_size,
                ltd_scale=self.config.ltd_scale,
                ltd_cap=self.config.ltd_cap,
            )
        else:
            m_lat_norm = torch.zeros((b, 1, t_lat, h, w), device=input_latents.device, dtype=torch.float32)

        return build_vfi_motion_weights(
            m_lat_norm=m_lat_norm.to(device=input_latents.device, dtype=torch.float32),
            alpha=self.config.motion_alpha,
            dilate_kernel=self.config.motion_dilate_kernel,
            mean_norm_mode=self.config.motion_mean_norm_mode,
        )

    def compute_loss(
        self,
        pipe,
        inputs_shared: dict,
        inputs_posi: dict,
        inputs_nega: Optional[dict] = None,
        generator: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        inputs = {**inputs_shared, **inputs_posi}
        gt_video_tensor = inputs.pop("vfi_gt_video_tensor", None)
        gt_keyframes_only = bool(inputs.pop("vfi_gt_keyframes_only", False))
        raw_input_video = inputs.pop("vfi_raw_input_video", None)

        if "lora" in inputs:
            pipe.clear_lora(verbose=0)
            pipe.load_lora(pipe.dit, state_dict=inputs["lora"], hotload=True, verbose=0)

        gate_hit: Optional[bool] = None
        if self.sync_gate is not None:
            timestep_id, gate_hit = self.sync_gate.sample_timestep_id(
                scheduler=pipe.scheduler,
                min_timestep_boundary=inputs.get("min_timestep_boundary", 0.0),
                max_timestep_boundary=inputs.get("max_timestep_boundary", 1.0),
                rank_generator=generator,
            )
        else:
            timestep_id = sample_vfi_timestep_id(
                scheduler=pipe.scheduler,
                min_timestep_boundary=inputs.get("min_timestep_boundary", 0.0),
                max_timestep_boundary=inputs.get("max_timestep_boundary", 1.0),
                sampling_mode=self.config.timestep_sampling,
                logit_normal_mean=self.config.logit_normal_mean,
                logit_normal_std=self.config.logit_normal_std,
                generator=generator,
            )
        timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
        sigma = pipe.scheduler.sigmas[timestep_id].to(dtype=torch.float32, device=pipe.device).reshape(())

        noise = torch.randn_like(inputs["input_latents"]) * inputs.get("noise_scale", 1.0)
        inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
        training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)

        has_first_frame = ("first_frame_latents" in inputs) and (inputs["first_frame_latents"] is not None)
        if has_first_frame:
            inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

        if has_first_frame:
            noise_pred = noise_pred[:, :, 1:]
            training_target = training_target[:, :, 1:]

        e_v = noise_pred.float() - training_target.float()
        dev = e_v.device

        if self.config.disable_bell_weight:
            w_sched = torch.ones((), device=dev, dtype=torch.float32)
        else:
            w_sched = pipe.scheduler.training_weight(timestep).to(device=dev, dtype=torch.float32).reshape(())

        w_lat_eff: Optional[torch.Tensor] = None
        m_lat_eff: Optional[torch.Tensor] = None
        if self.config.uses_motion_weights():
            w_lat, m_lat_eff, motion_stats = self.compute_motion_weights(
                input_latents=inputs["input_latents"],
                gt_video_tensor=gt_video_tensor,
                vfi_stride=int(inputs.get("vfi_stride", 4)),
                keyframes_already_subsampled=gt_keyframes_only,
            )
            w_lat_eff = w_lat[:, :, 1:] if has_first_frame else w_lat
            w_lat_eff = w_lat_eff.to(device=dev, dtype=torch.float32)
            loss_fm_raw = torch.mean(w_lat_eff * (e_v * e_v))
        else:
            one = torch.ones((), device=dev, dtype=torch.float32)
            motion_stats = {
                "motion_w_mean": one,
                "motion_w_p95": one,
                "motion_w_max": one,
                "motion_top5_ratio": one,
            }
            loss_fm_raw = torch.mean(e_v * e_v)

        loss_fm = loss_fm_raw * w_sched
        loss_total = loss_fm

        zero = torch.zeros((), device=dev, dtype=torch.float32)
        if self.config.loss_mode == "vfi_motion" and float(self.config.lambda_temp_lat) > 0.0 and e_v.shape[2] >= 2:
            diff1 = e_v[:, :, 1:] - e_v[:, :, :-1]
            if w_lat_eff is not None:
                w_mid1 = 0.5 * (w_lat_eff[:, :, 1:] + w_lat_eff[:, :, :-1])
                loss_temp_lat_raw = 0.5 * torch.mean(w_mid1 * (diff1 * diff1))
            else:
                loss_temp_lat_raw = 0.5 * torch.mean(diff1 * diff1)
            loss_temp_lat = loss_temp_lat_raw * w_sched
            loss_total = loss_total + float(self.config.lambda_temp_lat) * loss_temp_lat
        else:
            loss_temp_lat = zero

        if self.config.loss_mode == "vfi_motion" and float(self.config.lambda_temp_lat_2nd) > 0.0 and e_v.shape[2] >= 3:
            diff2 = e_v[:, :, 2:] - 2.0 * e_v[:, :, 1:-1] + e_v[:, :, :-2]
            if w_lat_eff is not None:
                w_mid2 = (w_lat_eff[:, :, 2:] + 2.0 * w_lat_eff[:, :, 1:-1] + w_lat_eff[:, :, :-2]) / 4.0
                loss_temp_lat_2nd_raw = (1.0 / 6.0) * torch.mean(w_mid2 * (diff2 * diff2))
            else:
                loss_temp_lat_2nd_raw = (1.0 / 6.0) * torch.mean(diff2 * diff2)
            loss_temp_lat_2nd = loss_temp_lat_2nd_raw * w_sched
            loss_total = loss_total + float(self.config.lambda_temp_lat_2nd) * loss_temp_lat_2nd
        else:
            loss_temp_lat_2nd = zero

        metrics: dict[str, torch.Tensor] = {
            "fm": loss_fm.detach().float(),
            "temp_lat": loss_temp_lat.detach().float(),
            "temp_lat_2nd": loss_temp_lat_2nd.detach().float(),
            "sigma": sigma.detach().float().to(device=dev),
            "motion_w_mean": motion_stats["motion_w_mean"].detach().float().to(device=dev),
            "motion_w_p95": motion_stats["motion_w_p95"].detach().float().to(device=dev),
            "motion_w_max": motion_stats["motion_w_max"].detach().float().to(device=dev),
            "motion_top5_ratio": motion_stats["motion_top5_ratio"].detach().float().to(device=dev),
        }

        if self.aux_hook is not None:
            hook_kwargs = dict(
                pipe=pipe,
                inputs=inputs,
                noise_pred=noise_pred,
                training_target=training_target,
                timestep=timestep,
                sigma=sigma,
                w_sched=w_sched,
                w_lat=w_lat_eff,
                m_lat_norm=m_lat_eff,
                gt_video_tensor=gt_video_tensor,
            )
            if isinstance(self.aux_hook, VFIAlignedMotionRoIAuxLoss):
                hook_kwargs.update(
                    gate_hit=gate_hit,
                    raw_input_video=raw_input_video,
                    gt_keyframes_only=gt_keyframes_only,
                    has_first_frame=has_first_frame,
                    loss_fm=loss_fm,
                )
            aux_loss, aux_metrics = self.aux_hook(**hook_kwargs)
            if aux_loss is not None:
                loss_total = loss_total + aux_loss
            if aux_metrics:
                for k, v in aux_metrics.items():
                    metrics[k] = v.detach().float().to(device=dev)

        return loss_total, metrics
