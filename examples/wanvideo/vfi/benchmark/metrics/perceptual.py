import math
import os
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core import ModelConfig, load_state_dict
from diffsynth.metrics.lpips import LPIPSMetric
from diffsynth.models.lpips import LPIPSCompute, LPIPSModel, _normalize_tensor
from examples.wanvideo.vfi.benchmark.prepare_metric_weights import resolve_metric_weight_paths


def uint8_thwc_to_minus1_1_tensor(arr_thwc: np.ndarray) -> torch.Tensor:
    """
    Convert `(T, H, W, 3)` uint8 array to `(T, 3, H, W)` float32 tensor in `[-1, 1]`.
    """
    t = torch.from_numpy(arr_thwc).permute(0, 3, 1, 2).to(dtype=torch.float32)
    return (t / 127.5) - 1.0


class OfflineLPIPSEvaluator:
    """
    Offline-capable full-resolution LPIPS evaluator (`alex` or `vgg`) without unintended 512 center-cropping.
    """

    def __init__(
        self,
        net: str = "alex",
        metric_weights_dir: Optional[str] = None,
        offline: bool = False,
        device: str = "cpu",
        batch_size: int = 16,
    ):
        self.net = net
        self.device = device
        self.batch_size = batch_size
        self.available = False
        self.status_reason = "uninitialized"
        self.compute_engine: Optional[LPIPSCompute] = None

        weight_key = f"lpips_{net}"
        local_path: Optional[str] = None
        if metric_weights_dir is not None:
            cand = resolve_metric_weight_paths(metric_weights_dir).get(weight_key)
            if cand and os.path.isfile(cand):
                local_path = cand

        if local_path is not None:
            metric = LPIPSMetric.from_pretrained(
                net=net,
                model_config=ModelConfig(path=local_path),
                device=device,
                batch_size=batch_size,
            )
            self.compute_engine = metric.model
            self.available = True
            self.status_reason = f"loaded_local:{local_path}"
        elif offline:
            self.available = False
            self.status_reason = (
                f"skipped_missing_offline_weight:{weight_key} "
                f"(run `prepare_metric_weights.py --download --metric_weights_dir <dir>`)"
            )
        else:
            metric = LPIPSMetric.from_pretrained(
                net=net,
                device=device,
                batch_size=batch_size,
            )
            self.compute_engine = metric.model
            self.available = True
            self.status_reason = "loaded_pretrained"

    @torch.no_grad()
    def evaluate_sequence(self, pred_thwc: np.ndarray, gt_thwc: np.ndarray) -> Optional[list[float]]:
        if not self.available or self.compute_engine is None:
            return None
        x_pred = uint8_thwc_to_minus1_1_tensor(pred_thwc)
        x_gt = uint8_thwc_to_minus1_1_tensor(gt_thwc)
        scores = self.compute_engine.compute_tensor_batch(x_pred, x_gt)
        return [float(v) for v in scores.tolist()]


# ======================================================================================
# Pure-PyTorch PWC-Net (0 CuPy dependency; compatible with `sniklaus/pytorch-pwc` weights)
# ======================================================================================
def _pwc_backwarp(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
    b, _, h, w = ten_input.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=ten_input.device, dtype=ten_input.dtype),
        torch.linspace(-1.0, 1.0, w, device=ten_input.device, dtype=ten_input.dtype),
        indexing="ij",
    )
    grid_x = xx.unsqueeze(0).expand(b, -1, -1) + ten_flow[:, 0, :, :] / max((w - 1.0) / 2.0, 1e-6)
    grid_y = yy.unsqueeze(0).expand(b, -1, -1) + ten_flow[:, 1, :, :] / max((h - 1.0) / 2.0, 1e-6)
    grid = torch.stack([grid_x, grid_y], dim=-1)
    # Match upstream `sniklaus/pytorch-pwc` `backwarp`: append an all-ones channel and
    # zero out any pixel whose bilinear sample falls even partially outside the image boundary.
    ones = torch.ones((b, 1, h, w), device=ten_input.device, dtype=ten_input.dtype)
    ten_cat = torch.cat([ten_input, ones], dim=1)
    ten_out = F.grid_sample(
        input=ten_cat,
        grid=grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    ten_mask = (ten_out[:, -1:, :, :] > 0.999).to(dtype=ten_out.dtype)
    return ten_out[:, :-1, :, :] * ten_mask


def _pwc_correlation_pure_torch(ten_first: torch.Tensor, ten_second: torch.Tensor, max_disp: int = 4) -> torch.Tensor:
    """
    Exact pure-PyTorch equivalent of PWC-Net's 9x9 local cost-volume correlation kernel (radius=4 -> 81 channels),
    eliminating runtime `cupy` / NVCC compilation requirements on offline GPU nodes.
    """
    b, c, h, w = ten_first.shape
    padded_second = F.pad(ten_second, (max_disp, max_disp, max_disp, max_disp), mode="constant", value=0.0)
    vols = []
    for dy in range(-max_disp, max_disp + 1):
        y0 = dy + max_disp
        for dx in range(-max_disp, max_disp + 1):
            x0 = dx + max_disp
            shifted = padded_second[:, :, y0 : y0 + h, x0 : x0 + w]
            vols.append(torch.mean(ten_first * shifted, dim=1, keepdim=True))
    return torch.cat(vols, dim=1)


class _PWCExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.moduleOne = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleTwo = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleThr = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleFou = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleFiv = nn.Sequential(
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleSix = nn.Sequential(
            nn.Conv2d(128, 196, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(196, 196, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(196, 196, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )

    def forward(self, ten_input: torch.Tensor) -> list[torch.Tensor]:
        ten_one = self.moduleOne(ten_input)
        ten_two = self.moduleTwo(ten_one)
        ten_thr = self.moduleThr(ten_two)
        ten_fou = self.moduleFou(ten_thr)
        ten_fiv = self.moduleFiv(ten_fou)
        ten_six = self.moduleSix(ten_fiv)
        return [ten_one, ten_two, ten_thr, ten_fou, ten_fiv, ten_six]


class _PWCDecoder(nn.Module):
    def __init__(self, int_level: int):
        super().__init__()
        int_previous = [None, None, 81 + 32 + 2 + 2, 81 + 64 + 2 + 2, 81 + 96 + 2 + 2, 81 + 128 + 2 + 2, 81, None][int_level + 1]
        int_current = [None, None, 81 + 32 + 2 + 2, 81 + 64 + 2 + 2, 81 + 96 + 2 + 2, 81 + 128 + 2 + 2, 81, None][int_level + 0]

        if int_level < 6:
            self.moduleUpflow = nn.ConvTranspose2d(2, 2, kernel_size=4, stride=2, padding=1)
            self.moduleUpfeat = nn.ConvTranspose2d(
                int_previous + 128 + 128 + 96 + 64 + 32, 2, kernel_size=4, stride=2, padding=1
            )
            self.fltBackwarp = [None, None, None, 5.0, 2.5, 1.25, 0.625, None][int_level + 1]

        self.moduleOne = nn.Sequential(
            nn.Conv2d(int_current, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleTwo = nn.Sequential(
            nn.Conv2d(int_current + 128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleThr = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128, 96, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleFou = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128 + 96, 64, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleFiv = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128 + 96 + 64, 32, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
        )
        self.moduleSix = nn.Sequential(
            nn.Conv2d(int_current + 128 + 128 + 96 + 64 + 32, 2, kernel_size=3, stride=1, padding=1)
        )

    def forward(
        self,
        ten_first: torch.Tensor,
        ten_second: torch.Tensor,
        obj_previous: Optional[dict],
    ) -> dict:
        if obj_previous is None:
            ten_volume = F.leaky_relu(_pwc_correlation_pure_torch(ten_first, ten_second), negative_slope=0.1, inplace=False)
            ten_feat = ten_volume
        else:
            ten_upflow = self.moduleUpflow(obj_previous["tenFlow"])
            ten_upfeat = self.moduleUpfeat(obj_previous["tenFeat"])
            ten_warped = _pwc_backwarp(ten_second, ten_upflow * self.fltBackwarp)
            ten_volume = F.leaky_relu(_pwc_correlation_pure_torch(ten_first, ten_warped), negative_slope=0.1, inplace=False)
            ten_feat = torch.cat([ten_volume, ten_first, ten_upflow, ten_upfeat], dim=1)

        ten_feat = torch.cat([self.moduleOne(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.moduleTwo(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.moduleThr(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.moduleFou(ten_feat), ten_feat], dim=1)
        ten_feat = torch.cat([self.moduleFiv(ten_feat), ten_feat], dim=1)
        ten_flow = self.moduleSix(ten_feat)
        return {"tenFlow": ten_flow, "tenFeat": ten_feat}


class _PWCRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        ch_in = 81 + 32 + 2 + 2 + 128 + 128 + 96 + 64 + 32
        self.moduleMain = nn.Sequential(
            nn.Conv2d(ch_in, 128, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=4, dilation=4),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(128, 96, kernel_size=3, stride=1, padding=8, dilation=8),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(96, 64, kernel_size=3, stride=1, padding=16, dilation=16),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.LeakyReLU(inplace=False, negative_slope=0.1),
            nn.Conv2d(32, 2, kernel_size=3, stride=1, padding=1, dilation=1),
        )

    def forward(self, ten_input: torch.Tensor) -> torch.Tensor:
        return self.moduleMain(ten_input)


class PurePyTorchPWCNet(nn.Module):
    """
    Pure-PyTorch PWC-Net matching `sniklaus/pytorch-pwc` (`network-default.pytorch`) state_dict layout.
    Inputs `img1, img2` are RGB `(B, 3, H, W)` in `[0, 1]` (internally converted to BGR as expected by PWC-Net).
    """

    def __init__(self):
        super().__init__()
        self.moduleExtractor = _PWCExtractor()
        self.moduleTwo = _PWCDecoder(2)
        self.moduleThr = _PWCDecoder(3)
        self.moduleFou = _PWCDecoder(4)
        self.moduleFiv = _PWCDecoder(5)
        self.moduleSix = _PWCDecoder(6)
        self.moduleRefiner = _PWCRefiner()
        self.eval()

    def load_compatible_state_dict(self, state_dict: dict) -> None:
        cleaned = {}
        for k, v in state_dict.items():
            nk = k.replace("module.", "") if k.startswith("module.") else k
            cleaned[nk] = v
        self.load_state_dict(cleaned, strict=True)
        self.eval()

    @torch.no_grad()
    def forward(self, rgb_first_01: torch.Tensor, rgb_second_01: torch.Tensor) -> torch.Tensor:
        # PWC-Net `network-default.pytorch` expects BGR [0, 1]
        bgr1 = rgb_first_01[:, [2, 1, 0], :, :]
        bgr2 = rgb_second_01[:, [2, 1, 0], :, :]
        _, _, h_orig, w_orig = bgr1.shape
        h_pad = int(math.ceil(h_orig / 64.0) * 64)
        w_pad = int(math.ceil(w_orig / 64.0) * 64)

        if h_pad != h_orig or w_pad != w_orig:
            bgr1_in = F.interpolate(bgr1, size=(h_pad, w_pad), mode="bilinear", align_corners=False)
            bgr2_in = F.interpolate(bgr2, size=(h_pad, w_pad), mode="bilinear", align_corners=False)
        else:
            bgr1_in, bgr2_in = bgr1, bgr2

        f1 = self.moduleExtractor(bgr1_in)
        f2 = self.moduleExtractor(bgr2_in)

        obj = self.moduleSix(f1[-1], f2[-1], None)
        obj = self.moduleFiv(f1[-2], f2[-2], obj)
        obj = self.moduleFou(f1[-3], f2[-3], obj)
        obj = self.moduleThr(f1[-4], f2[-4], obj)
        obj = self.moduleTwo(f1[-5], f2[-5], obj)

        flow = obj["tenFlow"] + self.moduleRefiner(obj["tenFeat"])
        flow = 20.0 * F.interpolate(flow, size=(h_orig, w_orig), mode="bilinear", align_corners=False)
        flow[:, 0, :, :] *= float(w_orig) / float(w_pad)
        flow[:, 1, :, :] *= float(h_orig) / float(h_pad)
        return flow


def compute_flolpips_from_models(
    lpips_alex_model: LPIPSModel,
    pwc_model: PurePyTorchPWCNet,
    pred_curr_m11: torch.Tensor,
    gt_curr_m11: torch.Tensor,
    pred_prev_01: torch.Tensor,
    gt_prev_01: torch.Tensor,
    pred_next_01: torch.Tensor,
    gt_next_01: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute FloLPIPS (Danier et al., PCS 2022 / AAAI 2024) on batch `(B, 3, H, W)`:
      1. Estimate bidirectional optical flow distortion maps E_bwd = ||F(pred->prev) - F(gt->prev)||_2
         and E_fwd = ||F(pred->next) - F(gt->next)||_2, averaging E_flow = 0.5 * (E_bwd + E_fwd).
      2. Spatially weight each LPIPS AlexNet layer difference map by pooled E_flow + eps (note: when
         E_flow == 0 everywhere, weights are uniform 1/(H_l*W_l), reducing identically to standard LPIPS).
    """
    lpips_alex_model.eval()
    pwc_model.eval()

    pred_curr_01 = (pred_curr_m11 + 1.0) * 0.5
    gt_curr_01 = (gt_curr_m11 + 1.0) * 0.5

    flow_pred_bwd = pwc_model(pred_curr_01, pred_prev_01)
    flow_gt_bwd = pwc_model(gt_curr_01, gt_prev_01)
    epe_bwd = torch.norm(flow_pred_bwd - flow_gt_bwd, p=2, dim=1, keepdim=True)

    flow_pred_fwd = pwc_model(pred_curr_01, pred_next_01)
    flow_gt_fwd = pwc_model(gt_curr_01, gt_next_01)
    epe_fwd = torch.norm(flow_pred_fwd - flow_gt_fwd, p=2, dim=1, keepdim=True)

    epe_map = 0.5 * (epe_bwd + epe_fwd)  # (B, 1, H, W)

    in0 = lpips_alex_model.scaling_layer(pred_curr_m11)
    in1 = lpips_alex_model.scaling_layer(gt_curr_m11)
    feats0 = lpips_alex_model.net(in0)
    feats1 = lpips_alex_model.net(in1)

    total = torch.zeros((pred_curr_m11.shape[0],), dtype=torch.float32, device=pred_curr_m11.device)
    for layer_idx in range(lpips_alex_model.num_layers):
        diff = (_normalize_tensor(feats0[layer_idx]) - _normalize_tensor(feats1[layer_idx])) ** 2
        lin_layer = getattr(lpips_alex_model, f"lin{layer_idx}")
        spatial_diff = lin_layer(diff)  # (B, 1, H_l, W_l)
        _, _, hl, wl = spatial_diff.shape
        w_map = F.adaptive_avg_pool2d(epe_map, output_size=(hl, wl)) + eps
        w_norm = w_map / w_map.sum(dim=(2, 3), keepdim=True).clamp_min(1e-12)
        layer_score = (spatial_diff * w_norm).sum(dim=(1, 2, 3))
        total = total + layer_score
    return total.detach().cpu()


class OfflineFloLPIPSEvaluator:
    """
    100% pure-PyTorch, offline-ready FloLPIPS evaluator (requires `lpips/alexnet.safetensors` + `flolpips/pwc_net.pth`).
    """

    def __init__(
        self,
        metric_weights_dir: Optional[str] = None,
        pwc_weight_path: Optional[str] = None,
        lpips_alex_evaluator: Optional[OfflineLPIPSEvaluator] = None,
        offline: bool = False,
        device: str = "cpu",
        batch_size: int = 8,
    ):
        self.device = device
        self.batch_size = batch_size
        self.available = False
        self.status_reason = "uninitialized"
        self.pwc_model: Optional[PurePyTorchPWCNet] = None
        self.lpips_model: Optional[LPIPSModel] = None

        if lpips_alex_evaluator is not None and lpips_alex_evaluator.available:
            self.lpips_model = lpips_alex_evaluator.compute_engine.model
        else:
            helper = OfflineLPIPSEvaluator(
                net="alex", metric_weights_dir=metric_weights_dir, offline=offline, device=device, batch_size=batch_size
            )
            if helper.available and helper.compute_engine is not None:
                self.lpips_model = helper.compute_engine.model

        resolved_pwc = pwc_weight_path
        if resolved_pwc is None and metric_weights_dir is not None:
            cand = resolve_metric_weight_paths(metric_weights_dir).get("flolpips_pwc")
            if cand and os.path.isfile(cand):
                resolved_pwc = cand

        if self.lpips_model is None:
            self.status_reason = "skipped_missing_lpips_alex_weight"
            return

        if resolved_pwc is not None and os.path.isfile(resolved_pwc):
            pwc = PurePyTorchPWCNet()
            sd = torch.load(resolved_pwc, map_location="cpu", weights_only=False)
            pwc.load_compatible_state_dict(sd)
            self.pwc_model = pwc.to(device).eval()
            self.available = True
            self.status_reason = f"loaded_local:{resolved_pwc}"
        else:
            self.available = False
            self.status_reason = (
                "skipped_missing_pwc_weight "
                "(place `flolpips/pwc_net.pth` via `prepare_metric_weights.py --download`)"
            )

    @torch.no_grad()
    def evaluate_interpolated_frames(
        self,
        pred_thwc: np.ndarray,
        gt_thwc: np.ndarray,
        interp_positions: list[int],
    ) -> Optional[float]:
        """
        Evaluate FloLPIPS over all `interp_positions` `t` (using `t-1` and `t+1` as temporal anchors).
        """
        if not self.available or self.pwc_model is None or self.lpips_model is None:
            return None
        t_len = pred_thwc.shape[0]
        valid_pos = [t for t in interp_positions if 0 < t < (t_len - 1)]
        if not valid_pos:
            return None

        scores: list[torch.Tensor] = []
        step = max(1, self.batch_size)
        for start in range(0, len(valid_pos), step):
            idx_chunk = valid_pos[start : start + step]
            prev_idx = [t - 1 for t in idx_chunk]
            next_idx = [t + 1 for t in idx_chunk]

            p_curr = uint8_thwc_to_minus1_1_tensor(pred_thwc[idx_chunk]).to(self.device)
            g_curr = uint8_thwc_to_minus1_1_tensor(gt_thwc[idx_chunk]).to(self.device)
            p_prev = (torch.from_numpy(pred_thwc[prev_idx]).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)) / 255.0
            g_prev = (torch.from_numpy(gt_thwc[prev_idx]).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)) / 255.0
            p_next = (torch.from_numpy(pred_thwc[next_idx]).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)) / 255.0
            g_next = (torch.from_numpy(gt_thwc[next_idx]).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32)) / 255.0

            batch_scores = compute_flolpips_from_models(
                lpips_alex_model=self.lpips_model,
                pwc_model=self.pwc_model,
                pred_curr_m11=p_curr,
                gt_curr_m11=g_curr,
                pred_prev_01=p_prev,
                gt_prev_01=g_prev,
                pred_next_01=p_next,
                gt_next_01=g_next,
            )
            scores.append(batch_scores)
        merged = torch.cat(scores, dim=0)
        return float(merged.mean().item())
