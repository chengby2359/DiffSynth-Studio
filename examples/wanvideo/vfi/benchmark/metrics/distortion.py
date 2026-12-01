import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def frames_to_uint8_array(frames: list[Image.Image]) -> np.ndarray:
    """
    Stack RGB PIL frames into a contiguous `(T, H, W, 3)` uint8 numpy array.
    """
    if len(frames) == 0:
        raise ValueError("`frames` cannot be empty.")
    expected_size = frames[0].size
    arrays = []
    for idx, im in enumerate(frames):
        if im.size != expected_size:
            raise ValueError(
                f"Frame {idx} size {im.size} does not match frame 0 size {expected_size}."
            )
        arrays.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return np.stack(arrays, axis=0)


def compute_psnr_per_frame(pred_thwc: np.ndarray, gt_thwc: np.ndarray) -> list[float]:
    """
    Compute standard RGB float64 PSNR per frame (in dB; capped at 100.0 dB for identical frames).
    """
    if pred_thwc.shape != gt_thwc.shape:
        raise ValueError(f"Shape mismatch in PSNR: pred {pred_thwc.shape} vs gt {gt_thwc.shape}.")
    diff = pred_thwc.astype(np.float64) - gt_thwc.astype(np.float64)
    mse_per_frame = np.mean(diff * diff, axis=(1, 2, 3))
    out: list[float] = []
    for mse in mse_per_frame:
        if mse < 1e-10:
            out.append(100.0)
        else:
            out.append(float(20.0 * math.log10(255.0 / math.sqrt(float(mse)))))
    return out


def _gaussian_kernel_2d(
    window_size: int = 11,
    sigma: float = 1.5,
    channels: int = 3,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g).unsqueeze(0).unsqueeze(0)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


@torch.no_grad()
def compute_ssim_per_frame(
    pred_thwc: np.ndarray,
    gt_thwc: np.ndarray,
    device: torch.device | str = "cpu",
    batch_size: int = 32,
) -> list[float]:
    """
    Batched PyTorch SSIM per frame using an 11x11 Gaussian window (sigma=1.5), matching `infer_vfi.py`.
    """
    if pred_thwc.shape != gt_thwc.shape:
        raise ValueError(f"Shape mismatch in SSIM: pred {pred_thwc.shape} vs gt {gt_thwc.shape}.")
    t_len, h, w, _ = pred_thwc.shape
    win_size = min(11, h if h % 2 == 1 else max(1, h - 1), w if w % 2 == 1 else max(1, w - 1))
    pad = win_size // 2
    window = _gaussian_kernel_2d(window_size=win_size, sigma=1.5, channels=3, device=device)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    scores: list[float] = []
    step = max(1, batch_size)
    for start in range(0, t_len, step):
        p_chunk = (
            torch.from_numpy(pred_thwc[start : start + step])
            .permute(0, 3, 1, 2)
            .to(device=device, dtype=torch.float32)
        )
        g_chunk = (
            torch.from_numpy(gt_thwc[start : start + step])
            .permute(0, 3, 1, 2)
            .to(device=device, dtype=torch.float32)
        )
        mu_x = F.conv2d(p_chunk, window, padding=pad, groups=3)
        mu_y = F.conv2d(g_chunk, window, padding=pad, groups=3)
        mu_x_sq = mu_x.pow(2)
        mu_y_sq = mu_y.pow(2)
        mu_xy = mu_x * mu_y

        sigma_x_sq = F.conv2d(p_chunk * p_chunk, window, padding=pad, groups=3) - mu_x_sq
        sigma_y_sq = F.conv2d(g_chunk * g_chunk, window, padding=pad, groups=3) - mu_y_sq
        sigma_xy = F.conv2d(p_chunk * g_chunk, window, padding=pad, groups=3) - mu_xy

        ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
            (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
        )
        per_img = ssim_map.mean(dim=(1, 2, 3)).detach().cpu().tolist()
        scores.extend(float(v) for v in per_img)
    return scores


def partition_frame_scores(
    per_frame_scores: list[float],
    keyframe_positions: list[int],
    interp_positions: list[int],
) -> dict[str, Optional[float]]:
    """
    Strictly separate `interpolated` (primary fair metric), `keyframes` (VAE fidelity check), and `all`.
    """
    interp_vals = [per_frame_scores[i] for i in interp_positions if i < len(per_frame_scores)]
    key_vals = [per_frame_scores[i] for i in keyframe_positions if i < len(per_frame_scores)]
    all_vals = list(per_frame_scores)
    return {
        "interpolated": float(np.mean(interp_vals)) if interp_vals else None,
        "keyframes": float(np.mean(key_vals)) if key_vals else None,
        "all": float(np.mean(all_vals)) if all_vals else None,
    }


def compute_temporal_boundary_jump(
    pred_thwc: np.ndarray,
    gt_thwc: np.ndarray,
    keyframe_positions: list[int],
) -> dict[str, Optional[float]]:
    """
    Diagnose staircase / freeze-and-jump / chunk-boundary temporal discontinuities (inspired by LDF-VFI Fig. 6):
      - `temporal_diff_mae`: mean | ||I_t^pred - I_{t-1}^pred||_1 - ||I_t^gt - I_{t-1}^gt||_1 | (0 = exact motion pacing).
      - `boundary_jump_ratio`: mean over keyframe intervals `[p_k, p_{k+1}]` of `max_{t} D_pred[t] / mean_{t} D_pred[t]`.
        For uniform smooth motion this equals `1.0`; for any freeze-and-jump staircase (whether at midpoint `nearest`
        or at keyframe boundary `repeat_interleave` / sliding-window seam) it spikes toward `interp_factor` (e.g. ~4.0 for 4x).
      - `norm_boundary_jump_ratio`: `boundary_jump_ratio` normalized by GT's interval peak-to-mean ratio (~1.0 = natural pacing,
        >>1.0 = temporal jump / stutter artifact).
    """
    t_len = pred_thwc.shape[0]
    if t_len < 3 or len(keyframe_positions) < 2:
        return {
            "temporal_diff_mae": None,
            "boundary_jump_ratio": None,
            "norm_boundary_jump_ratio": None,
        }

    p_f = pred_thwc.astype(np.float32)
    g_f = gt_thwc.astype(np.float32)

    d_pred = np.mean(np.abs(p_f[1:] - p_f[:-1]), axis=(1, 2, 3))  # length T - 1
    d_gt = np.mean(np.abs(g_f[1:] - g_f[:-1]), axis=(1, 2, 3))    # length T - 1
    temporal_diff_mae = float(np.mean(np.abs(d_pred - d_gt)))

    eps = 1e-3
    pred_interval_ratios: list[float] = []
    gt_interval_ratios: list[float] = []
    for seg_i in range(len(keyframe_positions) - 1):
        p0 = keyframe_positions[seg_i]
        p1 = keyframe_positions[seg_i + 1]
        if p1 - p0 < 2:
            continue
        seg_dp = d_pred[p0:p1]
        seg_dg = d_gt[p0:p1]
        pred_interval_ratios.append(float((np.max(seg_dp) + eps) / (np.mean(seg_dp) + eps)))
        gt_interval_ratios.append(float((np.max(seg_dg) + eps) / (np.mean(seg_dg) + eps)))

    if not pred_interval_ratios:
        return {
            "temporal_diff_mae": temporal_diff_mae,
            "boundary_jump_ratio": None,
            "norm_boundary_jump_ratio": None,
        }

    raw_ratio = float(np.mean(pred_interval_ratios))
    gt_ratio = float(np.mean(gt_interval_ratios))
    norm_ratio = float(raw_ratio / max(gt_ratio, 1e-6))

    return {
        "temporal_diff_mae": temporal_diff_mae,
        "boundary_jump_ratio": raw_ratio,
        "norm_boundary_jump_ratio": norm_ratio,
    }
