import contextlib
import math
import os
import sys
import types
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation.schema import (
    CurationGateConfig,
    assign_motion_bucket,
)

DEFAULT_LOCAL_SEA_RAFT_REPO = r"D:\Code\vfi\SEA-RAFT"
FLOW_BACKENDS = ("sea_raft", "pwcnet", "raft_small", "diff_proxy")


def _to_tchw_float255(
    frames: torch.Tensor | np.ndarray,
    device: torch.device | str = "cpu",
    assume_255: bool = False,
) -> torch.Tensor:
    """
    Convert `(T, H, W, 3)` uint8/float or `(T, 3, H, W)` tensor into `(T, 3, H, W)` float32 in `[0, 255]`.
    """
    is_uint8 = False
    if isinstance(frames, np.ndarray):
        is_uint8 = frames.dtype == np.uint8
        t = torch.from_numpy(frames)
    else:
        is_uint8 = frames.dtype == torch.uint8
        t = frames
    if t.ndim != 4:
        raise ValueError(f"Expected 4D video tensor, got shape={tuple(t.shape)}")
    if t.shape[-1] == 3 and t.shape[1] != 3:
        t = t.permute(0, 3, 1, 2)
    target_device = torch.device(device)
    if t.device != target_device or t.dtype != torch.float32:
        t = t.to(device=target_device, dtype=torch.float32)
    if not assume_255 and not is_uint8 and t.numel() > 0 and float(t.max().item()) <= 1.05:
        t = t * 255.0
    return t.contiguous()


def _rgb_to_luma(tchw_255: torch.Tensor) -> torch.Tensor:
    """
    Convert `(T, 3, H, W)` in `[0, 255]` to `(T, 1, H, W)` BT.601 luminance in `[0, 255]`.
    """
    r, g, b = tchw_255[:, 0:1], tchw_255[:, 1:2], tchw_255[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _sobel_3x3_valid(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact 3x3 valid-padding Sobel horizontal (`gx`) and vertical (`gy`) gradients via pure tensor slicing.
    Mathematically identical to `F.conv2d` with standard 3x3 Sobel kernels while avoiding cuDNN 1-channel
    FP32 kernel hangs on A100 GPUs and eliminating cuDNN workspace overhead.
    """
    gx = (
        (img[:, :, :-2, 2:] - img[:, :, :-2, :-2])
        + 2.0 * (img[:, :, 1:-1, 2:] - img[:, :, 1:-1, :-2])
        + (img[:, :, 2:, 2:] - img[:, :, 2:, :-2])
    )
    gy = (
        (img[:, :, 2:, :-2] - img[:, :, :-2, :-2])
        + 2.0 * (img[:, :, 2:, 1:-1] - img[:, :, :-2, 1:-1])
        + (img[:, :, 2:, 2:] - img[:, :, :-2, 2:])
    )
    return gx, gy


# ======================================================================================
# 1. D1: Shot-Cut Segmentation & Temporal Integrity (Duplicate / Pulldown Detection)
# ======================================================================================
@torch.no_grad()
def _compute_transition_signals_chunk(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    t_len, _, h, w = x.shape
    l1_diff = (x[1:] - x[:-1]).abs().mean(dim=(1, 2, 3))  # (T-1,)

    # 4x4 spatial grid x 3 channels x 16 intensity bins -> (T, 48, 16) normalized histograms
    gh, gw = 4, 4
    crop_h = (h // gh) * gh
    crop_w = (w // gw) * gw
    if crop_h == 0 or crop_w == 0:
        hist_dist = torch.zeros((t_len - 1,), device=x.device, dtype=torch.float32)
    else:
        n_cells = 3 * gh * gw
        n_pix = max((crop_h // gh) * (crop_w // gw), 1)
        hist = torch.empty((t_len, n_cells, 16), device=x.device, dtype=torch.float32)
        bin_ids = torch.arange(16, device=x.device, dtype=torch.uint8).view(1, 1, 1, 16)
        chunk_t = 32
        for t0 in range(0, t_len, chunk_t):
            t1 = min(t_len, t0 + chunk_t)
            xg = x[t0:t1, :, :crop_h, :crop_w].reshape(t1 - t0, 3, gh, crop_h // gh, gw, crop_w // gw)
            xg = xg.permute(0, 1, 2, 4, 3, 5).reshape(t1 - t0, n_cells, n_pix)
            bins = torch.clamp((xg * 0.0625).to(torch.int32), 0, 15).to(torch.uint8)
            hist[t0:t1] = (bins.unsqueeze(-1) == bin_ids).sum(dim=2, dtype=torch.float32) / float(n_pix)
        # L1 distance between normalized probability distributions is in [0, 2]; divide by 2 -> [0, 1]
        hist_dist = 0.5 * (hist[1:] - hist[:-1]).abs().sum(dim=-1).mean(dim=-1)  # (T-1,)

    return (
        l1_diff.cpu().numpy().astype(np.float32),
        hist_dist.cpu().numpy().astype(np.float32),
    )


@torch.no_grad()
def compute_frame_transition_signals(
    frames: torch.Tensor | np.ndarray,
    device: str = "cpu",
    assume_255: bool = False,
    chunk_frames: int = 256,
) -> dict[str, np.ndarray]:
    """
    Compute per-transition frame difference `l1_diff[t]` and 4x4 spatial-grid 16-bin RGB histogram L1
    distance `hist_dist[t]` for `t = 0 .. T - 2` (in `[0, 1]` scale for histogram distance).

    Streams long sequences (`T > chunk_frames`) in overlapping chunks of `chunk_frames + 1` frames
    so peak CPU/GPU memory stays bounded (< 300 MB even on 5,000+ frame HFR videos) while remaining
    mathematically identical to full-sequence evaluation.
    """
    if isinstance(frames, np.ndarray):
        if frames.ndim != 4:
            raise ValueError(f"Expected 4D video array, got shape={tuple(frames.shape)}")
        t_len = int(frames.shape[0])
        is_uint8 = frames.dtype == np.uint8
    else:
        if frames.ndim != 4:
            raise ValueError(f"Expected 4D video tensor, got shape={tuple(frames.shape)}")
        t_len = int(frames.shape[0])
        is_uint8 = frames.dtype == torch.uint8

    if t_len < 2:
        empty = np.zeros((0,), dtype=np.float32)
        return {"l1_diff": empty, "hist_dist": empty}

    step = max(2, int(chunk_frames))
    if t_len <= step + 1:
        x = _to_tchw_float255(frames, device=device, assume_255=assume_255)
        l1_np, hd_np = _compute_transition_signals_chunk(x)
        return {"l1_diff": l1_np, "hist_dist": hd_np}

    scale_255 = False
    if not assume_255 and not is_uint8:
        max_val = float(frames.max()) if isinstance(frames, np.ndarray) else float(frames.max().item())
        scale_255 = max_val <= 1.05

    l1_out = np.empty((t_len - 1,), dtype=np.float32)
    hd_out = np.empty((t_len - 1,), dtype=np.float32)
    for t0 in range(0, t_len - 1, step):
        t1 = min(t_len - 1, t0 + step)
        sub_x = _to_tchw_float255(frames[t0 : t1 + 1], device=device, assume_255=True)
        if scale_255:
            sub_x = sub_x * 255.0
        c_l1, c_hd = _compute_transition_signals_chunk(sub_x)
        l1_out[t0:t1] = c_l1
        hd_out[t0:t1] = c_hd

    return {"l1_diff": l1_out, "hist_dist": hd_out}


def segment_single_shots(
    frames: torch.Tensor | np.ndarray,
    min_segment_len: int = 65,
    cut_peak_ratio_thresh: float = 6.0,
    hist_cut_thresh: float = 0.42,
    device: str = "cpu",
    assume_255: bool = False,
) -> tuple[list[tuple[int, int]], dict[str, np.ndarray]]:
    """
    Split a raw `[0, T)` video into contiguous cut-free `[start, end)` segments (`end` exclusive)
    of length `>= min_segment_len`.
    A transition `t -> t+1` is flagged as a cut if:
      - `hist_dist[t] >= hist_cut_thresh` AND local peak ratio `>= 2.8`, OR
      - `l1_diff[t] >= 18.0` AND local peak ratio `>= cut_peak_ratio_thresh`.
    """
    sigs = compute_frame_transition_signals(frames, device=device, assume_255=assume_255)
    l1 = sigs["l1_diff"]
    hd = sigs["hist_dist"]
    total_t = len(l1) + 1
    if total_t < min_segment_len:
        return [], sigs

    cut_indices: list[int] = []
    win_rad = 8
    for t in range(len(l1)):
        lo = max(0, t - win_rad)
        hi = min(len(l1), t + win_rad + 1)
        neighbors = np.concatenate([l1[lo:t], l1[t + 1 : hi]])
        local_med = float(np.median(neighbors)) if neighbors.size > 0 else float(np.median(l1))
        peak_ratio = float(l1[t]) / max(local_med, 0.5)

        h_neighbors = np.concatenate([hd[lo:t], hd[t + 1 : hi]])
        h_med = float(np.median(h_neighbors)) if h_neighbors.size > 0 else float(np.median(hd))
        h_ratio = float(hd[t]) / max(h_med, 0.03)

        is_cut = (
            (float(hd[t]) >= hist_cut_thresh and h_ratio >= 2.5)
            or (float(l1[t]) >= 18.0 and peak_ratio >= cut_peak_ratio_thresh)
            or (peak_ratio >= cut_peak_ratio_thresh * 1.5 and float(l1[t]) >= 10.0)
        )
        if is_cut:
            cut_indices.append(t + 1)

    boundaries = [0] + cut_indices + [total_t]
    segments: list[tuple[int, int]] = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        if e - s >= min_segment_len:
            segments.append((int(s), int(e)))
    return segments, sigs


def compute_temporal_integrity_from_signals(
    l1: np.ndarray,
    hd: np.ndarray,
    dup_pixel_diff_thresh: float = 0.55,
) -> dict[str, float]:
    """
    Compute `cut_peak_ratio`, `hist_cut_max`, and `dup_ratio` directly from precomputed per-transition
    `l1_diff` and `hist_dist` arrays (zero recomputation when slicing shot-segmentation signals).
    """
    if l1.size == 0:
        return {"cut_peak_ratio": 1.0, "hist_cut_max": 0.0, "dup_ratio": 0.0}

    med_diff = float(np.median(l1))
    max_diff = float(np.max(l1))
    cut_peak_ratio = max_diff / max(med_diff, 0.5)
    hist_cut_max = float(np.max(hd))

    # Only count dropped/duplicated frames as stutter if the clip actually exhibits motion
    if max_diff > 1.8 and med_diff > 0.8:
        adaptive_dup_thresh = max(dup_pixel_diff_thresh, 0.08 * med_diff)
        is_dup = l1 < adaptive_dup_thresh
        dup_ratio = float(np.mean(is_dup))
    else:
        dup_ratio = 0.0

    return {
        "cut_peak_ratio": float(cut_peak_ratio),
        "hist_cut_max": float(hist_cut_max),
        "dup_ratio": float(dup_ratio),
    }


@torch.no_grad()
def compute_temporal_integrity_metrics(
    window_frames: torch.Tensor | np.ndarray,
    dup_pixel_diff_thresh: float = 0.55,
    device: str = "cpu",
) -> dict[str, float]:
    """
    Compute `cut_peak_ratio`, `hist_cut_max`, and `dup_ratio` over a 65-frame window.
    `dup_ratio` catches 3:2 pulldown / dropped-frame stutter: transitions where `l1_diff[t]` drops
    near zero (`< dup_pixel_diff_thresh` or `< 0.08 * median_diff`) inside an otherwise moving clip.
    """
    sigs = compute_frame_transition_signals(window_frames, device=device)
    return compute_temporal_integrity_from_signals(
        sigs["l1_diff"], sigs["hist_dist"], dup_pixel_diff_thresh=dup_pixel_diff_thresh
    )


# ======================================================================================
# 2. D2 & D5: Spatial Cleanliness (Sharpness, Blur Ratio, Overlay/Logo, Blockiness) & Gain
# ======================================================================================
@torch.no_grad()
def compute_spatial_cleanliness_metrics(
    window_frames: torch.Tensor | np.ndarray,
    vfi_stride: int = 4,
    device: str = "cpu",
    assume_255: bool = False,
) -> dict[str, float]:
    """
    Vectorized pure-PyTorch spatial cleanliness & artifact quantification:
      - `sharpness`: Sobel Tenengrad edge magnitude mean (excluding black/white letterbox bars)
      - `blur_ratio`: `sharpness(interpolated_frames) / sharpness(keyframes)`
      - `letterbox_ratio`: top/bottom/left/right constant border bar area fraction
      - `overlay_ratio`: OCR-free static watermark / subtitle / TV logo area fraction
      - `blockiness`: 8x8 macroblock boundary discontinuity index
    """
    x = _to_tchw_float255(window_frames, device=device, assume_255=assume_255)
    luma = _rgb_to_luma(x)  # (T, 1, H, W)
    t_len, _, h, w = luma.shape

    # 1. Detect top/bottom/left/right constant letterbox / pillarbox bars
    row_std = luma.std(dim=(0, 3)).squeeze(0)   # (H,)
    row_mean = luma.mean(dim=(0, 3)).squeeze(0)  # (H,)
    is_bar_row = ((row_std < 2.5) & ((row_mean < 18.0) | (row_mean > 242.0))).cpu().tolist()
    top_bars = 0
    while top_bars < h // 3 and is_bar_row[top_bars]:
        top_bars += 1
    bot_bars = 0
    while bot_bars < h // 3 and is_bar_row[h - 1 - bot_bars]:
        bot_bars += 1

    col_std = luma.std(dim=(0, 2)).squeeze(0)   # (W,)
    col_mean = luma.mean(dim=(0, 2)).squeeze(0)  # (W,)
    is_bar_col = ((col_std < 2.5) & ((col_mean < 18.0) | (col_mean > 242.0))).cpu().tolist()
    left_bars = 0
    while left_bars < w // 3 and is_bar_col[left_bars]:
        left_bars += 1
    right_bars = 0
    while right_bars < w // 3 and is_bar_col[w - 1 - right_bars]:
        right_bars += 1

    active_h = max(16, h - top_bars - bot_bars)
    active_w = max(16, w - left_bars - right_bars)
    letterbox_ratio = 1.0 - float(active_h * active_w) / float(max(h * w, 1))

    active_luma = luma[:, :, top_bars : h - bot_bars if bot_bars > 0 else h, left_bars : w - right_bars if right_bars > 0 else w]

    # 2. Sobel Tenengrad sharpness per frame (pure tensor slicing -> zero cuDNN conv2d dependency)
    if active_luma.shape[-2] >= 3 and active_luma.shape[-1] >= 3:
        gx, gy = _sobel_3x3_valid(active_luma)
        grad_mag = gx.mul_(gx).add_(gy.mul_(gy)).add_(1e-6).sqrt_()  # (T, 1, H'-2, W'-2)
        per_frame_sharp = grad_mag.mean(dim=(1, 2, 3))                # (T,)
        sharpness = float(per_frame_sharp.mean().item())

        if t_len > vfi_stride:
            key_mask = torch.zeros(t_len, dtype=torch.bool, device=x.device)
            key_mask[::vfi_stride] = True
            inter_mask = ~key_mask
            key_sharp = float(per_frame_sharp[key_mask].mean().item())
            inter_sharp = float(per_frame_sharp[inter_mask].mean().item()) if inter_mask.any() else key_sharp
            blur_ratio = inter_sharp / max(key_sharp, 1e-3)
        else:
            blur_ratio = 1.0
    else:
        grad_mag = active_luma.new_zeros((t_len, 1, 0, 0))
        sharpness = 0.0
        blur_ratio = 1.0

    # 3. OCR-free static watermark / subtitle / TV logo detection:
    #    Pixels that remain temporally frozen (`temporal_std < 3.0`) while carrying strong spatial edges
    #    (`mean_grad > 38.0`) inside a video that has global/local scene motion.
    frame_motion_med = float((active_luma[1:] - active_luma[:-1]).abs().mean(dim=(1, 2, 3)).median().item()) if t_len > 1 else 0.0
    if frame_motion_med > 1.5 and grad_mag.numel() > 0:
        inner_luma = active_luma[:, :, 1:-1, 1:-1]
        temp_std = inner_luma.std(dim=0)        # (1, H'-2, W'-2)
        mean_grad = grad_mag.mean(dim=0)        # (1, H'-2, W'-2)
        static_edge_mask = (temp_std < 3.0) & (mean_grad > 38.0)
        # Dilate with 5x5 max-pool to cover filled text glyph interiors around static edges
        dilated_overlay = F.max_pool2d(static_edge_mask.float().unsqueeze(0), kernel_size=5, stride=1, padding=2)
        overlay_ratio = float(dilated_overlay.mean().item())
    else:
        overlay_ratio = 0.0

    # 4. 8x8 macroblock boundary blockiness index
    if active_luma.shape[-2] >= 24 and active_luma.shape[-1] >= 24:
        dh = (active_luma[:, :, 1:, :] - active_luma[:, :, :-1, :]).abs().mean(dim=(0, 1, 3))  # (H'-1,)
        dw = (active_luma[:, :, :, 1:] - active_luma[:, :, :, :-1]).abs().mean(dim=(0, 1, 2))  # (W'-1,)
        h_idx = torch.arange(dh.shape[0], device=x.device)
        w_idx = torch.arange(dw.shape[0], device=x.device)
        b_h = dh[h_idx % 8 == 7].mean() / torch.clamp(dh[h_idx % 8 != 7].mean(), min=0.25)
        b_w = dw[w_idx % 8 == 7].mean() / torch.clamp(dw[w_idx % 8 != 7].mean(), min=0.25)
        blockiness = float(0.5 * (b_h + b_w).item())
    else:
        blockiness = 1.0

    return {
        "sharpness": sharpness,
        "blur_ratio": float(blur_ratio),
        "letterbox_ratio": float(letterbox_ratio),
        "overlay_ratio": float(overlay_ratio),
        "blockiness": float(blockiness),
    }


@torch.no_grad()
def precompute_video_stage1_maps(x_dev: torch.Tensor) -> dict:
    """
    Precompute per-video Stage-1 spatial maps (luminance, letterbox mask, Sobel gradient magnitude,
    per-frame sharpness, luma transitions, and 8x8 boundary diffs) ONCE on `x_dev` `(T, 3, H, W)`
    in `[0, 255]` so overlapping sliding windows reuse all heavy 2D ops without redundant work.
    """
    luma = _rgb_to_luma(x_dev)  # (T, 1, H, W)
    t_len, _, h, w = luma.shape

    row_std = luma.std(dim=(0, 3)).squeeze(0)
    row_mean = luma.mean(dim=(0, 3)).squeeze(0)
    col_std = luma.std(dim=(0, 2)).squeeze(0)
    col_mean = luma.mean(dim=(0, 2)).squeeze(0)
    is_bar_row_t = (row_std < 2.5) & ((row_mean < 18.0) | (row_mean > 242.0))
    is_bar_col_t = (col_std < 2.5) & ((col_mean < 18.0) | (col_mean > 242.0))
    bars_cpu = torch.cat([is_bar_row_t, is_bar_col_t], dim=0).cpu().tolist()
    is_bar_row = bars_cpu[:h]
    is_bar_col = bars_cpu[h:]

    top_bars = 0
    while top_bars < h // 3 and is_bar_row[top_bars]:
        top_bars += 1
    bot_bars = 0
    while bot_bars < h // 3 and is_bar_row[h - 1 - bot_bars]:
        bot_bars += 1
    left_bars = 0
    while left_bars < w // 3 and is_bar_col[left_bars]:
        left_bars += 1
    right_bars = 0
    while right_bars < w // 3 and is_bar_col[w - 1 - right_bars]:
        right_bars += 1

    active_h = max(16, h - top_bars - bot_bars)
    active_w = max(16, w - left_bars - right_bars)
    letterbox_ratio = 1.0 - float(active_h * active_w) / float(max(h * w, 1))
    active_luma = luma[:, :, top_bars : h - bot_bars if bot_bars > 0 else h, left_bars : w - right_bars if right_bars > 0 else w]

    if active_luma.shape[-2] >= 3 and active_luma.shape[-1] >= 3:
        gx, gy = _sobel_3x3_valid(active_luma)
        grad_mag = gx.mul_(gx).add_(gy.mul_(gy)).add_(1e-6).sqrt_()  # (T, 1, H'-2, W'-2)
        per_frame_sharp = grad_mag.mean(dim=(1, 2, 3))                # (T,)
    else:
        grad_mag = active_luma.new_zeros((t_len, 1, 0, 0))
        per_frame_sharp = active_luma.new_zeros((t_len,))

    luma_diff = (active_luma[1:] - active_luma[:-1]).abs().mean(dim=(1, 2, 3)) if t_len > 1 else active_luma.new_zeros((0,))

    if active_luma.shape[-2] >= 24 and active_luma.shape[-1] >= 24:
        dh_all = (active_luma[:, :, 1:, :] - active_luma[:, :, :-1, :]).abs().mean(dim=(1, 3))  # (T, H'-1)
        dw_all = (active_luma[:, :, :, 1:] - active_luma[:, :, :, :-1]).abs().mean(dim=(1, 2))  # (T, W'-1)
        h_b_mask = (torch.arange(dh_all.shape[1], device=x_dev.device) % 8) == 7
        w_b_mask = (torch.arange(dw_all.shape[1], device=x_dev.device) % 8) == 7
    else:
        dh_all = None
        dw_all = None
        h_b_mask = None
        w_b_mask = None

    return {
        "letterbox_ratio": float(letterbox_ratio),
        "active_luma": active_luma,
        "grad_mag": grad_mag,
        "per_frame_sharp": per_frame_sharp,
        "luma_diff": luma_diff,
        "dh_all": dh_all,
        "dw_all": dw_all,
        "h_b_mask": h_b_mask,
        "w_b_mask": w_b_mask,
    }


@torch.no_grad()
def compute_window_overlay_and_blockiness_tensors(
    active_luma_win: torch.Tensor,
    grad_mag_win: torch.Tensor,
    luma_diff_win: Optional[torch.Tensor],
    dh_win: Optional[torch.Tensor],
    dw_win: Optional[torch.Tensor],
    h_b_mask: Optional[torch.Tensor],
    w_b_mask: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute `(overlay_ratio, blockiness)` as 0-D device tensors with zero CUDA-CPU syncs.
    """
    t_len = active_luma_win.shape[0]
    zero = active_luma_win.new_zeros(())
    one = active_luma_win.new_ones(())

    if t_len > 1 and grad_mag_win.numel() > 0:
        if luma_diff_win is None:
            luma_diff_win = (active_luma_win[1:] - active_luma_win[:-1]).abs().mean(dim=(1, 2, 3))
        frame_motion_med = luma_diff_win.median()
        inner_luma = active_luma_win[:, :, 1:-1, 1:-1]
        temp_std = inner_luma.std(dim=0)
        mean_grad = grad_mag_win.mean(dim=0)
        static_edge_mask = (temp_std < 3.0) & (mean_grad > 38.0)
        dilated_overlay = F.max_pool2d(static_edge_mask.float().unsqueeze(0), kernel_size=5, stride=1, padding=2)
        overlay_t = torch.where(frame_motion_med > 1.5, dilated_overlay.mean(), zero)
    else:
        overlay_t = zero

    if dh_win is not None and dw_win is not None and h_b_mask is not None and w_b_mask is not None:
        dh = dh_win.mean(dim=0)
        dw = dw_win.mean(dim=0)
        b_h = dh[h_b_mask].mean() / torch.clamp(dh[~h_b_mask].mean(), min=0.25)
        b_w = dw[w_b_mask].mean() / torch.clamp(dw[~w_b_mask].mean(), min=0.25)
        blockiness_t = 0.5 * (b_h + b_w)
    else:
        blockiness_t = one

    return overlay_t, blockiness_t


@torch.no_grad()
def compute_linear_interp_psnr_tensor(win: torch.Tensor, vfi_stride: int = 4) -> torch.Tensor:
    """
    Zero-sync GPU tensor computation of linear-interpolation PSNR for a `(T, 3, H, W)` `[0, 255]` window.
    """
    t_len = win.shape[0]
    if t_len <= vfi_stride or (t_len - 1) % vfi_stride != 0:
        return win.new_tensor(25.0)

    num_intervals = (t_len - 1) // vfi_stride
    keys = win[::vfi_stride]  # (K+1, 3, H, W)
    k0 = keys[:-1].unsqueeze(1)
    k1 = keys[1:].unsqueeze(1)
    alphas = torch.arange(1, vfi_stride, device=win.device, dtype=torch.float32).view(1, vfi_stride - 1, 1, 1, 1) / float(vfi_stride)
    pred_inter = (1.0 - alphas) * k0 + alphas * k1
    gt_inter = win[:-1].reshape(num_intervals, vfi_stride, *win.shape[1:])[:, 1:]

    mse_per_frame = (pred_inter - gt_inter).pow(2).mean(dim=(2, 3, 4)).reshape(-1)
    psnr_per_frame = torch.where(
        mse_per_frame < 1e-10,
        torch.full_like(mse_per_frame, 100.0),
        20.0 * torch.log10(255.0 / torch.sqrt(torch.clamp(mse_per_frame, min=1e-10))),
    )
    return psnr_per_frame.mean()


@torch.no_grad()
def compute_linear_interp_gain(
    window_frames: torch.Tensor | np.ndarray,
    vfi_stride: int = 4,
    device: str = "cpu",
    assume_255: bool = False,
) -> dict[str, float]:
    """
    Compute parameter-free pixel linear interpolation PSNR across intermediate frames (`17 -> 65`)
    and VFI information gain `H_vfi = clip(36.0 - linear_psnr, 0.0, 20.0)`.
    """
    x = _to_tchw_float255(window_frames, device=device, assume_255=assume_255)
    linear_psnr = float(compute_linear_interp_psnr_tensor(x, vfi_stride=vfi_stride).item())
    vfi_info_gain = float(np.clip(36.0 - linear_psnr, 0.0, 20.0))
    return {"linear_psnr": linear_psnr, "vfi_info_gain": vfi_info_gain}


# ======================================================================================
# 3. D3 & D4: Optical Flow Backends (SEA-RAFT / PWC-Net / RAFT-Small / Diff-Proxy)
#    + Camera-Motion Decoupling + Lagrangian Non-Linearity + Uncertainty
# ======================================================================================
@contextlib.contextmanager
def _offline_safe_sea_raft_import(repo_dir: str):
    """
    Safely import `SEA-RAFT` on offline GPU servers or minimal Conda envs where:
      1) `scipy` may not be installed (`core/utils/utils.py` imports `scipy.interpolate` at top level
         even though `RAFT.forward` never invokes it);
      2) `huggingface_hub` may not be installed (`RAFT` inherits `PyTorchModelHubMixin`);
      3) `ResNetFPN.__init__` sets `init_weight=True` in `RAFT.__init__`, which would trigger an online
         HTTP download of `ResNet18_Weights.IMAGENET1K_V1` unless suppressed when loading a local ckpt.
    """
    core_dir = os.path.join(repo_dir, "core")
    added_paths: list[str] = []
    for p in (repo_dir, core_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
            added_paths.append(p)

    injected_modules: list[str] = []
    try:
        import scipy  # noqa: F401
    except ImportError:
        scipy_mod = types.ModuleType("scipy")
        interp_mod = types.ModuleType("scipy.interpolate")
        interp_mod.griddata = lambda *a, **kw: None
        scipy_mod.interpolate = interp_mod
        sys.modules["scipy"] = scipy_mod
        sys.modules["scipy.interpolate"] = interp_mod
        injected_modules.extend(["scipy", "scipy.interpolate"])

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        hf_mod = types.ModuleType("huggingface_hub")

        class _DummyHubMixin:
            def __init_subclass__(cls, **kwargs):
                super().__init_subclass__()

        hf_mod.PyTorchModelHubMixin = _DummyHubMixin
        sys.modules["huggingface_hub"] = hf_mod
        injected_modules.append("huggingface_hub")

    try:
        yield
    finally:
        for m in injected_modules:
            sys.modules.pop(m, None)
        for p in added_paths:
            if p in sys.path:
                sys.path.remove(p)


def extract_sea_raft_uncertainty_heatmap(info: torch.Tensor, var_min: float = 0.0, var_max: float = 10.0) -> torch.Tensor:
    """
    Exact Mixture-of-Laplace log-scale uncertainty map from `SEA-RAFT` `output['info'][-1]` (`(B, 4, H, W)`),
    matching `get_heatmap()` in `princeton-vl/SEA-RAFT/custom.py`.
    Returns `(B, 1, H, W)` non-negative uncertainty map.
    """
    raw_b = info[:, 2:]
    log_b = torch.zeros_like(raw_b)
    weight = info[:, :2].softmax(dim=1)
    log_b[:, 0] = torch.clamp(raw_b[:, 0], min=0.0, max=float(var_max))
    log_b[:, 1] = torch.clamp(raw_b[:, 1], min=float(var_min), max=0.0)
    heatmap = (log_b * weight).sum(dim=1, keepdim=True)
    return torch.clamp(heatmap, min=0.0)


def _warp_flow_field(flow_next: torch.Tensor, flow_curr: torch.Tensor) -> torch.Tensor:
    """
    Sample `flow_next(x + flow_curr(x))` using bilinear grid_sample to compute true Lagrangian
    velocity change `v_{t+dt}(x + v_t(x)) - v_t(x)` rather than Eulerian difference.
    Inputs: `(B, 2, H, W)` in pixel units.
    """
    b, _, h, w = flow_curr.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=flow_curr.device, dtype=flow_curr.dtype),
        torch.linspace(-1.0, 1.0, w, device=flow_curr.device, dtype=flow_curr.dtype),
        indexing="ij",
    )
    gx = xx.unsqueeze(0).expand(b, -1, -1) + flow_curr[:, 0] / max((w - 1.0) / 2.0, 1e-6)
    gy = yy.unsqueeze(0).expand(b, -1, -1) + flow_curr[:, 1] / max((h - 1.0) / 2.0, 1e-6)
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(flow_next, grid, mode="bilinear", padding_mode="border", align_corners=True)


def remove_affine_camera_flow(flow: torch.Tensor, trim_quantile: float = 0.75) -> torch.Tensor:
    """
    Fit a global 6-DoF affine background/camera motion field `(u_cam, v_cam) = A * [1, x, y]^T`
    via 2-pass trimmed least squares (so dominant background camera pan/zoom/tilt is stripped
    without allowing fast foreground objects to bias the camera fit), returning foreground residual
    flow `flow_res = flow - flow_cam` of shape `(B, 2, H, W)`.
    """
    b, _, h, w = flow.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=flow.device, dtype=torch.float32),
        torch.linspace(-1.0, 1.0, w, device=flow.device, dtype=torch.float32),
        indexing="ij",
    )
    ones = torch.ones_like(xx)
    design = torch.stack([ones, xx, yy], dim=-1).reshape(1, h * w, 3).expand(b, -1, -1)  # (B, N, 3)
    target = flow.to(torch.float32).permute(0, 2, 3, 1).reshape(b, h * w, 2)             # (B, N, 2)

    # Pass 1: ordinary least squares over all pixels
    theta = torch.linalg.lstsq(design, target).solution  # (B, 3, 2)
    pred1 = torch.bmm(design, theta)
    err1 = torch.norm(target - pred1, dim=-1)            # (B, N)

    # Pass 2: refit on background inliers (bottom `trim_quantile` residual error)
    thresh = torch.quantile(err1, trim_quantile, dim=-1, keepdim=True) + 1e-3
    inlier_weight = (err1 <= thresh).to(torch.float32).unsqueeze(-1)  # (B, N, 1)
    w_design = design * inlier_weight
    w_target = target * inlier_weight
    theta2 = torch.linalg.lstsq(w_design, w_target).solution
    cam_flow = torch.bmm(design, theta2).reshape(b, h, w, 2).permute(0, 3, 1, 2).to(flow.dtype)
    return flow - cam_flow


class VFIMotionComplexityScorer:
    """
    Unified GPU/CPU batched motion & complexity scorer supporting:
      - `sea_raft`: `princeton-vl/SEA-RAFT` (`iters=4`, offline-safe, native uncertainty heatmap)
      - `pwcnet`: Built-in `PurePyTorchPWCNet` (0 external repo dependency, forward-backward occlusion)
      - `raft_small`: `torchvision.models.optical_flow.raft_small`
      - `diff_proxy`: Zero-weight Sobel optical-flow Horn-Schunck/Lucas-Kanade tensor proxy (fast smoke/tests)
    """

    def __init__(
        self,
        backend: str = "sea_raft",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        proxy_size: tuple[int, int] = (240, 416),
        target_size: tuple[int, int] = (480, 832),
        sea_raft_repo_dir: Optional[str] = None,
        sea_raft_cfg: Optional[str] = None,
        sea_raft_ckpt_path: Optional[str] = None,
        sea_raft_iters: int = 4,
        metric_weights_dir: Optional[str] = None,
        raft_ckpt_path: Optional[str] = None,
        batch_size: int = 32,
        use_amp: bool = True,
        allow_random_init_for_test: bool = False,
    ):
        if backend not in FLOW_BACKENDS:
            raise ValueError(f"Unsupported flow backend `{backend}`. Choose from {FLOW_BACKENDS}.")
        self.backend = backend
        self.device = torch.device(device)
        min_proxy = 128 if backend in ("sea_raft", "pwcnet", "raft_small") else 32
        self.proxy_h = max(min_proxy, (int(proxy_size[0]) // 8) * 8)
        self.proxy_w = max(min_proxy, (int(proxy_size[1]) // 8) * 8)
        self.target_h, self.target_w = int(target_size[0]), int(target_size[1])
        self.batch_size = max(1, int(batch_size))
        self.sea_raft_iters = max(1, int(sea_raft_iters))
        self.use_amp = bool(use_amp) and self.device.type == "cuda"
        self.model: Optional[nn.Module] = None
        self.sea_raft_var_min: float = 0.0
        self.sea_raft_var_max: float = 10.0

        if backend == "sea_raft":
            self._init_sea_raft(
                repo_dir=sea_raft_repo_dir,
                cfg_path=sea_raft_cfg,
                ckpt_path=sea_raft_ckpt_path,
                allow_random_init=allow_random_init_for_test,
            )
        elif backend == "pwcnet":
            self._init_pwcnet(metric_weights_dir=metric_weights_dir, allow_random_init=allow_random_init_for_test)
        elif backend == "raft_small":
            self._init_raft_small(ckpt_path=raft_ckpt_path, allow_random_init=allow_random_init_for_test)

    def _init_sea_raft(
        self,
        repo_dir: Optional[str],
        cfg_path: Optional[str],
        ckpt_path: Optional[str],
        allow_random_init: bool = False,
    ):
        resolved_repo = (
            repo_dir
            or os.environ.get("VFI_SEA_RAFT_REPO_DIR")
            or (DEFAULT_LOCAL_SEA_RAFT_REPO if os.path.isdir(DEFAULT_LOCAL_SEA_RAFT_REPO) else None)
        )
        if not resolved_repo or not os.path.isdir(resolved_repo):
            raise FileNotFoundError(
                "SEA-RAFT repository not found. Provide `--sea_raft_repo_dir` or set `VFI_SEA_RAFT_REPO_DIR` "
                f"(checked `{resolved_repo}`)."
            )
        resolved_cfg = cfg_path or os.environ.get("VFI_SEA_RAFT_CFG")
        if resolved_cfg is None:
            resolved_cfg = os.path.join(resolved_repo, "config", "eval", "spring-M.json")
        elif not os.path.isabs(resolved_cfg) and not os.path.isfile(resolved_cfg):
            cand = os.path.join(resolved_repo, resolved_cfg)
            if os.path.isfile(cand):
                resolved_cfg = cand
        if not os.path.isfile(resolved_cfg):
            raise FileNotFoundError(f"SEA-RAFT config JSON not found: `{resolved_cfg}`.")

        resolved_ckpt = ckpt_path or os.environ.get("VFI_SEA_RAFT_CKPT")
        if resolved_ckpt is None and not allow_random_init:
            raise FileNotFoundError(
                "SEA-RAFT offline checkpoint path required (`--sea_raft_ckpt_path` or `VFI_SEA_RAFT_CKPT`), "
                "e.g. `Tartan-C-T-TSKH-spring540x960-M.pth` or `-S.pth`."
            )

        with _offline_safe_sea_raft_import(resolved_repo):
            from config.parser import json_to_args
            import extractor as sea_extractor
            from raft import RAFT

            args = json_to_args(resolved_cfg)
            args.iters = self.sea_raft_iters
            self.sea_raft_var_min = float(getattr(args, "var_min", 0.0))
            self.sea_raft_var_max = float(getattr(args, "var_max", 10.0))

            # Prevent `ResNetFPN.__init__` from attempting online ImageNet weight download on offline servers
            orig_init_weights = sea_extractor.ResNetFPN._init_weights

            def _offline_init_weights(module_self, m_args):
                module_self.init_weight = False
                return orig_init_weights(module_self, m_args)

            sea_extractor.ResNetFPN._init_weights = _offline_init_weights
            try:
                model = RAFT(args)
            finally:
                sea_extractor.ResNetFPN._init_weights = orig_init_weights

        if resolved_ckpt is not None:
            from diffsynth.core import load_state_dict

            if os.path.isdir(resolved_ckpt):
                # Support local HuggingFace snapshot directory containing `model.safetensors` or `pytorch_model.bin`
                cand_files = [
                    os.path.join(resolved_ckpt, fn)
                    for fn in ("model.safetensors", "pytorch_model.bin")
                    if os.path.isfile(os.path.join(resolved_ckpt, fn))
                ]
                if not cand_files:
                    raise FileNotFoundError(f"No model weight file found inside SEA-RAFT directory `{resolved_ckpt}`.")
                raw_sd = load_state_dict(cand_files[0])
            else:
                raw_sd = load_state_dict(resolved_ckpt)
            if isinstance(raw_sd, dict) and "state_dict" in raw_sd and isinstance(raw_sd["state_dict"], dict):
                raw_sd = raw_sd["state_dict"]
            cleaned_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}
            model.load_state_dict(cleaned_sd, strict=False)

        self.model = model.to(self.device).eval()

    def _init_pwcnet(self, metric_weights_dir: Optional[str], allow_random_init: bool = False):
        from examples.wanvideo.vfi.benchmark.metrics.perceptual import PurePyTorchPWCNet
        from examples.wanvideo.vfi.benchmark.prepare_metric_weights import resolve_metric_weight_paths

        model = PurePyTorchPWCNet()
        ckpt_path = None
        if metric_weights_dir is not None:
            cand = resolve_metric_weight_paths(metric_weights_dir).get("flolpips_pwc")
            if cand and os.path.isfile(cand):
                ckpt_path = cand
        if ckpt_path is not None:
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_compatible_state_dict(sd)
        elif not allow_random_init:
            raise FileNotFoundError(
                "Offline PWC-Net weight `flolpips/pwc_net.pth` not found. Pass `--metric_weights_dir` "
                "or switch `--flow_backend` to `sea_raft` / `diff_proxy`."
            )
        self.model = model.to(self.device).eval()

    def _init_raft_small(self, ckpt_path: Optional[str], allow_random_init: bool = False):
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        if ckpt_path is not None:
            from diffsynth.core import load_state_dict

            model = raft_small(weights=None)
            model.load_state_dict(load_state_dict(ckpt_path), strict=False)
        elif allow_random_init:
            model = raft_small(weights=None)
        else:
            model = raft_small(weights=Raft_Small_Weights.DEFAULT)
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def _predict_flow_and_uncertainty_batch(
        self,
        img1_255: torch.Tensor,
        img2_255: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Estimate optical flow `(N, 2, H_proxy, W_proxy)` in proxy pixel units and a per-pixel
        uncertainty/occlusion proxy `(N, 1, H_proxy, W_proxy)` for batched frame pairs in `[0, 255]`.
        """
        n = img1_255.shape[0]
        flows: list[torch.Tensor] = []
        uncerts: list[torch.Tensor] = []
        amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        for i in range(0, n, self.batch_size):
            a = img1_255[i : i + self.batch_size].to(self.device)
            b = img2_255[i : i + self.batch_size].to(self.device)

            if self.backend == "sea_raft":
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.use_amp):
                    out = self.model(a, b, iters=self.sea_raft_iters, test_mode=True)
                fl = out["flow"][-1].to(torch.float32)
                inf = out["info"][-1].to(torch.float32)
                unc = extract_sea_raft_uncertainty_heatmap(inf, self.sea_raft_var_min, self.sea_raft_var_max)
            elif self.backend == "pwcnet":
                a01 = a / 255.0
                b01 = b / 255.0
                fl = self.model(a01, b01).to(torch.float32)
                fl_bwd = self.model(b01, a01).to(torch.float32)
                warped_bwd = _warp_flow_field(fl_bwd, fl)
                fb_err = torch.norm(fl + warped_bwd, dim=1, keepdim=True)
                mag = torch.norm(fl, dim=1, keepdim=True)
                occ_mask = (fb_err > (0.08 * mag + 1.0)).to(torch.float32)
                unc = occ_mask
            elif self.backend == "raft_small":
                a_m11 = (a / 127.5) - 1.0
                b_m11 = (b / 127.5) - 1.0
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.use_amp):
                    fl = self.model(a_m11, b_m11, num_flow_updates=6)[-1].to(torch.float32)
                    fl_bwd = self.model(b_m11, a_m11, num_flow_updates=6)[-1].to(torch.float32)
                warped_bwd = _warp_flow_field(fl_bwd, fl)
                fb_err = torch.norm(fl + warped_bwd, dim=1, keepdim=True)
                mag = torch.norm(fl, dim=1, keepdim=True)
                unc = (fb_err > (0.08 * mag + 1.0)).to(torch.float32)
            else:
                # `diff_proxy`: fast multi-scale Lucas-Kanade structure-tensor displacement estimator
                fl, unc = _estimate_multiscale_lk_proxy_flow(a, b)

            flows.append(fl)
            uncerts.append(unc)

        return torch.cat(flows, dim=0), torch.cat(uncerts, dim=0)

    @torch.no_grad()
    def score_window(
        self,
        window_frames: torch.Tensor | np.ndarray,
        vfi_stride: int = 4,
        assume_255: bool = False,
    ) -> dict[str, float]:
        """
        Compute D3 & D4 motion metrics on a 65-frame window (only requiring keyframes `0, 4, ..., 64`
        and midpoint frames `2, 6, ..., 62` -> 32 proxy pairs total!).
        All displacements are scaled to `(target_h, target_w)` = `(480, 832)` pixel coordinates.
        """
        if isinstance(window_frames, torch.Tensor) and window_frames.device == self.device:
            x = _to_tchw_float255(window_frames, device=self.device, assume_255=assume_255)
        else:
            x = _to_tchw_float255(window_frames, device="cpu", assume_255=assume_255)
        t_len, _, h, w = x.shape
        num_intervals = (t_len - 1) // vfi_stride
        if num_intervals < 1:
            return {
                "flow_mean_480p": 0.0,
                "flow_p95_480p": 0.0,
                "flow_residual_p95": 0.0,
                "flow_nonlinearity": 0.0,
                "flow_uncertainty": 0.0,
                "occlusion_ratio": 0.0,
            }

        half_step = max(1, vfi_stride // 2)
        key_idx = [k * vfi_stride for k in range(num_intervals + 1)]
        mid_idx = [min(t_len - 1, k * vfi_stride + half_step) for k in range(num_intervals)]
        needed = sorted(set(key_idx + mid_idx))
        idx_map = {orig_i: sub_i for sub_i, orig_i in enumerate(needed)}

        sub_frames = x[needed].to(self.device) if x.device != self.device else x[needed]
        if (h, w) != (self.proxy_h, self.proxy_w):
            sub_frames = F.interpolate(
                sub_frames, size=(self.proxy_h, self.proxy_w), mode="bilinear", align_corners=False
            )

        # Build batched pairs:
        #   [0 : K)       -> full keyframe span (4k -> 4k+4)
        #   [K : 2K)      -> first half-step    (4k -> 4k+2)
        #   [2K : 3K)     -> second half-step   (4k+2 -> 4k+4)
        k0_t = [idx_map[k * vfi_stride] for k in range(num_intervals)]
        k1_t = [idx_map[(k + 1) * vfi_stride] for k in range(num_intervals)]
        km_t = [idx_map[min(t_len - 1, k * vfi_stride + half_step)] for k in range(num_intervals)]

        img_a = torch.cat([sub_frames[k0_t], sub_frames[k0_t], sub_frames[km_t]], dim=0)
        img_b = torch.cat([sub_frames[k1_t], sub_frames[km_t], sub_frames[k1_t]], dim=0)

        all_flows, all_unc = self._predict_flow_and_uncertainty_batch(img_a, img_b)

        scale_x = float(self.target_w) / float(self.proxy_w)
        scale_y = float(self.target_h) / float(self.proxy_h)
        scale_vec = torch.tensor([scale_x, scale_y], device=all_flows.device, dtype=torch.float32).view(1, 2, 1, 1)

        flow_full_proxy = all_flows[:num_intervals]
        flow_h1_proxy = all_flows[num_intervals : 2 * num_intervals]
        flow_h2_proxy = all_flows[2 * num_intervals : 3 * num_intervals]
        unc_full = all_unc[:num_intervals]

        flow_full_480 = flow_full_proxy * scale_vec
        mag_full = torch.norm(flow_full_480, dim=1)  # (K, H_p, W_p)

        flow_mean_480p = float(mag_full.mean().item())
        flow_p95_480p = float(torch.quantile(mag_full.reshape(num_intervals, -1), 0.95, dim=-1).mean().item())

        # Camera-compensated foreground residual motion
        flow_res_480 = remove_affine_camera_flow(flow_full_480)
        res_mag = torch.norm(flow_res_480, dim=1)
        flow_residual_p95 = float(torch.quantile(res_mag.reshape(num_intervals, -1), 0.95, dim=-1).mean().item())

        # True Lagrangian particle acceleration: warp second half-step flow back along first half-step trajectory
        warped_h2_proxy = _warp_flow_field(flow_h2_proxy, flow_h1_proxy)
        acc_480 = (warped_h2_proxy - flow_h1_proxy) * scale_vec
        acc_mag = torch.norm(acc_480, dim=1)
        acc_p90 = torch.quantile(acc_mag.reshape(num_intervals, -1), 0.90, dim=-1)
        span_p90 = torch.quantile(mag_full.reshape(num_intervals, -1), 0.90, dim=-1)
        nonlin_per_k = acc_p90 / (span_p90 + 1.5)
        flow_nonlinearity = float(nonlin_per_k.mean().item())

        flow_uncertainty = float(unc_full.mean().item())
        if self.backend == "sea_raft":
            # High log-scale Laplace variance (> 1.5) corresponds to occluded / disoccluded / blurred pixels
            occlusion_ratio = float((unc_full > 1.5).to(torch.float32).mean().item())
        else:
            occlusion_ratio = float(unc_full.mean().item())

        return {
            "flow_mean_480p": flow_mean_480p,
            "flow_p95_480p": flow_p95_480p,
            "flow_residual_p95": flow_residual_p95,
            "flow_nonlinearity": flow_nonlinearity,
            "flow_uncertainty": flow_uncertainty,
            "occlusion_ratio": occlusion_ratio,
        }


def _estimate_multiscale_lk_proxy_flow(
    img1_255: torch.Tensor,
    img2_255: torch.Tensor,
    num_levels: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pure-PyTorch pyramidal Lucas-Kanade optical flow proxy (`diff_proxy` backend) requiring zero
    external model weights. Used for fast unit tests and ultra-lightweight pre-screening.
    """
    y1 = _rgb_to_luma(img1_255)
    y2 = _rgb_to_luma(img2_255)
    b, _, h, w = y1.shape

    pyr1 = [y1]
    pyr2 = [y2]
    for _ in range(num_levels - 1):
        pyr1.append(F.avg_pool2d(pyr1[-1], kernel_size=2, stride=2))
        pyr2.append(F.avg_pool2d(pyr2[-1], kernel_size=2, stride=2))

    flow = torch.zeros((b, 2, pyr1[-1].shape[-2], pyr1[-1].shape[-1]), device=y1.device, dtype=torch.float32)
    for lvl in reversed(range(num_levels)):
        cur1 = pyr1[lvl]
        cur2 = pyr2[lvl]
        lh, lw = cur1.shape[-2], cur1.shape[-1]
        if flow.shape[-2:] != (lh, lw):
            scale_h = float(lh) / float(flow.shape[-2])
            scale_w = float(lw) / float(flow.shape[-1])
            flow = F.interpolate(flow, size=(lh, lw), mode="bilinear", align_corners=False)
            flow[:, 0] *= scale_w
            flow[:, 1] *= scale_h

        for _ in range(2):
            warped2 = _warp_flow_field(cur2, flow)
            mid_pad = F.pad(0.5 * (cur1 + warped2), (1, 1, 1, 1), mode="replicate")
            ix, iy = _sobel_3x3_valid(mid_pad)
            ix = ix * 0.125
            iy = iy * 0.125
            it = warped2 - cur1

            s_xx = F.avg_pool2d(ix * ix, kernel_size=7, stride=1, padding=3) + 4.0
            s_yy = F.avg_pool2d(iy * iy, kernel_size=7, stride=1, padding=3) + 4.0
            s_xy = F.avg_pool2d(ix * iy, kernel_size=7, stride=1, padding=3)
            s_xt = F.avg_pool2d(ix * it, kernel_size=7, stride=1, padding=3)
            s_yt = F.avg_pool2d(iy * it, kernel_size=7, stride=1, padding=3)

            det = torch.clamp(s_xx * s_yy - s_xy * s_xy, min=1e-3)
            du = (-s_yy * s_xt + s_xy * s_yt) / det
            dv = (s_xy * s_xt - s_xx * s_yt) / det
            flow = flow + torch.cat([torch.clamp(du, -4.0, 4.0), torch.clamp(dv, -4.0, 4.0)], dim=1)

    warped_final = _warp_flow_field(y2, flow)
    photometric_err = (warped_final - y1).abs()
    unc = (photometric_err > 14.0).to(torch.float32)
    return flow, unc


# ======================================================================================
# 4. Hard-Gate Evaluation & Composite VFI Quality Score
# ======================================================================================
def passes_hard_quality_gates(
    metrics: dict[str, float],
    gates: CurationGateConfig = CurationGateConfig(),
) -> tuple[bool, Optional[str]]:
    """
    Evaluate D1 & D2 hard defect gates, returning `(passed, reject_reason)`.
    """
    if metrics.get("cut_peak_ratio", 1.0) >= gates.max_cut_peak_ratio and metrics.get("hist_cut_max", 0.0) >= 0.20:
        return False, "shot_cut_peak"
    if metrics.get("hist_cut_max", 0.0) >= gates.max_hist_cut_dist:
        return False, "shot_cut_hist"
    if metrics.get("dup_ratio", 0.0) > gates.max_dup_ratio:
        return False, "duplicate_frames"
    if metrics.get("letterbox_ratio", 0.0) > gates.max_letterbox_ratio:
        return False, "letterbox_bars"
    if metrics.get("overlay_ratio", 0.0) > gates.max_overlay_ratio:
        return False, "static_overlay"
    if metrics.get("sharpness", 0.0) < gates.min_sharpness:
        return False, "low_sharpness"
    if metrics.get("blur_ratio", 1.0) < gates.min_blur_ratio:
        return False, "midframe_motion_blur"
    if metrics.get("blockiness", 1.0) > gates.max_blockiness:
        return False, "compression_blockiness"
    if metrics.get("linear_psnr", 25.0) > gates.max_linear_psnr:
        return False, "trivial_static"
    if metrics.get("aesthetic_score", 5.0) < gates.min_aesthetic_score:
        return False, "low_aesthetic"
    return True, None


def compute_composite_vfi_score(
    metrics: dict[str, float],
    sharpness_range: tuple[float, float] = (20.0, 100.0),
) -> float:
    """
    Compute bounded `[0, 1]` VFI composite quality & complexity score `Q_VFI`:
      0.25 * norm_sharpness_and_blur
    + 0.20 * norm_flow_residual_p95
    + 0.20 * norm_flow_nonlinearity
    + 0.15 * norm_uncertainty_or_occlusion
    + 0.15 * norm_vfi_info_gain
    + 0.05 * norm_aesthetic

    Normalization anchors are calibrated against the Pilot 5,000 OpenVidHD SEA-RAFT distribution
    (`sharpness` [20, 100], `blur_ratio` [0.90, 1.00], `occlusion_ratio` / 0.04, `flow_uncertainty` / 0.20).
    """
    s_lo, s_hi = float(sharpness_range[0]), float(sharpness_range[1])
    s_sharp = min(1.0, max(0.0, (float(metrics.get("sharpness", 0.0)) - s_lo) / max(s_hi - s_lo, 1e-6)))
    # Reward sharp midframes alongside raw sharpness
    s_blur = min(1.0, max(0.0, (float(metrics.get("blur_ratio", 1.0)) - 0.90) / 0.10))
    s_spatial = 0.90 * s_sharp + 0.10 * s_blur

    s_res = min(1.0, max(0.0, float(metrics.get("flow_residual_p95", 0.0)) / 40.0))
    s_nonlin = min(1.0, max(0.0, float(metrics.get("flow_nonlinearity", 0.0)) / 0.65))

    occ = float(metrics.get("occlusion_ratio", 0.0))
    unc = float(metrics.get("flow_uncertainty", 0.0))
    s_occ = min(1.0, max(0.0, max(occ / 0.04, unc / 0.20)))

    s_gain = min(1.0, max(0.0, float(metrics.get("vfi_info_gain", 0.0)) / 16.0))
    s_aes = min(1.0, max(0.0, (float(metrics.get("aesthetic_score", 5.0)) - 4.0) / 2.0))

    score = (
        0.25 * s_spatial
        + 0.20 * s_res
        + 0.20 * s_nonlin
        + 0.15 * s_occ
        + 0.15 * s_gain
        + 0.05 * s_aes
    )
    return float(round(score, 6))


def evaluate_full_window_metrics(
    window_frames: torch.Tensor | np.ndarray,
    motion_scorer: VFIMotionComplexityScorer,
    vfi_stride: int = 4,
    aesthetic_score: float = 5.0,
    temporal_consistency: float = 1.0,
    dup_pixel_diff_thresh: float = 0.55,
    cpu_metric_device: str = "cpu",
) -> dict[str, float | str]:
    """
    Convenience end-to-end evaluator computing all 6D metrics, motion bucket, and `vfi_quality_score`
    for a single candidate 65-frame window.
    """
    m_temp = compute_temporal_integrity_metrics(
        window_frames, dup_pixel_diff_thresh=dup_pixel_diff_thresh, device=cpu_metric_device
    )
    m_spat = compute_spatial_cleanliness_metrics(
        window_frames, vfi_stride=vfi_stride, device=cpu_metric_device
    )
    m_gain = compute_linear_interp_gain(
        window_frames, vfi_stride=vfi_stride, device=cpu_metric_device
    )
    m_flow = motion_scorer.score_window(window_frames, vfi_stride=vfi_stride)

    combined: dict[str, float | str] = {
        **m_temp,
        **m_spat,
        **m_gain,
        **m_flow,
        "aesthetic_score": float(aesthetic_score),
        "temporal_consistency": float(temporal_consistency),
    }
    combined["vfi_quality_score"] = compute_composite_vfi_score(combined)  # type: ignore[arg-type]
    combined["motion_bucket"] = assign_motion_bucket(float(combined["flow_p95_480p"]))
    combined["flow_backend"] = motion_scorer.backend
    return combined
