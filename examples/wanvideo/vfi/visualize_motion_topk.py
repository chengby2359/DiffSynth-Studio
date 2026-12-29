"""
Visualize VFI Motion Intensity Maps (`m_eff`) & Top-K High-Motion Slot Selection (`k*` + Top-5% spatial cells).

Uses the EXACT same functions as Stage-1 / Stage-2 VFI training (`vfi_loss.py`):
  - `VFIOfflineFlowMotionEstimator` (`flow_sea_raft` / `flow_pwc`) or `compute_struct_residual_motion_map`
  - `compute_flow_motion_map` -> `build_vfi_motion_weights` -> `select_top_tail_motion_window`

Supported input modes (pick one):
  1) `--dataset_metadata_path` + `--dataset_base_path`:
       Read training clips via `OpenVidHDVFIDataset` (e.g. `curated_main_100k.jsonl` or `manifests_with_hfr/curated_main_100k.jsonl`).
  2) `--manifest_json`:
       Read benchmark clips via `BenchmarkManifest` (e.g. `davis_val_480p_65f_4x.json`, filterable via `--clip_ids breakdance,bmx-trees`).
  3) `--video_path`:
       Read a single `.mp4`/`.mkv`/`.mov` video or PNG/JPG frame directory directly.
  4) `--synthetic_demo`:
       Generate a 65-frame synthetic clip (mild camera pan + localized fast target in slot 10) for instant zero-data self-check.

Outputs per sample under `--output_dir`:
  - `<tag>_overview_16slots.png`:
      Banner + 16-slot bar chart (Top-5% tail mean vs global mean, highlighting `k*` & `W_pre=3` warmup slots)
      + 4x4 grid of all 16 causal slots overlaid with `m_eff` heatmap & exact Top-5% spatial cell contours.
  - `<tag>_top1_slot_detail.png`:
      4-row x 4-col zoom-in of all 4 frames (`[INTERP, INTERP, INTERP, KEY]`) of the chosen slot `k*`:
      [ Raw GT | Motion Intensity Heatmap | GT + RoI Heatmap | Exact Top-5% Latent Cells & RoI Mass ].
  - `<tag>_stats.json`:
      Per-slot `top5_score`, `mean_score`, `max_val`, `roi_top5_mass_frac`, `k_star`, and `warmup_slots`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core.data.operators import ImageCropAndResize
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkManifest,
    load_task_raw_gt_frames,
)
from examples.wanvideo.vfi.dataset import IMAGE_EXTS, OpenVidHDVFIDataset
from examples.wanvideo.vfi.vfi_loss import (
    VFIOfflineFlowMotionEstimator,
    build_vfi_motion_weights,
    compute_flow_motion_map,
    compute_struct_residual_motion_map,
    select_top_tail_motion_window,
)
from examples.wanvideo.vfi.vfi_roi_loss import _jet_colormap_rgb_uint8
from examples.wanvideo.vfi.video_io import (
    count_video_frames_passthrough,
    open_ffmpeg_passthrough_reader,
)

DEFAULT_SEA_RAFT_REPO = "/DATA/cby/project/SEA-RAFT"
DEFAULT_SEA_RAFT_CKPT = (
    "/DATA/cby/utils/downloader/DownloadTool-master/MemorySlices/"
    "Tartan-C-T-TSKH-spring540x960-M/model.safetensors"
)
DEFAULT_SEA_RAFT_CFG = "config/eval/spring-M.json"


def _sanitize_tag(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    return cleaned.strip("._-") or "sample"


def _pil_list_to_m11_tensor(frames: list[Image.Image], device: torch.device) -> torch.Tensor:
    """Convert list of `F` RGB PIL images `(H, W)` into `(1, 3, F, H, W)` float32 in `[-1, 1]`."""
    arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) for im in frames]
    vid = np.stack(arrs, axis=0)  # (F, H, W, 3) in [0, 255]
    t = torch.from_numpy(vid).permute(3, 0, 1, 2).unsqueeze(0)  # (1, 3, F, H, W)
    return (t / 127.5 - 1.0).to(device=device, dtype=torch.float32)


def _compute_slot_topk_mask(m_2d: torch.Tensor, tail_frac: float = 0.05) -> tuple[np.ndarray, float, float, int]:
    """
    Given a single slot's 2D motion map `(h, w)` in `[0, 1]`, return:
      - `mask_bool`: `(h, w)` bool array marking the EXACT `k_pix = ceil(tail_frac * h * w)` cells
        selected by `select_top_tail_motion_window` (`torch.topk`).
      - `top5_score`: mean of those `k_pix` cells.
      - `mean_score`: global spatial mean over all `h * w` cells.
      - `k_pix`: integer count of selected latent cells.
    """
    h, w = int(m_2d.shape[0]), int(m_2d.shape[1])
    frac = min(1.0, max(1e-4, float(tail_frac)))
    k_pix = max(1, int(math.ceil(frac * h * w)))
    flat = m_2d.detach().float().cpu().reshape(-1)
    top_vals, top_idx = torch.topk(flat, k=k_pix, sorted=False)
    mask_flat = torch.zeros(h * w, dtype=torch.bool)
    mask_flat[top_idx] = True
    return (
        mask_flat.reshape(h, w).numpy(),
        float(top_vals.mean().item()),
        float(flat.mean().item()),
        k_pix,
    )


def _upsample_nearest_mask(mask_hw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    t = torch.from_numpy(mask_hw.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(out_h, out_w), mode="nearest")[0, 0].numpy()
    return up > 0.5


def _mask_outline(mask_hw: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Pure-NumPy morphological boundary of a boolean mask `(H, W)`."""
    t = torch.from_numpy(mask_hw.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    k = 2 * max(1, int(thickness)) + 1
    eroded = 1.0 - F.max_pool2d(1.0 - t, kernel_size=k, stride=1, padding=thickness)
    border = (t - eroded)[0, 0].numpy() > 0.5
    return border


def _overlay_heatmap_and_topk(
    rgb_u8: np.ndarray,       # (H, W, 3) uint8
    m_2d: torch.Tensor,       # (h_lat, w_lat) in [0, 1]
    topk_mask_lat: np.ndarray,  # (h_lat, w_lat) bool
    alpha_heat: float = 0.45,
    draw_topk_outline: bool = True,
    outline_thickness: int = 2,
) -> np.ndarray:
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    img_01 = rgb_u8.astype(np.float32) / 255.0
    m_up = (
        F.interpolate(
            m_2d.detach().float().cpu().unsqueeze(0).unsqueeze(0),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        .clamp(0.0, 1.0)
        .numpy()
    )
    heat = _jet_colormap_rgb_uint8(m_up)
    blended = np.clip((1.0 - alpha_heat) * img_01 + alpha_heat * heat, 0.0, 1.0)

    if draw_topk_outline:
        up_mask = _upsample_nearest_mask(topk_mask_lat, h, w)
        outline = _mask_outline(up_mask, thickness=outline_thickness)
        # Bright white-cyan outline on exact Top-K latent cells
        blended[outline] = np.array([0.95, 1.0, 1.0], dtype=np.float32)

    return np.clip(np.rint(blended * 255.0), 0.0, 255.0).astype(np.uint8)


def _render_topk_spotlight(
    rgb_u8: np.ndarray,         # (H, W, 3) uint8
    m_2d: torch.Tensor,         # (h_lat, w_lat) in [0, 1]
    topk_mask_lat: np.ndarray,  # (h_lat, w_lat) bool
) -> np.ndarray:
    """
    Spotlight view showing:
      - Darkened background outside the Top-5% latent cells;
      - Full-brightness RGB + magenta/cyan grid highlight inside the exact Top-5% (`k_pix`) latent cells.
    """
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    h_lat, w_lat = int(m_2d.shape[0]), int(m_2d.shape[1])
    img_01 = rgb_u8.astype(np.float32) / 255.0

    up_mask = _upsample_nearest_mask(topk_mask_lat, h, w)
    outline = _mask_outline(up_mask, thickness=2)

    # Darken non-selected regions so Top-5% selected latent cells pop unmistakably
    out = img_01 * 0.30
    tint = np.array([1.0, 0.25, 0.85], dtype=np.float32)
    out[up_mask] = np.clip(0.68 * img_01[up_mask] + 0.32 * tint, 0.0, 1.0)

    # Faint latent grid lines inside selected cells
    cell_h = h / float(h_lat)
    cell_w = w / float(w_lat)
    for r in range(1, h_lat):
        y = int(round(r * cell_h))
        if 0 <= y < h:
            sel = up_mask[y, :]
            out[y, sel] = np.clip(out[y, sel] * 0.55 + 0.45, 0.0, 1.0)
    for c in range(1, w_lat):
        x = int(round(c * cell_w))
        if 0 <= x < w:
            sel = up_mask[:, x]
            out[sel, x] = np.clip(out[sel, x] * 0.55 + 0.45, 0.0, 1.0)

    out[outline] = np.array([0.0, 1.0, 1.0], dtype=np.float32)
    return np.clip(np.rint(out * 255.0), 0.0, 255.0).astype(np.uint8)


def _atomic_save_png(canvas: Image.Image, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp.png"
    canvas.save(tmp, format="PNG")
    os.replace(tmp, out_path)
    return out_path


def render_overview_16slots_png(
    out_path: str,
    frames: list[Image.Image],
    m_eff: torch.Tensor,          # (1, 1, T_lat, h_lat, w_lat)
    k_star: int,
    warmup_slots: int,
    tail_frac: float,
    bg_floor: float,
    motion_stats: dict[str, torch.Tensor],
    sample_label: str,
    motion_source: str,
    vfi_stride: int = 4,
) -> tuple[str, dict]:
    """
    Render full-clip overview PNG:
      - Top header banner with motion & Top-K stats
      - 16-slot bar chart comparing Top-5% tail mean vs global spatial mean (highlighting `k*` & warmup)
      - 4x4 grid of all 16 causal slots overlaid with `m_eff` heatmap + Top-5% latent cell outline
    """
    t_lat = int(m_eff.shape[2])
    n_slots = t_lat - 1  # slots 1..16
    h_lat, w_lat = int(m_eff.shape[3]), int(m_eff.shape[4])
    s0_warm = max(0, k_star - max(1, int(warmup_slots)))
    warmup_set = set(range(s0_warm, k_star))

    slot_records: list[dict] = []
    slot_masks: dict[int, np.ndarray] = {}
    for s in range(1, t_lat):
        m_s = m_eff[0, 0, s]
        mask_s, top5_s, mean_s, k_pix = _compute_slot_topk_mask(m_s, tail_frac=tail_frac)
        slot_masks[s] = mask_s
        r_s = m_s.detach().float().cpu().numpy() + float(bg_floor)
        roi_top5_mass = float(r_s[mask_s].sum() / max(r_s.sum(), 1e-8))
        slot_records.append(
            {
                "slot": s,
                "frame_start": vfi_stride * s - (vfi_stride - 1),
                "frame_end": vfi_stride * s,
                "top5_score": round(top5_s, 5),
                "mean_score": round(mean_s, 5),
                "max_val": round(float(m_s.max().item()), 5),
                "k_pix": k_pix,
                "total_lat_cells": h_lat * w_lat,
                "roi_top5_mass_frac": round(roi_top5_mass, 4),
                "is_k_star": (s == k_star),
                "is_warmup": (s in warmup_set),
            }
        )

    # Thumbnail geometry (keep 16:9 ratio cleanly at 4 cols x 4 rows)
    orig_w, orig_h = frames[0].size
    cols = 4
    rows = int(math.ceil(n_slots / float(cols)))
    thumb_w = 320
    thumb_h = max(96, int(round(thumb_w * orig_h / float(max(1, orig_w)))))
    pad = 8
    banner_h = 56
    chart_h = 185
    grid_w = cols * thumb_w + (cols + 1) * pad
    grid_h = banner_h + chart_h + rows * thumb_h + (rows + 2) * pad

    canvas = Image.new("RGB", (grid_w, grid_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    k_rec = slot_records[k_star - 1]
    line1 = (
        f"[VFI Motion & Top-K Inspection] {sample_label} | source={motion_source} | "
        f"latent={h_lat}x{w_lat} ({h_lat * w_lat} cells) | tail_frac={tail_frac:.0%} (k_pix={k_rec['k_pix']})"
    )
    line2 = (
        f"Selected Top-1 Slot: k*={k_star} (frames f{k_rec['frame_start']:02d}..f{k_rec['frame_end']:02d}) | "
        f"top5={k_rec['top5_score']:.4f} vs mean={k_rec['mean_score']:.4f} | "
        f"RoI mass in Top-5%={k_rec['roi_top5_mass_frac']*100:.1f}% (bg_floor={bg_floor}) | "
        f"warmup(no_grad)={list(range(s0_warm, k_star))} | "
        f"w_p95={float(motion_stats['motion_w_p95'].item()):.3f} w_max={float(motion_stats['motion_w_max'].item()):.3f}"
    )
    draw.text((12, 8), line1, fill=(240, 246, 255))
    draw.text((12, 30), line2, fill=(255, 224, 130))

    # --- Bar chart: Top-5% tail mean vs global spatial mean across slots 1..16 ---
    chart_x0, chart_y0 = 46, banner_h + 24
    chart_x1, chart_y1 = grid_w - 20, banner_h + chart_h - 30
    draw.rectangle((chart_x0, chart_y0, chart_x1, chart_y1), fill=(26, 29, 36), outline=(70, 76, 90))

    max_y = max(0.15, max(r["top5_score"] for r in slot_records) * 1.15)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(round(chart_y1 - frac * (chart_y1 - chart_y0)))
        draw.line((chart_x0, yy, chart_x1, yy), fill=(48, 52, 64), width=1)
        draw.text((6, yy - 6), f"{frac * max_y:.2f}", fill=(160, 170, 185))

    # Legend
    lx = chart_x0 + 8
    ly = banner_h + 6
    legend_items = [
        ((239, 68, 68), "Selected Top-1 slot k* (grad)"),
        ((245, 158, 11), "Warmup slot (no_grad)"),
        ((56, 189, 248), "Other slot Top-5% score"),
        ((148, 163, 184), "Global spatial mean"),
    ]
    for col_rgb, txt in legend_items:
        draw.rectangle((lx, ly + 2, lx + 12, ly + 12), fill=col_rgb)
        draw.text((lx + 16, ly), txt, fill=(215, 222, 232))
        lx += 16 + len(txt) * 6 + 18

    slot_w = (chart_x1 - chart_x0) / float(max(1, n_slots))
    for i, rec in enumerate(slot_records):
        s = rec["slot"]
        cx0 = chart_x0 + i * slot_w
        bar_pad = max(3.0, slot_w * 0.14)
        bx0 = int(round(cx0 + bar_pad))
        bx1 = int(round(cx0 + slot_w - bar_pad))
        mid_x = (bx0 + bx1) // 2

        h_top5 = int(round((rec["top5_score"] / max_y) * (chart_y1 - chart_y0)))
        h_mean = int(round((rec["mean_score"] / max_y) * (chart_y1 - chart_y0)))

        if rec["is_k_star"]:
            bar_col = (239, 68, 68)
        elif rec["is_warmup"]:
            bar_col = (245, 158, 11)
        else:
            bar_col = (56, 189, 248)

        draw.rectangle((bx0, chart_y1 - h_top5, mid_x - 1, chart_y1), fill=bar_col)
        draw.rectangle((mid_x + 1, chart_y1 - h_mean, bx1, chart_y1), fill=(148, 163, 184))

        val_lbl = f"{rec['top5_score']:.2f}"
        draw.text((bx0, max(chart_y0 + 1, chart_y1 - h_top5 - 12)), val_lbl, fill=(245, 245, 245))
        s_lbl = f"k*={s}" if rec["is_k_star"] else f"s{s}"
        draw.text(
            (bx0 + 2, chart_y1 + 5),
            s_lbl,
            fill=(255, 120, 120) if rec["is_k_star"] else ((253, 224, 71) if rec["is_warmup"] else (190, 200, 215)),
        )

    # --- 4x4 grid of all 16 causal slots ---
    grid_y0 = banner_h + chart_h + pad
    for i, rec in enumerate(slot_records):
        s = rec["slot"]
        r_idx = i // cols
        c_idx = i % cols
        gx = pad + c_idx * (thumb_w + pad)
        gy = grid_y0 + r_idx * (thumb_h + pad)

        # Pick middle interpolated frame of slot s (`4s - 2`) as visual backdrop
        mid_f = min(len(frames) - 1, max(0, vfi_stride * s - 2))
        frame_thumb = frames[mid_f].resize((thumb_w, thumb_h), Image.BILINEAR)
        ov = _overlay_heatmap_and_topk(
            np.asarray(frame_thumb, dtype=np.uint8),
            m_eff[0, 0, s],
            slot_masks[s],
            alpha_heat=0.45,
            draw_topk_outline=True,
            outline_thickness=2,
        )
        canvas.paste(Image.fromarray(ov, mode="RGB"), (gx, gy))

        # Highlight border
        if rec["is_k_star"]:
            for bw in range(4):
                draw.rectangle((gx + bw, gy + bw, gx + thumb_w - 1 - bw, gy + thumb_h - 1 - bw), outline=(255, 60, 60))
        elif rec["is_warmup"]:
            for bw in range(3):
                draw.rectangle((gx + bw, gy + bw, gx + thumb_w - 1 - bw, gy + thumb_h - 1 - bw), outline=(245, 158, 11))
        else:
            draw.rectangle((gx, gy, gx + thumb_w - 1, gy + thumb_h - 1), outline=(70, 76, 88))

        # Top-left caption bar
        tag = " [TOP-1 k*]" if rec["is_k_star"] else (" [WARMUP]" if rec["is_warmup"] else "")
        cap = f"s{s:02d} f{rec['frame_start']:02d}..{rec['frame_end']:02d} | top5={rec['top5_score']:.3f} mean={rec['mean_score']:.3f}{tag}"
        draw.rectangle((gx + 4, gy + 4, gx + thumb_w - 4, gy + 20), fill=(10, 12, 16))
        draw.text(
            (gx + 7, gy + 6),
            cap,
            fill=(255, 110, 110) if rec["is_k_star"] else ((253, 224, 71) if rec["is_warmup"] else (230, 238, 248)),
        )

    _atomic_save_png(canvas, out_path)
    summary = {
        "sample_label": sample_label,
        "motion_source": motion_source,
        "latent_hw": [h_lat, w_lat],
        "tail_frac": float(tail_frac),
        "bg_floor": float(bg_floor),
        "k_star": int(k_star),
        "warmup_slots": list(range(s0_warm, k_star)),
        "motion_w_mean": round(float(motion_stats["motion_w_mean"].item()), 5),
        "motion_w_p95": round(float(motion_stats["motion_w_p95"].item()), 5),
        "motion_w_max": round(float(motion_stats["motion_w_max"].item()), 5),
        "motion_top5_ratio": round(float(motion_stats["motion_top5_ratio"].item()), 5),
        "slots": slot_records,
    }
    return out_path, summary


def render_top1_slot_detail_png(
    out_path: str,
    frames: list[Image.Image],
    m_eff: torch.Tensor,          # (1, 1, T_lat, h_lat, w_lat)
    k_star: int,
    tail_frac: float,
    bg_floor: float,
    sample_label: str,
    motion_source: str,
    vfi_stride: int = 4,
    panel_width: int = 416,
) -> str:
    """
    4-row x 4-col detailed visualization of the selected Top-1 causal slot `k*`:
      Rows:    frames `4k*-3, 4k*-2, 4k*-1` ([INTERP, supervised]) and `4k*` ([KEY, excluded by default])
      Columns: [ Raw GT | Motion Intensity Heatmap (m_eff) | GT + Heatmap Overlay | Exact Top-5% Latent Cells ]
    """
    orig_w, orig_h = frames[0].size
    pw = int(panel_width)
    ph = max(96, int(round(pw * orig_h / float(max(1, orig_w)))))

    m_s = m_eff[0, 0, k_star]
    topk_mask_lat, top5_s, mean_s, k_pix = _compute_slot_topk_mask(m_s, tail_frac=tail_frac)
    h_lat, w_lat = int(m_s.shape[0]), int(m_s.shape[1])

    m_up = (
        F.interpolate(
            m_s.detach().float().cpu().unsqueeze(0).unsqueeze(0),
            size=(ph, pw),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        .clamp(0.0, 1.0)
        .numpy()
    )
    heat_u8 = np.clip(np.rint(_jet_colormap_rgb_uint8(m_up) * 255.0), 0.0, 255.0).astype(np.uint8)
    # Draw Top-5% outline on pure heatmap too for instant cross-reference
    up_mask = _upsample_nearest_mask(topk_mask_lat, ph, pw)
    heat_outline = heat_u8.copy()
    heat_outline[_mask_outline(up_mask, thickness=2)] = np.array([255, 255, 255], dtype=np.uint8)

    r_s = m_s.detach().float().cpu().numpy() + float(bg_floor)
    roi_top5_mass = float(r_s[topk_mask_lat].sum() / max(r_s.sum(), 1e-8))

    banner_h = 38
    col_h = 24
    pad = 6
    grid_w = 4 * pw + 5 * pad
    grid_h = banner_h + col_h + 4 * ph + 5 * pad
    canvas = Image.new("RGB", (grid_w, grid_h), color=(18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    f0 = vfi_stride * k_star - (vfi_stride - 1)
    hdr = (
        f"Top-1 Slot Detail | {sample_label} | source={motion_source} | "
        f"k*={k_star} (f{f0:02d}..f{f0+3:02d}) | top5={top5_s:.4f} | mean={mean_s:.4f} | "
        f"Top-5% cells={k_pix}/{h_lat*w_lat} -> RoI loss mass={roi_top5_mass*100:.1f}%"
    )
    draw.text((10, 10), hdr, fill=(255, 226, 130))

    col_titles = (
        "1. Raw GT Frame",
        "2. Motion Map m_eff (white = Top-5% contour)",
        "3. GT + Motion-RoI Heatmap Overlay",
        f"4. Exact Top-5% Latent Cells ({k_pix}/{h_lat*w_lat})",
    )
    for ci, title in enumerate(col_titles):
        draw.text((pad + ci * (pw + pad) + 6, banner_h + 4), title, fill=(200, 225, 255))

    for ti in range(4):
        f_idx = min(len(frames) - 1, max(0, f0 + ti))
        im_r = frames[f_idx].resize((pw, ph), Image.BILINEAR)
        rgb_u8 = np.asarray(im_r, dtype=np.uint8)
        ov_u8 = _overlay_heatmap_and_topk(rgb_u8, m_s, topk_mask_lat, alpha_heat=0.45, draw_topk_outline=True)
        spot_u8 = _render_topk_spotlight(rgb_u8, m_s, topk_mask_lat)

        ry = banner_h + col_h + pad + ti * (ph + pad)
        for ci, arr in enumerate((rgb_u8, heat_outline, ov_u8, spot_u8)):
            canvas.paste(Image.fromarray(arr, mode="RGB"), (pad + ci * (pw + pad), ry))

        is_key = (ti == 3)
        tag = "KEY (default excluded)" if is_key else "INTERP (supervised)"
        draw.rectangle((pad + 6, ry + 6, pad + 205, ry + 24), fill=(10, 12, 16))
        draw.text(
            (pad + 10, ry + 8),
            f"f{f_idx:02d} [{tag}]",
            fill=(140, 255, 160) if is_key else (255, 224, 120),
        )

    return _atomic_save_png(canvas, out_path)


def _load_single_video_or_dir(
    path: str,
    num_frames: int,
    height: int,
    width: int,
    start_frame: int = 0,
    sample_stride: int = 1,
    spatial_divisor: int = 32,
) -> list[Image.Image]:
    proc = ImageCropAndResize(
        height=height,
        width=width,
        max_pixels=height * width,
        height_division_factor=spatial_divisor,
        width_division_factor=spatial_divisor,
    )
    req_span = (num_frames - 1) * sample_stride + 1

    if os.path.isdir(path):
        files = [
            os.path.join(path, fn)
            for fn in sorted(os.listdir(path))
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
        ]
        if len(files) < start_frame + req_span:
            raise ValueError(f"Frame dir `{path}` has {len(files)} frames, need >= {start_frame + req_span}.")
        out = []
        for i in range(num_frames):
            with Image.open(files[start_frame + i * sample_stride]) as im:
                out.append(proc(im.convert("RGB")))
        return out

    total = count_video_frames_passthrough(path)
    if total < start_frame + req_span:
        raise ValueError(f"Video `{path}` has {total} frames, need >= {start_frame + req_span}.")
    indices = [start_frame + i * sample_stride for i in range(num_frames)]
    wanted = set(indices)
    max_id = indices[-1]
    collected: dict[int, Image.Image] = {}
    reader = open_ffmpeg_passthrough_reader(path)
    try:
        for fid, raw in enumerate(reader):
            if fid in wanted:
                collected[fid] = proc(Image.fromarray(raw).convert("RGB"))
            if fid >= max_id:
                break
    finally:
        reader.close()
    return [collected[fid] for fid in indices]


def _make_synthetic_demo_clip(num_frames: int = 65, height: int = 480, width: int = 832) -> list[Image.Image]:
    """
    Generate a 65-frame synthetic video:
      - Mild checkerboard textured background panning slowly by ~0.5 px/frame across the whole clip
      - A localized bright textured moving block (~4% area) that stays still until slot 10 (f37..f40),
        where it darts rapidly across the center by ~95 px!
    This cleanly demonstrates why Top-5% tail mean locks onto slot k*=10 instead of mild camera pan.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    frames: list[Image.Image] = []
    for t in range(num_frames):
        shift_x = int(round(0.6 * t))
        # Textured low-contrast background
        bg_r = (55 + 22 * np.sin((xx + shift_x) * 0.045) * np.cos(yy * 0.045)).astype(np.float32)
        bg_g = (68 + 20 * np.cos((xx + shift_x) * 0.035 + yy * 0.02)).astype(np.float32)
        bg_b = (82 + 18 * np.sin((xx + shift_x - yy) * 0.03)).astype(np.float32)
        img = np.stack([bg_r, bg_g, bg_b], axis=-1)

        # Small moving object (~100x120 = 3% of 480x832) that accelerates explosively in slot 10 (f36..f40)
        if t <= 36:
            cx = 220 + int(1.0 * t)
            cy = 240
        elif t <= 40:
            # Fast burst of 26 px/frame (104 px across slot 10!)
            cx = 256 + (t - 36) * 26
            cy = 240 - (t - 36) * 14
        else:
            cx = 360 + int(1.0 * (t - 40))
            cy = 184

        x0, x1 = max(0, cx - 55), min(width, cx + 55)
        y0, y1 = max(0, cy - 50), min(height, cy + 50)
        patch_x = (xx[y0:y1, x0:x1] - cx).astype(np.float32)
        patch_y = (yy[y0:y1, x0:x1] - cy).astype(np.float32)
        stripes = 0.5 + 0.5 * np.sin(patch_x * 0.25) * np.cos(patch_y * 0.25)
        img[y0:y1, x0:x1, 0] = 220.0 * (0.4 + 0.6 * stripes)
        img[y0:y1, x0:x1, 1] = 175.0 * (0.3 + 0.7 * (1.0 - stripes))
        img[y0:y1, x0:x1, 2] = 65.0 + 140.0 * stripes

        frames.append(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode="RGB"))
    return frames


def load_samples(args) -> list[tuple[str, list[Image.Image]]]:
    samples: list[tuple[str, list[Image.Image]]] = []

    if args.synthetic_demo:
        samples.append(("synthetic_burst_slot10", _make_synthetic_demo_clip(args.num_frames, args.height, args.width)))
        return samples

    if args.video_path:
        tag = _sanitize_tag(os.path.splitext(os.path.basename(args.video_path.rstrip("/\\")))[0])
        frames = _load_single_video_or_dir(
            args.video_path,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            start_frame=args.start_frame,
            sample_stride=args.sample_stride,
            spatial_divisor=args.spatial_divisor,
        )
        samples.append((tag, frames))
        return samples

    if args.manifest_json:
        manifest = BenchmarkManifest.load(args.manifest_json)
        proc = ImageCropAndResize(
            height=args.height,
            width=args.width,
            max_pixels=args.height * args.width,
            height_division_factor=args.spatial_divisor,
            width_division_factor=args.spatial_divisor,
        )
        clips = list(manifest.clips)
        if args.clip_ids:
            wants = [c.strip().lower() for c in args.clip_ids.split(",") if c.strip()]
            clips = [c for c in clips if any(w in c.clip_id.lower() for w in wants)]
        else:
            clips = clips[: args.num_samples]
        if not clips:
            raise ValueError(f"No clips matched in `{args.manifest_json}` (clip_ids={args.clip_ids!r}).")
        for clip in clips:
            raw_frames, _ = load_task_raw_gt_frames(clip)
            frames = [proc(im.convert("RGB")) for im in raw_frames[: args.num_frames]]
            samples.append((_sanitize_tag(clip.clip_id), frames))
        return samples

    if args.dataset_metadata_path:
        if not args.dataset_base_path:
            raise ValueError("`--dataset_metadata_path` requires `--dataset_base_path`.")
        ds = OpenVidHDVFIDataset(
            base_path=args.dataset_base_path,
            metadata_path=args.dataset_metadata_path,
            num_frames=args.num_frames,
            vfi_stride=args.vfi_stride,
            height=args.height,
            width=args.width,
            max_pixels=args.height * args.width,
            random_temporal_crop=False,
            spatial_divisor=args.spatial_divisor,
        )
        if args.sample_indices:
            idxs = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()]
        else:
            rng = np.random.default_rng(args.seed)
            n_pick = min(args.num_samples, len(ds))
            idxs = rng.choice(len(ds), size=n_pick, replace=False).tolist()
        for idx in idxs:
            item = ds[idx]
            stem = os.path.splitext(os.path.basename(str(item.get("video_path", f"idx{idx}"))))[0]
            samples.append((_sanitize_tag(f"idx{idx:05d}_{stem}"), item["video"]))
        return samples

    raise ValueError(
        "Provide one of `--video_path`, `--manifest_json`, `--dataset_metadata_path`, or `--synthetic_demo`."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Visualize VFI latent motion intensity maps (m_eff) and Top-K slot/cell selection."
    )
    # Input source (pick one)
    p.add_argument("--video_path", type=str, default=None, help="Path to a single .mp4 video or frame directory.")
    p.add_argument("--manifest_json", type=str, default=None, help="Path to benchmark manifest JSON (e.g. davis_val_480p_65f_4x.json).")
    p.add_argument("--clip_ids", type=str, default=None, help="Comma-separated clip_id substrings for --manifest_json (e.g. breakdance,bmx-trees,parkour).")
    p.add_argument("--dataset_metadata_path", type=str, default=None, help="Path to training manifest JSONL/CSV (e.g. curated_main_100k.jsonl).")
    p.add_argument("--dataset_base_path", type=str, default=None, help="Single dir or multi-source `k=v,...` mapping for --dataset_metadata_path.")
    p.add_argument("--sample_indices", type=str, default=None, help="Comma-separated dataset indices (e.g. 0,10,42).")
    p.add_argument("--num_samples", type=int, default=4, help="Number of samples to visualize when indices/clip_ids are omitted.")
    p.add_argument("--seed", type=int, default=42, help="Random seed when sampling from --dataset_metadata_path.")
    p.add_argument("--synthetic_demo", action="store_true", help="Run on a built-in synthetic 65f clip for instant verification.")

    # Video / latent geometry (defaults match Wan2.2-TI2V-5B 480p 4x VFI)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=65)
    p.add_argument("--vfi_stride", type=int, default=4)
    p.add_argument("--start_frame", type=int, default=0)
    p.add_argument("--sample_stride", type=int, default=1)
    p.add_argument("--spatial_downsample", type=int, default=16, help="VAE spatial compression factor (16 for Wan2.2_VAE 30x52; 8 for Wan2.1_VAE 60x104).")
    p.add_argument("--spatial_divisor", type=int, default=32)

    # Motion map & Top-K parameters (defaults bit-exact to train_vfi.py / run_roi_aligned_pilot_8xa100.sh)
    p.add_argument(
        "--motion_source",
        choices=["flow_sea_raft", "flow_pwc", "struct_residual"],
        default="flow_sea_raft",
        help="Motion intensity source (default: flow_sea_raft).",
    )
    p.add_argument("--motion_alpha", type=float, default=1.5)
    p.add_argument("--motion_dilate_kernel", type=int, default=3)
    p.add_argument("--tail_frac", type=float, default=0.05, help="Top-K spatial tail fraction per slot (default: 0.05 -> 78/1560 cells).")
    p.add_argument("--bg_floor", type=float, default=0.05, help="Anti-dilution RoI floor eps_bg (default: 0.05).")
    p.add_argument("--warmup_slots", type=int, default=3, help="Number of no_grad causal warmup slots to annotate.")
    p.add_argument("--metric_weights_dir", type=str, default="./vfi_metric_weights")
    p.add_argument("--sea_raft_repo_dir", type=str, default=os.environ.get("SEA_RAFT_REPO_DIR", DEFAULT_SEA_RAFT_REPO))
    p.add_argument("--sea_raft_ckpt_path", type=str, default=os.environ.get("SEA_RAFT_CKPT_PATH", DEFAULT_SEA_RAFT_CKPT))
    p.add_argument("--sea_raft_cfg", type=str, default=os.environ.get("SEA_RAFT_CFG", DEFAULT_SEA_RAFT_CFG))
    p.add_argument("--sea_raft_iters", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Output
    p.add_argument("--output_dir", type=str, default="./outputs/vfi_motion_topk_vis")
    return p


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    flow_est: Optional[VFIOfflineFlowMotionEstimator] = None
    if args.motion_source in ("flow_sea_raft", "flow_pwc"):
        backend = "sea_raft" if args.motion_source == "flow_sea_raft" else "pwcnet"
        flow_est = VFIOfflineFlowMotionEstimator(
            backend=backend,
            proxy_size=(240, 416),
            metric_weights_dir=args.metric_weights_dir,
            sea_raft_repo_dir=args.sea_raft_repo_dir,
            sea_raft_ckpt_path=args.sea_raft_ckpt_path,
            sea_raft_cfg=args.sea_raft_cfg,
            sea_raft_iters=args.sea_raft_iters,
        )

    samples = load_samples(args)
    print(f"[VisMotionTopK] Loaded {len(samples)} sample(s) | source={args.motion_source} | device={device}")

    for tag, frames in samples:
        gt_m11 = _pil_list_to_m11_tensor(frames, device=device)  # (1, 3, F, H, W)
        _, _, f_len, h_px, w_px = gt_m11.shape
        t_lat = (f_len - 1) // 4 + 1
        h_lat = h_px // int(args.spatial_downsample)
        w_lat = w_px // int(args.spatial_downsample)

        if args.motion_source in ("flow_sea_raft", "flow_pwc"):
            assert flow_est is not None
            m_lat_norm = compute_flow_motion_map(
                gt_video_m11=gt_m11,
                flow_estimator=flow_est,
                target_latent_t=t_lat,
                target_hw=(h_lat, w_lat),
                vfi_stride=args.vfi_stride,
                keyframes_already_subsampled=False,
            )
        else:
            m_lat_norm = compute_struct_residual_motion_map(
                gt_video_m11=gt_m11,
                target_latent_t=t_lat,
                target_hw=(h_lat, w_lat),
                vfi_stride=args.vfi_stride,
            )

        _, m_eff, motion_stats = build_vfi_motion_weights(
            m_lat_norm=m_lat_norm,
            alpha=args.motion_alpha,
            dilate_kernel=args.motion_dilate_kernel,
            mean_norm_mode="bounded_upper",
        )
        k_star_t, _ = select_top_tail_motion_window(
            m_eff,
            window_chunks=1,
            tail_frac=args.tail_frac,
            min_start=1,
        )
        k_star = int(k_star_t[0].item())

        overview_path = os.path.join(args.output_dir, f"{tag}_overview_16slots.png")
        detail_path = os.path.join(args.output_dir, f"{tag}_top1_slot_detail.png")
        stats_path = os.path.join(args.output_dir, f"{tag}_stats.json")

        _, summary = render_overview_16slots_png(
            out_path=overview_path,
            frames=frames,
            m_eff=m_eff,
            k_star=k_star,
            warmup_slots=args.warmup_slots,
            tail_frac=args.tail_frac,
            bg_floor=args.bg_floor,
            motion_stats=motion_stats,
            sample_label=tag,
            motion_source=args.motion_source,
            vfi_stride=args.vfi_stride,
        )
        render_top1_slot_detail_png(
            out_path=detail_path,
            frames=frames,
            m_eff=m_eff,
            k_star=k_star,
            tail_frac=args.tail_frac,
            bg_floor=args.bg_floor,
            sample_label=tag,
            motion_source=args.motion_source,
            vfi_stride=args.vfi_stride,
        )
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        k_rec = summary["slots"][k_star - 1]
        print(
            f"  [{tag}] k*={k_star} (f{k_rec['frame_start']:02d}..f{k_rec['frame_end']:02d}) | "
            f"top5={k_rec['top5_score']:.4f} (mean={k_rec['mean_score']:.4f}) | "
            f"RoI Top-5% mass={k_rec['roi_top5_mass_frac']*100:.1f}% | "
            f"saved `{overview_path}` & `{detail_path}`"
        )


if __name__ == "__main__":
    main()
