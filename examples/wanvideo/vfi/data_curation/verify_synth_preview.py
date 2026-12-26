"""
Stage-1 Synthetic Data Diagnostic Preview, Auxiliary GT Verification & Wan2.2 VAE Oracle Check.

Generates comprehensive visual & quantitative diagnostics before committing to large-scale rendering
or training ablations:
  1) Per-template inspection MP4s showing 65f GT | 17f low-FPS stepped input | 2.5x zoomed ROI
     (auto-centered on highest-motion / foreground / thin-occluder region);
  2) Optional auxiliary geometric GT contact sheets (`RGB | Instance Mask | Depth | Flow HSV |
     Occlusion/Disocclusion`) plus quantitative photometric backward-warp consistency check;
  3) Paired rendering ablation summary (`16/32/64 spp`, `OIDN ON/OFF`, `anim_seed`, `DoF`,
     `Motion Blur`, `AgX` vs `Standard`) measuring static-pixel flicker & sharpness;
  4) Optional `Wan2.2_VAE` (`WanVideoVAE38`, 4x16x16) encode-decode reconstructability test
     quantifying PSNR, sharpness retention, and zoomed ROI fidelity on thin rods/spokes/rotation;
  5) Correlation audit comparing SEA-RAFT 6D metrics (`occlusion_ratio`, `flow_residual_p95`)
     against geometric ground-truth diagnostics (`true_occlusion_ratio`, `fg_flow_p95_480p`,
     `boundary_flow_p95_480p`, and `peak_occ_phase_mod4` phase uniformity).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
import sys
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation.schema import (
    CuratedWindowRecord,
    load_window_records_jsonl,
)
from examples.wanvideo.vfi.video_io import (
    read_video_frames_passthrough,
    write_video_frames_mp4_silent,
)


def _load_mp4_u8(mp4_path: str, max_frames: int = 65) -> np.ndarray:
    try:
        import decord

        vr = decord.VideoReader(mp4_path, num_threads=1)
        n = min(len(vr), max_frames)
        return vr.get_batch(list(range(n))).asnumpy()
    except Exception:
        pils, _ = read_video_frames_passthrough(mp4_path, max_frames=max_frames)
        return np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in pils], axis=0)


def _find_peak_motion_roi(seq_u8: np.ndarray, roi_h: int = 160, roi_w: int = 256) -> tuple[int, int, int, int]:
    """Locate `(y0, x0, y1, x1)` centered on the highest temporal-difference patch in `seq_u8`."""
    _, h, w, _ = seq_u8.shape
    rh = min(h, roi_h)
    rw = min(w, roi_w)
    diff = np.abs(seq_u8[1:].astype(np.float32) - seq_u8[:-1].astype(np.float32)).mean(axis=(0, 3))
    # Coarse grid search for peak activity patch
    best_s = -1.0
    best_yx = ((h - rh) // 2, (w - rw) // 2)
    step_y = max(8, rh // 4)
    step_x = max(8, rw // 4)
    for y in range(0, max(1, h - rh + 1), step_y):
        for x in range(0, max(1, w - rw + 1), step_x):
            s = float(diff[y : y + rh, x : x + rw].mean())
            if s > best_s:
                best_s = s
                best_yx = (y, x)
    y0, x0 = best_yx
    return y0, x0, y0 + rh, x0 + rw


def _flow_to_rgb_hsv(flow_hw2: np.ndarray, max_mag: float = 16.0) -> np.ndarray:
    dx = flow_hw2[..., 0].astype(np.float32)
    dy = flow_hw2[..., 1].astype(np.float32)
    mag = np.sqrt(dx * dx + dy * dy)
    ang = (np.arctan2(dy, dx) + math.pi) / (2.0 * math.pi)  # [0, 1]
    val = np.clip(mag / max(max_mag, 1e-3), 0.0, 1.0)
    # HSV -> RGB vectorized (S=1)
    h6 = ang * 6.0
    hi = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p = np.zeros_like(val)
    q = val * (1.0 - f)
    t = val * f
    r = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [val, q, p, p, t, val])
    g = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [t, val, val, q, p, p])
    b = np.select([hi == 0, hi == 1, hi == 2, hi == 3, hi == 4, hi == 5], [p, p, t, val, val, q])
    return np.clip(np.rint(np.stack([r, g, b], axis=-1) * 255.0), 0.0, 255.0).astype(np.uint8)


def _colorize_instance_mask(mask_hw: np.ndarray) -> np.ndarray:
    palette = np.array(
        [
            [20, 24, 32],
            [239, 68, 68],
            [59, 130, 246],
            [16, 185, 129],
            [245, 158, 11],
            [168, 85, 247],
            [236, 72, 153],
            [20, 184, 166],
            [249, 115, 22],
            [132, 204, 22],
            [250, 204, 21],
        ],
        dtype=np.uint8,
    )
    idx = np.where(mask_hw == 0, 0, 1 + ((mask_hw.astype(np.int32) - 1) % (len(palette) - 1)))
    return palette[idx]


def _colorize_depth(depth_hw: np.ndarray) -> np.ndarray:
    d = depth_hw.astype(np.float32)
    valid = d > 1e-3
    if not valid.any():
        return np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
    lo = float(np.quantile(d[valid], 0.02))
    hi = float(np.quantile(d[valid], 0.98))
    norm = np.clip((hi - d) / max(hi - lo, 1e-3), 0.0, 1.0)
    norm = np.where(valid, norm, 0.0)
    r = np.clip(norm * 1.5, 0.0, 1.0)
    g = np.clip(np.sin(norm * math.pi), 0.0, 1.0)
    b = np.clip(1.0 - norm * 1.2, 0.0, 1.0)
    return np.clip(np.rint(np.stack([r, g, b], axis=-1) * 255.0), 0.0, 255.0).astype(np.uint8)


def verify_aux_flow_warp_consistency(seq_u8: np.ndarray, aux_npz_path: str) -> dict:
    """
    Quantitatively verify optical flow coordinate convention & accuracy via backward photometric
    warping on non-occluded pixels (`I_{t+1}(x + flow_fwd(x))` vs `I_t(x)`).
    """
    data = np.load(aux_npz_path)
    if "flow_fwd" not in data:
        return {"has_flow": False}
    fl = data["flow_fwd"].astype(np.float32)
    occ = data["occlusion_mask"] if "occlusion_mask" in data else None
    inst = data["instance_mask"] if "instance_mask" in data else None
    n_pairs, h, w, _ = fl.shape
    t_use = min(n_pairs, seq_u8.shape[0] - 1)
    sample_ts = sorted({int(round(v)) for v in np.linspace(0, max(0, t_use - 1), num=min(8, max(1, t_use)))})

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    warp_errs = []
    zero_errs = []
    for t in sample_ts:
        f_cur = seq_u8[t].astype(np.float32)
        f_nxt = seq_u8[t + 1].astype(np.float32)
        if f_cur.shape[:2] != (h, w):
            f_cur = np.asarray(Image.fromarray(seq_u8[t]).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
            f_nxt = np.asarray(Image.fromarray(seq_u8[t + 1]).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)

        nx = np.rint(xx + fl[t, ..., 0]).astype(np.int32)
        ny = np.rint(yy + fl[t, ..., 1]).astype(np.int32)
        valid = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
        if occ is not None:
            valid &= occ[t] == 0
        if inst is not None:
            valid &= inst[t] > 0
        if int(valid.sum()) < 50:
            continue
        warped = f_nxt[np.clip(ny, 0, h - 1), np.clip(nx, 0, w - 1)]
        w_err = float(np.abs(warped[valid] - f_cur[valid]).mean())
        z_err = float(np.abs(f_nxt[valid] - f_cur[valid]).mean())
        warp_errs.append(w_err)
        zero_errs.append(z_err)

    if not warp_errs:
        return {"has_flow": True, "verified": False, "reason": "insufficient_fg_nonoccluded_pixels"}

    mean_w = float(np.mean(warp_errs))
    mean_z = float(np.mean(zero_errs))
    # Warped foreground error should be significantly lower than unwarped static error
    verified = (mean_w < mean_z * 0.75) or (mean_w < 8.0)
    return {
        "has_flow": True,
        "verified": bool(verified),
        "fg_warp_mae_255": round(mean_w, 3),
        "fg_unwarped_mae_255": round(mean_z, 3),
        "error_reduction_ratio": round(1.0 - mean_w / max(mean_z, 1e-4), 4),
    }


def render_inspect_mp4_with_roi(
    seq_u8: np.ndarray,
    out_mp4: str,
    title: str,
    vfi_stride: int = 4,
    fps: float = 16.0,
) -> str:
    """
    Export a 3-panel inspection MP4: `[65f GT (half) | 17f Low-FPS Stepped (half) | 2.5x Zoomed ROI]`.
    """
    t_len, h, w, _ = seq_u8.shape
    pw, ph = w // 2, h // 2
    y0, x0, y1, x1 = _find_peak_motion_roi(seq_u8, roi_h=min(h, 192), roi_w=min(w, 256))
    hud_h = 28
    out_w = pw * 3
    out_h = ph + hud_h

    pil_frames: list[Image.Image] = []
    for t in range(t_len):
        k_idx = (t // vfi_stride) * vfi_stride
        gt_im = Image.fromarray(seq_u8[t])
        low_im = Image.fromarray(seq_u8[k_idx])

        # Draw ROI box on GT preview
        gt_box = gt_im.copy()
        dr_b = ImageDraw.Draw(gt_box)
        dr_b.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 220, 40), width=3)

        roi_crop = gt_im.crop((x0, y0, x1, y1)).resize((pw, ph), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (out_w, out_h), (15, 23, 42))
        canvas.paste(gt_box.resize((pw, ph), Image.Resampling.BILINEAR), (0, hud_h))
        canvas.paste(low_im.resize((pw, ph), Image.Resampling.BILINEAR), (pw, hud_h))
        canvas.paste(roi_crop, (pw * 2, hud_h))

        dr = ImageDraw.Draw(canvas)
        tag = "KEY" if (t % vfi_stride == 0) else f"INT+{t % vfi_stride}"
        dr.text((8, 6), f"{title} | f={t:02d}/{t_len - 1} ({tag}) | [Left: 65f GT]  [Mid: 17f Input]  [Right: Zoom ROI]", fill=(241, 245, 249))
        pil_frames.append(canvas)

    return write_video_frames_mp4_silent(pil_frames, out_mp4, fps=fps, quality=8)


def render_aux_strip_png(seq_u8: np.ndarray, aux_npz_path: str, out_png: str, frame_idx: Optional[int] = None) -> Optional[str]:
    if not os.path.isfile(aux_npz_path):
        return None
    data = np.load(aux_npz_path)
    t_len = seq_u8.shape[0]
    f_i = int(frame_idx) if frame_idx is not None else (t_len // 2)
    f_i = max(0, min(t_len - 2, f_i))

    tiles: list[tuple[str, np.ndarray]] = [(f"RGB f={f_i}", seq_u8[f_i])]
    if "instance_mask" in data:
        tiles.append(("Instance Mask", _colorize_instance_mask(data["instance_mask"][f_i])))
    if "depth" in data:
        tiles.append(("Depth (Z)", _colorize_depth(data["depth"][f_i])))
    if "flow_fwd" in data:
        tiles.append(("Flow Fwd (CV)", _flow_to_rgb_hsv(data["flow_fwd"][f_i], max_mag=12.0)))
    if "occlusion_mask" in data:
        occ_rgb = np.zeros_like(seq_u8[f_i])
        occ_rgb[..., 0] = (data["occlusion_mask"][f_i] > 0).astype(np.uint8) * 240
        if "disocclusion_mask" in data:
            occ_rgb[..., 1] = (data["disocclusion_mask"][f_i] > 0).astype(np.uint8) * 220
        tiles.append(("Occ(R)/Disocc(G)", occ_rgb))

    tw, th = 320, 184
    hud = 24
    canvas = Image.new("RGB", (tw * len(tiles), th + hud), (15, 23, 42))
    dr = ImageDraw.Draw(canvas)
    for i, (lbl, arr) in enumerate(tiles):
        im = Image.fromarray(arr).resize((tw, th), Image.Resampling.NEAREST if "Mask" in lbl else Image.Resampling.BILINEAR)
        canvas.paste(im, (i * tw, hud))
        dr.text((i * tw + 6, 5), lbl, fill=(241, 245, 249))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png)
    return out_png


def evaluate_paired_ablation_dir(paired_dir: str, out_dir: str) -> dict:
    """
    Analyze temporal stability (flicker) & sharpness across paired rendering variants produced by
    `blender_scene_worker.py --mode paired_ablation`.
    """
    clips_dir = os.path.join(os.path.abspath(paired_dir), "clips")
    if not os.path.isdir(clips_dir):
        return {}
    by_tag: dict[str, list[dict]] = defaultdict(list)
    for fn in sorted(os.listdir(clips_dir)):
        if not (fn.startswith("paired_s") and fn.endswith(".mp4")):
            continue
        stem = os.path.splitext(fn)[0]
        parts = stem.split("_", 2)
        if len(parts) < 3:
            continue
        scene_key, tag = parts[1], parts[2]
        seq = _load_mp4_u8(os.path.join(clips_dir, fn), max_frames=65).astype(np.float32)
        diffs = np.abs(seq[1:] - seq[:-1]).mean(axis=-1)  # (T-1, H, W)
        # Static pixels proxy: bottom 40% temporal std pixels measure background/texture boiling flicker
        t_std = seq.mean(axis=-1).std(axis=0)
        q40 = float(np.quantile(t_std, 0.40))
        static_mask = t_std <= max(q40, 1e-3)
        static_flicker = float(diffs[:, static_mask].mean()) if static_mask.any() else float(diffs.mean())

        # Mean Sobel sharpness across frames
        luma = 0.299 * seq[..., 0] + 0.587 * seq[..., 1] + 0.114 * seq[..., 2]
        gx = (luma[:, :-2, 2:] - luma[:, :-2, :-2]) + 2.0 * (luma[:, 1:-1, 2:] - luma[:, 1:-1, :-2]) + (luma[:, 2:, 2:] - luma[:, 2:, :-2])
        gy = (luma[:, 2:, :-2] - luma[:, :-2, :-2]) + 2.0 * (luma[:, 2:, 1:-1] - luma[:, :-2, 1:-1]) + (luma[:, 2:, 2:] - luma[:, :-2, 2:])
        sharp_per_f = np.sqrt(gx * gx + gy * gy + 1e-6).mean(axis=(1, 2))

        e2e_s = None
        meta_p = os.path.join(os.path.abspath(paired_dir), "meta", f"{stem}.json")
        if os.path.isfile(meta_p):
            try:
                e2e_s = float((json.load(open(meta_p, "r", encoding="utf-8")).get("timings") or {}).get("e2e_s", 0.0))
            except Exception:
                pass

        by_tag[tag].append(
            {
                "scene": scene_key,
                "static_flicker_mae": static_flicker,
                "sharpness_mean": float(sharp_per_f.mean()),
                "sharpness_temporal_cv": float(sharp_per_f.std() / max(sharp_per_f.mean(), 1e-4)),
                "e2e_s": e2e_s,
            }
        )

    summary = {}
    for tag, rows in sorted(by_tag.items()):
        e2es = [r["e2e_s"] for r in rows if r["e2e_s"] is not None]
        summary[tag] = {
            "num_scenes": len(rows),
            "static_flicker_mae_mean": round(float(np.mean([r["static_flicker_mae"] for r in rows])), 4),
            "sharpness_mean": round(float(np.mean([r["sharpness_mean"] for r in rows])), 3),
            "sharpness_temporal_cv": round(float(np.mean([r["sharpness_temporal_cv"] for r in rows])), 4),
            "e2e_s_mean": round(float(np.mean(e2es)), 3) if e2es else None,
        }
    return summary


@torch.no_grad()
def run_wan22_vae_reconstructability_check(
    synth_dir: str,
    records: list[CuratedWindowRecord],
    vae_path: str,
    out_dir: str,
    max_clips: int = 16,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    """
    Encode-decode synthetic clips through `Wan2.2_VAE` (`WanVideoVAE38`, 4x16x16) to measure how well
    thin rods, wheel spokes, and fast-rotating textures survive VAE latent compression.
    """
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[ModelConfig(path=vae_path)],
        tokenizer_config=None,
    )
    vae = pipe.vae.to(device).eval()

    # Stratified sample across templates
    by_tpl: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
    for r in records:
        by_tpl[str((r.extra or {}).get("template", "unknown"))].append(r)
    picked: list[CuratedWindowRecord] = []
    tpls = sorted(by_tpl.keys())
    idx_i = 0
    while len(picked) < min(max_clips, len(records)):
        added = False
        for t in tpls:
            if idx_i < len(by_tpl[t]) and len(picked) < max_clips:
                picked.append(by_tpl[t][idx_i])
                added = True
        if not added:
            break
        idx_i += 1

    vae_roi_dir = os.path.join(out_dir, "vae_oracle_rois")
    os.makedirs(vae_roi_dir, exist_ok=True)
    per_clip = []
    for rec in picked:
        abs_p = os.path.join(os.path.abspath(synth_dir), rec.path)
        seq_u8 = _load_mp4_u8(abs_p, max_frames=min(rec.num_frames, 65))
        t_len, h, w, _ = seq_u8.shape
        # Match Wan2.2 5B VAE spatial alignment (divisible by 16; downscale 1080p to 480x832 to avoid OOM/stride mismatch)
        if (h, w) != (480, 832) and (h > 480 or w > 832 or h % 16 != 0 or w % 16 != 0):
            seq_u8 = np.stack(
                [np.asarray(Image.fromarray(fr).resize((832, 480), Image.Resampling.LANCZOS), dtype=np.uint8) for fr in seq_u8],
                axis=0,
            )
            t_len, h, w, _ = seq_u8.shape
        x = torch.from_numpy(seq_u8).to(device=device, dtype=torch.bfloat16).permute(3, 0, 1, 2).unsqueeze(0)
        x = (x / 127.5) - 1.0  # (1, 3, T, H, W) in [-1, 1]
        lat = vae.encode(x, device=device, tiled=False)
        recon = vae.decode(lat, device=device, tiled=False)
        recon_u8 = (
            ((recon.squeeze(0).float().clamp(-1.0, 1.0) + 1.0) * 127.5)
            .round()
            .clamp(0.0, 255.0)
            .to(torch.uint8)
            .permute(1, 2, 3, 0)
            .cpu()
            .numpy()
        )

        mse = float(np.mean((seq_u8.astype(np.float32) - recon_u8.astype(np.float32)) ** 2))
        psnr = 10.0 * math.log10((255.0 ** 2) / max(mse, 1e-6))

        def _sharp(arr: np.ndarray) -> float:
            lu = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            gx = lu[:, 1:-1, 2:] - lu[:, 1:-1, :-2]
            gy = lu[:, 2:, 1:-1] - lu[:, :-2, 1:-1]
            return float(np.sqrt(gx * gx + gy * gy + 1e-6).mean())

        sh_gt = _sharp(seq_u8.astype(np.float32))
        sh_rec = _sharp(recon_u8.astype(np.float32))
        tpl = str((rec.extra or {}).get("template", "unknown"))

        # Export zoomed ROI triplet: GT | Wan2.2 VAE Recon | 4x Abs Error
        y0, x0, y1, x1 = _find_peak_motion_roi(seq_u8, roi_h=160, roi_w=240)
        mid_f = t_len // 2
        gt_roi = seq_u8[mid_f, y0:y1, x0:x1]
        rc_roi = recon_u8[mid_f, y0:y1, x0:x1]
        err_roi = np.clip(np.abs(gt_roi.astype(np.int16) - rc_roi.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        zw, zh = 360, 240
        strip = Image.new("RGB", (zw * 3, zh + 24), (15, 23, 42))
        strip.paste(Image.fromarray(gt_roi).resize((zw, zh), Image.Resampling.NEAREST), (0, 24))
        strip.paste(Image.fromarray(rc_roi).resize((zw, zh), Image.Resampling.NEAREST), (zw, 24))
        strip.paste(Image.fromarray(err_roi).resize((zw, zh), Image.Resampling.NEAREST), (zw * 2, 24))
        dr = ImageDraw.Draw(strip)
        dr.text((8, 5), f"{os.path.basename(rec.path)} ({tpl}) | PSNR={psnr:.2f}dB | SharpRet={sh_rec / max(sh_gt, 1e-3):.3f} | [GT | Wan2.2 VAE | 4x Err]", fill=(241, 245, 249))
        roi_png = os.path.join(vae_roi_dir, f"{os.path.splitext(os.path.basename(rec.path))[0]}_vae_roi.png")
        strip.save(roi_png)

        per_clip.append(
            {
                "clip_id": rec.clip_id,
                "template": tpl,
                "occluder_type": str((rec.extra or {}).get("occluder_type", "none")),
                "vae_psnr_db": round(psnr, 3),
                "sharpness_retention": round(sh_rec / max(sh_gt, 1e-4), 4),
                "roi_png": roi_png,
            }
        )

    by_tpl_agg: dict[str, dict] = {}
    for t in sorted({c["template"] for c in per_clip}):
        rows = [c for c in per_clip if c["template"] == t]
        by_tpl_agg[t] = {
            "count": len(rows),
            "psnr_mean_db": round(float(np.mean([r["vae_psnr_db"] for r in rows])), 3),
            "sharpness_retention_mean": round(float(np.mean([r["sharpness_retention"] for r in rows])), 4),
        }

    return {
        "num_checked": len(per_clip),
        "overall_psnr_db": round(float(np.mean([c["vae_psnr_db"] for c in per_clip])), 3) if per_clip else 0.0,
        "overall_sharpness_retention": round(float(np.mean([c["sharpness_retention"] for c in per_clip])), 4) if per_clip else 0.0,
        "by_template": by_tpl_agg,
        "per_clip": per_clip,
    }


def _safe_pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    sa, sb = float(a.std()), float(b.std())
    if sa < 1e-8 or sb < 1e-8:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def run_preview_verification(args: argparse.Namespace) -> dict:
    abs_synth = os.path.abspath(args.synth_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    records = load_window_records_jsonl(args.score_jsonl)
    if not records:
        raise ValueError(f"Loaded 0 records from `{args.score_jsonl}`.")

    # 1. Stratified per-template inspection MP4s + Aux GT strips + Flow warp verification
    inspect_dir = os.path.join(out_dir, "inspect_mp4s")
    aux_viz_dir = os.path.join(out_dir, "aux_strips")
    os.makedirs(inspect_dir, exist_ok=True)

    by_tpl: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
    for r in records:
        by_tpl[str((r.extra or {}).get("template", "unknown"))].append(r)

    exported_mp4s = []
    aux_strips = []
    flow_warp_checks = []
    for tpl in sorted(by_tpl.keys()):
        for r in by_tpl[tpl][: max(1, int(args.clips_per_template))]:
            abs_p = os.path.join(abs_synth, r.path)
            if not os.path.isfile(abs_p):
                continue
            stem = os.path.splitext(os.path.basename(r.path))[0]
            seq_u8 = _load_mp4_u8(abs_p, max_frames=r.num_frames)
            out_m = os.path.join(inspect_dir, f"{tpl}_{stem}_inspect.mp4")
            render_inspect_mp4_with_roi(seq_u8, out_m, title=f"{tpl}/{stem}", vfi_stride=args.vfi_stride, fps=args.preview_fps)
            exported_mp4s.append(out_m)

            aux_rel = (r.extra or {}).get("aux_npz_rel_path")
            if aux_rel:
                aux_abs = os.path.join(abs_synth, aux_rel)
                st_p = render_aux_strip_png(seq_u8, aux_abs, os.path.join(aux_viz_dir, f"{tpl}_{stem}_aux.png"))
                if st_p:
                    aux_strips.append(st_p)
                fw = verify_aux_flow_warp_consistency(seq_u8, aux_abs)
                if fw.get("has_flow"):
                    fw["clip_id"] = r.clip_id
                    flow_warp_checks.append(fw)

    # 2. Geometric diagnostics vs 6D metric correlation + occlusion 4x phase uniformity
    sea_occ, geom_occ = [], []
    sea_res, geom_fg_fl, geom_bnd_fl = [], [], []
    phase_cnt = Counter()
    eff_occ_verified = 0
    eff_occ_checked = 0
    for r in records:
        gd = (r.extra or {}).get("geom_diag") or {}
        if "true_occlusion_ratio" in gd:
            sea_occ.append(float(r.occlusion_ratio))
            geom_occ.append(float(gd["true_occlusion_ratio"]))
        if "fg_flow_p95_480p" in gd:
            sea_res.append(float(r.flow_residual_p95))
            geom_fg_fl.append(float(gd["fg_flow_p95_480p"]))
        if "boundary_flow_p95_480p" in gd:
            geom_bnd_fl.append(float(gd["boundary_flow_p95_480p"]))
        ph = gd.get("observed_peak_occ_phase_mod4", gd.get("peak_occ_phase_mod4", -1))
        if isinstance(ph, int) and ph >= 0:
            phase_cnt[str(ph)] += 1
        if "effective_occlusion_verified" in gd:
            eff_occ_checked += 1
            if gd["effective_occlusion_verified"]:
                eff_occ_verified += 1

    paired_summary = evaluate_paired_ablation_dir(args.paired_dir, out_dir) if args.paired_dir else {}
    vae_report = {}
    if args.run_vae_oracle and args.vae_path and os.path.isfile(args.vae_path):
        vae_report = run_wan22_vae_reconstructability_check(
            synth_dir=abs_synth,
            records=records,
            vae_path=args.vae_path,
            out_dir=out_dir,
            max_clips=args.vae_max_clips,
        )

    diag_report = {
        "synth_dir": abs_synth,
        "num_records": len(records),
        "template_counts": {k: len(v) for k, v in sorted(by_tpl.items())},
        "exported_inspect_mp4s": exported_mp4s,
        "exported_aux_strips": aux_strips,
        "flow_warp_verification": flow_warp_checks,
        "metric_vs_geometry_audit": {
            "pearson_searaft_occ_vs_true_occ": _safe_pearson(sea_occ, geom_occ),
            "pearson_searaft_res_vs_fg_flow": _safe_pearson(sea_res, geom_fg_fl),
            "mean_geom_fg_flow_p95_480p": round(float(np.mean(geom_fg_fl)), 3) if geom_fg_fl else None,
            "mean_geom_boundary_flow_p95_480p": round(float(np.mean(geom_bnd_fl)), 3) if geom_bnd_fl else None,
            "occlusion_phase_mod4_counts": dict(sorted(phase_cnt.items())),
            "effective_occlusion_verified_ratio": round(float(eff_occ_verified) / max(eff_occ_checked, 1), 4) if eff_occ_checked else None,
        },
        "paired_rendering_ablation": paired_summary,
        "wan22_vae_oracle_check": vae_report,
    }

    diag_json = os.path.join(out_dir, "preview_diagnostics.json")
    with open(diag_json, "w", encoding="utf-8") as f:
        json.dump(diag_report, f, indent=2, ensure_ascii=False)

    # Render concise Markdown diagnostic report
    md = [
        "# Stage-1 Synthetic Preview & Diagnostic Report",
        "",
        f"- **Synth Dir**: `{abs_synth}` | **Total Scored Clips**: `{len(records)}`",
        f"- **Templates**: `{diag_report['template_counts']}`",
        f"- **4× Occlusion Phase Distribution (`t_occ mod 4`)**: `{diag_report['metric_vs_geometry_audit']['occlusion_phase_mod4_counts']}`",
        f"- **SEA-RAFT vs Geometric Correlations**: `occ_r={diag_report['metric_vs_geometry_audit']['pearson_searaft_occ_vs_true_occ']}`, `fg_flow_r={diag_report['metric_vs_geometry_audit']['pearson_searaft_res_vs_fg_flow']}`",
        "",
    ]
    if paired_summary:
        md.extend(
            [
                "## Paired Rendering Ablation (Flicker vs Sharpness vs Speed)",
                "",
                "| Variant | Scenes | Static Flicker MAE ↓ | Sharpness Mean | Sharpness Temporal CV ↓ | Mean E2E (s) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tag, st in paired_summary.items():
            md.append(
                f"| `{tag}` | {st['num_scenes']} | {st['static_flicker_mae_mean']:.4f} | "
                f"{st['sharpness_mean']:.2f} | {st['sharpness_temporal_cv']:.4f} | {st['e2e_s_mean']} |"
            )
        md.append("")
    if vae_report:
        md.extend(
            [
                "## Wan2.2 VAE (`WanVideoVAE38`, 4×16×16) Reconstructability Check",
                "",
                f"- Overall PSNR: **`{vae_report['overall_psnr_db']:.2f} dB`** | Sharpness Retention: **`{vae_report['overall_sharpness_retention']:.4f}`**",
                "",
                "| Template | Clips | VAE PSNR (dB) | Sharpness Retention |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for tpl, st in (vae_report.get("by_template") or {}).items():
            md.append(f"| `{tpl}` | {st['count']} | {st['psnr_mean_db']:.2f} | {st['sharpness_retention_mean']:.4f} |")
        md.append("")

    md_path = os.path.join(out_dir, "preview_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"[Preview Verifier] Diagnostics -> `{diag_json}` & `{md_path}` (inspect_mp4s={len(exported_mp4s)}, aux_strips={len(aux_strips)})", flush=True)
    return diag_report


def parse_args():
    p = argparse.ArgumentParser(description="Stage-1 diagnostic preview, aux GT verification & Wan2.2 VAE reconstructability check.")
    p.add_argument("--synth_dir", type=str, required=True)
    p.add_argument("--score_jsonl", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--paired_dir", type=str, default=None, help="Optional output dir of `--mode paired_ablation` for flicker/SPP comparison.")
    p.add_argument("--clips_per_template", type=int, default=2)
    p.add_argument("--vfi_stride", type=int, default=4)
    p.add_argument("--preview_fps", type=float, default=16.0)
    p.add_argument("--run_vae_oracle", action="store_true", help="Run Wan2.2 VAE encode-decode reconstructability check.")
    p.add_argument("--vae_path", type=str, default=None, help="Path to `Wan2.2_VAE.pth` / `Wan2.2_VAE.safetensors`.")
    p.add_argument("--vae_max_clips", type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()
    run_preview_verification(args)


if __name__ == "__main__":
    main()
