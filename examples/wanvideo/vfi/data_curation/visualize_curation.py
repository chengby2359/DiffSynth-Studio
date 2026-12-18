"""
Self-contained diagnostics, vector SVG/PNG visualization, visual frame-strip inspection,
and single-file HTML report generator for VFI data curation outputs.

Works with zero extra plotting dependencies (pure Python + NumPy + PIL + imageio),
and optionally exports high-DPI `.png` figures if `matplotlib` is installed.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import html
import json
import math
import os
import random
import sys
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation._video_decode_worker import (
    build_basename_map,
    fast_crop_and_resize_frame,
)
from examples.wanvideo.vfi.data_curation.build_curated_manifest import compute_bucket_entropy_bits
from examples.wanvideo.vfi.data_curation.schema import (
    MOTION_BUCKETS,
    CuratedWindowRecord,
    load_window_records_jsonl,
)
from examples.wanvideo.vfi.video_io import open_ffmpeg_passthrough_reader

BUCKET_COLORS = {
    "easy": "#64748b",
    "medium": "#0ea5e9",
    "hard": "#f59e0b",
    "extreme": "#ef4444",
}

SPLIT_COLORS = [
    "#2563eb",
    "#059669",
    "#d97706",
    "#dc2626",
]

CORE_METRICS: tuple[tuple[str, str, str], ...] = (
    ("sharpness", "Sharpness (Sobel)", "grad"),
    ("blur_ratio", "Blur Ratio (inter/key)", "ratio"),
    ("flow_p95_480p", "Flow p95 @480p", "px"),
    ("flow_residual_p95", "Fg Residual p95 @480p", "px"),
    ("flow_nonlinearity", "Lagrangian Non-Linearity", "ratio"),
    ("vfi_info_gain", "VFI Info Gain", "dB"),
    ("occlusion_ratio", "Occlusion Ratio", "frac"),
    ("vfi_quality_score", "Composite Q_VFI", "score"),
)

EXTRA_METRICS: tuple[tuple[str, str, str], ...] = (
    ("flow_uncertainty", "MoL Uncertainty", "log-b"),
    ("linear_psnr", "Linear Interp PSNR", "dB"),
)


def _parse_base_paths(base_path_spec: Optional[str]) -> tuple[str, dict[str, str]]:
    if not base_path_spec:
        return "", {}
    if "=" not in base_path_spec:
        return base_path_spec, {}
    source_map: dict[str, str] = {}
    default_root: Optional[str] = None
    for part in base_path_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            k_clean, v_clean = k.strip().lower(), v.strip()
            source_map[k_clean] = v_clean
            if default_root is None:
                default_root = v_clean
        elif default_root is None:
            default_root = part
    return (default_root or ""), source_map


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
        "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    )
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _metric_values(records: list[CuratedWindowRecord], attr: str) -> np.ndarray:
    vals = []
    for r in records:
        v = float(getattr(r, attr, 0.0))
        if math.isfinite(v):
            vals.append(v)
    return np.asarray(vals, dtype=np.float64)


def _summarize_metric(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p10": round(float(np.quantile(arr, 0.10)), 4),
        "p50": round(float(np.quantile(arr, 0.50)), 4),
        "p90": round(float(np.quantile(arr, 0.90)), 4),
        "p99": round(float(np.quantile(arr, 0.99)), 4),
    }


def _summarize_split(records: list[CuratedWindowRecord], name: str) -> dict:
    bkt = Counter(r.motion_bucket for r in records)
    src = Counter(r.source_group for r in records)
    strides = Counter(int(r.sample_stride) for r in records)
    per_vid = Counter(r.source_video_id for r in records)
    mult = Counter(per_vid.values())
    n = len(records)
    uniq = len(per_vid)
    pan_ratios = [
        float(r.flow_residual_p95) / max(float(r.flow_p95_480p), 1e-3)
        for r in records
        if float(r.flow_p95_480p) > 0.5
    ]

    metrics_summary = {}
    for attr, _, _ in CORE_METRICS + EXTRA_METRICS:
        metrics_summary[attr] = _summarize_metric(_metric_values(records, attr))

    sharp_arr = _metric_values(records, "sharpness")
    sat_frac = float((sharp_arr >= 100.0).mean()) if sharp_arr.size > 0 else 0.0

    return {
        "name": name,
        "num_windows": n,
        "unique_source_videos": uniq,
        "source_diversity_ratio": round(float(uniq) / max(float(n), 1.0), 4),
        "motion_bucket_counts": {b: bkt.get(b, 0) for b in MOTION_BUCKETS},
        "motion_bucket_ratios": {b: round(bkt.get(b, 0) / max(float(n), 1.0), 4) for b in MOTION_BUCKETS},
        "motion_bucket_entropy_bits": compute_bucket_entropy_bits(bkt),
        "source_group_counts": dict(src),
        "sample_stride_counts": {str(k): v for k, v in sorted(strides.items())},
        "windows_per_video_hist": {
            "1": mult.get(1, 0),
            "2": mult.get(2, 0),
            "3+": sum(v for k, v in mult.items() if k >= 3),
        },
        "hfr_stride2_count": sum(v for k, v in strides.items() if k > 1),
        "sharpness_saturation_pct": round(sat_frac * 100.0, 2),
        "camera_pan_strip_ratio": round(float(np.mean(pan_ratios)) if pan_ratios else 1.0, 4),
        "metrics": metrics_summary,
    }


def compute_curation_diagnostics(
    pool_records: list[CuratedWindowRecord],
    curated_splits: dict[str, list[CuratedWindowRecord]],
    funnel_data: Optional[dict] = None,
) -> dict:
    pool_summary = _summarize_split(pool_records, "scored_pool")
    split_summaries = {name: _summarize_split(recs, name) for name, recs in curated_splits.items()}

    primary_name = next(iter(curated_splits.keys()), None)
    primary_sum = split_summaries.get(primary_name) if primary_name else None

    deltas_vs_pool: dict[str, dict[str, float]] = {}
    if primary_sum is not None:
        for attr, _, _ in CORE_METRICS + EXTRA_METRICS:
            p_m = pool_summary["metrics"][attr]["mean"]
            c_m = primary_sum["metrics"][attr]["mean"]
            pct = ((c_m - p_m) / abs(p_m) * 100.0) if abs(p_m) > 1e-8 else 0.0
            deltas_vs_pool[attr] = {
                "pool_mean": p_m,
                "curated_mean": c_m,
                "delta_abs": round(c_m - p_m, 4),
                "delta_pct": round(pct, 2),
            }

    alerts: list[dict[str, str]] = []

    # 1. Sharpness score saturation check (s_sharp saturates at 100.0)
    sat_pct = pool_summary["sharpness_saturation_pct"]
    if sat_pct >= 30.0:
        alerts.append(
            {
                "level": "warn",
                "code": "sharpness_saturation",
                "title": f"Sharpness saturation in Q_VFI ({sat_pct:.1f}% of pool >= 100.0)",
                "detail": (
                    f"Pool mean sharpness is {pool_summary['metrics']['sharpness']['mean']:.2f} "
                    f"(p90={pool_summary['metrics']['sharpness']['p90']:.1f}), while `compute_composite_vfi_score` "
                    "saturates `s_sharp` at 100.0. Consider raising the upper normalization anchor if needed."
                ),
            }
        )

    # 2. Extreme bucket natural scarcity & full-corpus yield extrapolation
    pool_ext_ratio = pool_summary["motion_bucket_ratios"]["extreme"]
    ext_yield_projection: dict[str, int] = {}
    if funnel_data and funnel_data.get("stage0_stats"):
        s0 = funnel_data["stage0_stats"]
        raw_total = int(s0.get("raw_total", 0))
        pilot_pool = int(s0.get("pilot_sampled_pool", 0))
        if raw_total > 0 and pilot_pool > 0 and pool_records:
            scale = float(raw_total) / float(pilot_pool)
            proj_clean = int(round(len(pool_records) * scale))
            proj_ext = int(round(pool_summary["motion_bucket_counts"]["extreme"] * scale))
            ext_yield_projection = {
                "estimated_full_clean_windows": proj_clean,
                "estimated_full_extreme_windows": proj_ext,
            }
            if primary_sum and primary_sum["motion_bucket_ratios"]["extreme"] < 0.18:
                alerts.append(
                    {
                        "level": "info",
                        "code": "extreme_bucket_scarcity",
                        "title": (
                            f"Extreme motion scarcity: pool={pool_ext_ratio * 100:.1f}%, "
                            f"curated={primary_sum['motion_bucket_ratios']['extreme'] * 100:.1f}% (target 20%)"
                        ),
                        "detail": (
                            f"Extrapolated full OpenVidHD yield: ~{proj_clean:,} clean windows with only "
                            f"~{proj_ext:,} extreme (>=45px) windows. Multi-source HFR (stride 2/4/8) and 2.5D "
                            "parallax synthesis are recommended to hit the 20% extreme quota in `main_100k`/`anneal_20k`."
                        ),
                    }
                )

    # 3. Resume funnel count mismatch detection
    if funnel_data and funnel_data.get("stage0_stats"):
        s0 = funnel_data["stage0_stats"]
        s0_kept = int(s0.get("stage0_kept", 0))
        rej_sum = sum(int(v) for v in (funnel_data.get("stage1_window_reject_counts") or {}).values())
        dropped_vids = max(0, s0_kept - pool_summary["unique_source_videos"])
        if dropped_vids > 100 and rej_sum < int(0.55 * dropped_vids):
            alerts.append(
                {
                    "level": "warn",
                    "code": "resume_funnel_partial",
                    "title": (
                        f"Stage-1 reject counts appear partial ({rej_sum:,} logged vs ~{dropped_vids:,} videos without clean windows)"
                    ),
                    "detail": (
                        "Likely generated from a resumed run prior to cumulative `funnel_rankXX.json` merging. "
                        "`window_scores.jsonl` and curated manifests are unaffected and complete."
                    ),
                }
            )

    # 4. Camera-pan stripping & diversity summary
    if primary_sum is not None:
        alerts.append(
            {
                "level": "ok",
                "code": "difficulty_shift_ok",
                "title": (
                    f"Effective difficulty shift ({primary_name}): Hard+Ext "
                    f"{(pool_summary['motion_bucket_ratios']['hard'] + pool_summary['motion_bucket_ratios']['extreme']) * 100:.1f}% -> "
                    f"{(primary_sum['motion_bucket_ratios']['hard'] + primary_sum['motion_bucket_ratios']['extreme']) * 100:.1f}%"
                ),
                "detail": (
                    f"Flow Residual p95 +{deltas_vs_pool['flow_residual_p95']['delta_pct']:.1f}%, "
                    f"Non-Linearity +{deltas_vs_pool['flow_nonlinearity']['delta_pct']:.1f}%, "
                    f"Info Gain +{deltas_vs_pool['vfi_info_gain']['delta_pct']:.1f}%, "
                    f"Unique Video Diversity {primary_sum['source_diversity_ratio'] * 100:.1f}% "
                    f"({primary_sum['unique_source_videos']:,}/{primary_sum['num_windows']:,})."
                ),
            }
        )

    return {
        "pool": pool_summary,
        "curated_splits": split_summaries,
        "primary_split": primary_name,
        "deltas_vs_pool": deltas_vs_pool,
        "ext_yield_projection": ext_yield_projection,
        "funnel_summary": funnel_data or {},
        "alerts": alerts,
    }


# ======================================================================================
# Pure-Python Crisp Vector SVG Generators (0 external plotting dependencies)
# ======================================================================================
def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _svg_wrap(width: int, height: int, body: str, title: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" height="auto" style="font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;'
        f'background:#ffffff;border-radius:10px;">\n'
        f"<title>{_esc(title)}</title>\n"
        f"{body}\n</svg>\n"
    )


def render_svg_funnel_and_buckets(diag: dict, funnel_data: Optional[dict]) -> str:
    w, h = 1260, 480
    parts: list[str] = []
    pool = diag["pool"]
    splits = diag["curated_splits"]

    # Left panel: Funnel & Stage-1 Rejections
    parts.append('<rect x="14" y="14" width="600" height="452" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="34" y="44" font-size="16" font-weight="700" fill="#0f172a">1. Curation Funnel &amp; Defect Gate Rejections</text>')

    funnel_rows: list[tuple[str, int, str]] = []
    s0 = (funnel_data or {}).get("stage0_stats") or {}
    if s0.get("pilot_sampled_pool"):
        funnel_rows.append(("Sampled Pilot Pool", int(s0["pilot_sampled_pool"]), "#64748b"))
    elif s0.get("raw_total"):
        funnel_rows.append(("Raw Metadata", int(s0["raw_total"]), "#64748b"))
    if s0.get("stage0_kept"):
        funnel_rows.append(("Stage 0 Kept (videos)", int(s0["stage0_kept"]), "#475569"))
    funnel_rows.append(("Unique Videos w/ Clean Win", int(pool["unique_source_videos"]), "#0284c7"))
    funnel_rows.append(("Clean Scored Windows", int(pool["num_windows"]), "#2563eb"))
    for idx, (sname, ssum) in enumerate(list(splits.items())[:2]):
        funnel_rows.append((f"Curated: {sname}", int(ssum["num_windows"]), SPLIT_COLORS[(idx + 1) % len(SPLIT_COLORS)]))

    max_val = max([v for _, v, _ in funnel_rows] + [1])
    y_cur = 72
    bar_x = 225
    bar_max_w = 290
    for label, val, col in funnel_rows:
        bw = max(4.0, (float(val) / float(max_val)) * bar_max_w)
        parts.append(f'<text x="34" y="{y_cur + 17}" font-size="12.5" font-weight="600" fill="#334155">{_esc(label)}</text>')
        parts.append(f'<rect x="{bar_x}" y="{y_cur}" width="{bar_max_w}" height="24" rx="5" fill="#e2e8f0"/>')
        parts.append(f'<rect x="{bar_x}" y="{y_cur}" width="{bw:.1f}" height="24" rx="5" fill="{col}"/>')
        parts.append(f'<text x="{bar_x + bar_max_w + 10}" y="{y_cur + 17}" font-size="12.5" font-weight="700" fill="#0f172a">{val:,}</text>')
        y_cur += 34

    # Stage 1 Rejections sub-panel
    rej_counts = (funnel_data or {}).get("stage1_window_reject_counts") or {}
    parts.append(f'<line x1="34" y1="{y_cur + 8}" x2="594" y2="{y_cur + 8}" stroke="#cbd5e1" stroke-dasharray="4 4"/>')
    parts.append(f'<text x="34" y="{y_cur + 30}" font-size="13.5" font-weight="700" fill="#1e293b">Stage-1 Logged Window Rejections</text>')
    y_cur += 44
    if rej_counts:
        top_rej = sorted(rej_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
        r_max = max([v for _, v in top_rej] + [1])
        for k, v in top_rej:
            bw = max(3.0, (float(v) / float(r_max)) * bar_max_w)
            parts.append(f'<text x="34" y="{y_cur + 14}" font-size="12" fill="#475569">{_esc(k)}</text>')
            parts.append(f'<rect x="{bar_x}" y="{y_cur}" width="{bw:.1f}" height="18" rx="4" fill="#ef4444" opacity="0.82"/>')
            parts.append(f'<text x="{bar_x + bw + 8}" y="{y_cur + 14}" font-size="12" font-weight="600" fill="#991b1b">{int(v):,}</text>')
            y_cur += 24
    else:
        parts.append(f'<text x="34" y="{y_cur + 16}" font-size="12" fill="#64748b">No Stage-1 rejection summary file supplied.</text>')

    # Right panel: Motion Bucket Distribution
    parts.append('<rect x="636" y="14" width="610" height="452" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="656" y="44" font-size="16" font-weight="700" fill="#0f172a">2. Motion Difficulty Stratification (Pool vs Curated)</text>')

    series: list[tuple[str, dict[str, float], float, str]] = [
        (f"Pool (n={pool['num_windows']:,})", pool["motion_bucket_ratios"], pool["motion_bucket_entropy_bits"], "#94a3b8"),
    ]
    for idx, (sname, ssum) in enumerate(list(splits.items())[:2]):
        series.append((f"{sname} (n={ssum['num_windows']:,})", ssum["motion_bucket_ratios"], ssum["motion_bucket_entropy_bits"], SPLIT_COLORS[idx]))
    series.append(("Target (10/30/40/20)", {"easy": 0.10, "medium": 0.30, "hard": 0.40, "extreme": 0.20}, 1.8464, "#0f172a"))

    # Legend
    lx = 656
    for name, _, ent, col in series:
        parts.append(f'<rect x="{lx}" y="60" width="12" height="12" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{lx + 17}" y="71" font-size="11.5" font-weight="600" fill="#334155">{_esc(name)} H={ent:.2f}b</text>')
        lx += 148 if len(series) <= 4 else 120

    chart_x0, chart_y0, chart_w, chart_h = 696, 102, 520, 290
    max_pct = 0.55
    for g in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        gy = chart_y0 + chart_h - (g / max_pct) * chart_h
        parts.append(f'<line x1="{chart_x0}" y1="{gy:.1f}" x2="{chart_x0 + chart_w}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{chart_x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{int(g * 100)}%</text>')

    grp_w = chart_w / 4.0
    n_ser = len(series)
    bw = min(28.0, (grp_w - 28.0) / max(n_ser, 1))
    bkt_labels = {"easy": "Easy (<8px)", "medium": "Medium (8-20)", "hard": "Hard (20-45)", "extreme": "Extreme (>=45)"}
    for b_i, b in enumerate(MOTION_BUCKETS):
        gx = chart_x0 + b_i * grp_w + (grp_w - n_ser * (bw + 4)) * 0.5
        parts.append(
            f'<text x="{chart_x0 + (b_i + 0.5) * grp_w:.1f}" y="{chart_y0 + chart_h + 22}" '
            f'text-anchor="middle" font-size="12" font-weight="700" fill="{BUCKET_COLORS[b]}">{_esc(bkt_labels[b])}</text>'
        )
        for s_i, (_, ratios, _, col) in enumerate(series):
            val = min(max_pct, float(ratios.get(b, 0.0)))
            bh = (val / max_pct) * chart_h
            bx = gx + s_i * (bw + 4)
            by = chart_y0 + chart_h - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
            parts.append(
                f'<text x="{bx + bw * 0.5:.1f}" y="{by - 5:.1f}" text-anchor="middle" '
                f'font-size="10" font-weight="700" fill="#1e293b">{ratios.get(b, 0.0) * 100:.0f}%</text>'
            )

    parts.append(
        f'<text x="{chart_x0 + chart_w * 0.5:.1f}" y="446" text-anchor="middle" font-size="11.5" fill="#475569">'
        'Motion buckets measured on 480x832 pixel grid (4-frame stride, p95 displacement)</text>'
    )
    return _svg_wrap(w, h, "\n".join(parts), title="Funnel and Motion Buckets")


def render_svg_metric_distributions(
    pool_records: list[CuratedWindowRecord],
    curated_records: list[CuratedWindowRecord],
    curated_name: str,
    diag: dict,
) -> str:
    w, h = 1360, 700
    parts: list[str] = []
    parts.append('<text x="20" y="34" font-size="17" font-weight="700" fill="#0f172a">Metric Distribution Shift: Scored Pool (gray) vs Curated (' + _esc(curated_name) + ', blue)</text>')

    guides = {
        "sharpness": (100.0, "Q_VFI sat=100", "#dc2626"),
        "blur_ratio": (0.78, "gate=0.78", "#dc2626"),
        "flow_p95_480p": (20.0, "hard>=20", "#f59e0b"),
        "vfi_info_gain": (0.0, "gate=0dB", "#dc2626"),
    }

    cols, rows = 4, 2
    pw, ph = 322, 305
    for idx, (attr, label, unit) in enumerate(CORE_METRICS):
        c = idx % cols
        r = idx // cols
        x0 = 18 + c * (pw + 12)
        y0 = 54 + r * (ph + 14)

        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x0 + 12}" y="{y0 + 22}" font-size="13" font-weight="700" fill="#0f172a">{_esc(label)}</text>')

        p_arr = _metric_values(pool_records, attr)
        c_arr = _metric_values(curated_records, attr)
        if p_arr.size == 0:
            continue

        lo = float(min(np.quantile(p_arr, 0.005), np.quantile(c_arr, 0.005) if c_arr.size else np.quantile(p_arr, 0.005)))
        hi = float(max(np.quantile(p_arr, 0.985), np.quantile(c_arr, 0.985) if c_arr.size else np.quantile(p_arr, 0.985)))
        if hi <= lo:
            hi = lo + 1.0

        n_bins = 24
        bins = np.linspace(lo, hi, n_bins + 1)
        p_hist, _ = np.histogram(np.clip(p_arr, lo, hi), bins=bins, density=True)
        c_hist, _ = np.histogram(np.clip(c_arr, lo, hi), bins=bins, density=True) if c_arr.size else (np.zeros(n_bins), bins)
        y_max = max(float(p_hist.max()), float(c_hist.max()), 1e-6) * 1.12

        gx, gy, gw, gh = x0 + 18, y0 + 52, pw - 36, 185
        parts.append(f'<line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" stroke="#cbd5e1"/>')
        bin_w = gw / n_bins
        for b_i in range(n_bins):
            bx = gx + b_i * bin_w
            ph_h = (float(p_hist[b_i]) / y_max) * gh
            ch_h = (float(c_hist[b_i]) / y_max) * gh
            parts.append(f'<rect x="{bx:.1f}" y="{gy + gh - ph_h:.1f}" width="{max(1.0, bin_w - 1):.1f}" height="{ph_h:.1f}" fill="#94a3b8" opacity="0.55"/>')
            parts.append(f'<rect x="{bx:.1f}" y="{gy + gh - ch_h:.1f}" width="{max(1.0, bin_w - 1):.1f}" height="{ch_h:.1f}" fill="#2563eb" opacity="0.52"/>')

        p_mean = float(p_arr.mean())
        c_mean = float(c_arr.mean()) if c_arr.size else p_mean
        delta_pct = diag.get("deltas_vs_pool", {}).get(attr, {}).get("delta_pct", 0.0)
        sign = "+" if delta_pct >= 0 else ""
        badge_col = "#059669" if delta_pct >= 0 else "#dc2626"
        parts.append(
            f'<text x="{x0 + pw - 12}" y="{y0 + 22}" text-anchor="end" font-size="11.5" font-weight="700" fill="{badge_col}">'
            f'{sign}{delta_pct:.1f}%</text>'
        )
        parts.append(
            f'<text x="{x0 + 12}" y="{y0 + 40}" font-size="11" fill="#475569">'
            f'Pool={p_mean:.2f} | Curated={c_mean:.2f} {_esc(unit)}</text>'
        )

        # Mean lines
        for m_val, m_col in ((p_mean, "#475569"), (c_mean, "#1d4ed8")):
            if lo <= m_val <= hi:
                mx = gx + ((m_val - lo) / (hi - lo)) * gw
                parts.append(f'<line x1="{mx:.1f}" y1="{gy}" x2="{mx:.1f}" y2="{gy + gh}" stroke="{m_col}" stroke-width="1.8" stroke-dasharray="4 3"/>')

        # Optional threshold guide
        if attr in guides:
            g_val, g_lbl, g_col = guides[attr]
            if lo <= g_val <= hi:
                tx = gx + ((g_val - lo) / (hi - lo)) * gw
                parts.append(f'<line x1="{tx:.1f}" y1="{gy}" x2="{tx:.1f}" y2="{gy + gh}" stroke="{g_col}" stroke-width="1.5"/>')
                parts.append(f'<text x="{tx + 3:.1f}" y="{gy + 12}" font-size="10" font-weight="700" fill="{g_col}">{_esc(g_lbl)}</text>')

        parts.append(f'<text x="{gx}" y="{gy + gh + 16}" font-size="10.5" fill="#64748b">{lo:.2f}</text>')
        parts.append(f'<text x="{gx + gw * 0.5:.1f}" y="{gy + gh + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">{0.5 * (lo + hi):.2f}</text>')
        parts.append(f'<text x="{gx + gw}" y="{gy + gh + 16}" text-anchor="end" font-size="10.5" fill="#64748b">{hi:.2f}</text>')

    return _svg_wrap(w, h, "\n".join(parts), title="Metric Distributions")


def _subsample_indices(n: int, max_pts: int = 2500, seed: int = 42) -> list[int]:
    if n <= max_pts:
        return list(range(n))
    rng = random.Random(seed)
    idx = list(range(n))
    rng.shuffle(idx)
    return sorted(idx[:max_pts])


def render_svg_camera_decoupling_scatter(
    pool_records: list[CuratedWindowRecord],
    curated_ids: set[str],
    curated_name: str,
) -> str:
    w, h = 1260, 520
    parts: list[str] = []
    sub_idx = _subsample_indices(len(pool_records), max_pts=2500, seed=42)
    pts = [pool_records[i] for i in sub_idx]

    # Left panel: flow_p95_480p vs flow_residual_p95
    parts.append('<rect x="14" y="14" width="600" height="492" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="34" y="42" font-size="15.5" font-weight="700" fill="#0f172a">Camera Motion Decoupling: Raw Flow vs Fg Residual</text>')
    parts.append('<text x="34" y="61" font-size="11.5" fill="#475569">Points far below diagonal y=x are rigid camera pans stripped by 6-DoF affine fit</text>')

    gx, gy, gw, gh = 78, 84, 505, 365
    x_max = max([float(np.quantile([r.flow_p95_480p for r in pts], 0.985)) if pts else 60.0, 50.0])
    y_max = max([float(np.quantile([r.flow_residual_p95 for r in pts], 0.985)) if pts else 50.0, 40.0])
    lim = max(x_max, y_max)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = gx + frac * gw
        py = gy + gh - frac * gh
        parts.append(f'<line x1="{gx}" y1="{py:.1f}" x2="{gx + gw}" y2="{py:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{gy}" x2="{px:.1f}" y2="{gy + gh}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{gx - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b">{frac * lim:.0f}</text>')
        parts.append(f'<text x="{px:.1f}" y="{gy + gh + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">{frac * lim:.0f}</text>')

    parts.append(f'<line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy}" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="6 4"/>')

    for r in pts:
        if r.clip_id in curated_ids:
            continue
        cx = gx + min(1.0, max(0.0, r.flow_p95_480p / lim)) * gw
        cy = gy + gh - min(1.0, max(0.0, r.flow_residual_p95 / lim)) * gh
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.2" fill="#94a3b8" opacity="0.38"/>')
    for r in pts:
        if r.clip_id not in curated_ids:
            continue
        cx = gx + min(1.0, max(0.0, r.flow_p95_480p / lim)) * gw
        cy = gy + gh - min(1.0, max(0.0, r.flow_residual_p95 / lim)) * gh
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.6" fill="#2563eb" opacity="0.62"/>')

    parts.append(f'<text x="{gx + gw * 0.5:.1f}" y="485" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Raw flow_p95_480p (px)</text>')
    parts.append(f'<text x="28" y="{gy + gh * 0.5:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 28 {gy + gh * 0.5:.1f})">Foreground flow_residual_p95 (px)</text>')
    parts.append(f'<circle cx="425" cy="46" r="4" fill="#94a3b8"/><text x="434" y="50" font-size="11" fill="#475569">Dropped</text>')
    parts.append(f'<circle cx="495" cy="46" r="4" fill="#2563eb"/><text x="504" y="50" font-size="11" fill="#1e40af">{_esc(curated_name)}</text>')

    # Right panel: flow_residual_p95 vs flow_nonlinearity colored by bucket
    parts.append('<rect x="636" y="14" width="610" height="492" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="656" y="42" font-size="15.5" font-weight="700" fill="#0f172a">Foreground Complexity: Residual Flow vs Non-Linearity</text>')

    rx, ry, rw, rh = 700, 84, 510, 365
    rx_max = max([float(np.quantile([r.flow_residual_p95 for r in pts], 0.985)) if pts else 45.0, 40.0])
    ry_max = max([float(np.quantile([r.flow_nonlinearity for r in pts], 0.985)) if pts else 0.9, 0.8])

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = rx + frac * rw
        py = ry + rh - frac * rh
        parts.append(f'<line x1="{rx}" y1="{py:.1f}" x2="{rx + rw}" y2="{py:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{ry}" x2="{px:.1f}" y2="{ry + rh}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{rx - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b">{frac * ry_max:.2f}</text>')
        parts.append(f'<text x="{px:.1f}" y="{ry + rh + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">{frac * rx_max:.0f}</text>')

    for r in pts:
        cx = rx + min(1.0, max(0.0, r.flow_residual_p95 / rx_max)) * rw
        cy = ry + rh - min(1.0, max(0.0, r.flow_nonlinearity / ry_max)) * rh
        col = BUCKET_COLORS.get(r.motion_bucket, "#64748b")
        op = "0.75" if r.clip_id in curated_ids else "0.25"
        rad = "2.7" if r.clip_id in curated_ids else "2.0"
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{col}" opacity="{op}"/>')

    lx = 656
    for b in MOTION_BUCKETS:
        parts.append(f'<circle cx="{lx}" cy="62" r="4.5" fill="{BUCKET_COLORS[b]}"/><text x="{lx + 9}" y="66" font-size="11.5" font-weight="600" fill="#334155">{_esc(b)}</text>')
        lx += 82
    parts.append(f'<text x="{rx + rw * 0.5:.1f}" y="485" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Foreground flow_residual_p95 (px)</text>')
    parts.append(f'<text x="652" y="{ry + rh * 0.5:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 652 {ry + rh * 0.5:.1f})">Lagrangian flow_nonlinearity</text>')

    return _svg_wrap(w, h, "\n".join(parts), title="Camera Motion Decoupling and Complexity")


def render_svg_diversity_and_quality(
    pool_records: list[CuratedWindowRecord],
    curated_ids: set[str],
    curated_name: str,
    diag: dict,
) -> str:
    w, h = 1260, 460
    parts: list[str] = []
    sub_idx = _subsample_indices(len(pool_records), max_pts=2500, seed=7)
    pts = [pool_records[i] for i in sub_idx]

    # Left panel: linear_psnr vs vfi_quality_score
    parts.append('<rect x="14" y="14" width="600" height="432" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="34" y="42" font-size="15.5" font-weight="700" fill="#0f172a">Information Gain (Linear PSNR) vs Composite Score Q_VFI</text>')
    gx, gy, gw, gh = 78, 70, 505, 315
    x_lo, x_hi = 10.0, 38.0
    for xv in (12, 18, 24, 30, 36):
        px = gx + ((xv - x_lo) / (x_hi - x_lo)) * gw
        parts.append(f'<line x1="{px:.1f}" y1="{gy}" x2="{px:.1f}" y2="{gy + gh}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{px:.1f}" y="{gy + gh + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">{xv}</text>')
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        py = gy + gh - yv * gh
        parts.append(f'<line x1="{gx}" y1="{py:.1f}" x2="{gx + gw}" y2="{py:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{gx - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b">{yv:.2f}</text>')

    gate_x = gx + ((36.0 - x_lo) / (x_hi - x_lo)) * gw
    parts.append(f'<line x1="{gate_x:.1f}" y1="{gy}" x2="{gate_x:.1f}" y2="{gy + gh}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{gate_x - 4:.1f}" y="{gy + 14}" text-anchor="end" font-size="10.5" font-weight="700" fill="#dc2626">gate 36 dB</text>')

    for r in pts:
        cx = gx + min(1.0, max(0.0, (r.linear_psnr - x_lo) / (x_hi - x_lo))) * gw
        cy = gy + gh - min(1.0, max(0.0, r.vfi_quality_score)) * gh
        is_sel = r.clip_id in curated_ids
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{2.5 if is_sel else 2.0}" fill="{"#059669" if is_sel else "#94a3b8"}" opacity="{"0.65" if is_sel else "0.35"}"/>')

    parts.append(f'<text x="{gx + gw * 0.5:.1f}" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">linear_psnr (dB, lower = harder non-linear VFI)</text>')
    parts.append(f'<text x="28" y="{gy + gh * 0.5:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 28 {gy + gh * 0.5:.1f})">vfi_quality_score Q_VFI</text>')

    # Right panel: Diversity & Stride breakdown
    parts.append('<rect x="636" y="14" width="610" height="432" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="656" y="42" font-size="15.5" font-weight="700" fill="#0f172a">Source Video Diversity &amp; Temporal Stride Distribution</text>')

    pool = diag["pool"]
    prim = diag["curated_splits"].get(curated_name, pool)
    cards = [
        ("Pool Unique Videos", f"{pool['unique_source_videos']:,} / {pool['num_windows']:,}", f"{pool['source_diversity_ratio']*100:.1f}%"),
        (f"{curated_name} Unique", f"{prim['unique_source_videos']:,} / {prim['num_windows']:,}", f"{prim['source_diversity_ratio']*100:.1f}%"),
        ("HFR Stride>1 (Pool)", f"{pool['hfr_stride2_count']:,}", f"{pool['hfr_stride2_count']/max(pool['num_windows'],1)*100:.1f}%"),
        (f"Sharpness >=100 (Pool)", f"{pool['sharpness_saturation_pct']:.1f}%", "Q_VFI sat"),
    ]
    for i, (t, big, sub) in enumerate(cards):
        cx = 656 + (i % 2) * 290
        cy = 62 + (i // 2) * 78
        parts.append(f'<rect x="{cx}" y="{cy}" width="276" height="66" rx="8" fill="#ffffff" stroke="#cbd5e1"/>')
        parts.append(f'<text x="{cx + 12}" y="{cy + 20}" font-size="11.5" font-weight="600" fill="#64748b">{_esc(t)}</text>')
        parts.append(f'<text x="{cx + 12}" y="{cy + 46}" font-size="18" font-weight="700" fill="#0f172a">{_esc(big)}</text>')
        parts.append(f'<text x="{cx + 264}" y="{cy + 46}" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">{_esc(sub)}</text>')

    # Windows per video bar chart
    parts.append('<text x="656" y="248" font-size="13.5" font-weight="700" fill="#1e293b">Windows per Unique Source Video</text>')
    mult_keys = ("1", "2", "3+")
    m_max = max([pool["windows_per_video_hist"].get(k, 0) for k in mult_keys] + [1])
    y_b = 266
    for k in mult_keys:
        pv = pool["windows_per_video_hist"].get(k, 0)
        cv = prim["windows_per_video_hist"].get(k, 0)
        pw_b = max(2.0, pv / m_max * 280.0)
        cw_b = max(2.0, cv / m_max * 280.0)
        parts.append(f'<text x="656" y="{y_b + 16}" font-size="12" font-weight="600" fill="#334155">{_esc(k)} win/vid</text>')
        parts.append(f'<rect x="745" y="{y_b}" width="{pw_b:.1f}" height="12" rx="3" fill="#94a3b8"/>')
        parts.append(f'<text x="{751 + pw_b:.1f}" y="{y_b + 11}" font-size="10.5" fill="#475569">Pool {pv:,}</text>')
        parts.append(f'<rect x="745" y="{y_b + 15}" width="{cw_b:.1f}" height="12" rx="3" fill="#2563eb"/>')
        parts.append(f'<text x="{751 + cw_b:.1f}" y="{y_b + 26}" font-size="10.5" fill="#1e40af">Curated {cv:,}</text>')
        y_b += 40

    return _svg_wrap(w, h, "\n".join(parts), title="Diversity and Quality")


def _maybe_render_matplotlib_pngs(
    output_dir: str,
    pool_records: list[CuratedWindowRecord],
    curated_splits: dict[str, list[CuratedWindowRecord]],
    diag: dict,
) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    saved: list[str] = []
    primary_name = diag.get("primary_split")
    curated_recs = curated_splits.get(primary_name, []) if primary_name else []

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=200)
    for ax, (attr, label, unit) in zip(axes.flat, CORE_METRICS):
        p_arr = _metric_values(pool_records, attr)
        c_arr = _metric_values(curated_recs, attr)
        if p_arr.size == 0:
            continue
        lo, hi = float(np.quantile(p_arr, 0.005)), float(np.quantile(p_arr, 0.985))
        if hi <= lo:
            hi = lo + 1.0
        ax.hist(np.clip(p_arr, lo, hi), bins=28, density=True, alpha=0.45, color="#64748b", label="Pool")
        if c_arr.size:
            ax.hist(np.clip(c_arr, lo, hi), bins=28, density=True, alpha=0.55, color="#2563eb", label=primary_name)
        ax.set_title(f"{label} ({unit})", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    p_dist = os.path.join(output_dir, "02_metric_distributions.png")
    fig.savefig(p_dist, dpi=220)
    plt.close(fig)
    saved.append(p_dist)
    return saved


# ======================================================================================
# Visual Frame-Strip Contact Sheets & Dynamic Preview Videos
# ======================================================================================
def _resolve_media_path(
    rec: CuratedWindowRecord,
    default_root: str,
    source_map: dict[str, str],
    basename_cache: dict[str, dict[str, str]],
) -> Optional[str]:
    root = source_map.get((rec.source_dataset or "").lower(), default_root)
    if not root:
        return None
    if os.path.isabs(rec.path) and os.path.exists(rec.path):
        return rec.path
    direct = os.path.join(root, rec.path)
    if os.path.exists(direct):
        return direct
    if rec.media_type == "video":
        if root not in basename_cache:
            basename_cache[root] = build_basename_map(root)
        return basename_cache[root].get(os.path.basename(rec.path))
    return None


def _load_window_frames_rgb(
    rec: CuratedWindowRecord,
    default_root: str,
    source_map: dict[str, str],
    basename_cache: dict[str, dict[str, str]],
    target_h: int,
    target_w: int,
    local_indices: Optional[list[int]] = None,
) -> Optional[dict[int, np.ndarray]]:
    abs_path = _resolve_media_path(rec, default_root, source_map, basename_cache)
    if not abs_path:
        return None

    try:
        import cv2
        cv2.setNumThreads(1)
        has_cv2 = True
    except ImportError:
        has_cv2 = False

    n_f = max(1, int(rec.num_frames))
    want_local = local_indices if local_indices is not None else list(range(n_f))
    abs_indices = [int(rec.start_frame) + int(i) * max(1, int(rec.sample_stride)) for i in want_local]

    if rec.media_type == "frame_dir" and os.path.isdir(abs_path):
        img_exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        files = sorted(f for f in os.listdir(abs_path) if os.path.splitext(f)[1].lower() in img_exts)
        out: dict[int, np.ndarray] = {}
        for loc_i, abs_i in zip(want_local, abs_indices):
            if 0 <= abs_i < len(files):
                with Image.open(os.path.join(abs_path, files[abs_i])) as im:
                    out[loc_i] = fast_crop_and_resize_frame(np.asarray(im.convert("RGB")), target_h, target_w, has_cv2)
        return out if len(out) == len(want_local) else None

    try:
        import decord

        vr = decord.VideoReader(abs_path, num_threads=1)
        max_valid = len(vr) - 1
        clamped = [min(max(0, a), max_valid) for a in abs_indices]
        batch = vr.get_batch(clamped).asnumpy()
        del vr
        return {
            loc_i: fast_crop_and_resize_frame(batch[j], target_h, target_w, has_cv2)
            for j, loc_i in enumerate(want_local)
        }
    except Exception:
        try:
            reader = open_ffmpeg_passthrough_reader(abs_path)
            try:
                need_set = set(abs_indices)
                max_need = max(need_set)
                raw_by_abs: dict[int, np.ndarray] = {}
                for idx, frm in enumerate(reader):
                    if idx in need_set:
                        raw_by_abs[idx] = fast_crop_and_resize_frame(np.asarray(frm), target_h, target_w, has_cv2)
                    if idx >= max_need:
                        break
                if not all(a in raw_by_abs for a in abs_indices):
                    return None
                return {loc_i: raw_by_abs[a] for loc_i, a in zip(want_local, abs_indices)}
            finally:
                reader.close()
        except Exception:
            return None


def _apply_inferno_lut(gray_u8: np.ndarray) -> np.ndarray:
    """Map `(H, W)` uint8 error intensity to a crisp high-contrast dark->orange->yellow RGB heatmap."""
    x = gray_u8.astype(np.float32) / 255.0
    r = np.clip(1.6 * x, 0.0, 1.0)
    g = np.clip(1.8 * x - 0.55, 0.0, 1.0)
    b = np.clip(0.25 * np.sin(x * math.pi) + np.maximum(0.0, 2.2 * x - 1.45), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _render_contact_sheet_png(
    rows: list[tuple[str, str, CuratedWindowRecord, dict[int, np.ndarray]]],
    output_path: str,
    title: str,
) -> Optional[str]:
    if not rows:
        return None
    fw, fh = 240, 138
    strip_indices = (0, 16, 32, 48, 64)
    n_panels = 6
    pad = 10
    row_hdr_h = 30
    top_title_h = 42
    canvas_w = pad + n_panels * (fw + pad)
    canvas_h = top_title_h + len(rows) * (row_hdr_h + fh + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(18)
    f_row = _load_font(13)
    f_lbl = _load_font(11)

    draw.text((pad, 11), title, fill=(248, 250, 252), font=f_title)
    for r_i, (badge_txt, badge_hex, rec, fdict) in enumerate(rows):
        ry = top_title_h + r_i * (row_hdr_h + fh + pad)
        draw.rectangle([pad, ry, canvas_w - pad, ry + row_hdr_h - 4], fill=(30, 41, 59))
        rgb_col = tuple(int(badge_hex.lstrip("#")[j : j + 2], 16) for j in (0, 2, 4))
        draw.rectangle([pad, ry, pad + 92, ry + row_hdr_h - 4], fill=rgb_col)
        draw.text((pad + 8, ry + 5), badge_txt[:10], fill=(255, 255, 255), font=f_row)

        meta_str = (
            f"{os.path.basename(rec.path)} [{rec.start_frame}..{rec.end_frame}, st={rec.sample_stride}]  "
            f"Q={rec.vfi_quality_score:.3f} | sharp={rec.sharpness:.1f} | blur={rec.blur_ratio:.2f} | "
            f"flow={rec.flow_p95_480p:.1f} | res={rec.flow_residual_p95:.1f} | "
            f"nonlin={rec.flow_nonlinearity:.2f} | occ={rec.occlusion_ratio:.2f} | gain={rec.vfi_info_gain:.1f}dB"
        )
        draw.text((pad + 102, ry + 5), meta_str, fill=(226, 232, 240), font=f_row)

        py = ry + row_hdr_h
        for p_i, loc_i in enumerate(strip_indices):
            px = pad + p_i * (fw + pad)
            im = Image.fromarray(fdict[loc_i]).resize((fw, fh), Image.Resampling.BILINEAR)
            canvas.paste(im, (px, py))
            draw.rectangle([px + 4, py + 4, px + 44, py + 20], fill=(15, 23, 42))
            draw.text((px + 7, py + 5), f"t={loc_i}", fill=(248, 250, 252), font=f_lbl)

        # 6th panel: 3x amplified midpoint residual |0.5*(GT[28]+GT[32]) - GT[30]|
        lin_mid = 0.5 * (fdict[28].astype(np.float32) + fdict[32].astype(np.float32))
        err = np.abs(lin_mid - fdict[30].astype(np.float32)).mean(axis=-1)
        heat = _apply_inferno_lut(np.clip(err * 3.0, 0.0, 255.0).astype(np.uint8))
        px6 = pad + 5 * (fw + pad)
        canvas.paste(Image.fromarray(heat).resize((fw, fh), Image.Resampling.BILINEAR), (px6, py))
        draw.rectangle([px6 + 4, py + 4, px6 + 132, py + 20], fill=(15, 23, 42))
        draw.text((px6 + 7, py + 5), "3x |Lin(30)-GT(30)|", fill=(253, 224, 71), font=f_lbl)

    canvas.save(output_path)
    return output_path


def _fit_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: float,
) -> str:
    """Truncate `text` with `..` only if its rendered pixel width exceeds `max_width`."""
    if max_width <= 8:
        return ""
    if draw.textlength(text, font=font) <= max_width:
        return text
    ell = ".."
    ell_w = draw.textlength(ell, font=font)
    if ell_w >= max_width:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid], font=font) + ell_w <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ell


def _compact_clip_name(rec: CuratedWindowRecord) -> str:
    p = (rec.path or "").replace("\\", "/").strip().rstrip("/")
    if not p or p in (".", "./"):
        return os.path.basename((rec.clip_id or "clip").replace("\\", "/"))
    parts = [seg for seg in p.split("/") if seg]
    if rec.media_type == "frame_dir" and len(parts) >= 2:
        return "/".join(parts[-2:])
    return parts[-1]


def _save_grid_preview_mp4(
    items: list[tuple[str, CuratedWindowRecord, dict[int, np.ndarray]]],
    output_path: str,
    fps: float = 16.0,
) -> Optional[str]:
    if len(items) < 2:
        return None
    while len(items) < 4:
        items.append(items[-1])
    items = items[:4]

    n_frames = min(len(it[2]) for it in items)
    if n_frames <= 0:
        return None
    sample_arr = next(iter(items[0][2].values()))
    fh, fw = sample_arr.shape[0], sample_arr.shape[1]
    # 2-line compact HUD header (40px) guarantees full legibility with zero cross-tile truncation
    hdr_h = 40
    f_line1 = _load_font(12 if fw >= 380 else 11)
    f_line2 = _load_font(11 if fw >= 380 else 10)
    total_w = fw * 2
    total_h = (fh + hdr_h) * 2

    # Pre-format invariant per-tile line1/line2 strings once (strictly pixel-fitted inside tile width)
    probe_im = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    probe_draw = ImageDraw.Draw(probe_im)
    max_t_badge = f"t={n_frames - 1:02d}/{n_frames - 1:02d}"
    t_badge_w = probe_draw.textlength(max_t_badge, font=f_line1)
    tile_meta: list[tuple[tuple[int, int, int], str, str]] = []
    for label, rec, _ in items:
        bkt_hex = BUCKET_COLORS.get(rec.motion_bucket, "#64748b").lstrip("#")
        bkt_rgb = (int(bkt_hex[0:2], 16), int(bkt_hex[2:4], 16), int(bkt_hex[4:6], 16))
        clip_nm = _compact_clip_name(rec)
        raw_l1 = f"{label} | {clip_nm}"
        fit_l1 = _fit_text_to_width(probe_draw, raw_l1, f_line1, max_width=float(fw) - t_badge_w - 20.0)
        raw_l2 = (
            f"Q={rec.vfi_quality_score:.2f}  S={rec.sharpness:.0f}  "
            f"flow={rec.flow_p95_480p:.1f}  fg={rec.flow_residual_p95:.1f}  "
            f"nl={rec.flow_nonlinearity:.2f}  g={rec.vfi_info_gain:.1f}dB"
        )
        fit_l2 = _fit_text_to_width(probe_draw, raw_l2, f_line2, max_width=float(fw) - 16.0)
        tile_meta.append((bkt_rgb, fit_l1, fit_l2))

    frames_out: list[np.ndarray] = []
    for t in range(n_frames):
        grid = Image.new("RGB", (total_w, total_h), (15, 23, 42))
        draw = ImageDraw.Draw(grid)
        t_str = f"t={t:02d}/{n_frames - 1:02d}"
        for q_i, (_, _, fdict) in enumerate(items):
            bkt_rgb, fit_l1, fit_l2 = tile_meta[q_i]
            gx = (q_i % 2) * fw
            gy = (q_i // 2) * (fh + hdr_h)
            draw.rectangle([gx, gy, gx + fw - 1, gy + hdr_h - 1], fill=(24, 34, 52))
            draw.rectangle([gx, gy, gx + 4, gy + hdr_h - 1], fill=bkt_rgb)
            draw.text((gx + 10, gy + 4), fit_l1, fill=(248, 250, 252), font=f_line1)
            tw_cur = draw.textlength(t_str, font=f_line1)
            draw.text((gx + fw - tw_cur - 6, gy + 4), t_str, fill=(148, 163, 184), font=f_line1)
            draw.text((gx + 10, gy + 22), fit_l2, fill=(203, 213, 225), font=f_line2)
            grid.paste(Image.fromarray(fdict[t]), (gx, gy + hdr_h))
        # Subtle tile divider lines
        draw.line([(fw, 0), (fw, total_h - 1)], fill=(71, 85, 105), width=1)
        draw.line([(0, fh + hdr_h), (total_w - 1, fh + hdr_h)], fill=(71, 85, 105), width=1)
        frames_out.append(np.asarray(grid))

    try:
        import imageio

        writer = imageio.get_writer(output_path, fps=max(1.0, float(fps)), quality=7)
        try:
            for arr in frames_out:
                writer.append_data(arr)
        finally:
            writer.close()
        if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
            return output_path
        raise RuntimeError("imageio produced missing or 0-byte MP4")
    except Exception as e_imageio:
        try:
            import cv2

            vw = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, float(fps)), (fw * 2, (fh + hdr_h) * 2))
            if not vw.isOpened():
                raise RuntimeError("cv2.VideoWriter.isOpened() returned False")
            try:
                for arr in frames_out:
                    vw.write(arr[:, :, ::-1])
            finally:
                vw.release()
            if os.path.isfile(output_path) and os.path.getsize(output_path) > 0:
                return output_path
            raise RuntimeError("cv2.VideoWriter produced missing or 0-byte MP4")
        except Exception as e_cv2:
            print(
                f"[Visualize][Warn] Failed to write 2x2 preview MP4 `{output_path}` "
                f"(imageio: {e_imageio}; cv2: {e_cv2})"
            )
            return None


# ======================================================================================
# Self-Contained Single-File HTML Report
# ======================================================================================
def _encode_png_data_uri(png_path: Optional[str]) -> Optional[str]:
    if not png_path or not os.path.isfile(png_path):
        return None
    with open(png_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_html_report(
    diag: dict,
    svg_map: dict[str, str],
    contact_pngs: dict[str, Optional[str]],
) -> str:
    pool = diag["pool"]
    prim_name = diag.get("primary_split") or "curated"
    prim = diag["curated_splits"].get(prim_name, pool)
    deltas = diag.get("deltas_vs_pool", {})

    def _kpi(title: str, val: str, delta_key: Optional[str] = None) -> str:
        d_html = ""
        if delta_key and delta_key in deltas:
            dp = deltas[delta_key]["delta_pct"]
            col = "#059669" if dp >= 0 else "#dc2626"
            sign = "+" if dp >= 0 else ""
            d_html = f'<div class="kpi-sub" style="color:{col}">{sign}{dp:.1f}% vs pool ({deltas[delta_key]["pool_mean"]:.2f})</div>'
        return f'<div class="kpi"><div class="kpi-title">{_esc(title)}</div><div class="kpi-val">{_esc(val)}</div>{d_html}</div>'

    hard_ext_cur = (prim["motion_bucket_ratios"]["hard"] + prim["motion_bucket_ratios"]["extreme"]) * 100.0
    hard_ext_pool = (pool["motion_bucket_ratios"]["hard"] + pool["motion_bucket_ratios"]["extreme"]) * 100.0
    kpi_html = "".join(
        [
            _kpi("Scored Clean Pool", f"{pool['num_windows']:,} wins ({pool['unique_source_videos']:,} vids)"),
            _kpi(f"Curated ({prim_name})", f"{prim['num_windows']:,} wins ({prim['source_diversity_ratio']*100:.1f}% uniq)"),
            _kpi("Hard + Extreme Share", f"{hard_ext_cur:.1f}% (vs {hard_ext_pool:.1f}%)"),
            _kpi("Fg Flow Residual p95", f"{prim['metrics']['flow_residual_p95']['mean']:.2f} px", "flow_residual_p95"),
            _kpi("Lagrangian Non-Linearity", f"{prim['metrics']['flow_nonlinearity']['mean']:.3f}", "flow_nonlinearity"),
            _kpi("VFI Info Gain", f"{prim['metrics']['vfi_info_gain']['mean']:.2f} dB", "vfi_info_gain"),
        ]
    )

    alert_html = ""
    for al in diag.get("alerts", []):
        lvl = al.get("level", "info")
        alert_html += (
            f'<div class="alert alert-{_esc(lvl)}">'
            f'<strong>{_esc(al.get("title", ""))}</strong><br>'
            f'<span>{_esc(al.get("detail", ""))}</span></div>'
        )

    table_rows = ""
    for attr, label, unit in CORE_METRICS + EXTRA_METRICS:
        pm = pool["metrics"][attr]
        cm = prim["metrics"][attr]
        dp = deltas.get(attr, {}).get("delta_pct", 0.0)
        sign = "+" if dp >= 0 else ""
        table_rows += (
            f"<tr><td><strong>{_esc(label)}</strong> ({_esc(unit)})</td>"
            f"<td>{pm['mean']:.3f}</td><td>{pm['p50']:.3f}</td><td>{pm['p90']:.3f}</td>"
            f"<td><strong>{cm['mean']:.3f}</strong></td><td>{cm['p50']:.3f}</td><td>{cm['p90']:.3f}</td>"
            f'<td style="color:{"#059669" if dp >= 0 else "#dc2626"};font-weight:700">{sign}{dp:.1f}%</td></tr>'
        )

    img_sections = ""
    for key, heading in (
        ("samples_by_bucket", "5. Visual Sample Inspection by Motion Bucket (5 Keyframes + 3x Linear Midpoint Residual)"),
        ("top_vs_dropped", "6. Top Curated vs Unselected / Camera-Pan Samples"),
    ):
        uri = _encode_png_data_uri(contact_pngs.get(key))
        if uri:
            img_sections += f'<section class="card"><h2>{_esc(heading)}</h2><img src="{uri}" style="width:100%;border-radius:8px;"/></section>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>VFI Data Curation Visual Audit Report</title>
<style>
  body {{ margin:0; padding:28px; background:#f1f5f9; color:#0f172a; font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  .wrap {{ max-width:1380px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h2 {{ margin:0 0 14px; font-size:17px; color:#1e293b; }}
  .sub {{ color:#475569; margin-bottom:20px; font-size:14px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px; }}
  .kpi-title {{ font-size:12px; font-weight:600; color:#64748b; text-transform:uppercase; }}
  .kpi-val {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .kpi-sub {{ font-size:12px; font-weight:600; margin-top:4px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:18px; margin-bottom:18px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  .alert {{ padding:12px 14px; border-radius:8px; margin-bottom:10px; font-size:13.5px; line-height:1.45; }}
  .alert-warn {{ background:#fffbeb; border-left:4px solid #f59e0b; color:#78350f; }}
  .alert-info {{ background:#eff6ff; border-left:4px solid #3b82f6; color:#1e3a8a; }}
  .alert-ok {{ background:#ecfdf5; border-left:4px solid #10b981; color:#065f46; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #e2e8f0; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#f8fafc; color:#475569; font-weight:700; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>VFI Data Curation Visual Audit Report</h1>
  <div class="sub">Pool: {pool['num_windows']:,} clean windows ({pool['unique_source_videos']:,} videos) &rarr; Primary Curated Split: <strong>{_esc(prim_name)}</strong> ({prim['num_windows']:,} windows)</div>
  <div class="kpis">{kpi_html}</div>
  <section class="card"><h2>Automated Curation Diagnostics</h2>{alert_html}</section>
  <section class="card">{svg_map.get("01_funnel_and_buckets", "")}</section>
  <section class="card">{svg_map.get("02_metric_distributions", "")}</section>
  <section class="card">{svg_map.get("03_camera_decoupling_scatter", "")}</section>
  <section class="card">{svg_map.get("04_diversity_and_quality", "")}</section>
  <section class="card">
    <h2>Detailed Metric Quantile Comparison (Pool vs {_esc(prim_name)})</h2>
    <table>
      <thead><tr><th>Metric</th><th>Pool Mean</th><th>Pool p50</th><th>Pool p90</th><th>Curated Mean</th><th>Curated p50</th><th>Curated p90</th><th>Mean Delta</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
  </section>
  {img_sections}
</div>
</body>
</html>
"""


def _resolve_inputs(args) -> tuple[list[str], dict[str, str], Optional[str], Optional[str], str]:
    score_paths: list[str] = []
    if args.score_jsonl:
        score_paths = [s.strip() for s in args.score_jsonl.split(",") if s.strip()]
    elif args.pilot_dir:
        cand = os.path.join(args.pilot_dir, "scores", "window_scores.jsonl")
        if os.path.isfile(cand):
            score_paths = [cand]
    if not score_paths:
        raise ValueError("Provide `--score_jsonl` or `--pilot_dir` containing `scores/window_scores.jsonl`.")

    curated_map: dict[str, str] = {}
    if args.curated_jsonl:
        for tok in [s.strip() for s in args.curated_jsonl.split(",") if s.strip()]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                curated_map[k.strip()] = v.strip()
            else:
                lbl = os.path.splitext(os.path.basename(tok))[0].replace("curated_", "")
                curated_map[lbl] = tok
    elif args.pilot_dir:
        man_dir = os.path.join(args.pilot_dir, "manifests")
        if os.path.isdir(man_dir):
            for fn in sorted(os.listdir(man_dir)):
                if fn.startswith("curated_") and fn.endswith(".jsonl"):
                    lbl = os.path.splitext(fn)[0].replace("curated_", "")
                    curated_map[lbl] = os.path.join(man_dir, fn)

    funnel_json = args.funnel_json
    if not funnel_json and score_paths:
        cand = os.path.join(os.path.dirname(os.path.abspath(score_paths[0])), "scoring_funnel_summary.json")
        if os.path.isfile(cand):
            funnel_json = cand

    audit_json = args.audit_json
    if not audit_json and curated_map:
        first_c = next(iter(curated_map.values()))
        cand = os.path.join(os.path.dirname(os.path.abspath(first_c)), "curation_audit_report.json")
        if os.path.isfile(cand):
            audit_json = cand

    out_dir = args.output_dir or (os.path.join(args.pilot_dir, "visuals") if args.pilot_dir else "")
    if not out_dir:
        raise ValueError("Provide `--output_dir` or `--pilot_dir`.")
    return score_paths, curated_map, funnel_json, audit_json, out_dir


def run_visualization(args) -> dict:
    score_paths, curated_map, funnel_json, audit_json, out_dir = _resolve_inputs(args)
    os.makedirs(out_dir, exist_ok=True)

    pool_records: list[CuratedWindowRecord] = []
    for sp in score_paths:
        pool_records.extend(load_window_records_jsonl(sp))
    if not pool_records:
        raise ValueError(f"Loaded 0 scored records from {score_paths}.")

    curated_splits: dict[str, list[CuratedWindowRecord]] = {}
    for lbl, cp in curated_map.items():
        if os.path.isfile(cp):
            curated_splits[lbl] = load_window_records_jsonl(cp)

    funnel_data = None
    if funnel_json and os.path.isfile(funnel_json):
        with open(funnel_json, "r", encoding="utf-8") as f:
            funnel_data = json.load(f)

    diag = compute_curation_diagnostics(pool_records, curated_splits, funnel_data=funnel_data)
    if audit_json and os.path.isfile(audit_json):
        with open(audit_json, "r", encoding="utf-8") as f:
            diag["audit_report_summary"] = json.load(f).get("gate_reject_counts", {})

    diag_path = os.path.join(out_dir, "diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, ensure_ascii=False)

    primary_name = diag.get("primary_split") or "pool"
    primary_recs = curated_splits.get(primary_name, pool_records)
    curated_ids = {r.clip_id for r in primary_recs}

    svg_map = {
        "01_funnel_and_buckets": render_svg_funnel_and_buckets(diag, funnel_data),
        "02_metric_distributions": render_svg_metric_distributions(pool_records, primary_recs, primary_name, diag),
        "03_camera_decoupling_scatter": render_svg_camera_decoupling_scatter(pool_records, curated_ids, primary_name),
        "04_diversity_and_quality": render_svg_diversity_and_quality(pool_records, curated_ids, primary_name, diag),
    }
    for name, svg_txt in svg_map.items():
        with open(os.path.join(out_dir, f"{name}.svg"), "w", encoding="utf-8") as f:
            f.write(svg_txt)

    _maybe_render_matplotlib_pngs(out_dir, pool_records, curated_splits, diag)

    contact_pngs: dict[str, Optional[str]] = {"samples_by_bucket": None, "top_vs_dropped": None}
    preview_mp4s: list[str] = []
    if args.videos_dir:
        default_root, source_map = _parse_base_paths(args.videos_dir)
        basename_cache: dict[str, dict[str, str]] = {}
        idx_cand = os.path.join(os.path.dirname(os.path.abspath(score_paths[0])), "_video_basename_index.json")
        if default_root and os.path.isfile(idx_cand):
            try:
                with open(idx_cand, "r", encoding="utf-8") as f:
                    basename_cache[default_root] = json.load(f)
            except Exception:
                pass

        strip_need = [0, 16, 28, 30, 32, 48, 64]

        # 5. Samples by bucket
        by_bkt: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
        for r in primary_recs:
            by_bkt[r.motion_bucket].append(r)
        bucket_rows = []
        bucket_grid_items: list[tuple[str, CuratedWindowRecord, dict[int, np.ndarray]]] = []
        for b in MOTION_BUCKETS:
            cands = sorted(by_bkt.get(b, []), key=lambda x: (x.vfi_quality_score, x.flow_residual_p95), reverse=True)
            picked = 0
            for rec in cands:
                if picked >= max(1, int(args.samples_per_bucket)):
                    break
                fdict = _load_window_frames_rgb(rec, default_root, source_map, basename_cache, 138, 240, local_indices=strip_need)
                if fdict is not None:
                    bucket_rows.append((b.upper(), BUCKET_COLORS[b], rec, fdict))
                    if picked == 0 and args.export_preview_videos:
                        full_f = _load_window_frames_rgb(rec, default_root, source_map, basename_cache, 180, 312, local_indices=None)
                        if full_f is not None:
                            bucket_grid_items.append((b.upper(), rec, full_f))
                    picked += 1

        if bucket_rows:
            p5 = os.path.join(out_dir, "05_samples_by_bucket.png")
            contact_pngs["samples_by_bucket"] = _render_contact_sheet_png(
                bucket_rows, p5, f"Curated Samples by Motion Bucket ({primary_name})"
            )

        # 6. Top curated vs unselected / camera-pan outliers
        top_cur = sorted(primary_recs, key=lambda x: (x.vfi_quality_score, x.flow_residual_p95), reverse=True)[:3]
        unselected = [r for r in pool_records if r.clip_id not in curated_ids]
        unselected_low = sorted(
            unselected,
            key=lambda x: (x.vfi_quality_score, -(x.flow_p95_480p - x.flow_residual_p95)),
        )[:3]
        comp_rows = []
        comp_grid_items: list[tuple[str, CuratedWindowRecord, dict[int, np.ndarray]]] = []
        for tag, col, group in (("TOP-CUR", "#059669", top_cur), ("DROPPED", "#dc2626", unselected_low)):
            for idx_g, rec in enumerate(group):
                fdict = _load_window_frames_rgb(rec, default_root, source_map, basename_cache, 138, 240, local_indices=strip_need)
                if fdict is not None:
                    comp_rows.append((f"{tag}#{idx_g + 1}", col, rec, fdict))
                    if idx_g < 2 and args.export_preview_videos:
                        full_f = _load_window_frames_rgb(rec, default_root, source_map, basename_cache, 180, 312, local_indices=None)
                        if full_f is not None:
                            comp_grid_items.append((f"{tag}#{idx_g + 1}", rec, full_f))

        if comp_rows:
            p6 = os.path.join(out_dir, "06_top_vs_dropped_samples.png")
            contact_pngs["top_vs_dropped"] = _render_contact_sheet_png(
                comp_rows, p6, f"Top Curated ({primary_name}) vs Unselected / Low-Gain Clips"
            )

        if args.export_preview_videos:
            p7 = _save_grid_preview_mp4(bucket_grid_items, os.path.join(out_dir, "07_preview_buckets_2x2.mp4"), fps=args.preview_fps)
            if p7:
                preview_mp4s.append(p7)
            p8 = _save_grid_preview_mp4(comp_grid_items, os.path.join(out_dir, "08_preview_top_vs_dropped.mp4"), fps=args.preview_fps)
            if p8:
                preview_mp4s.append(p8)

    report_html = render_html_report(diag, svg_map, contact_pngs)
    report_path = os.path.join(out_dir, "curation_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_html)

    print(f"[Visualize] Generated curation report -> `{report_path}` (diagnostics -> `{diag_path}`)")
    if preview_mp4s:
        print(f"[Visualize] Exported MP4 previews -> {preview_mp4s}")
    return {"output_dir": out_dir, "report_html": report_path, "diagnostics_json": diag_path, "preview_mp4s": preview_mp4s}


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate quantitative charts, diagnostics, sample contact sheets & HTML report for VFI data curation."
    )
    p.add_argument("--pilot_dir", type=str, default=None, help="Convenience root (e.g. `./outputs/vfi_curation/pilot_5000`).")
    p.add_argument("--score_jsonl", type=str, default=None, help="Comma-separated `window_scores.jsonl` path(s).")
    p.add_argument("--curated_jsonl", type=str, default=None, help="Comma-separated `curated_*.jsonl` or `label=path` pairs.")
    p.add_argument("--funnel_json", type=str, default=None, help="Optional `scoring_funnel_summary.json` path.")
    p.add_argument("--audit_json", type=str, default=None, help="Optional `curation_audit_report.json` path.")
    p.add_argument("--output_dir", type=str, default=None, help="Output directory for SVG/PNG/MP4/HTML report.")
    p.add_argument("--videos_dir", type=str, default=None, help="Optional video root or `key=dir` spec to render visual sample strips.")
    p.add_argument("--samples_per_bucket", type=int, default=2, help="Curated clips rendered per motion bucket (default: 2).")
    p.add_argument("--export_preview_videos", action="store_true", help="Also render 65-frame 2x2 MP4 comparison previews.")
    p.add_argument("--preview_fps", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    run_visualization(args)


if __name__ == "__main__":
    main()
