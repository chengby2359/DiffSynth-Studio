"""
Multi-dataset metric comparison (vs a reference baseline such as `main_100k`) and
per-dataset visual sample inspection suite for VFI data curation.

Generates:
  1. Pure-Python crisp vector SVGs (zero extra plotting dependencies):
     - `01_overview_buckets_strides.svg`: Scale, unique-video diversity, motion buckets & stride breakdown
     - `02_metric_boxplots_vs_main100k.svg`: 10-metric quantile boxplots (p10/p25/p50/p75/p90 + mean) vs baseline
     - `03_qvfi_decomposition_and_heatmap.svg`: Exact stacked Q_VFI component decomposition & %delta heatmap
     - `04_motion_physics_and_strides.svg`: Raw vs foreground flow, non-linearity centroids & per-stride Q_VFI shift
  2. Optional high-DPI Matplotlib PNG exports when `matplotlib` is installed.
  3. Per-dataset visual sample galleries & cross-dataset side-by-side showcase:
     - `05_cross_dataset_showcase.png`: 2 representative clips per dataset stacked on one comparison sheet
     - `samples/<dataset>_samples.png`: Stratified multi-bucket, multi-stride sample contact sheet per dataset
     - `samples/<dataset>_preview_2x2.mp4`: Optional 65-frame 2x2 dynamic preview video per dataset
  4. Portable single-file HTML report (`dataset_comparison_report.html`),
     Markdown summary (`comparison_summary.md`), and structured JSON (`comparison_diagnostics.json`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import glob
import html
import json
import math
import os
import random
import re
import sys
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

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
from examples.wanvideo.vfi.data_curation.visualize_curation import (
    BUCKET_COLORS,
    CORE_METRICS,
    EXTRA_METRICS,
    _apply_inferno_lut,
    _encode_png_data_uri,
    _load_font,
    _metric_values,
    _parse_base_paths,
    _save_grid_preview_mp4,
    _subsample_indices,
)
from examples.wanvideo.vfi.video_io import open_ffmpeg_passthrough_reader

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
OPENVID_SOURCE_KEYS = frozenset({"", "openvidhd", "openvid", "openvid_1m"})

# Distinct colorblind-friendly palette anchored by deep slate for the reference baseline
KNOWN_DATASET_COLORS: dict[str, str] = {
    "main_100k": "#0f172a",
    "hfr_all": "#0d9488",
    "adobe240fps": "#2563eb",
    "bvi_hfr": "#059669",
    "inter4k": "#d97706",
    "sportsslomo": "#7c3aed",
    "x4k1000fps_train": "#e11d48",
    "bvi_vfi": "#0891b2",
    "synth_parallax": "#db2777",
    "synth_blender3d": "#c026d3",
    "openvidhd": "#334155",
}
FALLBACK_DATASET_COLORS: tuple[str, ...] = (
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#e11d48",
    "#0891b2",
    "#4f46e5",
    "#ea580c",
    "#65a30d",
)

STRIDE_COLORS: dict[str, str] = {
    "1": "#6366f1",
    "2": "#14b8a6",
    "4": "#f97316",
    "8+": "#ec4899",
}

QVFI_COMPONENTS: tuple[tuple[str, str, str, float], ...] = (
    ("w_spatial", "Spatial (0.25)", "#2563eb", 0.25),
    ("w_res", "Fg Resid (0.20)", "#059669", 0.20),
    ("w_nonlin", "Non-Lin (0.20)", "#d97706", 0.20),
    ("w_occ", "Occ/Unc (0.15)", "#7c3aed", 0.15),
    ("w_gain", "InfoGain (0.15)", "#e11d48", 0.15),
    ("w_aes", "Aesthetic (0.05)", "#64748b", 0.05),
)

ALL_COMPARE_METRICS: tuple[tuple[str, str, str, bool], ...] = (
    # (attr, label, unit, higher_is_stronger)
    ("vfi_quality_score", "Composite Q_VFI", "score", True),
    ("sharpness", "Sharpness (Sobel)", "grad", True),
    ("blur_ratio", "Blur Ratio (inter/key)", "ratio", True),
    ("flow_p95_480p", "Raw Flow p95 @480p", "px", True),
    ("flow_residual_p95", "Fg Residual p95 @480p", "px", True),
    ("flow_nonlinearity", "Lagrangian Non-Linearity", "ratio", True),
    ("vfi_info_gain", "VFI Info Gain", "dB", True),
    ("occlusion_ratio", "Occlusion Ratio", "frac", True),
    ("flow_uncertainty", "MoL Uncertainty", "log-b", True),
    ("linear_psnr", "Linear Interp PSNR", "dB", False),
)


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


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "dataset").strip())
    return cleaned.strip("_") or "dataset"


def _assign_cohort_colors(cohort_names: list[str], reference_name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    fb_idx = 0
    for name in cohort_names:
        low = name.lower()
        if name == reference_name:
            out[name] = "#0f172a"
        elif low in KNOWN_DATASET_COLORS:
            out[name] = KNOWN_DATASET_COLORS[low]
        else:
            out[name] = FALLBACK_DATASET_COLORS[fb_idx % len(FALLBACK_DATASET_COLORS)]
            fb_idx += 1
    return out


def _hex_to_rgb(hex_col: str) -> tuple[int, int, int]:
    h = hex_col.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _summarize_metric_extended(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "p99": 0.0}
    return {
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p10": round(float(np.quantile(arr, 0.10)), 4),
        "p25": round(float(np.quantile(arr, 0.25)), 4),
        "p50": round(float(np.quantile(arr, 0.50)), 4),
        "p75": round(float(np.quantile(arr, 0.75)), 4),
        "p90": round(float(np.quantile(arr, 0.90)), 4),
        "p99": round(float(np.quantile(arr, 0.99)), 4),
    }


def compute_qvfi_component_breakdown(
    records: list[CuratedWindowRecord],
    sharpness_range: tuple[float, float] = (20.0, 100.0),
) -> dict[str, float]:
    """
    Exact vectorized decomposition of `compute_composite_vfi_score` matching `quality_metrics.py`:
      Q_VFI = 0.25 * (0.90 * s_sharp + 0.10 * s_blur)
            + 0.20 * s_res + 0.20 * s_nonlin + 0.15 * s_occ + 0.15 * s_gain + 0.05 * s_aes
    """
    if not records:
        return {k: 0.0 for k, _, _, _ in QVFI_COMPONENTS} | {
            "recomputed_q_mean": 0.0,
            "stored_q_mean": 0.0,
            "q_calibration_gap": 0.0,
        }

    s_lo, s_hi = float(sharpness_range[0]), float(sharpness_range[1])
    sharp = np.asarray([float(r.sharpness) for r in records], dtype=np.float64)
    blur = np.asarray([float(r.blur_ratio) for r in records], dtype=np.float64)
    res = np.asarray([float(r.flow_residual_p95) for r in records], dtype=np.float64)
    nonlin = np.asarray([float(r.flow_nonlinearity) for r in records], dtype=np.float64)
    occ = np.asarray([float(r.occlusion_ratio) for r in records], dtype=np.float64)
    unc = np.asarray([float(r.flow_uncertainty) for r in records], dtype=np.float64)
    gain = np.asarray([float(r.vfi_info_gain) for r in records], dtype=np.float64)
    aes = np.asarray([float(r.aesthetic_score) for r in records], dtype=np.float64)
    stored_q = np.asarray([float(r.vfi_quality_score) for r in records], dtype=np.float64)

    s_sharp = np.clip((sharp - s_lo) / max(s_hi - s_lo, 1e-6), 0.0, 1.0)
    s_blur = np.clip((blur - 0.90) / 0.10, 0.0, 1.0)
    w_spatial = 0.25 * (0.90 * s_sharp + 0.10 * s_blur)
    w_res = 0.20 * np.clip(res / 40.0, 0.0, 1.0)
    w_nonlin = 0.20 * np.clip(nonlin / 0.65, 0.0, 1.0)
    w_occ = 0.15 * np.clip(np.maximum(occ / 0.04, unc / 0.20), 0.0, 1.0)
    w_gain = 0.15 * np.clip(gain / 16.0, 0.0, 1.0)
    w_aes = 0.05 * np.clip((aes - 4.0) / 2.0, 0.0, 1.0)

    recomp = w_spatial + w_res + w_nonlin + w_occ + w_gain + w_aes
    recomp_mean = float(recomp.mean())
    stored_mean = float(stored_q.mean())
    return {
        "w_spatial": round(float(w_spatial.mean()), 4),
        "w_res": round(float(w_res.mean()), 4),
        "w_nonlin": round(float(w_nonlin.mean()), 4),
        "w_occ": round(float(w_occ.mean()), 4),
        "w_gain": round(float(w_gain.mean()), 4),
        "w_aes": round(float(w_aes.mean()), 4),
        "recomputed_q_mean": round(recomp_mean, 4),
        "stored_q_mean": round(stored_mean, 4),
        "q_calibration_gap": round(stored_mean - recomp_mean, 4),
    }


def _summarize_cohort(
    records: list[CuratedWindowRecord],
    name: str,
    ref_sharpness_p70: Optional[float] = None,
) -> dict:
    n = len(records)
    bkt = Counter(r.motion_bucket for r in records)
    src_ds = Counter(r.source_dataset for r in records)
    src_grp = Counter(r.source_group for r in records)
    strides = Counter(int(r.sample_stride) for r in records)
    per_vid = Counter(r.source_video_id for r in records)
    uniq = len(per_vid)

    pan_ratios = [
        float(r.flow_residual_p95) / max(float(r.flow_p95_480p), 1e-3)
        for r in records
        if float(r.flow_p95_480p) > 0.5
    ]

    metrics_summary = {}
    for attr, _, _, _ in ALL_COMPARE_METRICS:
        metrics_summary[attr] = _summarize_metric_extended(_metric_values(records, attr))

    sharp_arr = _metric_values(records, "sharpness")
    sat_frac = float((sharp_arr >= 100.0).mean()) if sharp_arr.size > 0 else 0.0
    hard_ext_ratio = (bkt.get("hard", 0) + bkt.get("extreme", 0)) / max(float(n), 1.0)

    # Stride grouping: 1, 2, 4, 8+
    stride_bucket_counts = {
        "1": strides.get(1, 0),
        "2": strides.get(2, 0),
        "4": strides.get(4, 0),
        "8+": sum(v for k, v in strides.items() if k not in (1, 2, 4)),
    }
    stride_bucket_ratios = {k: round(v / max(float(n), 1.0), 4) for k, v in stride_bucket_counts.items()}

    # Per-stride metric breakdown (1, 2, 4, ...)
    by_stride: dict[int, list[CuratedWindowRecord]] = defaultdict(list)
    for r in records:
        by_stride[int(r.sample_stride)].append(r)
    per_stride_summary: dict[str, dict] = {}
    for st_val in sorted(by_stride.keys()):
        st_recs = by_stride[st_val]
        st_n = len(st_recs)
        st_bkt = Counter(r.motion_bucket for r in st_recs)
        per_stride_summary[str(st_val)] = {
            "count": st_n,
            "share": round(st_n / max(float(n), 1.0), 4),
            "q_mean": round(float(np.mean([r.vfi_quality_score for r in st_recs])), 4),
            "sharpness_mean": round(float(np.mean([r.sharpness for r in st_recs])), 2),
            "flow_p95_mean": round(float(np.mean([r.flow_p95_480p for r in st_recs])), 2),
            "flow_res_mean": round(float(np.mean([r.flow_residual_p95 for r in st_recs])), 2),
            "nonlin_mean": round(float(np.mean([r.flow_nonlinearity for r in st_recs])), 4),
            "hard_extreme_ratio": round((st_bkt.get("hard", 0) + st_bkt.get("extreme", 0)) / max(float(st_n), 1.0), 4),
        }

    # Estimate Stage-2 `anneal_20k` eligibility (`blur_ratio >= 0.90`, `bucket != easy`, sharpness >= ref p70)
    sharp_cut = float(ref_sharpness_p70) if ref_sharpness_p70 is not None else float(
        np.quantile(sharp_arr, 0.70) if sharp_arr.size else 0.0
    )
    anneal_elig_blur_bkt = sum(1 for r in records if r.blur_ratio >= 0.90 and r.motion_bucket != "easy")
    anneal_elig_full = sum(
        1 for r in records if r.blur_ratio >= 0.90 and r.motion_bucket != "easy" and r.sharpness >= sharp_cut
    )

    fps_vals = [float(r.fps) for r in records if math.isfinite(float(r.fps)) and float(r.fps) > 0]

    return {
        "name": name,
        "num_windows": n,
        "unique_source_videos": uniq,
        "source_diversity_ratio": round(float(uniq) / max(float(n), 1.0), 4),
        "windows_per_video_mean": round(float(n) / max(float(uniq), 1.0), 2),
        "mean_fps": round(float(np.mean(fps_vals)) if fps_vals else 0.0, 1),
        "motion_bucket_counts": {b: bkt.get(b, 0) for b in MOTION_BUCKETS},
        "motion_bucket_ratios": {b: round(bkt.get(b, 0) / max(float(n), 1.0), 4) for b in MOTION_BUCKETS},
        "hard_extreme_ratio": round(hard_ext_ratio, 4),
        "motion_bucket_entropy_bits": compute_bucket_entropy_bits(bkt),
        "source_dataset_counts": dict(sorted(src_ds.items())),
        "source_group_counts": dict(sorted(src_grp.items())),
        "sample_stride_counts": {str(k): v for k, v in sorted(strides.items())},
        "stride_bucket_counts": stride_bucket_counts,
        "stride_bucket_ratios": stride_bucket_ratios,
        "per_stride_summary": per_stride_summary,
        "stride_gt1_ratio": round(sum(v for k, v in strides.items() if k > 1) / max(float(n), 1.0), 4),
        "sharpness_saturation_pct": round(sat_frac * 100.0, 2),
        "camera_pan_strip_ratio": round(float(np.mean(pan_ratios)) if pan_ratios else 1.0, 4),
        "anneal_20k_blur_bucket_elig_pct": round(anneal_elig_blur_bkt / max(float(n), 1.0) * 100.0, 2),
        "anneal_20k_vs_ref_p70_elig_pct": round(anneal_elig_full / max(float(n), 1.0) * 100.0, 2),
        "anneal_20k_ref_sharp_p70": round(sharp_cut, 2),
        "qvfi_breakdown": compute_qvfi_component_breakdown(records),
        "metrics": metrics_summary,
    }


def compute_multi_dataset_diagnostics(
    cohorts: dict[str, list[CuratedWindowRecord]],
    reference_name: str,
    pooled_name: Optional[str] = None,
) -> dict:
    if reference_name not in cohorts:
        raise ValueError(f"Reference cohort `{reference_name}` not present in cohorts={list(cohorts.keys())}")

    ref_recs = cohorts[reference_name]
    ref_sharp_arr = _metric_values(ref_recs, "sharpness")
    ref_sharp_p70 = float(np.quantile(ref_sharp_arr, 0.70)) if ref_sharp_arr.size > 0 else 0.0

    summaries: dict[str, dict] = {}
    for cname, recs in cohorts.items():
        summaries[cname] = _summarize_cohort(recs, cname, ref_sharpness_p70=ref_sharp_p70)

    ref_sum = summaries[reference_name]
    deltas_vs_ref: dict[str, dict[str, dict[str, float]]] = {}
    for cname, csum in summaries.items():
        d_map: dict[str, dict[str, float]] = {}
        for attr, _, _, _ in ALL_COMPARE_METRICS:
            rm = ref_sum["metrics"][attr]["mean"]
            rstd = max(ref_sum["metrics"][attr]["std"], 1e-6)
            cm = csum["metrics"][attr]["mean"]
            pct = ((cm - rm) / abs(rm) * 100.0) if abs(rm) > 1e-8 else 0.0
            d_map[attr] = {
                "ref_mean": rm,
                "cohort_mean": cm,
                "delta_abs": round(cm - rm, 4),
                "delta_pct": round(pct, 2),
                "z_score": round((cm - rm) / rstd, 3),
            }
        # Derived ratios
        for key, ref_v, cur_v in (
            ("camera_pan_strip_ratio", ref_sum["camera_pan_strip_ratio"], csum["camera_pan_strip_ratio"]),
            ("hard_extreme_ratio", ref_sum["hard_extreme_ratio"], csum["hard_extreme_ratio"]),
            ("anneal_20k_vs_ref_p70_elig_pct", ref_sum["anneal_20k_vs_ref_p70_elig_pct"], csum["anneal_20k_vs_ref_p70_elig_pct"]),
        ):
            pct = ((cur_v - ref_v) / abs(ref_v) * 100.0) if abs(ref_v) > 1e-8 else 0.0
            d_map[key] = {
                "ref_mean": round(float(ref_v), 4),
                "cohort_mean": round(float(cur_v), 4),
                "delta_abs": round(float(cur_v - ref_v), 4),
                "delta_pct": round(float(pct), 2),
                "z_score": 0.0,
            }
        deltas_vs_ref[cname] = d_map

    # Automated data-driven diagnostic alerts
    alerts: list[dict[str, str]] = []
    indiv_names = [c for c in cohorts.keys() if c != reference_name and c != pooled_name]
    ref_q = ref_sum["metrics"]["vfi_quality_score"]["mean"]
    ref_sharp = ref_sum["metrics"]["sharpness"]["mean"]
    ref_blur = ref_sum["metrics"]["blur_ratio"]["mean"]
    ref_he = ref_sum["hard_extreme_ratio"] * 100.0

    # 1. Calibration consistency notice (if stored vs recomputed Q_VFI differs on reference or cohorts)
    ref_gap = abs(ref_sum["qvfi_breakdown"]["q_calibration_gap"])
    if ref_gap >= 0.01:
        alerts.append(
            {
                "level": "info",
                "code": "qvfi_calibration_gap",
                "title": (
                    f"{reference_name} stored Q_VFI ({ref_sum['qvfi_breakdown']['stored_q_mean']:.3f}) differs from "
                    f"recomputed Q_VFI ({ref_sum['qvfi_breakdown']['recomputed_q_mean']:.3f}, gap={ref_sum['qvfi_breakdown']['q_calibration_gap']:+.3f})"
                ),
                "detail": (
                    "This typically indicates `main_100k` was scored before the Pilot-5k Q_VFI anchor recalibration. "
                    "Use the individual raw 6D metrics and the unified recomputed Q_VFI decomposition chart for apples-to-apples comparisons."
                ),
            }
        )

    # 2. Low-Q bottleneck diagnosis (e.g., x4k1000fps_train)
    for cname in indiv_names:
        csum = summaries[cname]
        cq = csum["metrics"]["vfi_quality_score"]["mean"]
        if ref_q > 1e-6 and cq < 0.72 * ref_q:
            ref_bd = ref_sum["qvfi_breakdown"]
            cur_bd = csum["qvfi_breakdown"]
            comp_gaps = [
                (lbl, cur_bd[k] - ref_bd[k])
                for k, lbl, _, _ in QVFI_COMPONENTS
            ]
            comp_gaps.sort(key=lambda kv: kv[1])
            top_drops = ", ".join(f"{lbl} ({d:+.3f})" for lbl, d in comp_gaps[:3])
            st_only = list(csum["sample_stride_counts"].keys())
            alerts.append(
                {
                    "level": "warn",
                    "code": f"low_qvfi_{cname}",
                    "title": (
                        f"`{cname}` has markedly lower Q_VFI ({cq:.3f} vs {reference_name} {ref_q:.3f}, "
                        f"{deltas_vs_ref[cname]['vfi_quality_score']['delta_pct']:+.1f}%)"
                    ),
                    "detail": (
                        f"Largest Q_VFI component shortfalls vs `{reference_name}`: {top_drops}. "
                        f"Sharpness={csum['metrics']['sharpness']['mean']:.1f}, "
                        f"Fg/Raw Flow Ratio={csum['camera_pan_strip_ratio']:.2f} "
                        f"(vs {ref_sum['camera_pan_strip_ratio']:.2f}), "
                        f"Non-Linearity={csum['metrics']['flow_nonlinearity']['mean']:.3f}, "
                        f"strides={st_only}. Visually verify whether square-crop zoom or ultra-high-FPS linear motion limits its value."
                    ),
                }
            )

    # 3. Sharpness & shutter-blur-free HFR winners (ideal for Stage-2 anneal_20k)
    sharp_winners = [
        c
        for c in indiv_names
        if summaries[c]["metrics"]["sharpness"]["mean"] > ref_sharp * 1.05
        and summaries[c]["metrics"]["blur_ratio"]["mean"] >= min(0.95, ref_blur)
    ]
    if sharp_winners:
        desc = "; ".join(
            f"{c} (sharp={summaries[c]['metrics']['sharpness']['mean']:.1f}, "
            f"blur={summaries[c]['metrics']['blur_ratio']['mean']:.3f}, "
            f"anneal_elig={summaries[c]['anneal_20k_vs_ref_p70_elig_pct']:.1f}%)"
            for c in sharp_winners
        )
        alerts.append(
            {
                "level": "ok",
                "code": "hfr_sharpness_advantage",
                "title": f"{len(sharp_winners)} HFR dataset(s) exceed `{reference_name}` sharpness ({ref_sharp:.1f}) with crisp midframes",
                "detail": f"Strong candidates for Stage-2 `anneal_20k` sharpening: {desc}.",
            }
        )

    # 4. Small unique-video count concentration warning (e.g., BVI-HFR 22 clips -> 184 windows)
    concentrated = [
        c
        for c in indiv_names
        if summaries[c]["num_windows"] >= 50 and summaries[c]["windows_per_video_mean"] >= 4.0
    ]
    if concentrated:
        desc = "; ".join(
            f"{c}: {summaries[c]['num_windows']:,} wins from {summaries[c]['unique_source_videos']:,} vids "
            f"({summaries[c]['windows_per_video_mean']:.1f} win/vid)"
            for c in concentrated
        )
        alerts.append(
            {
                "level": "info",
                "code": "source_video_concentration",
                "title": "High window-per-video multiplicity in select HFR corpora",
                "detail": (
                    f"{desc}. Stage-3 `build_curated_manifest.py` caps non-overlapping windows via "
                    "`--max_windows_per_video_hfr` (default 8) to balance high quality with scene diversity."
                ),
            }
        )

    # 5. Pooled HFR dominance & summary vs reference
    if pooled_name and pooled_name in summaries and indiv_names:
        total_hfr = max(1, summaries[pooled_name]["num_windows"])
        top_ds = max(indiv_names, key=lambda c: summaries[c]["num_windows"])
        top_share = summaries[top_ds]["num_windows"] / float(total_hfr) * 100.0
        psum = summaries[pooled_name]
        if top_share >= 55.0:
            alerts.append(
                {
                    "level": "info",
                    "code": "hfr_volume_imbalance",
                    "title": f"HFR pool volume is led by `{top_ds}` ({top_share:.1f}% of {total_hfr:,} total HFR windows)",
                    "detail": (
                        f"Pooled HFR ({total_hfr:,} windows, {psum['unique_source_videos']:,} videos): "
                        f"Q={psum['metrics']['vfi_quality_score']['mean']:.3f} vs {reference_name} {ref_q:.3f}, "
                        f"sharp={psum['metrics']['sharpness']['mean']:.1f} vs {ref_sharp:.1f}, "
                        f"Hard+Ext={psum['hard_extreme_ratio']*100:.1f}% vs {ref_he:.1f}%."
                    ),
                }
            )

    return {
        "reference_name": reference_name,
        "pooled_name": pooled_name,
        "cohort_order": list(cohorts.keys()),
        "cohorts": summaries,
        "deltas_vs_reference": deltas_vs_ref,
        "alerts": alerts,
    }


# ======================================================================================
# Pure-Python Vector SVG Comparison Charts (0 external plotting dependencies)
# ======================================================================================
def render_svg_overview_buckets_strides(diag: dict, colors: dict[str, str]) -> str:
    order = diag["cohort_order"]
    cohorts = diag["cohorts"]
    ref_name = diag["reference_name"]

    row_h = 38
    n_rows = len(order)
    top_y = 92
    w = 1380
    h = max(360, top_y + (n_rows + 1) * row_h + 44)
    parts: list[str] = []

    # Panel frames
    parts.append(f'<rect x="14" y="14" width="420" height="{h - 28}" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'<rect x="448" y="14" width="514" height="{h - 28}" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(f'<rect x="976" y="14" width="390" height="{h - 28}" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')

    # Titles
    parts.append('<text x="30" y="42" font-size="15" font-weight="700" fill="#0f172a">1. Scale, Video Diversity &amp; Mean Q_VFI</text>')
    parts.append('<text x="30" y="60" font-size="11" fill="#64748b">Bar width uses log10(N) so small &amp; 100k cohorts remain legible</text>')

    parts.append('<text x="464" y="42" font-size="15" font-weight="700" fill="#0f172a">2. Motion Difficulty Bucket Mix (480p p95 flow)</text>')
    lx = 464
    for b, lbl in (("easy", "Easy <8"), ("medium", "Med 8-20"), ("hard", "Hard 20-45"), ("extreme", "Ext >=45")):
        parts.append(f'<rect x="{lx}" y="52" width="11" height="11" rx="2.5" fill="{BUCKET_COLORS[b]}"/>')
        parts.append(f'<text x="{lx + 15}" y="62" font-size="11" font-weight="600" fill="#334155">{_esc(lbl)}</text>')
        lx += 94

    parts.append('<text x="992" y="42" font-size="15" font-weight="700" fill="#0f172a">3. Temporal Stride Mix (st=1 / 2 / 4)</text>')
    slx = 992
    for sk, slbl in (("1", "st=1"), ("2", "st=2"), ("4", "st=4"), ("8+", "st>=8")):
        parts.append(f'<rect x="{slx}" y="52" width="11" height="11" rx="2.5" fill="{STRIDE_COLORS[sk]}"/>')
        parts.append(f'<text x="{slx + 15}" y="62" font-size="11" font-weight="600" fill="#334155">{_esc(slbl)}</text>')
        slx += 66

    max_log = max([math.log10(max(1, cohorts[c]["num_windows"]) + 1.0) for c in order] + [2.0])

    # Render each cohort row aligned across all 3 panels
    for idx, cname in enumerate(order):
        csum = cohorts[cname]
        col = colors[cname]
        y = top_y + idx * row_h
        is_ref = cname == ref_name
        if is_ref:
            parts.append(f'<rect x="20" y="{y - 4}" width="408" height="{row_h - 4}" rx="6" fill="#e2e8f0" opacity="0.45"/>')
            parts.append(f'<rect x="454" y="{y - 4}" width="502" height="{row_h - 4}" rx="6" fill="#e2e8f0" opacity="0.45"/>')
            parts.append(f'<rect x="982" y="{y - 4}" width="378" height="{row_h - 4}" rx="6" fill="#e2e8f0" opacity="0.45"/>')

        short_lbl = cname if len(cname) <= 17 else (cname[:15] + "..")
        weight = "700" if is_ref or cname == diag.get("pooled_name") else "600"

        # Panel 1: Scale bar + N + uniq + Q badge
        parts.append(f'<circle cx="34" cy="{y + 13}" r="4.5" fill="{col}"/>')
        parts.append(f'<text x="44" y="{y + 17}" font-size="11.8" font-weight="{weight}" fill="#0f172a">{_esc(short_lbl)}</text>')
        bx0, bw_max = 166, 112
        val_log = math.log10(max(1, csum["num_windows"]) + 1.0)
        bw = max(4.0, (val_log / max_log) * bw_max)
        parts.append(f'<rect x="{bx0}" y="{y + 3}" width="{bw_max}" height="18" rx="4" fill="#e2e8f0"/>')
        parts.append(f'<rect x="{bx0}" y="{y + 3}" width="{bw:.1f}" height="18" rx="4" fill="{col}" opacity="0.88"/>')
        parts.append(
            f'<text x="{bx0 + bw_max + 8}" y="{y + 12}" font-size="10.8" font-weight="700" fill="#0f172a">'
            f'{csum["num_windows"]:,} ({csum["unique_source_videos"]:,}v)</text>'
        )
        parts.append(
            f'<text x="{bx0 + bw_max + 8}" y="{y + 24}" font-size="10.2" fill="#475569">'
            f'Q={csum["metrics"]["vfi_quality_score"]["mean"]:.3f} | S={csum["metrics"]["sharpness"]["mean"]:.1f}</text>'
        )

        # Panel 2: 100% stacked motion bucket bar
        mx0, mw = 464, 348
        cur_x = float(mx0)
        for b in MOTION_BUCKETS:
            frac = float(csum["motion_bucket_ratios"].get(b, 0.0))
            seg_w = frac * mw
            if seg_w > 0.5:
                parts.append(
                    f'<rect x="{cur_x:.1f}" y="{y + 3}" width="{seg_w:.1f}" height="20" fill="{BUCKET_COLORS[b]}"/>'
                )
                if frac >= 0.095:
                    parts.append(
                        f'<text x="{cur_x + seg_w * 0.5:.1f}" y="{y + 17}" text-anchor="middle" '
                        f'font-size="10.5" font-weight="700" fill="#ffffff">{frac * 100:.0f}%</text>'
                    )
                cur_x += seg_w
        parts.append(f'<rect x="{mx0}" y="{y + 3}" width="{mw}" height="20" rx="3" fill="none" stroke="#cbd5e1" stroke-width="0.8"/>')
        he_pct = csum["hard_extreme_ratio"] * 100.0
        ent = csum["motion_bucket_entropy_bits"]
        parts.append(
            f'<text x="{mx0 + mw + 8}" y="{y + 13}" font-size="11" font-weight="700" fill="#0f172a">H+E {he_pct:.1f}%</text>'
        )
        parts.append(
            f'<text x="{mx0 + mw + 8}" y="{y + 24}" font-size="10.2" fill="#64748b">H={ent:.2f}b</text>'
        )

        # Panel 3: 100% stacked stride bar
        sx0, sw = 992, 268
        cur_sx = float(sx0)
        for sk in ("1", "2", "4", "8+"):
            frac = float(csum["stride_bucket_ratios"].get(sk, 0.0))
            seg_w = frac * sw
            if seg_w > 0.5:
                parts.append(
                    f'<rect x="{cur_sx:.1f}" y="{y + 3}" width="{seg_w:.1f}" height="20" fill="{STRIDE_COLORS[sk]}"/>'
                )
                if frac >= 0.11:
                    parts.append(
                        f'<text x="{cur_sx + seg_w * 0.5:.1f}" y="{y + 17}" text-anchor="middle" '
                        f'font-size="10.5" font-weight="700" fill="#ffffff">{frac * 100:.0f}%</text>'
                    )
                cur_sx += seg_w
        parts.append(f'<rect x="{sx0}" y="{y + 3}" width="{sw}" height="20" rx="3" fill="none" stroke="#cbd5e1" stroke-width="0.8"/>')
        st_gt1 = csum["stride_gt1_ratio"] * 100.0
        parts.append(
            f'<text x="{sx0 + sw + 8}" y="{y + 13}" font-size="11" font-weight="700" fill="#0f172a">st&gt;1: {st_gt1:.0f}%</text>'
        )
        parts.append(
            f'<text x="{sx0 + sw + 8}" y="{y + 24}" font-size="10.2" fill="#64748b">{csum["mean_fps"]:.0f} fps</text>'
        )

    # Reference Target row (10 / 30 / 40 / 20) in Panel 2
    ty = top_y + n_rows * row_h + 6
    parts.append(f'<line x1="464" y1="{ty - 6}" x2="948" y2="{ty - 6}" stroke="#cbd5e1" stroke-dasharray="4 3"/>')
    mx0, mw = 464, 348
    cur_x = float(mx0)
    for b, frac in (("easy", 0.10), ("medium", 0.30), ("hard", 0.40), ("extreme", 0.20)):
        seg_w = frac * mw
        parts.append(f'<rect x="{cur_x:.1f}" y="{ty + 2}" width="{seg_w:.1f}" height="18" fill="{BUCKET_COLORS[b]}" opacity="0.72"/>')
        parts.append(
            f'<text x="{cur_x + seg_w * 0.5:.1f}" y="{ty + 15}" text-anchor="middle" '
            f'font-size="10" font-weight="700" fill="#ffffff">{int(frac * 100)}%</text>'
        )
        cur_x += seg_w
    parts.append(
        f'<text x="{mx0 + mw + 8}" y="{ty + 15}" font-size="11" font-weight="700" fill="#334155">Preset Target (60%)</text>'
    )
    parts.append(
        f'<text x="30" y="{ty + 15}" font-size="11" fill="#64748b">Anchor row shaded: {_esc(ref_name)} baseline</text>'
    )
    parts.append(
        f'<text x="992" y="{ty + 15}" font-size="11" fill="#64748b">st=1 uses 65f; st=2 uses 129f; st=4 uses 257f</text>'
    )

    return _svg_wrap(w, h, "\n".join(parts), title="Overview, Motion Buckets, and Strides")


def render_svg_metric_boxplots_vs_ref(
    cohorts: dict[str, list[CuratedWindowRecord]],
    diag: dict,
    colors: dict[str, str],
) -> str:
    order = diag["cohort_order"]
    ref_name = diag["reference_name"]
    deltas = diag["deltas_vs_reference"]
    summaries = diag["cohorts"]

    n_rows = len(order)
    cols = 2
    n_metric_rows = int(math.ceil(len(ALL_COMPARE_METRICS) / float(cols)))
    row_step = 24
    pw = 668
    ph = max(210, 74 + n_rows * row_step + 28)
    w = 14 + cols * pw + (cols - 1) * 16 + 14
    h = 74 + n_metric_rows * ph + (n_metric_rows - 1) * 14 + 18

    guides: dict[str, list[tuple[float, str, str]]] = {
        "sharpness": [(15.0, "min=15", "#dc2626"), (100.0, "sat=100", "#d97706")],
        "blur_ratio": [(0.78, "gate=0.78", "#dc2626"), (0.90, "anneal=0.90", "#059669")],
        "flow_p95_480p": [(8.0, "8", "#64748b"), (20.0, "hard=20", "#f59e0b"), (45.0, "ext=45", "#ef4444")],
        "linear_psnr": [(36.0, "gate=36", "#dc2626")],
    }

    parts: list[str] = []
    parts.append(
        f'<text x="20" y="34" font-size="17" font-weight="700" fill="#0f172a">'
        f'10-Metric Quantile Distribution Comparison vs {_esc(ref_name)} Baseline</text>'
    )
    parts.append(
        '<text x="20" y="54" font-size="12" fill="#475569">'
        'Horizontal whisker = [p10, p90], solid box = IQR [p25, p75], vertical bar = median (p50), white-outlined diamond = mean. '
        f'Shaded band &amp; dashed line mark {_esc(ref_name)} IQR &amp; mean.</text>'
    )

    for m_idx, (attr, label, unit, higher_is_stronger) in enumerate(ALL_COMPARE_METRICS):
        c = m_idx % cols
        r = m_idx // cols
        x0 = 14 + c * (pw + 16)
        y0 = 74 + r * (ph + 14)

        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
        ref_m = summaries[ref_name]["metrics"][attr]
        dir_hint = "↑ higher=stronger" if higher_is_stronger else "↓ lower=harder VFI"
        parts.append(
            f'<text x="{x0 + 14}" y="{y0 + 24}" font-size="13.5" font-weight="700" fill="#0f172a">'
            f'{_esc(label)} <tspan font-weight="500" fill="#64748b">({_esc(unit)}, {dir_hint})</tspan></text>'
        )
        parts.append(
            f'<text x="{x0 + pw - 14}" y="{y0 + 24}" text-anchor="end" font-size="11.5" font-weight="600" fill="#334155">'
            f'{_esc(ref_name)} mean={ref_m["mean"]:.2f} (p50={ref_m["p50"]:.2f})</text>'
        )

        # Compute robust shared x-axis bounds across all cohorts (p10..p90 + mean)
        lows = [summaries[cn]["metrics"][attr]["p10"] for cn in order if summaries[cn]["num_windows"] > 0]
        highs = [
            max(summaries[cn]["metrics"][attr]["p90"], summaries[cn]["metrics"][attr]["mean"])
            for cn in order
            if summaries[cn]["num_windows"] > 0
        ]
        if not lows:
            continue
        lo = min(lows)
        hi = max(highs)
        if attr in ("vfi_quality_score",):
            lo = min(lo, 0.0)
            hi = max(hi, 0.85)
        elif attr == "blur_ratio":
            lo = min(lo, 0.78)
            hi = max(hi, 1.02)
        span = max(hi - lo, 1e-3)
        lo = lo - 0.04 * span
        hi = hi + 0.06 * span
        if attr in ("vfi_quality_score", "sharpness", "flow_p95_480p", "flow_residual_p95", "flow_nonlinearity", "vfi_info_gain", "occlusion_ratio"):
            lo = max(0.0, lo)

        gx = x0 + 150
        gw = 356
        gy_top = y0 + 42
        gh = n_rows * row_step

        def _xmap(v: float) -> float:
            t = min(1.0, max(0.0, (float(v) - lo) / max(hi - lo, 1e-6)))
            return gx + t * gw

        # Grid ticks
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            vx = lo + frac * (hi - lo)
            px = gx + frac * gw
            parts.append(f'<line x1="{px:.1f}" y1="{gy_top}" x2="{px:.1f}" y2="{gy_top + gh}" stroke="#e2e8f0"/>')
            fmt = f"{vx:.2f}" if (hi - lo) < 3.0 else f"{vx:.1f}"
            parts.append(f'<text x="{px:.1f}" y="{gy_top + gh + 16}" text-anchor="middle" font-size="10" fill="#64748b">{fmt}</text>')

        # Reference IQR shading & mean vertical line
        ref_x25 = _xmap(ref_m["p25"])
        ref_x75 = _xmap(ref_m["p75"])
        ref_xm = _xmap(ref_m["mean"])
        if ref_x75 > ref_x25:
            parts.append(
                f'<rect x="{ref_x25:.1f}" y="{gy_top}" width="{ref_x75 - ref_x25:.1f}" height="{gh}" '
                'fill="#94a3b8" opacity="0.16"/>'
            )
        parts.append(
            f'<line x1="{ref_xm:.1f}" y1="{gy_top}" x2="{ref_xm:.1f}" y2="{gy_top + gh}" '
            'stroke="#0f172a" stroke-width="1.4" stroke-dasharray="4 3" opacity="0.85"/>'
        )

        # Optional curation threshold guides
        for g_val, g_lbl, g_col in guides.get(attr, []):
            if lo <= g_val <= hi:
                tx = _xmap(g_val)
                parts.append(
                    f'<line x1="{tx:.1f}" y1="{gy_top}" x2="{tx:.1f}" y2="{gy_top + gh}" '
                    f'stroke="{g_col}" stroke-width="1.1" stroke-dasharray="2 3" opacity="0.85"/>'
                )
                parts.append(
                    f'<text x="{tx + 2:.1f}" y="{gy_top - 4}" font-size="9.2" font-weight="700" fill="{g_col}">{_esc(g_lbl)}</text>'
                )

        # Cohort horizontal boxplots
        for r_i, cname in enumerate(order):
            ms = summaries[cname]["metrics"][attr]
            col = colors[cname]
            cy = gy_top + r_i * row_step + row_step * 0.5
            is_ref = cname == ref_name
            if is_ref:
                parts.append(f'<rect x="{x0 + 8}" y="{cy - 10:.1f}" width="{pw - 16}" height="20" rx="4" fill="#e2e8f0" opacity="0.45"/>')

            lbl = cname if len(cname) <= 17 else (cname[:15] + "..")
            parts.append(f'<circle cx="{x0 + 18}" cy="{cy:.1f}" r="3.8" fill="{col}"/>')
            parts.append(
                f'<text x="{x0 + 27}" y="{cy + 4:.1f}" font-size="11.2" font-weight="{"700" if is_ref else "600"}" fill="#1e293b">{_esc(lbl)}</text>'
            )

            x10, x25, x50, x75, x90, xm = (
                _xmap(ms["p10"]),
                _xmap(ms["p25"]),
                _xmap(ms["p50"]),
                _xmap(ms["p75"]),
                _xmap(ms["p90"]),
                _xmap(ms["mean"]),
            )
            # p10-p90 whisker
            parts.append(f'<line x1="{x10:.1f}" y1="{cy:.1f}" x2="{x90:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="1.8" opacity="0.8"/>')
            parts.append(f'<line x1="{x10:.1f}" y1="{cy - 4:.1f}" x2="{x10:.1f}" y2="{cy + 4:.1f}" stroke="{col}" stroke-width="1.5"/>')
            parts.append(f'<line x1="{x90:.1f}" y1="{cy - 4:.1f}" x2="{x90:.1f}" y2="{cy + 4:.1f}" stroke="{col}" stroke-width="1.5"/>')
            # p25-p75 IQR box
            bw = max(2.0, x75 - x25)
            parts.append(
                f'<rect x="{x25:.1f}" y="{cy - 6:.1f}" width="{bw:.1f}" height="12" rx="2.5" '
                f'fill="{col}" opacity="{"0.45" if is_ref else "0.34"}" stroke="{col}" stroke-width="1.4"/>'
            )
            # p50 median line
            parts.append(f'<line x1="{x50:.1f}" y1="{cy - 6.5:.1f}" x2="{x50:.1f}" y2="{cy + 6.5:.1f}" stroke="{col}" stroke-width="2.4"/>')
            # mean diamond
            d = 4.6
            parts.append(
                f'<polygon points="{xm:.1f},{cy - d:.1f} {xm + d:.1f},{cy:.1f} {xm:.1f},{cy + d:.1f} {xm - d:.1f},{cy:.1f}" '
                f'fill="{col}" stroke="#ffffff" stroke-width="1.2"/>'
            )

            # Right numeric summary & delta vs reference
            val_fmt = f"{ms['mean']:.3f}" if (hi - lo) < 2.0 else f"{ms['mean']:.1f}"
            if is_ref:
                parts.append(
                    f'<text x="{gx + gw + 10}" y="{cy + 4:.1f}" font-size="10.8" font-weight="700" fill="#0f172a">{val_fmt} (ref)</text>'
                )
            else:
                dp = deltas[cname][attr]["delta_pct"]
                good = (dp >= 0) if higher_is_stronger else (dp <= 0)
                if abs(dp) < 3.0:
                    dcol = "#64748b"
                else:
                    dcol = "#059669" if good else "#dc2626"
                sign = "+" if dp >= 0 else ""
                parts.append(
                    f'<text x="{gx + gw + 10}" y="{cy + 4:.1f}" font-size="10.8" font-weight="600" fill="#1e293b">'
                    f'{val_fmt} <tspan fill="{dcol}" font-weight="700">({sign}{dp:.1f}%)</tspan></text>'
                )

    return _svg_wrap(w, h, "\n".join(parts), title="10-Metric Boxplots vs Reference")


def _diverging_heat_color(pct: float, higher_is_good: bool = True) -> tuple[str, str]:
    eff = float(pct) if higher_is_good else -float(pct)
    t = max(-1.0, min(1.0, eff / 55.0))
    if abs(t) < 0.06:
        return "#f1f5f9", "#334155"
    if t > 0:
        # White -> Emerald
        r = int(round(241 - t * (241 - 16)))
        g = int(round(248 - t * (248 - 185)))
        b = int(round(245 - t * (245 - 129)))
    else:
        a = -t
        # White -> Rose
        r = int(round(253 - a * (253 - 225)))
        g = int(round(242 - a * (242 - 29)))
        b = int(round(244 - a * (244 - 72)))
    txt = "#ffffff" if abs(t) >= 0.58 else "#0f172a"
    return f"#{r:02x}{g:02x}{b:02x}", txt


def render_svg_qvfi_decomposition_and_heatmap(diag: dict, colors: dict[str, str]) -> str:
    order = diag["cohort_order"]
    cohorts = diag["cohorts"]
    ref_name = diag["reference_name"]
    deltas = diag["deltas_vs_reference"]

    n_rows = len(order)
    row_h = 40
    top_y = 104
    w = 1380
    h = max(410, top_y + n_rows * row_h + 62)
    parts: list[str] = []

    # Left panel: Exact Q_VFI stacked component breakdown
    parts.append(f'<rect x="14" y="14" width="596" height="{h - 28}" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="30" y="42" font-size="15.5" font-weight="700" fill="#0f172a">3. Exact Q_VFI Component Decomposition</text>')
    parts.append('<text x="30" y="60" font-size="11.2" fill="#475569">Shows which sub-term(s) lift or depress each dataset\'s composite score</text>')

    # Legend (2 rows x 3 cols)
    for i, (_, lbl, col, _) in enumerate(QVFI_COMPONENTS):
        lx = 30 + (i % 3) * 188
        ly = 72 + (i // 3) * 16
        parts.append(f'<rect x="{lx}" y="{ly}" width="11" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 15}" y="{ly + 9}" font-size="10.5" font-weight="600" fill="#334155">{_esc(lbl)}</text>')

    bx0 = 166
    bw_max = 360
    max_q = max([cohorts[c]["qvfi_breakdown"]["recomputed_q_mean"] for c in order] + [0.68]) * 1.12
    max_q = min(1.0, max(0.65, max_q))

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        qv = frac * max_q
        px = bx0 + frac * bw_max
        parts.append(f'<line x1="{px:.1f}" y1="{top_y - 4}" x2="{px:.1f}" y2="{top_y + n_rows * row_h}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{px:.1f}" y="{top_y + n_rows * row_h + 16}" text-anchor="middle" font-size="10.2" fill="#64748b">{qv:.2f}</text>')

    ref_rq = cohorts[ref_name]["qvfi_breakdown"]["recomputed_q_mean"]
    ref_rx = bx0 + (ref_rq / max_q) * bw_max

    for idx, cname in enumerate(order):
        bd = cohorts[cname]["qvfi_breakdown"]
        y = top_y + idx * row_h
        is_ref = cname == ref_name
        if is_ref:
            parts.append(f'<rect x="22" y="{y - 3}" width="580" height="{row_h - 4}" rx="5" fill="#e2e8f0" opacity="0.48"/>')
        lbl = cname if len(cname) <= 16 else (cname[:14] + "..")
        parts.append(f'<circle cx="34" cy="{y + 15}" r="4.2" fill="{colors[cname]}"/>')
        parts.append(f'<text x="44" y="{y + 19}" font-size="11.8" font-weight="{"700" if is_ref else "600"}" fill="#0f172a">{_esc(lbl)}</text>')

        cx = float(bx0)
        for comp_k, _, comp_col, _ in QVFI_COMPONENTS:
            val = float(bd[comp_k])
            sw = (val / max_q) * bw_max
            if sw > 0.5:
                parts.append(f'<rect x="{cx:.1f}" y="{y + 4}" width="{sw:.1f}" height="22" fill="{comp_col}"/>')
                if sw >= 28.0:
                    parts.append(
                        f'<text x="{cx + sw * 0.5:.1f}" y="{y + 19}" text-anchor="middle" '
                        f'font-size="9.5" font-weight="700" fill="#ffffff">{val:.2f}</text>'
                    )
                cx += sw
        parts.append(
            f'<text x="{cx + 6:.1f}" y="{y + 19}" font-size="11.5" font-weight="700" fill="#0f172a">{bd["recomputed_q_mean"]:.3f}</text>'
        )

    parts.append(
        f'<line x1="{ref_rx:.1f}" y1="{top_y - 6}" x2="{ref_rx:.1f}" y2="{top_y + n_rows * row_h}" '
        'stroke="#0f172a" stroke-width="1.6" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'<text x="30" y="{h - 24}" font-size="10.8" fill="#64748b">'
        f'Dashed vertical line marks {_esc(ref_name)} recomputed Q_VFI ({ref_rq:.3f}).</text>'
    )

    # Right panel: Relative Delta Heatmap (% vs reference)
    parts.append(f'<rect x="624" y="14" width="742" height="{h - 28}" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append(
        f'<text x="640" y="42" font-size="15.5" font-weight="700" fill="#0f172a">'
        f'4. Relative Metric Shift Heatmap (%Δ vs {_esc(ref_name)})</text>'
    )
    parts.append(
        '<text x="640" y="60" font-size="11.2" fill="#475569">'
        'Green = stronger VFI signal / sharper / higher foreground complexity than baseline; Red = weaker (clamped ±55%)</text>'
    )

    hm_cols: tuple[tuple[str, str, bool], ...] = (
        ("vfi_quality_score", "Q_VFI", True),
        ("sharpness", "Sharp", True),
        ("blur_ratio", "Blur", True),
        ("flow_p95_480p", "Flow", True),
        ("flow_residual_p95", "FgRes", True),
        ("camera_pan_strip_ratio", "Fg/Raw", True),
        ("flow_nonlinearity", "NonLin", True),
        ("occlusion_ratio", "Occ", True),
        ("vfi_info_gain", "Gain", True),
        ("hard_extreme_ratio", "H+E%", True),
        ("anneal_20k_vs_ref_p70_elig_pct", "Ann20k", True),
    )

    hx0 = 768
    cell_w = 52
    cell_h = row_h - 6
    for c_i, (_, clbl, _) in enumerate(hm_cols):
        cx = hx0 + c_i * cell_w + cell_w * 0.5
        parts.append(f'<text x="{cx:.1f}" y="{top_y - 10}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#334155">{_esc(clbl)}</text>')

    for idx, cname in enumerate(order):
        y = top_y + idx * row_h
        is_ref = cname == ref_name
        lbl = cname if len(cname) <= 17 else (cname[:15] + "..")
        parts.append(f'<circle cx="640" cy="{y + 15}" r="4.0" fill="{colors[cname]}"/>')
        parts.append(f'<text x="650" y="{y + 19}" font-size="11.2" font-weight="{"700" if is_ref else "600"}" fill="#0f172a">{_esc(lbl)}</text>')

        for c_i, (attr, _, higher_good) in enumerate(hm_cols):
            cx = hx0 + c_i * cell_w
            if is_ref:
                val = deltas[cname][attr]["ref_mean"]
                if attr in ("hard_extreme_ratio",):
                    txt_val = f"{val * 100:.0f}%"
                elif attr == "anneal_20k_vs_ref_p70_elig_pct":
                    txt_val = f"{val:.0f}%"
                elif abs(val) >= 10.0:
                    txt_val = f"{val:.1f}"
                else:
                    txt_val = f"{val:.2f}"
                parts.append(
                    f'<rect x="{cx + 1.5:.1f}" y="{y + 1}" width="{cell_w - 3:.1f}" height="{cell_h}" rx="4" fill="#1e293b"/>'
                )
                parts.append(
                    f'<text x="{cx + cell_w * 0.5:.1f}" y="{y + 21}" text-anchor="middle" '
                    f'font-size="10.2" font-weight="700" fill="#f8fafc">{_esc(txt_val)}</text>'
                )
            else:
                dp = deltas[cname][attr]["delta_pct"]
                bg, fg = _diverging_heat_color(dp, higher_is_good=higher_good)
                sign = "+" if dp >= 0 else ""
                txt_val = f"{sign}{dp:.0f}%" if abs(dp) >= 10.0 else f"{sign}{dp:.1f}%"
                parts.append(
                    f'<rect x="{cx + 1.5:.1f}" y="{y + 1}" width="{cell_w - 3:.1f}" height="{cell_h}" rx="4" fill="{bg}" stroke="#e2e8f0" stroke-width="0.6"/>'
                )
                parts.append(
                    f'<text x="{cx + cell_w * 0.5:.1f}" y="{y + 21}" text-anchor="middle" '
                    f'font-size="10.2" font-weight="700" fill="{fg}">{_esc(txt_val)}</text>'
                )

    parts.append(
        f'<text x="640" y="{h - 24}" font-size="10.2" fill="#64748b">'
        'Top dark row = baseline absolute values; Fg/Raw = fg_res / raw_flow; Ann20k = % passing blur&gt;=0.90 + non-easy + sharp&gt;=ref_p70.</text>'
    )
    return _svg_wrap(w, h, "\n".join(parts), title="Q_VFI Decomposition and Delta Heatmap")


def render_svg_motion_physics_and_strides(
    cohorts: dict[str, list[CuratedWindowRecord]],
    diag: dict,
    colors: dict[str, str],
    seed: int = 42,
) -> str:
    order = diag["cohort_order"]
    pooled = diag.get("pooled_name")
    ref_name = diag["reference_name"]
    summaries = diag["cohorts"]
    plot_names = [c for c in order if c != pooled]

    w, h = 1380, 495
    parts: list[str] = []

    # Shared legend strip at top
    lx = 24
    for cname in plot_names:
        parts.append(f'<circle cx="{lx}" cy="24" r="5" fill="{colors[cname]}"/>')
        parts.append(f'<text x="{lx + 9}" y="28" font-size="11.5" font-weight="700" fill="#1e293b">{_esc(cname)}</text>')
        lx += max(98, len(cname) * 7 + 34)

    # Subsample lightweight scatter points per cohort
    sampled: dict[str, list[CuratedWindowRecord]] = {}
    for idx_c, cname in enumerate(plot_names):
        recs = cohorts[cname]
        s_idx = _subsample_indices(len(recs), max_pts=280, seed=seed + idx_c * 17)
        sampled[cname] = [recs[i] for i in s_idx]

    # ---- Panel 1: Raw Flow vs Foreground Residual ----
    parts.append('<rect x="14" y="42" width="442" height="438" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="30" y="68" font-size="14.5" font-weight="700" fill="#0f172a">5. Camera Pan Decoupling (Centroids)</text>')
    parts.append('<text x="30" y="85" font-size="10.8" fill="#64748b">Closer to y=x = richer foreground motion; lower = global pan</text>')

    gx1, gy1, gw1, gh1 = 68, 102, 366, 316
    all_raw = [r.flow_p95_480p for recs in sampled.values() for r in recs]
    all_res = [r.flow_residual_p95 for recs in sampled.values() for r in recs]
    lim1 = max(
        float(np.quantile(all_raw, 0.98)) if all_raw else 55.0,
        float(np.quantile(all_res, 0.98)) if all_res else 45.0,
        50.0,
    )
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = gx1 + frac * gw1
        py = gy1 + gh1 - frac * gh1
        parts.append(f'<line x1="{gx1}" y1="{py:.1f}" x2="{gx1 + gw1}" y2="{py:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{gy1}" x2="{px:.1f}" y2="{gy1 + gh1}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{gx1 - 6}" y="{py + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{frac * lim1:.0f}</text>')
        parts.append(f'<text x="{px:.1f}" y="{gy1 + gh1 + 15}" text-anchor="middle" font-size="10" fill="#64748b">{frac * lim1:.0f}</text>')

    # y=x and y=0.5x guides
    parts.append(f'<line x1="{gx1}" y1="{gy1 + gh1}" x2="{gx1 + gw1}" y2="{gy1}" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="5 3"/>')
    parts.append(f'<line x1="{gx1}" y1="{gy1 + gh1}" x2="{gx1 + gw1}" y2="{gy1 + gh1 * 0.5:.1f}" stroke="#cbd5e1" stroke-width="1.1" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{gx1 + gw1 - 6}" y="{gy1 + 14}" text-anchor="end" font-size="9.5" fill="#64748b">y = x</text>')
    parts.append(f'<text x="{gx1 + gw1 - 6}" y="{gy1 + gh1 * 0.5 + 12:.1f}" text-anchor="end" font-size="9.5" fill="#94a3b8">y = 0.5x</text>')

    for cname in plot_names:
        col = colors[cname]
        for r in sampled[cname]:
            cx = gx1 + min(1.0, max(0.0, r.flow_p95_480p / lim1)) * gw1
            cy = gy1 + gh1 - min(1.0, max(0.0, r.flow_residual_p95 / lim1)) * gh1
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.8" fill="{col}" opacity="0.22"/>')

    for cname in plot_names:
        col = colors[cname]
        mx = summaries[cname]["metrics"]["flow_p95_480p"]["mean"]
        my = summaries[cname]["metrics"]["flow_residual_p95"]["mean"]
        cx = gx1 + min(1.0, max(0.0, mx / lim1)) * gw1
        cy = gy1 + gh1 - min(1.0, max(0.0, my / lim1)) * gh1
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.2" fill="{col}" stroke="#ffffff" stroke-width="2.2"/>')
        lbl = cname if len(cname) <= 12 else cname[:10]
        if cx > gx1 + gw1 - 75:
            parts.append(
                f'<text x="{cx - 9:.1f}" y="{cy + 4:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="{col}">{_esc(lbl)}</text>'
            )
        else:
            parts.append(
                f'<text x="{cx + 9:.1f}" y="{cy + 4:.1f}" font-size="10" font-weight="700" fill="{col}">{_esc(lbl)}</text>'
            )

    parts.append(f'<text x="{gx1 + gw1 * 0.5:.1f}" y="460" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Raw flow_p95_480p (px)</text>')
    parts.append(f'<text x="26" y="{gy1 + gh1 * 0.5:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 26 {gy1 + gh1 * 0.5:.1f})">Fg flow_residual_p95 (px)</text>')

    # ---- Panel 2: Fg Residual vs Non-Linearity ----
    parts.append('<rect x="468" y="42" width="442" height="438" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="484" y="68" font-size="14.5" font-weight="700" fill="#0f172a">6. Foreground Complexity Regime</text>')
    parts.append('<text x="484" y="85" font-size="10.8" fill="#64748b">Upper-right = non-linear, accelerating foreground VFI motion</text>')

    gx2, gy2, gw2, gh2 = 524, 102, 364, 316
    all_nl = [r.flow_nonlinearity for recs in sampled.values() for r in recs]
    xlim2 = max(float(np.quantile(all_res, 0.98)) if all_res else 42.0, 36.0)
    ylim2 = max(float(np.quantile(all_nl, 0.98)) if all_nl else 0.85, 0.70)

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = gx2 + frac * gw2
        py = gy2 + gh2 - frac * gh2
        parts.append(f'<line x1="{gx2}" y1="{py:.1f}" x2="{gx2 + gw2}" y2="{py:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{gy2}" x2="{px:.1f}" y2="{gy2 + gh2}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{gx2 - 6}" y="{py + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{frac * ylim2:.2f}</text>')
        parts.append(f'<text x="{px:.1f}" y="{gy2 + gh2 + 15}" text-anchor="middle" font-size="10" fill="#64748b">{frac * xlim2:.0f}</text>')

    for cname in plot_names:
        col = colors[cname]
        for r in sampled[cname]:
            cx = gx2 + min(1.0, max(0.0, r.flow_residual_p95 / xlim2)) * gw2
            cy = gy2 + gh2 - min(1.0, max(0.0, r.flow_nonlinearity / ylim2)) * gh2
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="1.8" fill="{col}" opacity="0.22"/>')

    for cname in plot_names:
        col = colors[cname]
        mx = summaries[cname]["metrics"]["flow_residual_p95"]["mean"]
        my = summaries[cname]["metrics"]["flow_nonlinearity"]["mean"]
        cx = gx2 + min(1.0, max(0.0, mx / xlim2)) * gw2
        cy = gy2 + gh2 - min(1.0, max(0.0, my / ylim2)) * gh2
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.2" fill="{col}" stroke="#ffffff" stroke-width="2.2"/>')
        lbl = cname if len(cname) <= 12 else cname[:10]
        if cx > gx2 + gw2 - 75:
            parts.append(
                f'<text x="{cx - 9:.1f}" y="{cy + 4:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="{col}">{_esc(lbl)}</text>'
            )
        else:
            parts.append(
                f'<text x="{cx + 9:.1f}" y="{cy + 4:.1f}" font-size="10" font-weight="700" fill="{col}">{_esc(lbl)}</text>'
            )

    parts.append(f'<text x="{gx2 + gw2 * 0.5:.1f}" y="460" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">Foreground flow_residual_p95 (px)</text>')
    parts.append(f'<text x="480" y="{gy2 + gh2 * 0.5:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 480 {gy2 + gh2 * 0.5:.1f})">Lagrangian flow_nonlinearity</text>')

    # ---- Panel 3: Per-Stride Q_VFI Effect ----
    parts.append('<rect x="922" y="42" width="444" height="438" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="938" y="68" font-size="14.5" font-weight="700" fill="#0f172a">7. Temporal Stride Effect on Q_VFI</text>')
    parts.append('<text x="938" y="85" font-size="10.8" fill="#64748b">Compares mean Q_VFI across st=1 / st=2 / st=4 per dataset</text>')

    gx3, gy3, gw3, gh3 = 974, 114, 374, 286
    strides_show = ("1", "2", "4")
    # Mini legend
    slx = 974
    for sk, slbl in (("1", "st=1"), ("2", "st=2"), ("4", "st=4")):
        parts.append(f'<rect x="{slx}" y="94" width="11" height="10" rx="2" fill="{STRIDE_COLORS[sk]}"/>')
        parts.append(f'<text x="{slx + 15}" y="103" font-size="10.5" font-weight="600" fill="#334155">{slbl}</text>')
        slx += 58

    hfr_names = [c for c in plot_names if c != ref_name]
    if not hfr_names:
        hfr_names = list(plot_names)
    ref_q = summaries[ref_name]["metrics"]["vfi_quality_score"]["mean"]
    all_sq = [
        summaries[c]["per_stride_summary"][sk]["q_mean"]
        for c in hfr_names
        for sk in strides_show
        if sk in summaries[c]["per_stride_summary"]
    ]
    y_max3 = max(all_sq + [ref_q, 0.65]) * 1.15
    y_max3 = min(1.0, max(0.5, y_max3))

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        qv = frac * y_max3
        py = gy3 + gh3 - frac * gh3
        parts.append(f'<line x1="{gx3}" y1="{py:.1f}" x2="{gx3 + gw3}" y2="{py:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{gx3 - 6}" y="{py + 4:.1f}" text-anchor="end" font-size="10" fill="#64748b">{qv:.2f}</text>')

    # Reference Q_VFI horizontal dashed line
    ref_py = gy3 + gh3 - min(1.0, ref_q / y_max3) * gh3
    parts.append(f'<line x1="{gx3}" y1="{ref_py:.1f}" x2="{gx3 + gw3}" y2="{ref_py:.1f}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="5 3"/>')
    parts.append(
        f'<text x="{gx3 + gw3 - 2}" y="{ref_py - 5:.1f}" text-anchor="end" font-size="9.8" font-weight="700" fill="#0f172a">'
        f'{_esc(ref_name)} Q={ref_q:.3f}</text>'
    )

    grp_w = gw3 / max(len(hfr_names), 1)
    bw = min(18.0, (grp_w - 14.0) / 3.0)
    for g_i, cname in enumerate(hfr_names):
        ps = summaries[cname]["per_stride_summary"]
        g_cx = gx3 + (g_i + 0.5) * grp_w
        short_c = cname.replace("x4k1000fps_train", "x4k_train").replace("sportsslomo", "sports")
        short_c = short_c if len(short_c) <= 11 else short_c[:10]
        parts.append(
            f'<text x="{g_cx:.1f}" y="{gy3 + gh3 + 18}" text-anchor="middle" font-size="10.2" font-weight="700" fill="{colors[cname]}">{_esc(short_c)}</text>'
        )
        bar_start = g_cx - (3 * bw + 6) * 0.5
        for s_i, sk in enumerate(strides_show):
            bx = bar_start + s_i * (bw + 3)
            if sk in ps:
                qv = float(ps[sk]["q_mean"])
                bh = min(1.0, max(0.0, qv / y_max3)) * gh3
                by = gy3 + gh3 - bh
                parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2.5" fill="{STRIDE_COLORS[sk]}"/>')
                parts.append(
                    f'<text x="{bx + bw * 0.5:.1f}" y="{by - 3:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e293b">{qv:.2f}</text>'
                )
            else:
                parts.append(
                    f'<text x="{bx + bw * 0.5:.1f}" y="{gy3 + gh3 - 4:.1f}" text-anchor="middle" font-size="8.5" fill="#cbd5e1">-</text>'
                )

    parts.append(f'<text x="{gx3 + gw3 * 0.5:.1f}" y="460" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">External HFR Dataset (bars = st 1 / 2 / 4)</text>')

    return _svg_wrap(w, h, "\n".join(parts), title="Motion Physics and Stride Effects")


def _maybe_render_matplotlib_pngs(
    output_dir: str,
    cohorts: dict[str, list[CuratedWindowRecord]],
    diag: dict,
    colors: dict[str, str],
) -> list[str]:
    """Optional high-DPI `.png` figures when `matplotlib` is installed in the environment."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    saved: list[str] = []
    order = diag["cohort_order"]
    ref_name = diag["reference_name"]
    summaries = diag["cohorts"]

    # 1. 2x5 Metric Boxplot PNG
    fig, axes = plt.subplots(2, 5, figsize=(21, 8.8), dpi=200)
    y_pos = np.arange(len(order))
    for ax, (attr, label, unit, _) in zip(axes.flat, ALL_COMPARE_METRICS):
        ref_m = summaries[ref_name]["metrics"][attr]
        ax.axvspan(ref_m["p25"], ref_m["p75"], color="#94a3b8", alpha=0.18, zorder=0)
        ax.axvline(ref_m["mean"], color="#0f172a", linestyle="--", linewidth=1.2, zorder=1)
        for i, cname in enumerate(order):
            ms = summaries[cname]["metrics"][attr]
            col = colors[cname]
            ax.plot([ms["p10"], ms["p90"]], [i, i], color=col, linewidth=1.6, alpha=0.8)
            ax.barh(i, max(1e-6, ms["p75"] - ms["p25"]), left=ms["p25"], height=0.45, color=col, alpha=0.35, edgecolor=col)
            ax.plot([ms["p50"], ms["p50"]], [i - 0.24, i + 0.24], color=col, linewidth=2.0)
            ax.scatter([ms["mean"]], [i], marker="D", s=26, color=col, edgecolor="white", linewidth=0.8, zorder=4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(order, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{label} ({unit})", fontsize=9.5, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"Multi-Dataset 6D Metric Quantiles vs {ref_name} (p10-p90 whisker, IQR box, p50 bar, mean diamond)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    p_box = os.path.join(output_dir, "02_metric_boxplots_vs_main100k.png")
    fig.savefig(p_box, dpi=220)
    plt.close(fig)
    saved.append(p_box)

    # 2. Q_VFI Decomposition stacked bar PNG
    fig, ax = plt.subplots(figsize=(11, max(4.2, 0.65 * len(order) + 1.5)), dpi=200)
    left = np.zeros(len(order), dtype=np.float64)
    for comp_k, comp_lbl, comp_col, _ in QVFI_COMPONENTS:
        vals = np.asarray([summaries[c]["qvfi_breakdown"][comp_k] for c in order], dtype=np.float64)
        ax.barh(y_pos, vals, left=left, height=0.58, color=comp_col, label=comp_lbl)
        left += vals
    ref_rq = summaries[ref_name]["qvfi_breakdown"]["recomputed_q_mean"]
    ax.axvline(ref_rq, color="#0f172a", linestyle="--", linewidth=1.4, label=f"{ref_name} Q={ref_rq:.3f}")
    for i, tot in enumerate(left):
        ax.text(tot + 0.008, i, f"{tot:.3f}", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.0, min(1.0, max(float(left.max()) * 1.15, 0.65)))
    ax.set_xlabel("Weighted Q_VFI Contribution")
    ax.set_title(f"Exact Q_VFI Component Decomposition vs {ref_name}", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    p_decomp = os.path.join(output_dir, "03_qvfi_decomposition.png")
    fig.savefig(p_decomp, dpi=220)
    plt.close(fig)
    saved.append(p_decomp)
    return saved


# ======================================================================================
# Strict Multi-Source Media Decoding & Stratified Sample Selection
# ======================================================================================
def _resolve_media_path_strict(
    rec: CuratedWindowRecord,
    default_root: str,
    source_map: dict[str, str],
    basename_cache: dict[str, dict[str, str]],
    allow_walk_fallback: bool = True,
) -> Optional[str]:
    """
    Strictly resolve media within the record's own `source_dataset` root (no cross-dataset fallback).
    Supports both `video` files and `frame_dir` directories (including `path == "."`).
    """
    ds_key = (rec.source_dataset or "").strip().lower()
    if source_map:
        if ds_key in source_map:
            root = source_map[ds_key]
        elif ds_key in OPENVID_SOURCE_KEYS:
            root = source_map.get("openvidhd") or default_root
        else:
            return None
    else:
        root = default_root

    if not root or not os.path.exists(root):
        return None

    rel_p = (rec.path or "").strip()
    if os.path.isabs(rel_p) and os.path.exists(rel_p):
        return rel_p
    if rel_p in ("", ".", "./"):
        return root if os.path.isdir(root) else None

    direct = os.path.normpath(os.path.join(root, rel_p))
    if os.path.exists(direct):
        return direct

    if rec.media_type == "video":
        if root in basename_cache:
            return basename_cache[root].get(os.path.basename(rel_p))
        if allow_walk_fallback and ds_key in OPENVID_SOURCE_KEYS:
            basename_cache[root] = build_basename_map(root)
            return basename_cache[root].get(os.path.basename(rel_p))
    return None


def _load_window_frames_with_meta(
    rec: CuratedWindowRecord,
    default_root: str,
    source_map: dict[str, str],
    basename_cache: dict[str, dict[str, str]],
    target_h: int,
    target_w: int,
    local_indices: Optional[list[int]] = None,
    allow_walk_fallback: bool = True,
) -> Optional[tuple[dict[int, np.ndarray], tuple[int, int]]]:
    """
    Decode selected frames for `rec`, returning `(frames_by_local_idx, (orig_w, orig_h))`
    cropped/resized to `(target_h, target_w)` with exact 480x832 center-crop aspect ratio.
    """
    abs_path = _resolve_media_path_strict(
        rec, default_root, source_map, basename_cache, allow_walk_fallback=allow_walk_fallback
    )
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
    stride = max(1, int(rec.sample_stride))
    abs_indices = [int(rec.start_frame) + int(i) * stride for i in want_local]

    if rec.media_type == "frame_dir" and os.path.isdir(abs_path):
        files = sorted(f for f in os.listdir(abs_path) if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
        if not files or max(abs_indices) >= len(files):
            return None
        out: dict[int, np.ndarray] = {}
        orig_wh = (0, 0)
        for loc_i, abs_i in zip(want_local, abs_indices):
            if 0 <= abs_i < len(files):
                with Image.open(os.path.join(abs_path, files[abs_i])) as im:
                    rgb = im.convert("RGB")
                    if orig_wh == (0, 0):
                        orig_wh = (rgb.width, rgb.height)
                    out[loc_i] = fast_crop_and_resize_frame(np.asarray(rgb), target_h, target_w, has_cv2)
        return (out, orig_wh) if len(out) == len(want_local) else None

    # Video file: fast decord random-access first, fallback to FFmpeg passthrough sequential reader
    try:
        import decord

        vr = decord.VideoReader(abs_path, num_threads=1)
        total = len(vr)
        if total <= 0 or max(abs_indices) >= total:
            del vr
            raise IndexError(f"decord frame count {total} <= max requested index {max(abs_indices)}")
        batch = vr.get_batch(abs_indices).asnumpy()
        del vr
        orig_wh = (int(batch.shape[2]), int(batch.shape[1]))
        out = {
            loc_i: fast_crop_and_resize_frame(batch[j], target_h, target_w, has_cv2)
            for j, loc_i in enumerate(want_local)
        }
        return out, orig_wh
    except Exception:
        try:
            reader = open_ffmpeg_passthrough_reader(abs_path)
            try:
                need_set = set(abs_indices)
                max_need = max(need_set)
                raw_by_abs: dict[int, np.ndarray] = {}
                orig_wh = (0, 0)
                for idx, frm in enumerate(reader):
                    if idx in need_set:
                        arr = np.asarray(frm)
                        if orig_wh == (0, 0) and arr.ndim >= 2:
                            orig_wh = (int(arr.shape[1]), int(arr.shape[0]))
                        raw_by_abs[idx] = fast_crop_and_resize_frame(arr, target_h, target_w, has_cv2)
                    if idx >= max_need:
                        break
                if not all(a in raw_by_abs for a in abs_indices):
                    return None
                return {loc_i: raw_by_abs[a] for loc_i, a in zip(want_local, abs_indices)}, orig_wh
            finally:
                reader.close()
        except Exception:
            return None


def _build_stratified_candidate_queue(
    records: list[CuratedWindowRecord],
    target_count: int,
) -> list[tuple[str, str, CuratedWindowRecord]]:
    """
    Build an ordered candidate queue `(bucket, rank_tag, record)` covering all 4 motion buckets
    (`extreme`, `hard`, `medium`, `easy`) with diverse `source_video_id` and `sample_stride`,
    mixing High-Q (`TOP`), Typical (`MED`), and Lower-tail (`LOW`) representatives so visual
    inspection is honest rather than cherry-picked.
    """
    if not records or target_count <= 0:
        return []

    by_bkt: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
    for r in records:
        by_bkt[r.motion_bucket].append(r)
    for b in by_bkt:
        by_bkt[b].sort(key=lambda r: (r.vfi_quality_score, r.flow_residual_p95, r.clip_id), reverse=True)

    bucket_order = ("extreme", "hard", "medium", "easy")
    active_buckets = [b for b in bucket_order if by_bkt.get(b)]
    if not active_buckets:
        return []

    # Distribute target_count slots across active buckets (prioritizing extreme/hard/medium/easy)
    per_bkt_quota: dict[str, int] = {b: 0 for b in active_buckets}
    for i in range(target_count):
        b = active_buckets[i % len(active_buckets)]
        if per_bkt_quota[b] < len(by_bkt[b]):
            per_bkt_quota[b] += 1

    # Round-robin pick primary ranked slots (trying distinct source_video_id & distinct strides)
    used_clip_ids: set[str] = set()
    used_video_ids: set[str] = set()
    used_strides_by_bkt: dict[str, set[int]] = defaultdict(set)
    primary_queue: list[tuple[str, str, CuratedWindowRecord]] = []

    def _pick_near_quantile(
        pool: list[CuratedWindowRecord],
        q_pos: float,
        bkt_name: str,
        prefer_new_stride: bool,
    ) -> Optional[CuratedWindowRecord]:
        n_p = len(pool)
        if n_p == 0:
            return None
        center = min(n_p - 1, max(0, int(round(q_pos * (n_p - 1)))))
        # Search outward from `center` for best unused candidate
        order_idx = sorted(range(n_p), key=lambda idx: (abs(idx - center), idx))
        best_vid_and_stride = None
        best_vid_only = None
        best_any = None
        for idx in order_idx:
            cand = pool[idx]
            if cand.clip_id in used_clip_ids:
                continue
            if best_any is None:
                best_any = cand
            if cand.source_video_id not in used_video_ids:
                if best_vid_only is None:
                    best_vid_only = cand
                if prefer_new_stride and int(cand.sample_stride) not in used_strides_by_bkt[bkt_name]:
                    best_vid_and_stride = cand
                    break
                if not prefer_new_stride:
                    break
        chosen = best_vid_and_stride or best_vid_only or best_any
        if chosen is not None:
            used_clip_ids.add(chosen.clip_id)
            used_video_ids.add(chosen.source_video_id)
            used_strides_by_bkt[bkt_name].add(int(chosen.sample_stride))
        return chosen

    for b in active_buckets:
        q = per_bkt_quota[b]
        if q <= 0:
            continue
        if q == 1:
            slot_specs = [(0.15, "TOP")]
        elif q == 2:
            slot_specs = [(0.05, "TOP"), (0.55, "MED")]
        elif q == 3:
            slot_specs = [(0.02, "TOP"), (0.50, "MED"), (0.88, "LOW")]
        else:
            qs = np.linspace(0.0, 0.90, num=q).tolist()
            slot_specs = [
                (qv, "TOP" if i == 0 else ("LOW" if i == q - 1 else f"Q{int(round((1.0 - qv) * 100))}"))
                for i, qv in enumerate(qs)
            ]
        for s_i, (q_pos, rtag) in enumerate(slot_specs):
            cand = _pick_near_quantile(by_bkt[b], q_pos, b, prefer_new_stride=(s_i > 0))
            if cand is not None:
                primary_queue.append((b, rtag, cand))

    # Append fallback candidates (interleaved across buckets) in case any primary clip fails decode
    fallback_queue: list[tuple[str, str, CuratedWindowRecord]] = []
    max_len = max(len(by_bkt[b]) for b in active_buckets)
    for rank_i in range(max_len):
        for b in active_buckets:
            if rank_i < len(by_bkt[b]):
                cand = by_bkt[b][rank_i]
                if cand.clip_id not in used_clip_ids:
                    used_clip_ids.add(cand.clip_id)
                    fallback_queue.append((b, "ALT", cand))
        if len(fallback_queue) >= target_count * 4:
            break

    return primary_queue + fallback_queue


def _strip_indices_for_record(rec: CuratedWindowRecord) -> tuple[list[int], tuple[int, int, int, int, int], tuple[int, int, int]]:
    """Return `(need_local_indices, five_keyframes, (mid_prev, mid_cur, mid_next))` safely for any `num_frames`."""
    n_f = max(5, int(rec.num_frames))
    if n_f >= 65:
        kf = (0, 16, 32, 48, 64)
        mid = (28, 30, 32)
    else:
        kf = tuple(int(round(x)) for x in np.linspace(0, n_f - 1, num=5))  # type: ignore[assignment]
        m_c = n_f // 2
        mid = (max(0, m_c - 2), m_c, min(n_f - 1, m_c + 2))
    need = sorted(set(kf) | set(mid))
    return need, kf, mid


def _format_display_path(rec: CuratedWindowRecord, max_len: int = 34) -> str:
    p = (rec.path or "").replace("\\", "/").strip()
    if p in ("", ".", "./"):
        p = rec.clip_id
    if len(p) <= max_len:
        return p
    return "..." + p[-(max_len - 3) :]


def _render_dataset_contact_sheet_png(
    rows: list[tuple[str, str, str, CuratedWindowRecord, dict[int, np.ndarray], tuple[int, int]]],
    output_path: str,
    title: str,
    subtitle: str,
) -> Optional[str]:
    """
    Render crisp contact sheet with 5 keyframes (`t=0,16,32,48,64`) + 3x linear midpoint residual heatmap.
    Each row tuple: `(badge_txt, badge_hex, sub_tag, rec, frames_dict, (orig_w, orig_h))`.
    """
    if not rows:
        return None
    fw, fh = 260, 150  # exact 832:480 aspect ratio
    n_panels = 6
    pad = 10
    row_hdr_h = 34
    top_hdr_h = 60
    canvas_w = pad + n_panels * (fw + pad)
    canvas_h = top_hdr_h + len(rows) * (row_hdr_h + fh + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(19)
    f_sub = _load_font(12)
    f_row = _load_font(12)
    f_badge = _load_font(12)
    f_lbl = _load_font(11)

    draw.text((pad, 10), title, fill=(248, 250, 252), font=f_title)
    draw.text((pad, 36), subtitle, fill=(148, 163, 184), font=f_sub)

    for r_i, (badge_txt, badge_hex, sub_tag, rec, fdict, orig_wh) in enumerate(rows):
        ry = top_hdr_h + r_i * (row_hdr_h + fh + pad)
        draw.rectangle([pad, ry, canvas_w - pad, ry + row_hdr_h - 4], fill=(30, 41, 59))

        rgb_col = _hex_to_rgb(badge_hex)
        badge_w = 144
        # Ensure very dark baseline badges (e.g. #0f172a) remain clearly visible against dark slate header
        if sum(rgb_col) < 90:
            draw.rectangle([pad, ry, pad + badge_w, ry + row_hdr_h - 4], fill=(51, 65, 85), outline=(148, 163, 184))
        else:
            draw.rectangle([pad, ry, pad + badge_w, ry + row_hdr_h - 4], fill=rgb_col)
        draw.text((pad + 7, ry + 7), badge_txt[:17], fill=(255, 255, 255), font=f_badge)

        tag_x = pad + badge_w + 6
        if sub_tag:
            draw.rectangle([tag_x, ry + 3, tag_x + 80, ry + row_hdr_h - 7], fill=(51, 65, 85))
            draw.text((tag_x + 6, ry + 7), sub_tag[:11], fill=(226, 232, 240), font=f_lbl)
            meta_x = tag_x + 90
        else:
            meta_x = tag_x + 4

        res_str = f"{orig_wh[0]}x{orig_wh[1]}" if orig_wh[0] > 0 else "?"
        disp_p = _format_display_path(rec, max_len=34)
        meta_str = (
            f"{disp_p} ({res_str}) [{rec.start_frame}..{rec.end_frame}, st={rec.sample_stride}]  |  "
            f"Q={rec.vfi_quality_score:.3f} | sharp={rec.sharpness:.1f} | blur={rec.blur_ratio:.2f} | "
            f"flow={rec.flow_p95_480p:.1f} | fg_res={rec.flow_residual_p95:.1f} | "
            f"nonlin={rec.flow_nonlinearity:.2f} | occ={rec.occlusion_ratio:.2f} | "
            f"linPSNR={rec.linear_psnr:.1f} | gain={rec.vfi_info_gain:.1f}dB"
        )
        draw.text((meta_x, ry + 8), meta_str, fill=(226, 232, 240), font=f_row)

        _, kf_indices, (m_prev, m_cur, m_next) = _strip_indices_for_record(rec)
        py = ry + row_hdr_h
        for p_i, loc_i in enumerate(kf_indices):
            px = pad + p_i * (fw + pad)
            im = Image.fromarray(fdict[loc_i]).resize((fw, fh), Image.Resampling.BILINEAR)
            canvas.paste(im, (px, py))
            draw.rectangle([px + 4, py + 4, px + 46, py + 20], fill=(15, 23, 42))
            draw.text((px + 7, py + 5), f"t={loc_i}", fill=(248, 250, 252), font=f_lbl)

        # 6th panel: 3x amplified linear midpoint residual heatmap
        lin_mid = 0.5 * (fdict[m_prev].astype(np.float32) + fdict[m_next].astype(np.float32))
        err = np.abs(lin_mid - fdict[m_cur].astype(np.float32)).mean(axis=-1)
        heat = _apply_inferno_lut(np.clip(err * 3.0, 0.0, 255.0).astype(np.uint8))
        px6 = pad + 5 * (fw + pad)
        canvas.paste(Image.fromarray(heat).resize((fw, fh), Image.Resampling.BILINEAR), (px6, py))
        draw.rectangle([px6 + 4, py + 4, px6 + 150, py + 20], fill=(15, 23, 42))
        draw.text((px6 + 7, py + 5), f"3x |Lin({m_cur})-GT({m_cur})|", fill=(253, 224, 71), font=f_lbl)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    canvas.save(output_path)
    return output_path


def _interleave_by_bucket(
    items: list[tuple[str, CuratedWindowRecord]],
    seen_ids: set[str],
) -> list[tuple[str, CuratedWindowRecord]]:
    """Interleave `(bucket, record)` items round-robin across `extreme -> hard -> medium -> easy`."""
    bucket_order = ("extreme", "hard", "medium", "easy")
    grouped: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
    for bkt, rec in items:
        if rec.clip_id in seen_ids:
            continue
        seen_ids.add(rec.clip_id)
        grouped[bkt].append(rec)

    ordered: list[tuple[str, CuratedWindowRecord]] = []
    active = [b for b in bucket_order if grouped.get(b)]
    # Preserve any unexpected bucket names defensively
    for b in grouped:
        if b not in active:
            active.append(b)
    if not active:
        return ordered
    max_len = max(len(grouped[b]) for b in active)
    for i in range(max_len):
        for b in active:
            if i < len(grouped[b]):
                ordered.append((b, grouped[b][i]))
    return ordered


def _parse_tile_size(spec: Optional[str], default: tuple[int, int] = (416, 240)) -> tuple[int, int]:
    """Parse `WxH` (e.g. `416x240`, `832x480`) into `(width, height)` with even dimensions."""
    if not spec:
        return default
    raw = spec.strip().lower().replace(",", "x").replace("*", "x")
    parts = [p.strip() for p in raw.split("x") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Invalid `--preview_tile_size` value `{spec}`; expected `WxH` like `416x240` or `832x480`.")
    w_val, h_val = int(parts[0]), int(parts[1])
    if w_val < 64 or h_val < 64:
        raise ValueError(f"`--preview_tile_size` must be >= 64x64, got {w_val}x{h_val}.")
    # Enforce even dimensions for yuv420p MP4 compatibility
    w_val = (w_val // 2) * 2
    h_val = (h_val // 2) * 2
    return w_val, h_val


def _cleanup_stale_dataset_mp4s(samples_dir: str, safe_dataset_name: str) -> None:
    patterns = (
        os.path.join(samples_dir, f"{safe_dataset_name}_preview_2x2.mp4"),
        os.path.join(samples_dir, f"{safe_dataset_name}_preview_2x2_*.mp4"),
    )
    for pat in patterns:
        for old_fp in glob.glob(pat):
            try:
                os.remove(old_fp)
            except OSError:
                pass


def render_dataset_samples(
    cohorts: dict[str, list[CuratedWindowRecord]],
    diag: dict,
    colors: dict[str, str],
    videos_dir: str,
    output_dir: str,
    samples_per_dataset: int = 8,
    showcase_per_dataset: int = 2,
    export_preview_videos: bool = False,
    preview_video_grids: Optional[int] = None,
    preview_fps: float = 16.0,
    preview_tile_size: tuple[int, int] = (416, 240),
    write_showcase: bool = True,
    openvid_basename_index: Optional[str] = None,
) -> dict:
    if preview_video_grids is not None:
        num_preview_grids = max(0, int(preview_video_grids))
    else:
        num_preview_grids = 1 if export_preview_videos else 0

    tile_w, tile_h = int(preview_tile_size[0]), int(preview_tile_size[1])
    default_root, source_map = _parse_base_paths(videos_dir)
    basename_cache: dict[str, dict[str, str]] = {}

    # Pre-load OpenVidHD basename index if provided (avoids slow os.walk on 433k files)
    openvid_root = source_map.get("openvidhd") or (default_root if not source_map else "")
    if openvid_root and openvid_basename_index and os.path.isfile(openvid_basename_index):
        try:
            with open(openvid_basename_index, "r", encoding="utf-8") as f:
                basename_cache[openvid_root] = json.load(f)
        except Exception:
            pass

    samples_dir = os.path.join(output_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)

    pooled_name = diag.get("pooled_name")
    dataset_names = [c for c in diag["cohort_order"] if c != pooled_name and c in cohorts]
    summaries = diag["cohorts"]

    per_dataset_pngs: dict[str, Optional[str]] = {}
    per_dataset_mp4s: dict[str, list[str]] = {}
    showcase_rows: list[tuple[str, str, str, CuratedWindowRecord, dict[int, np.ndarray], tuple[int, int]]] = []
    sample_status: dict[str, dict] = {}

    for cname in dataset_names:
        recs = cohorts[cname]
        csum = summaries[cname]
        if not recs:
            per_dataset_pngs[cname] = None
            sample_status[cname] = {"rendered_rows": 0, "skipped_reason": "empty_records"}
            continue

        # Quick check whether ANY source_dataset in this cohort has an existing media root
        present_ds_keys = {(r.source_dataset or "").strip().lower() for r in recs}
        available_roots: list[str] = []
        for dk in sorted(present_ds_keys):
            if source_map:
                rc = source_map.get(dk) or (source_map.get("openvidhd") if dk in OPENVID_SOURCE_KEYS else None)
            else:
                rc = default_root
            if rc and os.path.exists(rc):
                available_roots.append(rc)
        if not available_roots:
            print(
                f"[SampleViz] Skipping visual strips for `{cname}`: no existing media root found "
                f"(source_datasets={sorted(present_ds_keys)})."
            )
            per_dataset_pngs[cname] = None
            sample_status[cname] = {"rendered_rows": 0, "skipped_reason": f"missing_media_root:{sorted(present_ds_keys)}"}
            continue

        # Avoid slow full-directory walk on huge OpenVidHD roots unless basename index was supplied
        has_openvid = bool(present_ds_keys & OPENVID_SOURCE_KEYS)
        allow_walk = not (has_openvid and openvid_root not in basename_cache)
        queue = _build_stratified_candidate_queue(recs, target_count=max(samples_per_dataset, showcase_per_dataset, 4))

        picked_rows: list[tuple[str, str, str, CuratedWindowRecord, dict[int, np.ndarray], tuple[int, int]]] = []
        attempts = 0
        max_attempts = max(40, samples_per_dataset * 6)

        for bkt, rtag, rec in queue:
            if len(picked_rows) >= samples_per_dataset:
                break
            if attempts >= max_attempts:
                break
            attempts += 1
            need_idx, _, _ = _strip_indices_for_record(rec)
            loaded = _load_window_frames_with_meta(
                rec,
                default_root=default_root,
                source_map=source_map,
                basename_cache=basename_cache,
                target_h=150,
                target_w=260,
                local_indices=need_idx,
                allow_walk_fallback=allow_walk,
            )
            if loaded is None:
                continue
            fdict, orig_wh = loaded
            badge = f"{bkt.upper()} · {rtag}"
            sub_tag = f"st={rec.sample_stride}"
            picked_rows.append((badge, BUCKET_COLORS.get(bkt, "#475569"), sub_tag, rec, fdict, orig_wh))

        if picked_rows:
            safe_c = _safe_filename(cname)
            out_png = os.path.join(samples_dir, f"{safe_c}_samples.png")
            stride_desc = ", ".join(f"st={k}:{v}" for k, v in csum["sample_stride_counts"].items())
            subtitle = (
                f"N={csum['num_windows']:,} windows ({csum['unique_source_videos']:,} unique vids) | "
                f"Q_VFI={csum['metrics']['vfi_quality_score']['mean']:.3f} | "
                f"sharp={csum['metrics']['sharpness']['mean']:.1f} | "
                f"blur={csum['metrics']['blur_ratio']['mean']:.3f} | "
                f"flow={csum['metrics']['flow_p95_480p']['mean']:.1f}px | "
                f"fg_res={csum['metrics']['flow_residual_p95']['mean']:.1f}px | "
                f"H+E={csum['hard_extreme_ratio'] * 100:.1f}% | {stride_desc}"
            )
            per_dataset_pngs[cname] = _render_dataset_contact_sheet_png(
                picked_rows,
                out_png,
                title=f"Sample Gallery: {cname}  (Stratified across Motion Buckets, Score Quantiles & Strides)",
                subtitle=subtitle,
            )

            # Pick showcase rows for cross-dataset side-by-side sheet:
            # 1) Best Hard/Extreme High-Q clip + 2) Typical Median clip from a distinct bucket (preferring medium/hard)
            if showcase_per_dataset > 0:
                he_rows = [row for row in picked_rows if row[3].motion_bucket in ("extreme", "hard")]
                chosen_sc = []
                if he_rows:
                    chosen_sc.append(he_rows[0])
                # Prefer a distinct-bucket median clip for slot #2 so showcase reflects diversity
                if len(chosen_sc) < showcase_per_dataset:
                    first_bkt = chosen_sc[0][3].motion_bucket if chosen_sc else ""
                    for pref_group in (
                        [r for r in picked_rows if r[3].motion_bucket == "medium" and "MED" in r[0]],
                        [r for r in picked_rows if r[3].motion_bucket != first_bkt and "MED" in r[0]],
                        [r for r in picked_rows if r[3].motion_bucket != first_bkt],
                        [r for r in picked_rows if "MED" in r[0]],
                        picked_rows,
                    ):
                        for row in pref_group:
                            if len(chosen_sc) >= showcase_per_dataset:
                                break
                            if all(row[3].clip_id != prev[3].clip_id for prev in chosen_sc):
                                chosen_sc.append(row)
                        if len(chosen_sc) >= showcase_per_dataset:
                            break
                for _, _, _, rec, fdict, orig_wh in chosen_sc:
                    showcase_rows.append(
                        (
                            cname[:17],
                            colors[cname],
                            f"{rec.motion_bucket[:4].upper()} st={rec.sample_stride}",
                            rec,
                            fdict,
                            orig_wh,
                        )
                    )

            # Optional 2x2 65-frame MP4 preview video(s): supports 1 or N grids per dataset (4 distinct clips/grid)
            exported_mp4s: list[str] = []
            _cleanup_stale_dataset_mp4s(samples_dir, safe_c)
            if num_preview_grids > 0:
                target_clips = 4 * num_preview_grids
                seen_vid_ids: set[str] = set()
                # Prioritize already-verified clips from `picked_rows` interleaved by bucket,
                # then draw additional stratified clips independently so N grids does not depend on `samples_per_dataset`.
                vid_queue = _interleave_by_bucket(
                    [(row[3].motion_bucket, row[3]) for row in picked_rows],
                    seen_ids=seen_vid_ids,
                )
                extra_queue = _build_stratified_candidate_queue(recs, target_count=max(target_clips, 4))
                vid_queue.extend(
                    _interleave_by_bucket([(b, r) for b, _, r in extra_queue], seen_ids=seen_vid_ids)
                )

                decoded_grid_items: list[tuple[str, CuratedWindowRecord, dict[int, np.ndarray]]] = []
                vid_attempts = 0
                max_vid_attempts = max(40, target_clips * 4)
                for bkt, rec in vid_queue:
                    if len(decoded_grid_items) >= target_clips or vid_attempts >= max_vid_attempts:
                        break
                    vid_attempts += 1
                    full_loaded = _load_window_frames_with_meta(
                        rec,
                        default_root=default_root,
                        source_map=source_map,
                        basename_cache=basename_cache,
                        target_h=tile_h,
                        target_w=tile_w,
                        local_indices=None,
                        allow_walk_fallback=allow_walk,
                    )
                    if full_loaded is not None:
                        lbl = f"{cname[:10]}:{bkt[:4].upper()} st={rec.sample_stride}"
                        decoded_grid_items.append((lbl, rec, full_loaded[0]))

                for g_idx in range(num_preview_grids):
                    chunk = decoded_grid_items[g_idx * 4 : (g_idx + 1) * 4]
                    if len(chunk) < 2:
                        break
                    if num_preview_grids == 1:
                        mp4_name = f"{safe_c}_preview_2x2.mp4"
                    else:
                        mp4_name = f"{safe_c}_preview_2x2_{g_idx + 1:02d}.mp4"
                    mp4_path = os.path.join(samples_dir, mp4_name)
                    saved_mp4 = _save_grid_preview_mp4(list(chunk), mp4_path, fps=preview_fps)
                    if saved_mp4:
                        exported_mp4s.append(saved_mp4)

                per_dataset_mp4s[cname] = exported_mp4s

            sample_status[cname] = {
                "rendered_rows": len(picked_rows),
                "contact_sheet_png": per_dataset_pngs[cname],
                "preview_mp4": exported_mp4s[0] if exported_mp4s else None,
                "preview_mp4s": exported_mp4s,
            }
            print(f"[SampleViz] Rendered {len(picked_rows)} sample strips for `{cname}` -> `{out_png}`")
            if num_preview_grids > 0:
                if exported_mp4s:
                    rel_list = [f"samples/{os.path.basename(p)}" for p in exported_mp4s]
                    disp_mp4 = rel_list[0] if len(rel_list) == 1 else f"{rel_list[0]} .. {rel_list[-1]}"
                    print(f"[SampleViz] Exported {len(exported_mp4s)}/{num_preview_grids} 2x2 MP4 preview(s) for `{cname}` -> {disp_mp4}")
                else:
                    print(
                        f"[SampleViz][Warn] Requested {num_preview_grids} 2x2 MP4 preview(s) for `{cname}` "
                        f"but 0 were exported (decoded_clips={len(decoded_grid_items)})."
                    )
        else:
            per_dataset_pngs[cname] = None
            sample_status[cname] = {"rendered_rows": 0, "skipped_reason": "decode_failed_or_missing_files"}
            tip = (
                " (tip: pass --openvid_basename_index <scores_dir>/_video_basename_index.json if videos are in subdirs)"
                if has_openvid and openvid_root not in basename_cache
                else ""
            )
            print(f"[SampleViz] Warning: 0 readable sample clips decoded for `{cname}` (roots={available_roots}){tip}.")

    showcase_png = None
    if write_showcase and showcase_rows:
        showcase_png = _render_dataset_contact_sheet_png(
            showcase_rows,
            os.path.join(output_dir, "05_cross_dataset_showcase.png"),
            title=f"Cross-Dataset Visual Showcase ({len(dataset_names)} Cohorts Side-by-Side)",
            subtitle="Each dataset shows representative High-Q (Hard/Extreme) & Typical (Median) clips cropped to exact 480x832 training geometry + 3x midpoint residual.",
        )

    return {
        "showcase_png": showcase_png,
        "per_dataset_pngs": per_dataset_pngs,
        "per_dataset_mp4s": per_dataset_mp4s,
        "sample_status": sample_status,
    }


# ======================================================================================
# Markdown Summary & Portable Single-File HTML Report
# ======================================================================================
def render_markdown_summary(diag: dict) -> str:
    order = diag["cohort_order"]
    cohorts = diag["cohorts"]
    ref_name = diag["reference_name"]
    deltas = diag["deltas_vs_reference"]

    lines: list[str] = []
    lines.append(f"# External HFR vs `{ref_name}` Quantitative Comparison Summary")
    lines.append("")
    lines.append("## 1. Corpus Overview, Buckets & Strides")
    lines.append("")
    lines.append(
        "| Dataset | Windows | Unique Vids | Win/Vid | Mean FPS | Easy / Med / Hard / Ext (%) | H+E (%) | Entropy (b) | Strides (`1/2/4`) | Ann20k Elig (%) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |")
    for cname in order:
        cs = cohorts[cname]
        br = cs["motion_bucket_ratios"]
        b_str = f"{br['easy']*100:.1f} / {br['medium']*100:.1f} / {br['hard']*100:.1f} / {br['extreme']*100:.1f}"
        sr = cs["stride_bucket_ratios"]
        s_str = f"{sr['1']*100:.0f}% / {sr['2']*100:.0f}% / {sr['4']*100:.0f}%"
        tag = f"**{cname}** (ref)" if cname == ref_name else (f"**{cname}**" if cname == diag.get("pooled_name") else cname)
        lines.append(
            f"| {tag} | {cs['num_windows']:,} | {cs['unique_source_videos']:,} | {cs['windows_per_video_mean']:.2f} | "
            f"{cs['mean_fps']:.0f} | {b_str} | {cs['hard_extreme_ratio']*100:.1f}% | "
            f"{cs['motion_bucket_entropy_bits']:.2f} | {s_str} | {cs['anneal_20k_vs_ref_p70_elig_pct']:.1f}% |"
        )

    lines.append("")
    lines.append(f"## 2. 6D Quality & Motion Metrics (Mean and `%Δ` vs `{ref_name}`)")
    lines.append("")
    lines.append(
        "| Dataset | Q_VFI | Sharpness | BlurRatio | Flow p95 | Fg Resid | Fg/Raw | NonLin | OccRatio | MoL Unc | LinPSNR↓ | InfoGain |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cname in order:
        cs = cohorts[cname]
        m = cs["metrics"]
        d = deltas[cname]

        def _cell(attr: str, fmt: str = ".2f", raw_val: Optional[float] = None) -> str:
            val = raw_val if raw_val is not None else m[attr]["mean"]
            s_val = format(val, fmt)
            if cname == ref_name:
                return f"**{s_val}**"
            dp = d[attr]["delta_pct"]
            return f"{s_val} ({dp:+.0f}%)"

        lines.append(
            f"| {cname} | {_cell('vfi_quality_score', '.3f')} | {_cell('sharpness', '.1f')} | "
            f"{_cell('blur_ratio', '.3f')} | {_cell('flow_p95_480p', '.1f')} | {_cell('flow_residual_p95', '.1f')} | "
            f"{_cell('camera_pan_strip_ratio', '.2f', cs['camera_pan_strip_ratio'])} | "
            f"{_cell('flow_nonlinearity', '.3f')} | {_cell('occlusion_ratio', '.3f')} | "
            f"{_cell('flow_uncertainty', '.3f')} | {_cell('linear_psnr', '.1f')} | {_cell('vfi_info_gain', '.1f')} |"
        )

    lines.append("")
    lines.append("## 3. Exact `Q_VFI` Weighted Component Decomposition")
    lines.append("")
    lines.append("| Dataset | Spatial (0.25) | Fg Resid (0.20) | Non-Lin (0.20) | Occ/Unc (0.15) | InfoGain (0.15) | Aesthetic (0.05) | Recomp Q | Stored Q |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for cname in order:
        bd = cohorts[cname]["qvfi_breakdown"]
        lines.append(
            f"| {cname} | {bd['w_spatial']:.4f} | {bd['w_res']:.4f} | {bd['w_nonlin']:.4f} | "
            f"{bd['w_occ']:.4f} | {bd['w_gain']:.4f} | {bd['w_aes']:.4f} | "
            f"**{bd['recomputed_q_mean']:.4f}** | {bd['stored_q_mean']:.4f} |"
        )

    lines.append("")
    lines.append("## 4. Automated Diagnostics")
    lines.append("")
    if diag.get("alerts"):
        for al in diag["alerts"]:
            lines.append(f"- **[{al['level'].upper()}] {al['title']}**: {al['detail']}")
    else:
        lines.append("- No anomalies detected.")
    lines.append("")
    return "\n".join(lines)


def render_html_comparison_report(
    diag: dict,
    colors: dict[str, str],
    svg_map: dict[str, str],
    sample_outputs: dict,
) -> str:
    order = diag["cohort_order"]
    cohorts = diag["cohorts"]
    ref_name = diag["reference_name"]
    pooled_name = diag.get("pooled_name")
    deltas = diag["deltas_vs_reference"]

    # Top dataset cards
    cards_html = []
    for cname in order:
        cs = cohorts[cname]
        col = colors[cname]
        is_ref = cname == ref_name
        q_val = cs["metrics"]["vfi_quality_score"]["mean"]
        s_val = cs["metrics"]["sharpness"]["mean"]
        he_val = cs["hard_extreme_ratio"] * 100.0
        if is_ref:
            badge = '<span class="pill pill-ref">BASELINE</span>'
            q_sub = f"FgRes {cs['metrics']['flow_residual_p95']['mean']:.1f}px · H+E {he_val:.1f}%"
        else:
            q_dp = deltas[cname]["vfi_quality_score"]["delta_pct"]
            s_dp = deltas[cname]["sharpness"]["delta_pct"]
            q_col = "#059669" if q_dp >= 0 else "#dc2626"
            badge = f'<span class="pill" style="background:{col}1a;color:{col}">{"POOLED" if cname == pooled_name else "HFR"}</span>'
            q_sub = (
                f'<span style="color:{q_col};font-weight:700">Q {q_dp:+.1f}%</span> · '
                f'Sharp {s_dp:+.1f}% · H+E {he_val:.1f}%'
            )
        cards_html.append(
            f'<div class="kpi" style="border-top:4px solid {col}">'
            f'<div class="kpi-head"><span class="kpi-title">{_esc(cname)}</span>{badge}</div>'
            f'<div class="kpi-val">{cs["num_windows"]:,} <span class="kpi-unit">wins ({cs["unique_source_videos"]:,}v)</span></div>'
            f'<div class="kpi-meta">Q=<strong>{q_val:.3f}</strong> · Sharp=<strong>{s_val:.1f}</strong></div>'
            f'<div class="kpi-sub">{q_sub}</div>'
            f"</div>"
        )

    # Diagnostic alerts
    alerts_html = ""
    for al in diag.get("alerts", []):
        lvl = al.get("level", "info")
        alerts_html += (
            f'<div class="alert alert-{_esc(lvl)}">'
            f'<strong>{_esc(al.get("title", ""))}</strong><br>'
            f'<span>{_esc(al.get("detail", ""))}</span></div>'
        )
    if not alerts_html:
        alerts_html = '<div class="alert alert-ok"><strong>All datasets within normal ranges.</strong></div>'

    # Main quantitative comparison table
    metric_rows = []
    for cname in order:
        cs = cohorts[cname]
        m = cs["metrics"]
        d = deltas[cname]
        is_ref = cname == ref_name
        row_cls = ' class="ref-row"' if is_ref else ""

        def _td(attr: str, fmt: str = ".2f", higher_good: bool = True, raw_v: Optional[float] = None) -> str:
            val = raw_v if raw_v is not None else m[attr]["mean"]
            s_v = format(val, fmt)
            if is_ref:
                return f"<td><strong>{s_v}</strong></td>"
            dp = d[attr]["delta_pct"]
            good = (dp >= 0) if higher_good else (dp <= 0)
            c_txt = "#64748b" if abs(dp) < 3.0 else ("#059669" if good else "#dc2626")
            return f'<td>{s_v}<br><span style="font-size:11px;font-weight:700;color:{c_txt}">{dp:+.1f}%</span></td>'

        metric_rows.append(
            f"<tr{row_cls}>"
            f'<td><span class="dot" style="background:{colors[cname]}"></span><strong>{_esc(cname)}</strong></td>'
            f"<td>{cs['num_windows']:,}<br><span class='muted'>{cs['unique_source_videos']:,}v</span></td>"
            f"{_td('vfi_quality_score', '.3f', True)}"
            f"{_td('sharpness', '.1f', True)}"
            f"{_td('blur_ratio', '.3f', True)}"
            f"{_td('flow_p95_480p', '.1f', True)}"
            f"{_td('flow_residual_p95', '.1f', True)}"
            f"{_td('camera_pan_strip_ratio', '.2f', True, cs['camera_pan_strip_ratio'])}"
            f"{_td('flow_nonlinearity', '.3f', True)}"
            f"{_td('occlusion_ratio', '.3f', True)}"
            f"{_td('flow_uncertainty', '.3f', True)}"
            f"{_td('linear_psnr', '.1f', False)}"
            f"{_td('vfi_info_gain', '.1f', True)}"
            f"{_td('hard_extreme_ratio', '.1%', True, cs['hard_extreme_ratio'])}"
            f"</tr>"
        )

    # Per-stride table
    stride_rows = []
    for cname in order:
        if cname == pooled_name:
            continue
        ps = cohorts[cname]["per_stride_summary"]
        for st_k in sorted(ps.keys(), key=lambda x: int(x)):
            st = ps[st_k]
            stride_rows.append(
                f"<tr>"
                f'<td><span class="dot" style="background:{colors[cname]}"></span>{_esc(cname)}</td>'
                f"<td>st={_esc(st_k)}</td>"
                f"<td>{st['count']:,} ({st['share']*100:.1f}%)</td>"
                f"<td><strong>{st['q_mean']:.3f}</strong></td>"
                f"<td>{st['sharpness_mean']:.1f}</td>"
                f"<td>{st['flow_p95_mean']:.1f}</td>"
                f"<td>{st['flow_res_mean']:.1f}</td>"
                f"<td>{st['nonlin_mean']:.3f}</td>"
                f"<td>{st['hard_extreme_ratio']*100:.1f}%</td>"
                f"</tr>"
            )

    # Visual sample sections
    nav_sample_links = []
    sample_sections = []
    showcase_uri = _encode_png_data_uri(sample_outputs.get("showcase_png"))
    if showcase_uri:
        nav_sample_links.append('<a href="#sec-showcase">Cross-Dataset Showcase</a>')
        sample_sections.append(
            '<section class="card" id="sec-showcase">'
            '<h2>8. Cross-Dataset Side-by-Side Visual Showcase</h2>'
            '<p class="muted">Representative High-Q (Hard/Extreme) and Typical (Median) clips from each cohort, '
            'center-cropped to exact 480x832 training geometry, paired with 3x amplified linear midpoint residual heatmaps.</p>'
            f'<img src="{showcase_uri}" style="width:100%;border-radius:8px;"/>'
            "</section>"
        )

    per_ds_pngs = sample_outputs.get("per_dataset_pngs") or {}
    per_ds_mp4s = sample_outputs.get("per_dataset_mp4s") or {}
    for cname in order:
        if cname == pooled_name:
            continue
        uri = _encode_png_data_uri(per_ds_pngs.get(cname))
        if not uri:
            continue
        anchor = f"sec-sample-{_safe_filename(cname)}"
        nav_sample_links.append(f'<a href="#{anchor}">{_esc(cname)}</a>')
        mp4_note = ""
        raw_mp4 = per_ds_mp4s.get(cname)
        mp4_list = raw_mp4 if isinstance(raw_mp4, list) else ([raw_mp4] if raw_mp4 else [])
        if mp4_list:
            rels = [f"samples/{os.path.basename(p)}" for p in mp4_list]
            if len(rels) <= 2:
                pills = " ".join(
                    f'<span class="pill" style="background:#e2e8f0;color:#334155">MP4: {_esc(r)}</span>'
                    for r in rels
                )
            else:
                pills = (
                    f'<span class="pill" style="background:#e2e8f0;color:#334155">'
                    f'{len(rels)} MP4s: {_esc(rels[0])} .. {_esc(os.path.basename(rels[-1]))}</span>'
                )
            mp4_note = " " + pills
        sample_sections.append(
            f'<section class="card" id="{anchor}">'
            f'<h2><span class="dot" style="background:{colors[cname]}"></span>Sample Gallery: {_esc(cname)}{mp4_note}</h2>'
            f'<img src="{uri}" style="width:100%;border-radius:8px;"/>'
            "</section>"
        )

    sample_nav_html = (
        '<div class="nav-samples"><strong>Samples:</strong> ' + " ".join(nav_sample_links) + "</div>"
        if nav_sample_links
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>VFI Multi-Dataset Comparison &amp; Sample Gallery (vs {_esc(ref_name)})</title>
<style>
  body {{ margin:0; padding:24px 28px 48px; background:#f1f5f9; color:#0f172a; font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  .wrap {{ max-width:1420px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  h2 {{ margin:0 0 12px; font-size:17px; color:#1e293b; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
  .sub {{ color:#475569; margin-bottom:14px; font-size:14px; }}
  .nav {{ position:sticky; top:0; z-index:20; background:rgba(241,245,249,0.95); backdrop-filter:blur(6px); padding:10px 0; margin-bottom:14px; border-bottom:1px solid #cbd5e1; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  .nav a {{ text-decoration:none; background:#fff; border:1px solid #cbd5e1; color:#1e293b; padding:5px 10px; border-radius:6px; font-size:12px; font-weight:600; }}
  .nav a:hover {{ background:#e2e8f0; }}
  .nav-samples {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-left:6px; font-size:12px; color:#475569; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(205px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:12px 14px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  .kpi-head {{ display:flex; justify-content:space-between; align-items:center; gap:6px; }}
  .kpi-title {{ font-size:12.5px; font-weight:700; color:#334155; }}
  .kpi-val {{ font-size:20px; font-weight:800; margin-top:4px; }}
  .kpi-unit {{ font-size:12px; font-weight:500; color:#64748b; }}
  .kpi-meta {{ font-size:12.5px; color:#334155; margin-top:4px; }}
  .kpi-sub {{ font-size:11.5px; color:#64748b; margin-top:3px; }}
  .pill {{ display:inline-block; font-size:10px; font-weight:700; padding:2px 6px; border-radius:999px; letter-spacing:.03em; }}
  .pill-ref {{ background:#0f172a; color:#fff; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:middle; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:12px; padding:18px; margin-bottom:18px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  .alert {{ padding:11px 14px; border-radius:8px; margin-bottom:10px; font-size:13px; line-height:1.45; }}
  .alert-warn {{ background:#fffbeb; border-left:4px solid #f59e0b; color:#78350f; }}
  .alert-info {{ background:#eff6ff; border-left:4px solid #3b82f6; color:#1e3a8a; }}
  .alert-ok {{ background:#ecfdf5; border-left:4px solid #10b981; color:#065f46; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:8px 8px; border-bottom:1px solid #e2e8f0; text-align:right; vertical-align:middle; }}
  th:first-child, td:first-child {{ text-align:left; white-space:nowrap; }}
  th {{ background:#f8fafc; color:#475569; font-weight:700; }}
  tr.ref-row {{ background:#f1f5f9; }}
  .muted {{ color:#64748b; font-size:12px; }}
  .tbl-wrap {{ overflow-x:auto; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>VFI Multi-Dataset Metric Comparison &amp; Sample Inspection Report</h1>
  <div class="sub">Comparing {len([c for c in order if c != ref_name and c != pooled_name])} external HFR datasets against reference baseline <strong>{_esc(ref_name)}</strong> ({cohorts[ref_name]['num_windows']:,} windows)</div>
  <div class="nav">
    <a href="#sec-overview">Overview &amp; Buckets</a>
    <a href="#sec-boxplots">10-Metric Boxplots</a>
    <a href="#sec-decomp">Q_VFI &amp; Heatmap</a>
    <a href="#sec-physics">Physics &amp; Strides</a>
    <a href="#sec-table">Metric Tables</a>
    {sample_nav_html}
  </div>
  <div class="kpis">{''.join(cards_html)}</div>
  <section class="card"><h2>Automated Cross-Dataset Diagnostics</h2>{alerts_html}</section>
  <section class="card" id="sec-overview">{svg_map.get("01_overview_buckets_strides", "")}</section>
  <section class="card" id="sec-boxplots">{svg_map.get("02_metric_boxplots_vs_main100k", "")}</section>
  <section class="card" id="sec-decomp">{svg_map.get("03_qvfi_decomposition_and_heatmap", "")}</section>
  <section class="card" id="sec-physics">{svg_map.get("04_motion_physics_and_strides", "")}</section>
  <section class="card" id="sec-table">
    <h2>Detailed 6D Metric Table (Mean &amp; %Δ vs {_esc(ref_name)})</h2>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>Dataset</th><th>Windows</th><th>Q_VFI↑</th><th>Sharp↑</th><th>Blur↑</th>
            <th>Flow p95</th><th>FgRes↑</th><th>Fg/Raw↑</th><th>NonLin↑</th><th>Occ↑</th>
            <th>MoL Unc</th><th>LinPSNR↓</th><th>InfoGain↑</th><th>H+E%↑</th>
          </tr>
        </thead>
        <tbody>{''.join(metric_rows)}</tbody>
      </table>
    </div>
  </section>
  <section class="card">
    <h2>Per-Stride Quality &amp; Motion Breakdown</h2>
    <div class="tbl-wrap">
      <table>
        <thead>
          <tr>
            <th>Dataset</th><th>Stride</th><th>Windows (Share)</th><th>Mean Q_VFI</th>
            <th>Sharpness</th><th>Flow p95</th><th>Fg Resid</th><th>Non-Lin</th><th>Hard+Ext %</th>
          </tr>
        </thead>
        <tbody>{''.join(stride_rows)}</tbody>
      </table>
    </div>
  </section>
  {''.join(sample_sections)}
</div>
</body>
</html>
"""


# ======================================================================================
# Input Resolution & Orchestration
# ======================================================================================
def _label_from_score_path(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    for suf in ("_scores", "_score", "_manifest"):
        if stem.endswith(suf) and len(stem) > len(suf):
            stem = stem[: -len(suf)]
            break
    if stem.startswith("curated_") and len(stem) > len("curated_"):
        stem = stem[len("curated_") :]
    return stem


def resolve_comparison_inputs(args) -> tuple[Optional[str], Optional[str], list[tuple[str, str]], Optional[str]]:
    samples_only = bool(getattr(args, "samples_only", False))
    ref_name: Optional[str] = None
    ref_path: Optional[str] = None
    seen_labels: set[str] = set()

    if args.reference_jsonl:
        if "=" in args.reference_jsonl and not os.path.isfile(args.reference_jsonl):
            ref_name, ref_path = args.reference_jsonl.split("=", 1)
            ref_name, ref_path = ref_name.strip(), ref_path.strip()
        else:
            ref_path = args.reference_jsonl.strip()
            ref_name = (args.reference_name or _label_from_score_path(ref_path) or "main_100k").strip()
        if not os.path.isfile(ref_path):
            if not samples_only:
                raise FileNotFoundError(f"Reference JSONL not found: `{ref_path}`")
            ref_name, ref_path = None, None
        else:
            seen_labels.add(ref_name)
    elif not samples_only:
        raise ValueError("Provide `--reference_jsonl` (e.g. `./outputs/vfi_curation/manifests/curated_main_100k.jsonl`).")

    target_pairs: list[tuple[str, str]] = []

    if args.external_scores_dir:
        if not os.path.isdir(args.external_scores_dir):
            raise FileNotFoundError(f"External scores directory not found: `{args.external_scores_dir}`")
        for fp in sorted(glob.glob(os.path.join(args.external_scores_dir, "*_scores.jsonl"))):
            if os.path.isfile(fp) and os.path.getsize(fp) > 0:
                lbl = _label_from_score_path(fp)
                if lbl not in seen_labels:
                    target_pairs.append((lbl, fp))
                    seen_labels.add(lbl)

    if args.datasets:
        for tok in [s.strip() for s in args.datasets.split(",") if s.strip()]:
            if "=" in tok and not os.path.isfile(tok):
                lbl, fp = tok.split("=", 1)
                lbl, fp = lbl.strip(), fp.strip()
            else:
                fp = tok
                lbl = _label_from_score_path(fp)
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"Dataset score JSONL not found for `{lbl}`: `{fp}`")
            if lbl not in seen_labels:
                target_pairs.append((lbl, fp))
                seen_labels.add(lbl)

    if not target_pairs and not (samples_only and ref_path):
        raise ValueError(
            "No external datasets discovered. Provide `--external_scores_dir` containing non-empty `*_scores.jsonl` "
            "or pass explicit `--datasets name=path,...`."
        )

    # Auto-detect OpenVidHD basename index if not explicitly supplied
    ov_idx = args.openvid_basename_index
    if not ov_idx and ref_path:
        ref_parent = os.path.dirname(os.path.abspath(ref_path))
        for cand in (
            os.path.join(ref_parent, "_video_basename_index.json"),
            os.path.join(os.path.dirname(ref_parent), "openvidhd_full_scores", "_video_basename_index.json"),
        ):
            if os.path.isfile(cand):
                ov_idx = cand
                break

    return ref_name, ref_path, target_pairs, ov_idx


def _scan_existing_sample_artifacts(output_dir: str, cohort_names: list[str]) -> dict:
    """Discover existing per-dataset sample PNGs, MP4s, and showcase PNG under `output_dir`."""
    samples_dir = os.path.join(output_dir, "samples")
    showcase_cand = os.path.join(output_dir, "05_cross_dataset_showcase.png")
    showcase_png = showcase_cand if os.path.isfile(showcase_cand) and os.path.getsize(showcase_cand) > 0 else None
    per_ds_pngs: dict[str, Optional[str]] = {}
    per_ds_mp4s: dict[str, list[str]] = {}
    for cname in cohort_names:
        safe_c = _safe_filename(cname)
        png_cand = os.path.join(samples_dir, f"{safe_c}_samples.png")
        per_ds_pngs[cname] = png_cand if os.path.isfile(png_cand) and os.path.getsize(png_cand) > 0 else None
        mp4s: list[str] = []
        single_mp4 = os.path.join(samples_dir, f"{safe_c}_preview_2x2.mp4")
        if os.path.isfile(single_mp4) and os.path.getsize(single_mp4) > 0:
            mp4s.append(single_mp4)
        for p in sorted(glob.glob(os.path.join(samples_dir, f"{safe_c}_preview_2x2_*.mp4"))):
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                mp4s.append(p)
        per_ds_mp4s[cname] = mp4s
    return {"showcase_png": showcase_png, "per_dataset_pngs": per_ds_pngs, "per_dataset_mp4s": per_ds_mp4s}


def _run_samples_only(args, ref_name: Optional[str], ref_path: Optional[str], target_pairs: list[tuple[str, str]], openvid_idx: Optional[str]) -> dict:
    out_dir = args.output_dir
    if not out_dir:
        raise ValueError("Provide `--output_dir`.")
    if not args.videos_dir:
        raise ValueError("`--samples_only` requires `--videos_dir` so media files can be decoded.")
    os.makedirs(out_dir, exist_ok=True)
    tile_size = _parse_tile_size(args.preview_tile_size)

    all_sources: list[tuple[str, str]] = []
    if ref_name and ref_path:
        all_sources.append((ref_name, ref_path))
    all_sources.extend(target_pairs)

    subset_filter: Optional[set[str]] = None
    if args.sample_datasets:
        subset_filter = {s.strip().lower() for s in args.sample_datasets.split(",") if s.strip()}
        selected_sources = [(lbl, fp) for lbl, fp in all_sources if lbl.lower() in subset_filter]
        if not selected_sources:
            avail = [lbl for lbl, _ in all_sources]
            raise ValueError(
                f"`--sample_datasets={args.sample_datasets}` matched 0 datasets. Available: {avail}"
            )
    else:
        selected_sources = list(all_sources)

    # Reuse existing `comparison_diagnostics.json` if present (avoids recomputing metrics)
    diag_path = os.path.join(out_dir, "comparison_diagnostics.json")
    existing_diag = None
    if os.path.isfile(diag_path):
        try:
            with open(diag_path, "r", encoding="utf-8") as f:
                existing_diag = json.load(f)
        except Exception:
            existing_diag = None

    cohorts: dict[str, list[CuratedWindowRecord]] = {}
    for lbl, fp in selected_sources:
        recs = load_window_records_jsonl(fp)
        if not recs:
            print(f"[SamplesOnly] Skipping empty score file `{fp}` for `{lbl}`.")
            continue
        cohorts[lbl] = recs
        print(f"[SamplesOnly] Loaded `{lbl}`: {len(recs):,} records from `{fp}`")

    if not cohorts:
        raise ValueError("Loaded 0 records across selected datasets for `--samples_only`.")

    eff_ref = (existing_diag.get("reference_name") if existing_diag else None) or ref_name or next(iter(cohorts.keys()))
    order_all = (
        list(existing_diag["cohort_order"])
        if existing_diag and isinstance(existing_diag.get("cohort_order"), list)
        else list(cohorts.keys())
    )
    for cname in cohorts:
        if cname not in order_all:
            order_all.append(cname)
    colors = _assign_cohort_colors(order_all, reference_name=eff_ref)

    # Build lightweight `diag_for_samples` reusing cached cohort stats when available
    cached_cohorts = (existing_diag.get("cohorts") or {}) if existing_diag else {}
    sample_cohort_stats: dict[str, dict] = {}
    for cname, recs in cohorts.items():
        if cname in cached_cohorts:
            sample_cohort_stats[cname] = cached_cohorts[cname]
        else:
            sample_cohort_stats[cname] = _summarize_cohort(recs, cname)

    diag_for_samples = {
        "reference_name": eff_ref,
        "pooled_name": existing_diag.get("pooled_name") if existing_diag else None,
        "cohort_order": [c for c in order_all if c in cohorts],
        "cohorts": sample_cohort_stats,
    }

    showcase_exists = os.path.isfile(os.path.join(out_dir, "05_cross_dataset_showcase.png"))
    write_showcase = (subset_filter is None) or (not showcase_exists)
    sample_outputs = render_dataset_samples(
        cohorts=cohorts,
        diag=diag_for_samples,
        colors=colors,
        videos_dir=args.videos_dir,
        output_dir=out_dir,
        samples_per_dataset=max(1, int(args.samples_per_dataset)),
        showcase_per_dataset=max(0, int(args.showcase_per_dataset)),
        export_preview_videos=bool(args.export_preview_videos),
        preview_video_grids=args.preview_video_grids,
        preview_fps=float(args.preview_fps),
        preview_tile_size=tile_size,
        write_showcase=write_showcase,
        openvid_basename_index=openvid_idx,
    )

    all_mp4s = [p for lst in (sample_outputs.get("per_dataset_mp4s") or {}).values() for p in (lst or [])]
    print(f"[SamplesOnly] Re-rendered sample galleries for {list(cohorts.keys())} (tile={tile_size[0]}x{tile_size[1]}, mp4s={len(all_mp4s)})")

    # If existing metric SVGs & diagnostics are present in `out_dir`, refresh HTML report in-place cleanly
    svg_keys = (
        "01_overview_buckets_strides",
        "02_metric_boxplots_vs_main100k",
        "03_qvfi_decomposition_and_heatmap",
        "04_motion_physics_and_strides",
    )
    report_path = os.path.join(out_dir, "dataset_comparison_report.html")
    if existing_diag and all(os.path.isfile(os.path.join(out_dir, f"{k}.svg")) for k in svg_keys):
        svg_map = {}
        for k in svg_keys:
            with open(os.path.join(out_dir, f"{k}.svg"), "r", encoding="utf-8") as sf:
                svg_map[k] = sf.read()
        merged_samples = _scan_existing_sample_artifacts(out_dir, existing_diag["cohort_order"])
        report_html = render_html_comparison_report(existing_diag, colors, svg_map, merged_samples)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_html)
        print(f"[SamplesOnly] Refreshed HTML report using existing metric SVGs -> `{report_path}`")
    else:
        report_path = None

    return {
        "output_dir": out_dir,
        "report_html": report_path,
        "summary_md": os.path.join(out_dir, "comparison_summary.md") if os.path.isfile(os.path.join(out_dir, "comparison_summary.md")) else None,
        "diagnostics_json": diag_path if existing_diag else None,
        "sample_outputs": sample_outputs,
    }


def run_dataset_comparison(args) -> dict:
    ref_name, ref_path, target_pairs, openvid_idx = resolve_comparison_inputs(args)
    if getattr(args, "samples_only", False):
        return _run_samples_only(args, ref_name, ref_path, target_pairs, openvid_idx)

    assert ref_name is not None and ref_path is not None
    out_dir = args.output_dir
    if not out_dir:
        raise ValueError("Provide `--output_dir`.")
    os.makedirs(out_dir, exist_ok=True)
    tile_size = _parse_tile_size(args.preview_tile_size)

    cohorts: dict[str, list[CuratedWindowRecord]] = {}
    ref_recs = load_window_records_jsonl(ref_path)
    if not ref_recs:
        raise ValueError(f"Loaded 0 records from reference JSONL `{ref_path}`.")
    cohorts[ref_name] = ref_recs
    print(f"[CompareViz] Loaded reference `{ref_name}`: {len(ref_recs):,} records from `{ref_path}`")

    pooled_recs: list[CuratedWindowRecord] = []
    for lbl, fp in target_pairs:
        recs = load_window_records_jsonl(fp)
        if not recs:
            print(f"[CompareViz] Skipping empty score file `{fp}` for `{lbl}`.")
            continue
        cohorts[lbl] = recs
        pooled_recs.extend(recs)
        print(f"[CompareViz] Loaded `{lbl}`: {len(recs):,} records from `{fp}`")

    if len(cohorts) < 2:
        raise ValueError("Need at least one non-empty external dataset alongside the reference baseline.")

    pooled_name: Optional[str] = None
    if args.include_hfr_pooled and len(cohorts) >= 3 and pooled_recs:
        pooled_name = "hfr_all"
        cohorts[pooled_name] = pooled_recs

    colors = _assign_cohort_colors(list(cohorts.keys()), reference_name=ref_name)
    diag = compute_multi_dataset_diagnostics(cohorts, reference_name=ref_name, pooled_name=pooled_name)

    diag_path = os.path.join(out_dir, "comparison_diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, ensure_ascii=False)

    md_summary = render_markdown_summary(diag)
    md_path = os.path.join(out_dir, "comparison_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_summary)

    svg_map = {
        "01_overview_buckets_strides": render_svg_overview_buckets_strides(diag, colors),
        "02_metric_boxplots_vs_main100k": render_svg_metric_boxplots_vs_ref(cohorts, diag, colors),
        "03_qvfi_decomposition_and_heatmap": render_svg_qvfi_decomposition_and_heatmap(diag, colors),
        "04_motion_physics_and_strides": render_svg_motion_physics_and_strides(cohorts, diag, colors, seed=args.seed),
    }
    for name, svg_txt in svg_map.items():
        with open(os.path.join(out_dir, f"{name}.svg"), "w", encoding="utf-8") as f:
            f.write(svg_txt)

    mpl_pngs = _maybe_render_matplotlib_pngs(out_dir, cohorts, diag, colors)

    sample_outputs: dict = {"showcase_png": None, "per_dataset_pngs": {}, "per_dataset_mp4s": {}, "sample_status": {}}
    if args.videos_dir:
        sample_outputs = render_dataset_samples(
            cohorts=cohorts,
            diag=diag,
            colors=colors,
            videos_dir=args.videos_dir,
            output_dir=out_dir,
            samples_per_dataset=max(1, int(args.samples_per_dataset)),
            showcase_per_dataset=max(0, int(args.showcase_per_dataset)),
            export_preview_videos=bool(args.export_preview_videos),
            preview_video_grids=args.preview_video_grids,
            preview_fps=float(args.preview_fps),
            preview_tile_size=tile_size,
            openvid_basename_index=openvid_idx,
        )

    report_html = render_html_comparison_report(diag, colors, svg_map, sample_outputs)
    report_path = os.path.join(out_dir, "dataset_comparison_report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_html)

    all_mp4s = [p for lst in (sample_outputs.get("per_dataset_mp4s") or {}).values() for p in (lst or [])]
    print(f"[CompareViz] Generated HTML report -> `{report_path}`")
    print(f"[CompareViz] Saved Markdown summary -> `{md_path}` | Diagnostics -> `{diag_path}`")
    if all_mp4s:
        print(f"[CompareViz] Exported {len(all_mp4s)} total 2x2 MP4 preview video(s) under `{os.path.join(out_dir, 'samples')}`")
    if mpl_pngs:
        print(f"[CompareViz] Exported Matplotlib PNGs -> {mpl_pngs}")
    return {
        "output_dir": out_dir,
        "report_html": report_path,
        "summary_md": md_path,
        "diagnostics_json": diag_path,
        "sample_outputs": sample_outputs,
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Compare external HFR dataset metrics against `main_100k` and render per-dataset visual sample galleries."
    )
    p.add_argument(
        "--reference_jsonl",
        type=str,
        default=None,
        help="Reference baseline manifest JSONL (required unless `--samples_only` is set; e.g. `./outputs/vfi_curation/manifests/curated_main_100k.jsonl`, or `label=path`).",
    )
    p.add_argument("--reference_name", type=str, default="main_100k", help="Display label for the reference baseline.")
    p.add_argument(
        "--external_scores_dir",
        type=str,
        default=None,
        help="Directory to auto-discover all non-empty `*_scores.jsonl` files (e.g. `./outputs/vfi_curation/external_scores`).",
    )
    p.add_argument(
        "--datasets",
        type=str,
        default=None,
        help="Optional comma-separated `label=path` or `path` list of additional/explicit dataset score JSONLs.",
    )
    p.add_argument(
        "--samples_only",
        action="store_true",
        help="Skip metric recomputation & SVG/MD/JSON chart generation; only re-render `samples/` PNGs/MP4s (and refresh HTML if existing SVGs & diagnostics exist).",
    )
    p.add_argument(
        "--sample_datasets",
        type=str,
        default=None,
        help="Optional comma-separated dataset subset to re-render under `--samples_only` (e.g. `adobe240fps,bvi_hfr`).",
    )
    p.add_argument(
        "--no_include_hfr_pooled",
        dest="include_hfr_pooled",
        action="store_false",
        help="Disable adding the aggregated `hfr_all` cohort row when >=2 external datasets are compared.",
    )
    p.set_defaults(include_hfr_pooled=True)
    p.add_argument(
        "--videos_dir",
        type=str,
        default=None,
        help="Multi-source root spec `openvidhd=...,inter4k=...,x4k1000fps_train=...,sportsslomo=...,adobe240fps=...,bvi_hfr=...`.",
    )
    p.add_argument(
        "--openvid_basename_index",
        type=str,
        default=None,
        help="Optional `_video_basename_index.json` for O(1) OpenVidHD video lookup without scanning subdirectories.",
    )
    p.add_argument("--output_dir", type=str, required=True, help="Output directory for charts, samples, JSON, MD & HTML report.")
    p.add_argument("--samples_per_dataset", type=int, default=8, help="Stratified sample rows per dataset contact sheet (default: 8).")
    p.add_argument("--showcase_per_dataset", type=int, default=2, help="Rows per dataset in `05_cross_dataset_showcase.png` (default: 2).")
    p.add_argument("--export_preview_videos", action="store_true", help="Shorthand for `--preview_video_grids 1` (render 1 65-frame 2x2 MP4 per dataset).")
    p.add_argument(
        "--preview_video_grids",
        type=int,
        default=None,
        help="Number of 65-frame 2x2 MP4 preview grids to export per dataset (0=off, 1=`<ds>_preview_2x2.mp4`, N>=2=`<ds>_preview_2x2_01..0N.mp4`, 4 distinct clips/grid).",
    )
    p.add_argument(
        "--preview_tile_size",
        type=str,
        default="416x240",
        help="Single-tile `WxH` resolution for 2x2 MP4 previews (default: `416x240`, exact 1/2 of 832x480; use `832x480` for native training resolution).",
    )
    p.add_argument("--preview_fps", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    run_dataset_comparison(args)


if __name__ == "__main__":
    main()
