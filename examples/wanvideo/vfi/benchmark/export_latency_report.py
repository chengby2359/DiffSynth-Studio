from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from typing import Optional

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.manifest_schema import SPATIAL_PROTOCOLS, write_json_atomic

_SKIP_WALK_DIRS = frozenset(
    {
        "predictions",
        "videos",
        "input_low",
        "previews",
        "comparisons",
        "compare_previews",
        "leaderboards",
        "latency_reports",
        "__pycache__",
        ".git",
    }
)

LATENCY_SORT_CHOICES = ("e2e_s", "name", "ms_per_frame", "peak_vram_gib")


def _infer_manifest_and_protocol_from_path(method_dir: str) -> tuple[str, str]:
    parent_dir = os.path.dirname(os.path.abspath(method_dir))
    parent_name = os.path.basename(parent_dir)
    grandparent_name = os.path.basename(os.path.dirname(parent_dir))
    if parent_name in SPATIAL_PROTOCOLS:
        return (grandparent_name or "unknown_manifest"), parent_name
    return (parent_name or "unknown_manifest"), "unknown_protocol"


def _summarize_frames_span(per_clip: list[dict]) -> str:
    if not per_clip:
        return "-"
    in_set = sorted({int(r["num_input_frames"]) for r in per_clip if r.get("num_input_frames") is not None})
    out_set = sorted({int(r["num_output_frames"]) for r in per_clip if r.get("num_output_frames") is not None})
    if not in_set or not out_set:
        return "-"
    in_str = str(in_set[0]) if len(in_set) == 1 else f"{in_set[0]}..{in_set[-1]}"
    out_str = str(out_set[0]) if len(out_set) == 1 else f"{out_set[0]}..{out_set[-1]}"
    return f"{in_str}→{out_str}"


def _summarize_resolution(per_clip: list[dict], fallback: Optional[str]) -> str:
    res_set = sorted({str(r["resolution"]) for r in per_clip if r.get("resolution")})
    if len(res_set) == 1:
        return res_set[0]
    if len(res_set) > 1:
        return f"mixed({len(res_set)}:{res_set[0]}..)"
    return str(fallback or "-")


def discover_latency_entries(search_paths: list[str]) -> list[dict]:
    """
    Discover all method directories containing `efficiency_summary.json` (without requiring
    GT `eval_summary.json`), pairing each with sibling `run_meta.json` when available.
    """
    found_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for sp in search_paths:
        abs_sp = os.path.abspath(sp)
        if not os.path.isdir(abs_sp):
            continue
        if os.path.isfile(os.path.join(abs_sp, "efficiency_summary.json")):
            if abs_sp not in seen_dirs:
                seen_dirs.add(abs_sp)
                found_dirs.append(abs_sp)
            continue
        walk_found: list[str] = []
        for root, dirs, files in os.walk(abs_sp):
            if "efficiency_summary.json" in files:
                walk_found.append(root)
                dirs[:] = []
                continue
            dirs[:] = [d for d in sorted(dirs) if d not in _SKIP_WALK_DIRS]
        for d in sorted(walk_found):
            if d not in seen_dirs:
                seen_dirs.add(d)
                found_dirs.append(d)

    entries: list[dict] = []
    for d in found_dirs:
        eff_path = os.path.join(d, "efficiency_summary.json")
        with open(eff_path, "r", encoding="utf-8") as f:
            eff_raw = json.load(f)

        run_meta: dict = {}
        meta_path = os.path.join(d, "run_meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    loaded_meta = json.load(f)
                if isinstance(loaded_meta, dict):
                    run_meta = loaded_meta
            except Exception:
                run_meta = {}

        inferred_manifest, inferred_proto = _infer_manifest_and_protocol_from_path(d)
        manifest_name = str(run_meta.get("manifest_name") or inferred_manifest)
        spatial_protocol = str(run_meta.get("spatial_protocol") or inferred_proto)
        method_tag = str(eff_raw.get("method_tag") or run_meta.get("method_tag") or os.path.basename(d))
        method_type = str(run_meta.get("method") or method_tag)

        eff_sum = eff_raw.get("summary") or {}
        steady = eff_sum.get("primary_steady_state") or {}
        per_clip = eff_raw.get("per_clip") or []
        stage_share = steady.get("stage_share_pct") or {}

        num_measured = int(steady.get("num_clips") or len(per_clip))
        num_total = eff_sum.get("num_total_clips") or run_meta.get("num_total_clips")
        clips_str = f"{num_measured}/{num_total}" if num_total is not None else str(num_measured)

        has_stage_breakdown = (
            steady.get("mean_encoder_s") is not None
            and steady.get("mean_dit_s") is not None
            and steady.get("mean_decoder_s") is not None
        )

        # Backfill `pad_overhead_s` gracefully for historical `efficiency_summary.json` files
        mean_pad_s = steady.get("mean_pad_overhead_s")
        pad_pct = stage_share.get("pad_overhead_pct")
        if has_stage_breakdown and mean_pad_s is None and steady.get("mean_e2e_s") is not None:
            mean_pad_s = max(
                0.0,
                float(steady["mean_e2e_s"])
                - (float(steady["mean_encoder_s"]) + float(steady["mean_dit_s"]) + float(steady["mean_decoder_s"])),
            )
            if float(steady["mean_e2e_s"]) > 0:
                pad_pct = round(100.0 * mean_pad_s / float(steady["mean_e2e_s"]), 2)

        entries.append(
            {
                "dir": d,
                "method": method_type,
                "method_tag": method_tag,
                "manifest_name": manifest_name,
                "spatial_protocol": spatial_protocol,
                "interp_factor": run_meta.get("interp_factor"),
                "gpu_name": eff_sum.get("gpu_name"),
                "clips_str": clips_str,
                "num_clips": num_measured,
                "num_total_clips": int(num_total) if num_total is not None else num_measured,
                "used_steady_state": bool(eff_sum.get("used_steady_state_subset", False)),
                "resolution": _summarize_resolution(per_clip, eff_sum.get("sample_resolution")),
                "frames_span": _summarize_frames_span(per_clip),
                "e2e_mean_s": steady.get("mean_e2e_s"),
                "e2e_median_s": steady.get("median_e2e_s"),
                "e2e_std_s": steady.get("std_e2e_s"),
                "ms_per_output_frame": steady.get("mean_ms_per_output_frame"),
                "ms_per_interpolated_frame": steady.get("mean_ms_per_interpolated_frame"),
                "effective_output_fps": steady.get("effective_output_fps"),
                "nfe": steady.get("mean_total_nfe"),
                "tflops": eff_sum.get("task_tflops"),
                "peak_vram_gib": steady.get("max_peak_allocated_gib"),
                "peak_reserved_gib": steady.get("max_peak_reserved_gib"),
                "has_stage_breakdown": has_stage_breakdown,
                "encoder_mean_s": steady.get("mean_encoder_s"),
                "encoder_pct": stage_share.get("encoder_pct"),
                "dit_mean_s": steady.get("mean_dit_s"),
                "dit_pct": stage_share.get("dit_pct"),
                "dit_per_step_ms": (
                    float(steady["mean_dit_per_step_s"]) * 1000.0
                    if steady.get("mean_dit_per_step_s") is not None
                    else None
                ),
                "vfi_cond_prefill_mean_s": steady.get("mean_vfi_cond_prefill_s"),
                "dit_denoise_mean_s": steady.get("mean_dit_denoise_s"),
                "dit_denoise_per_step_ms": (
                    float(steady["mean_dit_denoise_per_step_s"]) * 1000.0
                    if steady.get("mean_dit_denoise_per_step_s") is not None
                    else None
                ),
                "decoder_mean_s": steady.get("mean_decoder_s"),
                "decoder_pct": stage_share.get("decoder_pct"),
                "pad_overhead_mean_s": mean_pad_s,
                "pad_overhead_pct": pad_pct,
                "vfi_cond_mode": run_meta.get("vfi_cond_mode"),
                "vfi_token_attn_mode": run_meta.get("vfi_token_attn_mode"),
                "vfi_use_kv_cache": run_meta.get("vfi_use_kv_cache"),
                "tiled": run_meta.get("tiled"),
                "per_clip": per_clip,
            }
        )
    return entries


def _sort_latency_rows(rows: list[dict], sort_by: str = "e2e_s") -> list[dict]:
    if sort_by == "name":
        return sorted(rows, key=lambda r: r["method_tag"])
    key_map = {
        "e2e_s": "e2e_mean_s",
        "ms_per_frame": "ms_per_output_frame",
        "peak_vram_gib": "peak_vram_gib",
    }
    if sort_by not in key_map:
        raise ValueError(f"Unsupported sort_by `{sort_by}`. Expected one of {LATENCY_SORT_CHOICES}.")
    field = key_map[sort_by]

    def _k(r: dict):
        v = r.get(field)
        if v is None or not np.isfinite(v):
            return (1, 0.0, r["method_tag"])
        return (0, float(v), r["method_tag"])

    return sorted(rows, key=_k)


def _rank_lowest_two(values: list[Optional[float]]) -> tuple[Optional[float], Optional[float]]:
    finite = sorted({float(v) for v in values if v is not None and np.isfinite(v)})
    if not finite:
        return None, None
    return finite[0], (finite[1] if len(finite) > 1 else None)


def _fmt_num(
    val: Optional[float],
    decimals: int = 3,
    best: Optional[float] = None,
    second: Optional[float] = None,
) -> str:
    if val is None or not np.isfinite(val):
        return "-"
    txt = f"{float(val):.{decimals}f}"
    if best is not None and abs(float(val) - best) < 1e-12:
        return f"**{txt}**"
    if second is not None and abs(float(val) - second) < 1e-12:
        return f"<u>{txt}</u>"
    return txt


def _fmt_stage_cell(sec: Optional[float], pct: Optional[float]) -> str:
    if sec is None or not np.isfinite(sec):
        return "-"
    if pct is not None and np.isfinite(pct):
        return f"{float(sec):.3f}s ({float(pct):.1f}%)"
    return f"{float(sec):.3f}s"


def render_latency_markdown(
    grouped: dict[tuple[str, str], list[dict]],
    sort_by: str = "e2e_s",
    include_per_clip: bool = False,
) -> str:
    lines: list[str] = ["# VFI Cross-Method Inference Latency Report\n"]
    for (manifest_name, spatial_protocol), rows in sorted(grouped.items()):
        rows = _sort_latency_rows(rows, sort_by=sort_by)
        gpu_names = sorted({str(r["gpu_name"]) for r in rows if r.get("gpu_name")})
        gpu_desc = f" | GPU: `{', '.join(gpu_names)}`" if gpu_names else ""
        lines.append(f"## Dataset: `{manifest_name}` | Spatial Protocol: `{spatial_protocol}`{gpu_desc}\n")

        # Table 1: All-Method E2E Latency Comparison
        lines.append("### 1. Cross-Method End-to-End Inference Latency (Steady-State, Pure Model Inference)\n")
        e2e_b, e2e_s = _rank_lowest_two([r["e2e_mean_s"] for r in rows])
        msf_b, msf_s = _rank_lowest_two([r["ms_per_output_frame"] for r in rows])

        headers = [
            "Method",
            "Clips",
            "Resolution",
            "Frames (In→Out)",
            "E2E Mean (s)↓",
            "E2E Median (s)",
            "E2E Std (s)",
            "ms/out_f↓",
            "ms/interp_f↓",
            "Eff. FPS↑",
            "NFE",
            "Peak VRAM (GiB)",
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join([":---"] + ["---:"] * (len(headers) - 1)) + " |")
        for r in rows:
            cells = [
                f"`{r['method_tag']}`",
                r["clips_str"],
                r["resolution"],
                r["frames_span"],
                _fmt_num(r["e2e_mean_s"], 3, e2e_b, e2e_s),
                _fmt_num(r["e2e_median_s"], 3),
                _fmt_num(r["e2e_std_s"], 3),
                _fmt_num(r["ms_per_output_frame"], 1, msf_b, msf_s),
                _fmt_num(r["ms_per_interpolated_frame"], 1),
                _fmt_num(r["effective_output_fps"], 2),
                f"{int(round(r['nfe']))}" if r["nfe"] is not None else "-",
                _fmt_num(r["peak_vram_gib"], 2),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

        # Table 2: Stage-Level Breakdown for Our Method (`wan_vfi` and any stage-instrumented methods)
        staged_rows = [r for r in rows if r["has_stage_breakdown"]]
        if staged_rows:
            lines.append("### 2. Stage-Level Latency Breakdown (Our Method / Stage-Instrumented Models)\n")
            has_prefill = any(r.get("vfi_cond_prefill_mean_s") is not None for r in staged_rows)
            s_headers = [
                "Method",
                "Tiled",
                "E2E (s)",
                "Encoder (s / %)",
                "DiT Total (s / %)",
                "DiT ms/step",
            ]
            if has_prefill:
                s_headers.extend(["Cond Prefill (s)", "Denoise (s / ms/step)"])
            s_headers.extend(["Decoder (s / %)", "Pad/Other (s / %)", "Peak VRAM (GiB)"])

            lines.append("| " + " | ".join(s_headers) + " |")
            lines.append("| " + " | ".join([":---"] + ["---:"] * (len(s_headers) - 1)) + " |")
            for r in staged_rows:
                tiled_str = "yes" if r.get("tiled") is True else ("no" if r.get("tiled") is False else "-")
                s_cells = [
                    f"`{r['method_tag']}`",
                    tiled_str,
                    _fmt_num(r["e2e_mean_s"], 3),
                    _fmt_stage_cell(r["encoder_mean_s"], r["encoder_pct"]),
                    _fmt_stage_cell(r["dit_mean_s"], r["dit_pct"]),
                    _fmt_num(r["dit_per_step_ms"], 1),
                ]
                if has_prefill:
                    pf_s = r.get("vfi_cond_prefill_mean_s")
                    dn_s = r.get("dit_denoise_mean_s")
                    dn_ms = r.get("dit_denoise_per_step_ms")
                    s_cells.append(_fmt_num(pf_s, 3))
                    if dn_s is not None and dn_ms is not None:
                        s_cells.append(f"{float(dn_s):.3f}s ({float(dn_ms):.1f}ms)")
                    else:
                        s_cells.append(_fmt_num(dn_s, 3))
                s_cells.extend(
                    [
                        _fmt_stage_cell(r["decoder_mean_s"], r["decoder_pct"]),
                        _fmt_stage_cell(r["pad_overhead_mean_s"], r["pad_overhead_pct"]),
                        _fmt_num(r["peak_vram_gib"], 2),
                    ]
                )
                lines.append("| " + " | ".join(s_cells) + " |")
            lines.append("")

        if include_per_clip:
            clip_ids = sorted({str(c["clip_id"]) for r in rows for c in r.get("per_clip", []) if c.get("clip_id")})
            if clip_ids:
                lines.append("### 3. Per-Video E2E Latency Matrix (seconds)\n")
                p_headers = ["Clip ID"] + [f"`{r['method_tag']}`" for r in rows]
                lines.append("| " + " | ".join(p_headers) + " |")
                lines.append("| " + " | ".join([":---"] + ["---:"] * len(rows)) + " |")
                per_method_map = [
                    {str(c["clip_id"]): c for c in r.get("per_clip", []) if c.get("clip_id")}
                    for r in rows
                ]
                for cid in clip_ids:
                    p_cells = [f"`{cid}`"]
                    for m_map in per_method_map:
                        rec = m_map.get(cid)
                        p_cells.append(_fmt_num(rec.get("e2e_s") if rec else None, 3))
                    lines.append("| " + " | ".join(p_cells) + " |")
                lines.append("")
    return "\n".join(lines)


def write_latency_csv(entries: list[dict], csv_path: str, sort_by: str = "e2e_s") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = [
        "manifest_name",
        "spatial_protocol",
        "method_tag",
        "method",
        "clips",
        "resolution",
        "frames_span",
        "tiled",
        "e2e_mean_s",
        "e2e_median_s",
        "e2e_std_s",
        "ms_per_output_frame",
        "ms_per_interpolated_frame",
        "effective_output_fps",
        "nfe",
        "tflops",
        "peak_vram_gib",
        "peak_reserved_gib",
        "encoder_mean_s",
        "encoder_pct",
        "dit_mean_s",
        "dit_pct",
        "dit_per_step_ms",
        "vfi_cond_prefill_mean_s",
        "dit_denoise_mean_s",
        "dit_denoise_per_step_ms",
        "decoder_mean_s",
        "decoder_pct",
        "pad_overhead_mean_s",
        "pad_overhead_pct",
        "gpu_name",
    ]
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        grouped[(e["manifest_name"], e["spatial_protocol"])].append(e)

    ordered: list[dict] = []
    for _, rows in sorted(grouped.items()):
        ordered.extend(_sort_latency_rows(rows, sort_by=sort_by))

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in ordered:
            writer.writerow(
                {
                    "manifest_name": r["manifest_name"],
                    "spatial_protocol": r["spatial_protocol"],
                    "method_tag": r["method_tag"],
                    "method": r["method"],
                    "clips": r["clips_str"],
                    "resolution": r["resolution"],
                    "frames_span": r["frames_span"],
                    "tiled": r["tiled"],
                    "e2e_mean_s": r["e2e_mean_s"],
                    "e2e_median_s": r["e2e_median_s"],
                    "e2e_std_s": r["e2e_std_s"],
                    "ms_per_output_frame": r["ms_per_output_frame"],
                    "ms_per_interpolated_frame": r["ms_per_interpolated_frame"],
                    "effective_output_fps": r["effective_output_fps"],
                    "nfe": r["nfe"],
                    "tflops": r["tflops"],
                    "peak_vram_gib": r["peak_vram_gib"],
                    "peak_reserved_gib": r["peak_reserved_gib"],
                    "encoder_mean_s": r["encoder_mean_s"],
                    "encoder_pct": r["encoder_pct"],
                    "dit_mean_s": r["dit_mean_s"],
                    "dit_pct": r["dit_pct"],
                    "dit_per_step_ms": r["dit_per_step_ms"],
                    "vfi_cond_prefill_mean_s": r["vfi_cond_prefill_mean_s"],
                    "dit_denoise_mean_s": r["dit_denoise_mean_s"],
                    "dit_denoise_per_step_ms": r["dit_denoise_per_step_ms"],
                    "decoder_mean_s": r["decoder_mean_s"],
                    "decoder_pct": r["decoder_pct"],
                    "pad_overhead_mean_s": r["pad_overhead_mean_s"],
                    "pad_overhead_pct": r["pad_overhead_pct"],
                    "gpu_name": r["gpu_name"],
                }
            )


def export_latency_report_from_entries(
    entries: list[dict],
    output_dir: str,
    sort_by: str = "e2e_s",
    include_per_clip: bool = True,
    print_stdout: bool = True,
) -> dict[str, str]:
    if not entries:
        raise ValueError("Cannot export latency report from an empty entry list.")

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        grouped[(e["manifest_name"], e["spatial_protocol"])].append(e)

    out_dir = os.path.abspath(output_dir)
    os.makedirs(out_dir, exist_ok=True)

    md_text = render_latency_markdown(grouped, sort_by=sort_by, include_per_clip=include_per_clip)
    md_path = os.path.join(out_dir, "latency_summary.md")
    csv_path = os.path.join(out_dir, "latency_summary.csv")
    json_path = os.path.join(out_dir, "latency_summary.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    write_latency_csv(entries, csv_path, sort_by=sort_by)

    json_groups: dict[str, list[dict]] = {}
    for (m_name, proto), rows in sorted(grouped.items()):
        json_groups[f"{m_name}:{proto}"] = _sort_latency_rows(rows, sort_by=sort_by)
    write_json_atomic(
        json_path,
        {
            "sort_by": sort_by,
            "num_entries": len(entries),
            "groups": json_groups,
        },
    )

    if print_stdout:
        print(md_text)
        print(f"[LatencyReport] Exported:\n  - `{md_path}`\n  - `{csv_path}`\n  - `{json_path}`")
    return {
        "md": md_path,
        "csv": csv_path,
        "json": json_path,
        "markdown": md_text,
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate `efficiency_summary.json` files across VFI methods (with or without GT) into "
            "Markdown, CSV, and JSON latency tables including per-stage breakdown for Wan-VFI."
        )
    )
    parser.add_argument(
        "--search_dirs",
        type=str,
        nargs="+",
        required=True,
        help="Root directory (or multiple method directories) containing `efficiency_summary.json`.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to write `latency_summary.{md,csv,json}`.",
    )
    parser.add_argument(
        "--sort_by",
        choices=LATENCY_SORT_CHOICES,
        default="e2e_s",
        help="Row ordering within each `(manifest, protocol)` table (default: `e2e_s`).",
    )
    parser.add_argument(
        "--no_per_clip",
        dest="include_per_clip",
        action="store_false",
        default=True,
        help="Omit the per-video E2E latency matrix section from `latency_summary.md`.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    entries = discover_latency_entries(args.search_dirs)
    if not entries:
        raise ValueError(f"No `efficiency_summary.json` files found under `{args.search_dirs}`.")
    export_latency_report_from_entries(
        entries=entries,
        output_dir=args.output_dir,
        sort_by=args.sort_by,
        include_per_clip=args.include_per_clip,
        print_stdout=True,
    )


if __name__ == "__main__":
    main()
