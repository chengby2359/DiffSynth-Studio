import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Optional

import numpy as np

# `(metric_key, column_header, direction_or_higher_is_better, decimals)`
# `direction`: `True` (higher is better), `False` (lower is better), or `"target_1"` (closest to 1.0 is best).
QUALITY_COLUMNS = [
    ("psnr_interpolated", "PSNR(inter)↑", True, 2),
    ("ssim_interpolated", "SSIM(inter)↑", True, 4),
    ("lpips_alex_interpolated", "LPIPS↓", False, 4),
    ("flolpips_interpolated", "FloLPIPS↓", False, 4),
    ("fid", "FID↓", False, 2),
    ("fvd_full", "FVD(full)↓", False, 2),
    ("fvd_16f", "FVD(16f)↓", False, 2),
    ("norm_boundary_jump_ratio", "JumpRatio(≈1)", "target_1", 3),
    ("psnr_keyframes", "PSNR(key)↑", True, 2),
]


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

LEADERBOARD_SORT_SPECS: dict[str, tuple[str, str, bool]] = {
    "psnr": ("headline", "psnr_interpolated", True),
    "ssim": ("headline", "ssim_interpolated", True),
    "lpips": ("headline", "lpips_alex_interpolated", False),
    "flolpips": ("headline", "flolpips_interpolated", False),
    "fid": ("headline", "fid", False),
    "fvd_full": ("headline", "fvd_full", False),
    "fvd_16f": ("headline", "fvd_16f", False),
    "e2e_s": ("top", "e2e_s", False),
}
LEADERBOARD_SORT_CHOICES = ("name", "selection", *LEADERBOARD_SORT_SPECS.keys())


def _sort_rows(rows: list[dict], sort_by: str = "name") -> list[dict]:
    if sort_by == "selection":
        return list(rows)
    if sort_by == "name":
        return sorted(rows, key=lambda r: r["method_tag"])
    if sort_by not in LEADERBOARD_SORT_SPECS:
        raise ValueError(f"Unsupported sort_by `{sort_by}`. Expected one of {LEADERBOARD_SORT_CHOICES}.")
    src, key, higher_is_better = LEADERBOARD_SORT_SPECS[sort_by]

    def _sort_key(r: dict):
        raw = r["headline"].get(key) if src == "headline" else r.get(key)
        if raw is None or not np.isfinite(raw):
            return (1, 0.0, r["method_tag"])
        val = float(raw)
        return (0, -val if higher_is_better else val, r["method_tag"])

    return sorted(rows, key=_sort_key)


def discover_method_entries(search_paths: list[str]) -> list[dict]:
    found_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for sp in search_paths:
        abs_sp = os.path.abspath(sp)
        if os.path.isfile(os.path.join(abs_sp, "eval_summary.json")):
            if abs_sp not in seen_dirs:
                seen_dirs.add(abs_sp)
                found_dirs.append(abs_sp)
            continue
        walk_found: list[str] = []
        for root, dirs, files in os.walk(abs_sp):
            if "eval_summary.json" in files:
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
        with open(os.path.join(d, "eval_summary.json"), "r", encoding="utf-8") as f:
            eval_sum = json.load(f)

        eff_sum = {}
        eff_path = os.path.join(d, "efficiency_summary.json")
        if os.path.isfile(eff_path):
            with open(eff_path, "r", encoding="utf-8") as f:
                eff_sum = json.load(f).get("summary", {})

        per_clip_map = {}
        jsonl_path = os.path.join(d, "per_clip_metrics.jsonl")
        if os.path.isfile(jsonl_path):
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        per_clip_map[obj["clip_id"]] = obj

        steady = eff_sum.get("primary_steady_state", {})
        entries.append(
            {
                "dir": d,
                "method_tag": eval_sum["method_tag"],
                "manifest_name": eval_sum["manifest_name"],
                "dataset": eval_sum["dataset"],
                "subset": eval_sum["subset"],
                "interp_factor": eval_sum["interp_factor"],
                "spatial_protocol": eval_sum["spatial_protocol"],
                "valid_str": f"{eval_sum['num_valid_clips']}/{eval_sum['num_manifest_clips']}",
                "headline": eval_sum.get("headline_metrics", {}),
                "e2e_s": steady.get("mean_e2e_s"),
                "ms_per_frame": steady.get("mean_ms_per_output_frame"),
                "nfe": steady.get("mean_total_nfe"),
                "tflops": eff_sum.get("task_tflops"),
                "peak_vram_gib": steady.get("max_peak_allocated_gib"),
                "per_clip": per_clip_map,
            }
        )
    return entries


def _rank_best_and_second(
    values: list[Optional[float]],
    higher_is_better: bool | str,
) -> tuple[Optional[float], Optional[float]]:
    if higher_is_better == "target_1":
        dists = sorted({round(abs(float(v) - 1.0), 12) for v in values if v is not None and np.isfinite(v)})
        if not dists:
            return None, None
        return dists[0], (dists[1] if len(dists) > 1 else None)
    finite = sorted({v for v in values if v is not None and np.isfinite(v)}, reverse=bool(higher_is_better))
    if not finite:
        return None, None
    best = finite[0]
    second = finite[1] if len(finite) > 1 else None
    return best, second


def _fmt_val(
    val: Optional[float],
    decimals: int,
    best: Optional[float] = None,
    second: Optional[float] = None,
    style: str = "md",
    target: Optional[float] = None,
) -> str:
    if val is None or not np.isfinite(val):
        return "-"
    txt = f"{val:.{decimals}f}"
    cmp_val = abs(float(val) - target) if target is not None else float(val)
    if best is not None and abs(cmp_val - best) < 1e-12:
        return f"**{txt}**" if style == "md" else f"\\textbf{{{txt}}}"
    if second is not None and abs(cmp_val - second) < 1e-12:
        return f"<u>{txt}</u>" if style == "md" else f"\\underline{{{txt}}}"
    return txt


def compute_paired_win_rate(
    cand_entry: dict,
    ref_entry: dict,
    metric_key: str,
    higher_is_better: bool,
) -> Optional[str]:
    common_ids = sorted(set(cand_entry["per_clip"].keys()) & set(ref_entry["per_clip"].keys()))
    wins, ties, losses = 0, 0, 0
    for cid in common_ids:
        vc = cand_entry["per_clip"][cid].get(metric_key)
        vr = ref_entry["per_clip"][cid].get(metric_key)
        if vc is None or vr is None or not (np.isfinite(vc) and np.isfinite(vr)):
            continue
        if abs(vc - vr) < 1e-9:
            ties += 1
        elif (vc > vr and higher_is_better) or (vc < vr and not higher_is_better):
            wins += 1
        else:
            losses += 1
    total = wins + ties + losses
    if total == 0:
        return None
    win_pct = 100.0 * wins / total
    return f"{win_pct:.1f}% ({wins}W/{ties}T/{losses}L, N={total})"


def render_markdown_tables(
    grouped: dict[tuple[str, str], list[dict]],
    reference_method: Optional[str] = None,
    sort_by: str = "name",
) -> str:
    lines: list[str] = ["# VFI Public Benchmark Leaderboard\n"]
    for (manifest_name, spatial_protocol), rows in sorted(grouped.items()):
        rows = _sort_rows(rows, sort_by=sort_by)
        lines.append(f"## Benchmark: `{manifest_name}` | Spatial Protocol: `{spatial_protocol}`\n")

        # Determine active rankings per column
        col_ranks = {}
        for m_key, _, hib, _ in QUALITY_COLUMNS:
            col_ranks[m_key] = _rank_best_and_second([r["headline"].get(m_key) for r in rows], hib)
        e2e_ranks = _rank_best_and_second([r["e2e_s"] for r in rows], higher_is_better=False)

        ref_entry = next((r for r in rows if r["method_tag"] == reference_method), None) if reference_method else None

        headers = ["Method", "Valid"] + [hdr for _, hdr, _, _ in QUALITY_COLUMNS] + [
            "E2E (s)↓",
            "ms/f↓",
            "NFE",
            "TFLOPs",
            "VRAM (GiB)",
        ]
        if ref_entry is not None:
            headers.append(f"WinRate vs `{reference_method}` (LPIPS)")

        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join([":---"] + ["---:"] * (len(headers) - 1)) + " |")

        for r in rows:
            cells = [f"`{r['method_tag']}`", r["valid_str"]]
            for m_key, _, hib, dec in QUALITY_COLUMNS:
                b, s = col_ranks[m_key]
                target_val = 1.0 if hib == "target_1" else None
                cells.append(_fmt_val(r["headline"].get(m_key), dec, b, s, style="md", target=target_val))
            cells.append(_fmt_val(r["e2e_s"], 3, e2e_ranks[0], e2e_ranks[1], style="md"))
            cells.append(_fmt_val(r["ms_per_frame"], 1, style="md"))
            cells.append(f"{int(round(r['nfe']))}" if r["nfe"] is not None else "-")
            cells.append(_fmt_val(r["tflops"], 2, style="md"))
            cells.append(_fmt_val(r["peak_vram_gib"], 2, style="md"))
            if ref_entry is not None:
                if r["method_tag"] == reference_method:
                    cells.append("ref")
                else:
                    wr = compute_paired_win_rate(r, ref_entry, "lpips_alex_interpolated", higher_is_better=False)
                    if wr is None:
                        wr = compute_paired_win_rate(r, ref_entry, "psnr_interpolated", higher_is_better=True)
                    cells.append(wr or "-")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def render_latex_tables(grouped: dict[tuple[str, str], list[dict]], sort_by: str = "name") -> str:
    blocks: list[str] = ["% Auto-generated LaTeX booktabs tables for VFI Benchmarks"]
    tex_cols = [
        ("psnr_interpolated", "PSNR$\\uparrow$", True, 2),
        ("ssim_interpolated", "SSIM$\\uparrow$", True, 4),
        ("lpips_alex_interpolated", "LPIPS$\\downarrow$", False, 4),
        ("flolpips_interpolated", "FloLPIPS$\\downarrow$", False, 4),
        ("fid", "FID$\\downarrow$", False, 2),
        ("fvd_full", "FVD$\\downarrow$", False, 2),
    ]
    for (manifest_name, spatial_protocol), rows in sorted(grouped.items()):
        rows = _sort_rows(rows, sort_by=sort_by)
        col_ranks = {
            m_key: _rank_best_and_second([r["headline"].get(m_key) for r in rows], hib)
            for m_key, _, hib, _ in tex_cols
        }
        e2e_ranks = _rank_best_and_second([r["e2e_s"] for r in rows], higher_is_better=False)

        safe_cap = f"{manifest_name} ({spatial_protocol})".replace("_", "\\_")
        blocks.append("\\begin{table}[t]")
        blocks.append("\\centering")
        blocks.append(f"\\caption{{Quantitative and efficiency comparison on {safe_cap}.}}")
        blocks.append("\\begin{tabular}{l" + "c" * (len(tex_cols) + 3) + "}")
        blocks.append("\\toprule")
        hdrs = ["Method"] + [h for _, h, _, _ in tex_cols] + ["Time (s)$\\downarrow$", "NFE", "VRAM (GiB)"]
        blocks.append(" & ".join(hdrs) + " \\\\")
        blocks.append("\\midrule")
        for r in rows:
            m_tex = r["method_tag"].replace("_", "\\_")
            cells = [m_tex]
            for m_key, _, _, dec in tex_cols:
                b, s = col_ranks[m_key]
                cells.append(_fmt_val(r["headline"].get(m_key), dec, b, s, style="tex"))
            cells.append(_fmt_val(r["e2e_s"], 2, e2e_ranks[0], e2e_ranks[1], style="tex"))
            cells.append(f"{int(round(r['nfe']))}" if r["nfe"] is not None else "-")
            cells.append(_fmt_val(r["peak_vram_gib"], 2, style="tex"))
            blocks.append(" & ".join(cells) + " \\\\")
        blocks.append("\\bottomrule")
        blocks.append("\\end{tabular}")
        blocks.append("\\end{table}\n")
    return "\n".join(blocks)


def write_csv_table(entries: list[dict], csv_path: str, sort_by: str = "name") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = (
        ["manifest_name", "spatial_protocol", "method_tag", "valid_clips"]
        + [k for k, _, _, _ in QUALITY_COLUMNS]
        + ["e2e_s", "ms_per_frame", "nfe", "tflops", "peak_vram_gib"]
    )
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        grouped[(e["manifest_name"], e["spatial_protocol"])].append(e)

    ordered_entries: list[dict] = []
    for _, rows in sorted(grouped.items()):
        ordered_entries.extend(_sort_rows(rows, sort_by=sort_by))

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in ordered_entries:
            row = {
                "manifest_name": r["manifest_name"],
                "spatial_protocol": r["spatial_protocol"],
                "method_tag": r["method_tag"],
                "valid_clips": r["valid_str"],
                "e2e_s": r["e2e_s"],
                "ms_per_frame": r["ms_per_frame"],
                "nfe": r["nfe"],
                "tflops": r["tflops"],
                "peak_vram_gib": r["peak_vram_gib"],
            }
            for k, _, _, _ in QUALITY_COLUMNS:
                row[k] = r["headline"].get(k)
            writer.writerow(row)


def export_leaderboard_from_entries(
    entries: list[dict],
    output_dir: str,
    reference_method: Optional[str] = None,
    sort_by: str = "name",
    print_stdout: bool = True,
) -> dict[str, str]:
    if not entries:
        raise ValueError("Cannot export leaderboard from an empty entry list.")

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        grouped[(e["manifest_name"], e["spatial_protocol"])].append(e)

    out_dir = os.path.abspath(output_dir)
    os.makedirs(out_dir, exist_ok=True)

    md_text = render_markdown_tables(grouped, reference_method=reference_method, sort_by=sort_by)
    tex_text = render_latex_tables(grouped, sort_by=sort_by)
    md_path = os.path.join(out_dir, "leaderboard.md")
    tex_path = os.path.join(out_dir, "leaderboard.tex")
    csv_path = os.path.join(out_dir, "leaderboard.csv")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_text)
    write_csv_table(entries, csv_path, sort_by=sort_by)

    if print_stdout:
        print(md_text)
        print(f"[Leaderboard] Exported:\n  - `{md_path}`\n  - `{csv_path}`\n  - `{tex_path}`")
    return {
        "md": md_path,
        "csv": csv_path,
        "tex": tex_path,
        "markdown": md_text,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate evaluated VFI benchmark directories into Markdown, CSV, and LaTeX leaderboards."
    )
    parser.add_argument(
        "--search_dirs",
        type=str,
        nargs="+",
        required=True,
        help="Root directory (or multiple method directories) containing `eval_summary.json`.",
    )
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write `leaderboard.{md,csv,tex}`.")
    parser.add_argument(
        "--reference_method",
        type=str,
        default=None,
        help="Optional `method_tag` to compute paired clip-level win/tie/loss rates against.",
    )
    parser.add_argument(
        "--sort_by",
        choices=LEADERBOARD_SORT_CHOICES,
        default="name",
        help="Row ordering within each benchmark table (`name`, `selection`, or a metric key).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    entries = discover_method_entries(args.search_dirs)
    if not entries:
        raise ValueError(f"No `eval_summary.json` files found under `{args.search_dirs}`.")
    export_leaderboard_from_entries(
        entries=entries,
        output_dir=args.output_dir,
        reference_method=args.reference_method,
        sort_by=args.sort_by,
        print_stdout=True,
    )


if __name__ == "__main__":
    main()
