import argparse
from collections import Counter, defaultdict
import json
import math
import os
import random
import sys
from typing import Optional

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation.quality_metrics import (
    compute_composite_vfi_score,
    passes_hard_quality_gates,
)
from examples.wanvideo.vfi.data_curation.schema import (
    MOTION_BUCKETS,
    PRESET_SPECS,
    CuratedWindowRecord,
    CurationGateConfig,
    PresetSpec,
    load_window_records_jsonl,
    save_window_records_jsonl,
)
from examples.wanvideo.vfi.data_curation.score_openvidhd import (
    is_path_excluded,
    load_exclude_set,
    stage0_filter_openvidhd_metadata,
)


def compute_bucket_entropy_bits(bucket_counts: dict[str, int]) -> float:
    total = sum(bucket_counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for b in MOTION_BUCKETS:
        c = bucket_counts.get(b, 0)
        if c > 0:
            p = float(c) / float(total)
            ent -= p * math.log2(p)
    return round(ent, 4)


def _parse_source_ratios_arg(spec: Optional[str]) -> Optional[dict[str, float]]:
    if not spec:
        return None
    out: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                f"Invalid `--source_ratios` token `{part}`; expected `key=ratio` pairs like `openvidhd=0.80,hfr=0.15,synthetic=0.05`."
            )
        k, v = part.split("=", 1)
        out[k.strip().lower()] = float(v.strip())
    if not out:
        return None
    return out


DEFAULT_SAME_STRIDE_DEDUP_GROUPS: frozenset[str] = frozenset({"hfr"})


def _deduplicate_per_source_video(
    records: list[CuratedWindowRecord],
    max_windows_per_video: int = 2,
    same_stride_only: bool = False,
) -> list[CuratedWindowRecord]:
    """
    Keep at most `max_windows_per_video` non-overlapping highest-scoring windows per `source_video_id`.
    When `same_stride_only=True`, temporal overlap is checked only among windows sharing the same
    `sample_stride` (matching `ingest_external_datasets.py` multi-stride HFR harvesting), while
    `max_windows_per_video` still caps total windows per source video across all strides.
    """
    sorted_recs = sorted(records, key=lambda r: (r.vfi_quality_score, r.flow_residual_p95, r.clip_id), reverse=True)
    by_vid: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
    kept: list[CuratedWindowRecord] = []

    for rec in sorted_recs:
        prev_list = by_vid[rec.source_video_id]
        if len(prev_list) >= max_windows_per_video:
            continue
        overlaps = any(
            (not same_stride_only or int(rec.sample_stride) == int(p.sample_stride))
            and not (rec.end_frame < p.start_frame or rec.start_frame > p.end_frame)
            for p in prev_list
        )
        if not overlaps:
            prev_list.append(rec)
            kept.append(rec)
    return kept


def _allocate_quotas_with_redistribution(
    target_total: int,
    desired_ratios: dict[str, float],
    available_counts: dict[str, int],
    priority_order: tuple[str, ...],
) -> dict[str, int]:
    """
    Allocate integer quotas summing up to `min(target_total, sum(available_counts))`,
    automatically redistributing any deficit from scarce categories to available categories
    following `priority_order`.
    """
    active_keys = [k for k in priority_order if available_counts.get(k, 0) > 0]
    if not active_keys or target_total <= 0:
        return {k: 0 for k in priority_order}

    max_possible = sum(available_counts[k] for k in active_keys)
    goal = min(target_total, max_possible)

    ratio_sum = sum(max(0.0, desired_ratios.get(k, 0.0)) for k in active_keys)
    if ratio_sum <= 1e-8:
        norm_ratios = {k: 1.0 / len(active_keys) for k in active_keys}
    else:
        norm_ratios = {k: max(0.0, desired_ratios.get(k, 0.0)) / ratio_sum for k in active_keys}

    alloc = {k: 0 for k in priority_order}
    for k in active_keys:
        alloc[k] = min(available_counts[k], int(round(goal * norm_ratios[k])))

    # Reconcile rounding or scarcity deficits/surpluses
    diff = goal - sum(alloc.values())
    while diff > 0:
        progressed = False
        for k in priority_order:
            if diff <= 0:
                break
            if alloc.get(k, 0) < available_counts.get(k, 0):
                alloc[k] += 1
                diff -= 1
                progressed = True
        if not progressed:
            break

    while diff < 0:
        for k in reversed(priority_order):
            if diff >= 0:
                break
            if alloc.get(k, 0) > 0:
                alloc[k] -= 1
                diff += 1
    return alloc


def select_stratified_subset(
    clean_pool: list[CuratedWindowRecord],
    spec: PresetSpec,
    max_windows_per_video: int = 2,
    max_windows_per_video_by_group: Optional[dict[str, int]] = None,
    same_stride_dedup_groups: Optional[set[str] | frozenset[str]] = None,
    target_size_override: Optional[int] = None,
    source_ratios_override: Optional[dict[str, float]] = None,
) -> list[CuratedWindowRecord]:
    """
    Select a stratified high-quality subset according to `PresetSpec`:
      1) Filter by `allowed_buckets` (excluding zero-quota buckets like `easy` in `anneal_20k`)
         and `min_blur_ratio` FIRST so ineligible windows cannot crowd out qualified windows
         from the same source video;
      2) Filter by `min_sharpness_quantile` within each `source_group`;
      3) Enforce per-source-group `max_windows_per_video` non-overlapping deduplication ONLY
         among preset-eligible candidates (by default, `hfr` deduplicates overlaps within the
         same `sample_stride` so multi-stride HFR windows can coexist up to the per-video cap);
      4) Allocate across `source_group` (`openvidhd`, `hfr`, `synthetic`) with automatic fallback;
      5) Within each `source_group`, allocate across `motion_bucket` taking the top `vfi_quality_score`.
    """
    target_total = int(target_size_override) if target_size_override is not None else spec.target_size
    if not clean_pool or target_total <= 0:
        return []

    # Step 1: Preset-level bucket & blur eligibility BEFORE per-video overlap deduplication
    allowed_buckets = {b for b, ratio in spec.bucket_ratios.items() if ratio > 0.0}
    by_src_raw: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
    for r in clean_pool:
        if r.blur_ratio >= spec.min_blur_ratio and r.motion_bucket in allowed_buckets:
            by_src_raw[r.source_group].append(r)

    # Step 2 & 3: Per-source sharpness quantile gate, followed by non-overlapping video cap
    filtered_by_src: dict[str, list[CuratedWindowRecord]] = {}
    group_caps = max_windows_per_video_by_group or {}
    same_stride_groups = (
        DEFAULT_SAME_STRIDE_DEDUP_GROUPS
        if same_stride_dedup_groups is None
        else frozenset(same_stride_dedup_groups)
    )
    for sg, recs in by_src_raw.items():
        if not recs:
            continue
        if spec.min_sharpness_quantile > 0.0 and len(recs) >= 10:
            q_val = float(np.quantile([x.sharpness for x in recs], spec.min_sharpness_quantile))
            eligible_sg = [x for x in recs if x.sharpness >= q_val]
        else:
            eligible_sg = list(recs)
        sg_cap = max(1, int(group_caps.get(sg, max_windows_per_video)))
        deduped_sg = _deduplicate_per_source_video(
            eligible_sg,
            max_windows_per_video=sg_cap,
            same_stride_only=(sg in same_stride_groups),
        )
        if deduped_sg:
            filtered_by_src[sg] = deduped_sg

    if not filtered_by_src:
        return []

    src_order = ("hfr", "synthetic", "openvidhd")
    src_avail = {sg: len(filtered_by_src.get(sg, [])) for sg in src_order}
    desired_src_ratios = source_ratios_override if source_ratios_override is not None else spec.source_ratios
    src_quotas = _allocate_quotas_with_redistribution(
        target_total=target_total,
        desired_ratios=desired_src_ratios,
        available_counts=src_avail,
        priority_order=("hfr", "synthetic", "openvidhd"),
    )

    selected: list[CuratedWindowRecord] = []
    bucket_priority = tuple(b for b in ("hard", "extreme", "medium", "easy") if b in allowed_buckets)
    for sg in ("openvidhd", "hfr", "synthetic"):
        sg_goal = src_quotas.get(sg, 0)
        if sg_goal <= 0:
            continue
        sg_pool = filtered_by_src.get(sg, [])
        by_bkt: dict[str, list[CuratedWindowRecord]] = defaultdict(list)
        for r in sg_pool:
            by_bkt[r.motion_bucket].append(r)
        for b in by_bkt:
            by_bkt[b].sort(key=lambda r: (r.vfi_quality_score, r.flow_residual_p95, r.clip_id), reverse=True)

        bkt_avail = {b: len(by_bkt.get(b, [])) for b in MOTION_BUCKETS}
        bkt_quotas = _allocate_quotas_with_redistribution(
            target_total=sg_goal,
            desired_ratios=spec.bucket_ratios,
            available_counts=bkt_avail,
            priority_order=bucket_priority,
        )
        for b in MOTION_BUCKETS:
            q = bkt_quotas.get(b, 0)
            if q > 0:
                selected.extend(by_bkt[b][:q])

    selected.sort(key=lambda r: r.clip_id)
    return selected


def subsample_nested_half(
    parent_records: list[CuratedWindowRecord],
    child_target_size: int,
) -> list[CuratedWindowRecord]:
    """
    Guarantee strict subset nesting (`child ⊂ parent`) with identical `(source_group, motion_bucket)`
    proportions by ranking each stratum of `parent_records` by `vfi_quality_score` and selecting
    evenly spaced ranks (preserving full score range & bucket distribution of `parent_records`).
    """
    if len(parent_records) <= child_target_size:
        return list(parent_records)

    ratio = float(child_target_size) / float(len(parent_records))
    strata: dict[tuple[str, str], list[CuratedWindowRecord]] = defaultdict(list)
    for r in parent_records:
        strata[(r.source_group, r.motion_bucket)].append(r)

    child: list[CuratedWindowRecord] = []
    leftovers: list[CuratedWindowRecord] = []
    for key in sorted(strata.keys()):
        group = sorted(strata[key], key=lambda r: (r.vfi_quality_score, r.clip_id), reverse=True)
        k = int(round(len(group) * ratio))
        k = min(len(group), max(0, k))
        if k > 0:
            chosen_idx = set(np.linspace(0, len(group) - 1, num=k, dtype=int).tolist())
            for i, rec in enumerate(group):
                if i in chosen_idx:
                    child.append(rec)
                else:
                    leftovers.append(rec)
        else:
            leftovers.extend(group)

    leftovers.sort(key=lambda r: (r.vfi_quality_score, r.clip_id), reverse=True)
    while len(child) < child_target_size and leftovers:
        child.append(leftovers.pop(0))
    if len(child) > child_target_size:
        child.sort(key=lambda r: (r.vfi_quality_score, r.clip_id), reverse=True)
        child = child[:child_target_size]

    child.sort(key=lambda r: r.clip_id)
    return child


def summarize_corpus_quality(records: list[CuratedWindowRecord], name: str) -> dict:
    if not records:
        return {"name": name, "num_windows": 0}

    bkt = Counter(r.motion_bucket for r in records)
    src = Counter(r.source_group for r in records)
    src_ds = Counter(r.source_dataset for r in records)
    unique_vids = len({r.source_video_id for r in records})

    def _stat(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "p50": round(float(np.quantile(arr, 0.50)), 4),
            "p90": round(float(np.quantile(arr, 0.90)), 4),
        }

    return {
        "name": name,
        "num_windows": len(records),
        "unique_source_videos": unique_vids,
        "source_diversity_ratio": round(float(unique_vids) / float(len(records)), 4),
        "motion_bucket_counts": {b: bkt.get(b, 0) for b in MOTION_BUCKETS},
        "motion_bucket_ratios": {b: round(bkt.get(b, 0) / len(records), 4) for b in MOTION_BUCKETS},
        "motion_bucket_entropy_bits": compute_bucket_entropy_bits(bkt),
        "source_group_counts": dict(sorted(src.items())),
        "source_dataset_counts": dict(sorted(src_ds.items())),
        "metrics": {
            "vfi_quality_score": _stat([r.vfi_quality_score for r in records]),
            "sharpness": _stat([r.sharpness for r in records]),
            "blur_ratio": _stat([r.blur_ratio for r in records]),
            "flow_p95_480p": _stat([r.flow_p95_480p for r in records]),
            "flow_residual_p95": _stat([r.flow_residual_p95 for r in records]),
            "flow_nonlinearity": _stat([r.flow_nonlinearity for r in records]),
            "vfi_info_gain": _stat([r.vfi_info_gain for r in records]),
            "linear_psnr": _stat([r.linear_psnr for r in records]),
        },
    }


def export_random_unfiltered_baseline(
    output_path: str,
    target_size: int,
    videos_dir: str,
    metadata_path: Optional[str] = None,
    pilot_pool_jsonl: Optional[str] = None,
    exclude_list_path: Optional[str] = None,
    seed: int = 42,
) -> int:
    """
    Export an equal-sized random unfiltered manifest (`start_frame = -1` -> random runtime crop,
    matching legacy `OpenVidHDVFIDataset`) from the exact same leak-free video pool for fair
    Pilot A/B testing and Paper `Exp-D0` comparisons.
    """
    excluded = load_exclude_set(exclude_list_path)
    pool: list[dict] = []
    if pilot_pool_jsonl and os.path.isfile(pilot_pool_jsonl):
        with open(pilot_pool_jsonl, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    obj = json.loads(ln)
                    vp = obj.get("video") or obj.get("path")
                    if vp and not is_path_excluded(vp, excluded):
                        pool.append({"path": vp, "caption": obj.get("caption", "")})
    else:
        items, _ = stage0_filter_openvidhd_metadata(
            videos_dir=videos_dir,
            metadata_path=metadata_path,
            exclude_list_path=exclude_list_path,
            min_aesthetic_score=-1e9,
            min_fps=0.0,
            apply_caption_blacklist=False,
        )
        pool = [{"path": it["path"], "caption": it.get("caption", "")} for it in items]

    if not pool:
        raise ValueError("Cannot build random baseline: 0 candidate videos found.")

    rng = random.Random(seed)
    chosen = list(pool)
    rng.shuffle(chosen)
    chosen = chosen[: min(target_size, len(chosen))]

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for it in chosen:
            f.write(json.dumps({"video": it["path"], "caption": it["caption"]}, ensure_ascii=False) + "\n")
    return len(chosen)


def _render_markdown_summary(audits: dict[str, dict]) -> str:
    lines = [
        "# VFI Curated Training Manifest Audit Summary",
        "",
        "| Split / Preset | Windows | Unique Videos | Bucket Entropy (bits) | Easy / Med / Hard / Ext | Sharpness (mean) | Flow Res p95 (px) | Non-Linearity | Info Gain (dB) |",
        "| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for name, rep in audits.items():
        if rep.get("num_windows", 0) == 0:
            continue
        br = rep["motion_bucket_ratios"]
        b_str = f"{br['easy']*100:.0f}% / {br['medium']*100:.0f}% / {br['hard']*100:.0f}% / {br['extreme']*100:.0f}%"
        m = rep["metrics"]
        lines.append(
            f"| `{name}` | {rep['num_windows']:,} | {rep['unique_source_videos']:,} | "
            f"{rep['motion_bucket_entropy_bits']:.3f} | {b_str} | "
            f"{m['sharpness']['mean']:.2f} | {m['flow_residual_p95']['mean']:.2f} | "
            f"{m['flow_nonlinearity']['mean']:.3f} | {m['vfi_info_gain']['mean']:.2f} |"
        )
    lines.append("")
    all_datasets = sorted(
        {
            ds_name
            for rep in audits.values()
            for ds_name in (rep.get("source_dataset_counts") or {}).keys()
        }
    )
    if all_datasets:
        lines.append("## Per-`source_dataset` Selected Window Counts")
        lines.append("")
        header = "| Split / Preset | Total | " + " | ".join(f"`{d}`" for d in all_datasets) + " |"
        sep = "| :--- | ---: | " + " | ".join("---:" for _ in all_datasets) + " |"
        lines.append(header)
        lines.append(sep)
        for name, rep in audits.items():
            if rep.get("num_windows", 0) == 0:
                continue
            ds_counts = rep.get("source_dataset_counts") or {}
            cols = " | ".join(f"{int(ds_counts.get(d, 0)):,}" for d in all_datasets)
            lines.append(f"| `{name}` | {rep['num_windows']:,} | {cols} |")
        lines.append("")
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(
        description="Build stratified VFI training manifests (`ablation_50k`, `main_100k`, `anneal_20k`, or custom Pilot)."
    )
    p.add_argument("--score_jsonl", type=str, required=True, help="Comma-separated path(s) to `window_scores.jsonl`.")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--preset", choices=["ablation_50k", "main_100k", "anneal_20k", "all", "custom"], default="all")
    p.add_argument("--target_size", type=int, default=None, help="Override target window count (e.g. `--target_size 2000` for Pilot).")
    p.add_argument("--bucket_ratios", type=str, default=None, help="Optional custom `easy,medium,hard,extreme` ratios, e.g. `0.1,0.3,0.4,0.2`.")
    p.add_argument("--source_ratios", type=str, default=None, help="Optional custom source group ratios, e.g. `openvidhd=0.80,hfr=0.15,synthetic=0.05`.")
    p.add_argument("--max_windows_per_video", type=int, default=2, help="Default max non-overlapping windows per source video (used for OpenVidHD).")
    p.add_argument(
        "--max_windows_per_video_hfr",
        type=int,
        default=8,
        help="Max non-overlapping windows per source video for external `hfr` sources (default: 8 to harvest multi-shot long HFR videos).",
    )
    p.add_argument(
        "--hfr_cross_stride_dedup",
        action="store_true",
        help=(
            "Block temporal overlaps across different `sample_stride` values for external `hfr` sources "
            "(legacy behavior). By default, `hfr` checks overlap only within the same `sample_stride` "
            "while still enforcing `--max_windows_per_video_hfr`."
        ),
    )
    p.add_argument("--exclude_list", type=str, default=None, help="Held-out benchmark/validation exclude file.")

    # Optional gate overrides for rapid Stage-3 re-thresholding without re-decoding videos
    p.add_argument("--min_sharpness", type=float, default=15.0)
    p.add_argument("--min_blur_ratio", type=float, default=0.78)
    p.add_argument("--max_dup_ratio", type=float, default=0.02)
    p.add_argument("--max_overlay_ratio", type=float, default=0.12)
    p.add_argument("--max_linear_psnr", type=float, default=36.0)
    p.add_argument("--min_aesthetic_score", type=float, default=4.0)
    p.add_argument("--recompute_composite_score", action="store_true", help="Recompute `vfi_quality_score` from raw window metrics (zero video re-decoding).")
    p.add_argument("--sharpness_norm_range", type=str, default="20.0,100.0", help="Sharpness normalization range `lo,hi` when `--recompute_composite_score` is enabled.")

    # Optional random baseline export for Pilot A/B & Paper Exp-D0
    p.add_argument("--export_random_baseline", action="store_true")
    p.add_argument("--videos_dir", type=str, default=None)
    p.add_argument("--raw_metadata_path", type=str, default=None)
    p.add_argument("--pilot_pool_jsonl", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    excluded = load_exclude_set(args.exclude_list)

    all_scored: list[CuratedWindowRecord] = []
    seen_cid_identity: dict[str, tuple] = {}
    exact_dup_cids = 0
    for p_str in [s.strip() for s in args.score_jsonl.split(",") if s.strip()]:
        for rec in load_window_records_jsonl(p_str):
            ident = (
                rec.source_dataset,
                rec.path.replace("\\", "/"),
                int(rec.start_frame),
                int(rec.end_frame),
                int(rec.sample_stride),
                rec.media_type,
            )
            if rec.clip_id in seen_cid_identity:
                if seen_cid_identity[rec.clip_id] != ident:
                    raise ValueError(
                        f"Duplicate `clip_id` collision across merged score JSONLs: `{rec.clip_id}` "
                        f"maps to both {seen_cid_identity[rec.clip_id]} and {ident}."
                    )
                exact_dup_cids += 1
                continue
            seen_cid_identity[rec.clip_id] = ident
            all_scored.append(rec)
    if exact_dup_cids > 0:
        print(f"[Manifest Builder] Deduplicated {exact_dup_cids} exact duplicate `clip_id` entries across input JSONLs.")

    source_ratios_override = _parse_source_ratios_arg(args.source_ratios)
    group_caps = {
        "openvidhd": max(1, int(args.max_windows_per_video)),
        "hfr": max(1, int(args.max_windows_per_video_hfr)) if args.max_windows_per_video_hfr else max(1, int(args.max_windows_per_video)),
    }
    same_stride_groups: frozenset[str] = frozenset() if args.hfr_cross_stride_dedup else DEFAULT_SAME_STRIDE_DEDUP_GROUPS

    if args.recompute_composite_score:
        parts_sr = [float(x.strip()) for x in args.sharpness_norm_range.split(",") if x.strip()]
        if len(parts_sr) != 2:
            raise ValueError(f"--sharpness_norm_range must be `lo,hi`, got `{args.sharpness_norm_range}`")
        sharp_range = (parts_sr[0], parts_sr[1])
        for rec in all_scored:
            rec.vfi_quality_score = compute_composite_vfi_score(rec.to_dict(), sharpness_range=sharp_range)

    gates = CurationGateConfig(
        max_dup_ratio=args.max_dup_ratio,
        max_overlay_ratio=args.max_overlay_ratio,
        min_sharpness=args.min_sharpness,
        min_blur_ratio=args.min_blur_ratio,
        max_linear_psnr=args.max_linear_psnr,
        min_aesthetic_score=args.min_aesthetic_score,
    )

    clean_pool: list[CuratedWindowRecord] = []
    gate_drops = Counter()
    for rec in all_scored:
        if is_path_excluded(rec.path, excluded):
            gate_drops["excluded_val"] += 1
            continue
        passed, reason = passes_hard_quality_gates(rec.to_dict(), gates)
        if not passed:
            gate_drops[reason or "gate_failed"] += 1
            continue
        clean_pool.append(rec)

    audits: dict[str, dict] = {
        "input_scored_pool": summarize_corpus_quality(all_scored, "input_scored_pool"),
        "post_gate_clean_pool": summarize_corpus_quality(clean_pool, "post_gate_clean_pool"),
    }

    exported_files: dict[str, str] = {}
    if args.preset in ("all", "main_100k", "ablation_50k"):
        main_spec = PRESET_SPECS["main_100k"]
        main_target = args.target_size * 2 if (args.preset == "ablation_50k" and args.target_size) else (
            args.target_size if (args.preset == "main_100k" and args.target_size) else main_spec.target_size
        )
        main_recs = select_stratified_subset(
            clean_pool,
            main_spec,
            max_windows_per_video=args.max_windows_per_video,
            max_windows_per_video_by_group=group_caps,
            same_stride_dedup_groups=same_stride_groups,
            target_size_override=main_target,
            source_ratios_override=source_ratios_override,
        )
        if args.preset in ("all", "main_100k"):
            p_main = os.path.join(args.output_dir, "curated_main_100k.jsonl")
            save_window_records_jsonl(main_recs, p_main)
            exported_files["main_100k"] = p_main
            audits["main_100k"] = summarize_corpus_quality(main_recs, "main_100k")

        if args.preset in ("all", "ablation_50k"):
            abl_target = args.target_size if (args.preset == "ablation_50k" and args.target_size) else PRESET_SPECS["ablation_50k"].target_size
            abl_target = min(abl_target, max(1, len(main_recs) // 2 if args.target_size is None and len(main_recs) < main_spec.target_size else abl_target))
            abl_recs = subsample_nested_half(main_recs, child_target_size=abl_target)
            p_abl = os.path.join(args.output_dir, "curated_ablation_50k.jsonl")
            save_window_records_jsonl(abl_recs, p_abl)
            exported_files["ablation_50k"] = p_abl
            audits["ablation_50k"] = summarize_corpus_quality(abl_recs, "ablation_50k")

    if args.preset in ("all", "anneal_20k"):
        ann_spec = PRESET_SPECS["anneal_20k"]
        ann_target = args.target_size if (args.preset == "anneal_20k" and args.target_size) else ann_spec.target_size
        ann_recs = select_stratified_subset(
            clean_pool,
            ann_spec,
            max_windows_per_video=args.max_windows_per_video,
            max_windows_per_video_by_group=group_caps,
            same_stride_dedup_groups=same_stride_groups,
            target_size_override=ann_target,
            source_ratios_override=source_ratios_override,
        )
        p_ann = os.path.join(args.output_dir, "curated_anneal_20k.jsonl")
        save_window_records_jsonl(ann_recs, p_ann)
        exported_files["anneal_20k"] = p_ann
        audits["anneal_20k"] = summarize_corpus_quality(ann_recs, "anneal_20k")

    if args.preset == "custom":
        if args.bucket_ratios:
            vals = [float(x) for x in args.bucket_ratios.split(",")]
            if len(vals) != 4:
                raise ValueError("--bucket_ratios must have 4 comma-separated floats: easy,medium,hard,extreme")
            b_ratios = dict(zip(MOTION_BUCKETS, vals))
        else:
            b_ratios = {"easy": 0.10, "medium": 0.30, "hard": 0.40, "extreme": 0.20}
        custom_size = args.target_size or min(10_000, len(clean_pool))
        custom_spec = PresetSpec(
            name=f"custom_{custom_size}",
            target_size=custom_size,
            bucket_ratios=b_ratios,
            source_ratios={"openvidhd": 0.80, "hfr": 0.15, "synthetic": 0.05},
            min_sharpness_quantile=0.10,
            min_blur_ratio=args.min_blur_ratio,
        )
        c_recs = select_stratified_subset(
            clean_pool,
            custom_spec,
            max_windows_per_video=args.max_windows_per_video,
            max_windows_per_video_by_group=group_caps,
            same_stride_dedup_groups=same_stride_groups,
            source_ratios_override=source_ratios_override,
        )
        p_cust = os.path.join(args.output_dir, f"curated_{custom_spec.name}.jsonl")
        save_window_records_jsonl(c_recs, p_cust)
        exported_files[custom_spec.name] = p_cust
        audits[custom_spec.name] = summarize_corpus_quality(c_recs, custom_spec.name)

    if args.export_random_baseline:
        ref_size = args.target_size or next((audits[k]["num_windows"] for k in exported_files if k in audits), 2000)
        p_rand = os.path.join(args.output_dir, f"random_baseline_{ref_size}.jsonl")
        n_rand = export_random_unfiltered_baseline(
            output_path=p_rand,
            target_size=ref_size,
            videos_dir=args.videos_dir or "",
            metadata_path=args.raw_metadata_path,
            pilot_pool_jsonl=args.pilot_pool_jsonl,
            exclude_list_path=args.exclude_list,
            seed=args.seed,
        )
        exported_files["random_baseline"] = p_rand
        print(f"[Random Baseline] Exported {n_rand} unfiltered records -> `{p_rand}`")

    audit_payload = {
        "hfr_same_stride_dedup": not bool(args.hfr_cross_stride_dedup),
        "gate_reject_counts": dict(gate_drops),
        "exported_manifests": exported_files,
        "audits": audits,
    }
    audit_json = os.path.join(args.output_dir, "curation_audit_report.json")
    with open(audit_json, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False)

    md_path = os.path.join(args.output_dir, "curation_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(_render_markdown_summary(audits))

    print(f"[Manifest Builder] Exported {list(exported_files.keys())} | Audit -> `{audit_json}` & `{md_path}`")


if __name__ == "__main__":
    main()
