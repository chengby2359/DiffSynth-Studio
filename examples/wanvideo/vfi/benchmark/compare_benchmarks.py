from __future__ import annotations

import argparse
import datetime
import fnmatch
import json
import os
import shlex
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.export_leaderboard import (
    LEADERBOARD_SORT_CHOICES,
    discover_method_entries,
    export_leaderboard_from_entries,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    SPATIAL_PROTOCOLS,
    BenchmarkClipTask,
    BenchmarkManifest,
    compute_infer_config_hash,
    enable_offline_environment,
    has_complete_prediction_pngs,
    should_allow_legacy_unmarked_clips,
    write_json_atomic,
)
from examples.wanvideo.vfi.benchmark.render_previews import (
    _sanitize_filename_token,
    parse_target_480p_size,
    render_previews_from_args,
)

SKIP_WALK_DIRS = frozenset(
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

LIST_SORT_CHOICES = ("name", "psnr", "lpips", "flolpips", "fvd", "e2e", "mtime")
ACTION_CHOICES = ("leaderboard", "preview", "both")


@dataclass
class MethodCandidate:
    dir: str
    rel_dir: str
    method_tag: str
    display_tag: str
    manifest_name: str
    spatial_protocol: str
    manifest_hash: Optional[str] = None
    dataset: Optional[str] = None
    subset: Optional[str] = None
    interp_factor: Optional[int] = None
    target_480p_size: Optional[tuple[int, int]] = None
    target_size_str: str = "-"
    has_eval: bool = False
    has_run_meta: bool = False
    has_predictions: bool = False
    run_status: Optional[str] = None
    valid_str: str = "-"
    num_valid_clips: Optional[int] = None
    num_manifest_clips: Optional[int] = None
    num_failed_clips: int = 0
    failed_clip_ids: set[str] = field(default_factory=set)
    infer_config_hash: Optional[str] = None
    allow_legacy_unmarked: bool = True
    headline: dict = field(default_factory=dict)
    e2e_s: Optional[float] = None
    ms_per_frame: Optional[float] = None
    nfe: Optional[float] = None
    tflops: Optional[float] = None
    peak_vram_gib: Optional[float] = None
    mtime: float = 0.0
    notes: list[str] = field(default_factory=list)


@dataclass
class ComparableGroup:
    manifest_name: str
    spatial_protocol: str
    candidates: list[MethodCandidate]
    manifest_path: Optional[str] = None
    manifest_obj: Optional[BenchmarkManifest] = None
    manifest_match_note: str = "not_found"
    manifest_warnings: list[str] = field(default_factory=list)

    @property
    def group_key(self) -> str:
        return f"{self.manifest_name}:{self.spatial_protocol}"

    @property
    def eval_count(self) -> int:
        return sum(1 for c in self.candidates if c.has_eval)

    @property
    def pred_count(self) -> int:
        return sum(1 for c in self.candidates if c.has_predictions)


@dataclass
class SelectionAudit:
    selected: list[MethodCandidate]
    eval_ready: list[MethodCandidate]
    eval_missing: list[MethodCandidate]
    pred_ready: list[MethodCandidate]
    pred_missing: list[MethodCandidate]
    spatial_protocol: str
    resolved_size: Optional[tuple[int, int]]
    size_conflict: bool
    manifest_hashes: list[str]
    hash_conflict: bool
    warnings: list[str] = field(default_factory=list)
    common_clips: list[BenchmarkClipTask] = field(default_factory=list)
    missing_by_method: dict[str, list[str]] = field(default_factory=dict)
    stale_by_method: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class CompareRunPlan:
    group: ComparableGroup
    selected: list[MethodCandidate]
    action: str
    output_dir: str
    preview_output_dir: str
    preview_output_dir_custom: bool
    method_tags: list[str]
    # Leaderboard options
    reference_method: Optional[str] = None
    sort_by: str = "selection"
    # Preview options
    manifest_path: Optional[str] = None
    manifest_obj: Optional[BenchmarkManifest] = None
    spatial_protocol: str = "resize_crop_480p"
    height: int = 480
    width: int = 832
    clip_ids: Optional[list[str]] = None
    max_clips: Optional[int] = 4
    layout: str = "row"
    grid_cols: Optional[int] = None
    fps: Optional[float] = None
    quality: int = 7
    include_low_fps: bool = True
    include_gt: bool = True
    add_labels: bool = True
    skip_existing: bool = False


def _read_json_safe(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _has_nonempty_predictions_dir(method_dir: str) -> bool:
    pred_dir = os.path.join(method_dir, "predictions")
    if not os.path.isdir(pred_dir):
        return False
    try:
        with os.scandir(pred_dir) as it:
            return any(True for _ in it)
    except OSError:
        return False


def _infer_manifest_and_protocol_from_path(method_dir: str) -> tuple[str, str]:
    parent_dir = os.path.dirname(method_dir)
    parent_name = os.path.basename(parent_dir)
    grandparent_name = os.path.basename(os.path.dirname(parent_dir))
    if parent_name in SPATIAL_PROTOCOLS:
        return (grandparent_name or "unknown_manifest"), parent_name
    return (parent_name or "unknown_manifest"), "unknown_protocol"


def _inspect_method_dir(method_dir: str, root_base: str) -> MethodCandidate:
    abs_dir = os.path.abspath(method_dir)
    try:
        rel_dir = os.path.relpath(abs_dir, os.path.abspath(root_base)).replace("\\", "/")
    except ValueError:
        rel_dir = abs_dir.replace("\\", "/")

    eval_path = os.path.join(abs_dir, "eval_summary.json")
    meta_path = os.path.join(abs_dir, "run_meta.json")
    eff_path = os.path.join(abs_dir, "efficiency_summary.json")

    eval_sum = _read_json_safe(eval_path)
    run_meta = _read_json_safe(meta_path)
    eff_raw = _read_json_safe(eff_path)
    eff_sum = eff_raw.get("summary", {}) if isinstance(eff_raw, dict) else {}
    steady = eff_sum.get("primary_steady_state", {}) if isinstance(eff_sum, dict) else {}

    has_eval = eval_sum is not None
    has_run_meta = run_meta is not None
    has_predictions = _has_nonempty_predictions_dir(abs_dir)

    inferred_manifest, inferred_proto = _infer_manifest_and_protocol_from_path(abs_dir)
    manifest_name = str(
        (eval_sum or {}).get("manifest_name")
        or (run_meta or {}).get("manifest_name")
        or inferred_manifest
    )
    spatial_protocol = str(
        (eval_sum or {}).get("spatial_protocol")
        or (run_meta or {}).get("spatial_protocol")
        or inferred_proto
    )
    manifest_hash = (eval_sum or {}).get("manifest_hash") or (run_meta or {}).get("manifest_hash")
    manifest_hash = str(manifest_hash) if manifest_hash else None

    method_tag = str(
        (eval_sum or {}).get("method_tag")
        or (run_meta or {}).get("method_tag")
        or os.path.basename(abs_dir)
    )
    dataset = (eval_sum or {}).get("dataset") or (run_meta or {}).get("dataset")
    subset = (eval_sum or {}).get("subset") or (run_meta or {}).get("subset")
    interp_raw = (eval_sum or {}).get("interp_factor")
    if interp_raw is None and run_meta is not None:
        interp_raw = run_meta.get("interp_factor")
    interp_factor = int(interp_raw) if interp_raw is not None else None

    parsed_size = parse_target_480p_size(run_meta or {})
    if spatial_protocol == "native_pad":
        target_size_str = "native"
    elif spatial_protocol == "scale_480p":
        target_size_str = "480p(aspect)"
    elif spatial_protocol == "scale_1080p":
        target_size_str = "1080p(aspect)"
    elif parsed_size is not None:
        target_size_str = f"{parsed_size[0]}x{parsed_size[1]}"
    else:
        target_size_str = "-"

    num_valid = eval_sum.get("num_valid_clips") if eval_sum is not None else None
    num_manifest = eval_sum.get("num_manifest_clips") if eval_sum is not None else None
    valid_str = f"{num_valid}/{num_manifest}" if (num_valid is not None and num_manifest is not None) else "-"

    run_status = str(run_meta.get("status")) if (run_meta and run_meta.get("status")) else None
    failed_list = (run_meta or {}).get("failed_clips") or []
    failed_clip_ids = {
        str(fc["clip_id"])
        for fc in failed_list
        if isinstance(fc, dict) and fc.get("clip_id")
    }
    num_failed = int((run_meta or {}).get("num_failed_clips") or len(failed_clip_ids))

    infer_config_hash: Optional[str] = None
    if run_meta is not None:
        if run_meta.get("infer_config_hash"):
            infer_config_hash = str(run_meta["infer_config_hash"])
        elif isinstance(run_meta.get("infer_config"), dict):
            infer_config_hash = compute_infer_config_hash(run_meta["infer_config"])
    allow_legacy_unmarked = should_allow_legacy_unmarked_clips(run_meta) if run_meta is not None else True

    mtimes = []
    for p in (eval_path, meta_path, eff_path, abs_dir):
        if os.path.exists(p):
            try:
                mtimes.append(os.path.getmtime(p))
            except OSError:
                pass
    mtime = max(mtimes) if mtimes else 0.0

    notes: list[str] = []
    if not has_eval and not has_run_meta:
        notes.append("no_meta_inferred_from_path")
    if run_status and run_status != "completed":
        notes.append(f"status={run_status}")
    if num_failed > 0:
        notes.append(f"failed={num_failed}")

    return MethodCandidate(
        dir=abs_dir,
        rel_dir=rel_dir,
        method_tag=method_tag,
        display_tag=method_tag,
        manifest_name=manifest_name,
        spatial_protocol=spatial_protocol,
        manifest_hash=manifest_hash,
        dataset=str(dataset) if dataset else None,
        subset=str(subset) if subset else None,
        interp_factor=interp_factor,
        target_480p_size=parsed_size,
        target_size_str=target_size_str,
        has_eval=has_eval,
        has_run_meta=has_run_meta,
        has_predictions=has_predictions,
        run_status=run_status,
        valid_str=valid_str,
        num_valid_clips=int(num_valid) if num_valid is not None else None,
        num_manifest_clips=int(num_manifest) if num_manifest is not None else None,
        num_failed_clips=num_failed,
        failed_clip_ids=failed_clip_ids,
        infer_config_hash=infer_config_hash,
        allow_legacy_unmarked=allow_legacy_unmarked,
        headline=(eval_sum or {}).get("headline_metrics", {}) or {},
        e2e_s=steady.get("mean_e2e_s"),
        ms_per_frame=steady.get("mean_ms_per_output_frame"),
        nfe=steady.get("mean_total_nfe"),
        tflops=eff_sum.get("task_tflops") if isinstance(eff_sum, dict) else None,
        peak_vram_gib=steady.get("max_peak_allocated_gib"),
        mtime=mtime,
        notes=notes,
    )


def _is_candidate_method_dir(path: str, files: list[str], dirs: list[str]) -> bool:
    if "eval_summary.json" in files or "run_meta.json" in files:
        return True
    if "predictions" in dirs and _has_nonempty_predictions_dir(path):
        return True
    return False


def _disambiguate_display_tags(candidates: list[MethodCandidate]) -> None:
    by_tag: dict[str, list[MethodCandidate]] = defaultdict(list)
    for c in candidates:
        by_tag[c.method_tag].append(c)
    for tag, items in by_tag.items():
        if len(items) <= 1:
            continue
        basenames = [os.path.basename(c.dir) for c in items]
        if len(set(basenames)) == len(items):
            for c, bn in zip(items, basenames):
                c.display_tag = f"{tag} [{bn}]" if bn != tag else tag
        else:
            for idx, c in enumerate(items, start=1):
                c.display_tag = f"{tag} [#{idx}:{c.rel_dir}]"


def sort_candidates(candidates: list[MethodCandidate], sort_by: str = "name") -> list[MethodCandidate]:
    if sort_by == "name":
        return sorted(candidates, key=lambda c: (c.display_tag.lower(), c.dir))
    if sort_by == "mtime":
        return sorted(candidates, key=lambda c: (-c.mtime, c.display_tag.lower()))

    metric_specs: dict[str, tuple[str, str, bool]] = {
        "psnr": ("headline", "psnr_interpolated", True),
        "lpips": ("headline", "lpips_alex_interpolated", False),
        "flolpips": ("headline", "flolpips_interpolated", False),
        "fvd": ("headline", "fvd_full", False),
        "e2e": ("top", "e2e_s", False),
    }
    if sort_by not in metric_specs:
        raise ValueError(f"Unsupported list sort `{sort_by}`. Expected one of {LIST_SORT_CHOICES}.")
    src, key, higher_is_better = metric_specs[sort_by]

    def _k(c: MethodCandidate):
        raw = c.headline.get(key) if src == "headline" else getattr(c, key, None)
        if raw is None or not np.isfinite(raw):
            return (1, 0.0, c.display_tag.lower())
        val = float(raw)
        return (0, -val if higher_is_better else val, c.display_tag.lower())

    return sorted(candidates, key=_k)


def discover_comparable_methods(
    search_dirs: list[str],
    sort_list: str = "name",
) -> list[ComparableGroup]:
    seen: set[str] = set()
    candidates: list[MethodCandidate] = []

    for raw_sp in search_dirs:
        abs_sp = os.path.abspath(raw_sp)
        if not os.path.isdir(abs_sp):
            continue

        # Direct check if `abs_sp` itself is a method directory
        try:
            top_entries = list(os.scandir(abs_sp))
        except OSError:
            continue
        top_files = [e.name for e in top_entries if e.is_file()]
        top_dirs = [e.name for e in top_entries if e.is_dir()]
        if _is_candidate_method_dir(abs_sp, top_files, top_dirs):
            if abs_sp not in seen:
                seen.add(abs_sp)
                candidates.append(_inspect_method_dir(abs_sp, os.path.dirname(abs_sp)))
            continue

        for root, dirs, files in os.walk(abs_sp):
            if root != abs_sp and "compare_meta.json" in files and not _is_candidate_method_dir(root, files, dirs):
                dirs[:] = []
                continue
            if root != abs_sp and _is_candidate_method_dir(root, files, dirs):
                abs_root = os.path.abspath(root)
                if abs_root not in seen:
                    seen.add(abs_root)
                    candidates.append(_inspect_method_dir(abs_root, abs_sp))
                dirs[:] = []
                continue
            dirs[:] = [d for d in sorted(dirs) if d not in SKIP_WALK_DIRS]

    grouped_map: dict[tuple[str, str], list[MethodCandidate]] = defaultdict(list)
    for c in candidates:
        grouped_map[(c.manifest_name, c.spatial_protocol)].append(c)

    groups: list[ComparableGroup] = []
    for (m_name, proto), items in sorted(grouped_map.items()):
        _disambiguate_display_tags(items)
        ordered = sort_candidates(items, sort_by=sort_list)
        groups.append(
            ComparableGroup(
                manifest_name=m_name,
                spatial_protocol=proto,
                candidates=ordered,
            )
        )
    return groups


def _collect_manifest_search_dirs(manifest_dirs: list[str], search_dirs: list[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(p: str):
        ap = os.path.abspath(p)
        if ap not in seen and os.path.isdir(ap):
            seen.add(ap)
            ordered.append(ap)

    for md in manifest_dirs:
        _add(md)
    for sd in search_dirs:
        abs_sd = os.path.abspath(sd)
        for cand in (
            os.path.join(os.path.dirname(abs_sd), "vfi_manifests"),
            os.path.join(os.path.dirname(os.path.dirname(abs_sd)), "vfi_manifests"),
            os.path.join(abs_sd, "vfi_manifests"),
        ):
            _add(cand)
    _add(os.path.join(os.getcwd(), "outputs", "vfi_manifests"))
    return ordered


def _try_load_manifest_file(path: str) -> Optional[BenchmarkManifest]:
    raw = _read_json_safe(path)
    if not raw or not isinstance(raw.get("clips"), list) or not raw.get("name"):
        return None
    try:
        return BenchmarkManifest.load(path)
    except Exception:
        return None


def resolve_manifest_for_group(
    group: ComparableGroup,
    manifest_dirs: list[str],
    search_dirs: Optional[list[str]] = None,
    explicit_manifest: Optional[str] = None,
    manifest_cache: Optional[dict[str, Optional[BenchmarkManifest]]] = None,
) -> tuple[Optional[str], Optional[BenchmarkManifest], str, list[str]]:
    """
    Auto-resolve the matching `BenchmarkManifest` JSON for a `ComparableGroup`.
    Priority:
      1) explicit `--manifest`
      2) exact `(name + manifest_hash)` match
      3) exact `manifest_hash` match (handles renamed files)
      4) exact `name` / filename stem match (warns if hash differs)
    """
    cache = manifest_cache if manifest_cache is not None else {}
    warnings_out: list[str] = []
    group_hashes = {c.manifest_hash for c in group.candidates if c.manifest_hash}

    def _load_cached(fp: str) -> Optional[BenchmarkManifest]:
        afp = os.path.abspath(fp)
        if afp not in cache:
            cache[afp] = _try_load_manifest_file(afp)
        return cache[afp]

    if explicit_manifest:
        abs_exp = os.path.abspath(explicit_manifest)
        if not os.path.isfile(abs_exp):
            raise FileNotFoundError(f"Explicit manifest not found: `{abs_exp}`")
        m_obj = BenchmarkManifest.load(abs_exp)
        note = "explicit"
        if group_hashes and m_obj.manifest_hash not in group_hashes:
            warnings_out.append(
                f"Explicit manifest hash `{m_obj.manifest_hash}` does not match group metadata hash(es) {sorted(group_hashes)}."
            )
            note = "explicit (hash mismatch)"
        return abs_exp, m_obj, note, warnings_out

    cand_dirs = _collect_manifest_search_dirs(manifest_dirs, search_dirs or [])
    if not cand_dirs:
        return None, None, "manifest_dir_missing", warnings_out

    # Fast path: `<manifest_dir>/<manifest_name>.json`
    direct_hits: list[tuple[str, BenchmarkManifest]] = []
    for mdir in cand_dirs:
        direct_fp = os.path.join(mdir, f"{group.manifest_name}.json")
        if os.path.isfile(direct_fp):
            m_obj = _load_cached(direct_fp)
            if m_obj is not None:
                if group_hashes and m_obj.manifest_hash in group_hashes and m_obj.name == group.manifest_name:
                    return os.path.abspath(direct_fp), m_obj, "exact (name+hash)", warnings_out
                direct_hits.append((os.path.abspath(direct_fp), m_obj))

    # Full scan of `*.json` in manifest search dirs
    tier1: list[tuple[str, BenchmarkManifest]] = []
    tier2: list[tuple[str, BenchmarkManifest]] = []
    tier3: list[tuple[str, BenchmarkManifest]] = []

    visited_files: set[str] = set()
    for mdir in cand_dirs:
        try:
            fnames = sorted(os.listdir(mdir))
        except OSError:
            continue
        for fn in fnames:
            if not fn.lower().endswith(".json"):
                continue
            fp = os.path.abspath(os.path.join(mdir, fn))
            if fp in visited_files or not os.path.isfile(fp):
                continue
            visited_files.add(fp)
            m_obj = _load_cached(fp)
            if m_obj is None:
                continue
            stem = os.path.splitext(fn)[0]
            hash_match = bool(group_hashes and m_obj.manifest_hash in group_hashes)
            name_match = (m_obj.name == group.manifest_name) or (stem == group.manifest_name)
            if hash_match and name_match:
                tier1.append((fp, m_obj))
            elif hash_match:
                tier2.append((fp, m_obj))
            elif name_match:
                tier3.append((fp, m_obj))

    if tier1:
        fp, m_obj = tier1[0]
        return fp, m_obj, "exact (name+hash)", warnings_out
    if tier2:
        fp, m_obj = tier2[0]
        return fp, m_obj, "matched (hash)", warnings_out
    if direct_hits:
        fp, m_obj = direct_hits[0]
        if group_hashes and m_obj.manifest_hash not in group_hashes:
            warnings_out.append(
                f"Manifest `{fp}` matched by name (`{m_obj.name}`) but hash `{m_obj.manifest_hash}` != group hash(es) {sorted(group_hashes)}."
            )
            return fp, m_obj, "name_only (hash mismatch)", warnings_out
        return fp, m_obj, "matched (name)", warnings_out
    if tier3:
        fp, m_obj = tier3[0]
        if group_hashes and m_obj.manifest_hash not in group_hashes:
            warnings_out.append(
                f"Manifest `{fp}` matched by name (`{m_obj.name}`) but hash `{m_obj.manifest_hash}` != group hash(es) {sorted(group_hashes)}."
            )
            return fp, m_obj, "name_only (hash mismatch)", warnings_out
        return fp, m_obj, "matched (name)", warnings_out

    return None, None, "not_found", warnings_out


def audit_selected_methods(
    selected: list[MethodCandidate],
    manifest: Optional[BenchmarkManifest] = None,
) -> SelectionAudit:
    eval_ready = [c for c in selected if c.has_eval]
    eval_missing = [c for c in selected if not c.has_eval]
    pred_ready = [c for c in selected if c.has_predictions]
    pred_missing = [c for c in selected if not c.has_predictions]

    protos = sorted({c.spatial_protocol for c in selected if c.spatial_protocol})
    spatial_protocol = protos[0] if len(protos) == 1 else (protos[0] if protos else "resize_crop_480p")

    warnings_out: list[str] = []
    if len(protos) > 1:
        warnings_out.append(f"Selected methods mix multiple spatial protocols: {protos}.")

    hashes = sorted({c.manifest_hash for c in selected if c.manifest_hash})
    hash_conflict = len(hashes) > 1
    if hash_conflict:
        warnings_out.append(f"Selected methods have differing manifest_hash values: {hashes}.")
    if manifest is not None and hashes and any(h != manifest.manifest_hash for h in hashes):
        warnings_out.append(
            f"Loaded manifest hash `{manifest.manifest_hash}` differs from selected method hash(es) {hashes}."
        )

    sizes = sorted({c.target_480p_size for c in selected if c.target_480p_size is not None})
    size_conflict = len(sizes) > 1
    resolved_size: Optional[tuple[int, int]] = sizes[0] if sizes else None
    if spatial_protocol == "resize_crop_480p" and size_conflict:
        size_labels = [f"{w}x{h}" for w, h in sizes]
        warnings_out.append(
            f"Selected methods have conflicting `target_480p_size` values: {size_labels} (defaulting to `{sizes[0][0]}x{sizes[0][1]}`)."
        )

    for c in selected:
        if c.run_status and c.run_status != "completed":
            warnings_out.append(f"Method `{c.display_tag}` has non-completed status `{c.run_status}`.")
        if c.num_failed_clips > 0:
            warnings_out.append(f"Method `{c.display_tag}` recorded {c.num_failed_clips} failed clip(s) in `run_meta.json`.")

    common_clips: list[BenchmarkClipTask] = []
    missing_by_method: dict[str, list[str]] = defaultdict(list)
    stale_by_method: dict[str, list[str]] = defaultdict(list)

    if manifest is not None and pred_ready:
        for task in manifest.clips:
            all_have_pngs = True
            for c in pred_ready:
                if not has_complete_prediction_pngs(c.dir, task.clip_id, task.num_frames):
                    all_have_pngs = False
                    missing_by_method[c.display_tag].append(task.clip_id)
                else:
                    is_failed = task.clip_id in c.failed_clip_ids
                    is_stale = bool(
                        c.infer_config_hash
                        and not has_complete_prediction_pngs(
                            c.dir,
                            task.clip_id,
                            task.num_frames,
                            expected_config_hash=c.infer_config_hash,
                            allow_legacy_unmarked=c.allow_legacy_unmarked,
                        )
                    )
                    if is_failed or is_stale:
                        stale_by_method[c.display_tag].append(task.clip_id)
            if all_have_pngs:
                common_clips.append(task)

        for tag, miss in missing_by_method.items():
            sample = ", ".join(miss[:3]) + ("..." if len(miss) > 3 else "")
            warnings_out.append(f"Method `{tag}` is missing complete PNG predictions for {len(miss)} clip(s): {sample}.")
        for tag, stale in stale_by_method.items():
            sample = ", ".join(stale[:3]) + ("..." if len(stale) > 3 else "")
            warnings_out.append(
                f"Method `{tag}` has {len(stale)} clip(s) marked failed or with stale `.clip_meta.json`: {sample}."
            )

    return SelectionAudit(
        selected=selected,
        eval_ready=eval_ready,
        eval_missing=eval_missing,
        pred_ready=pred_ready,
        pred_missing=pred_missing,
        spatial_protocol=spatial_protocol,
        resolved_size=resolved_size,
        size_conflict=size_conflict,
        manifest_hashes=hashes,
        hash_conflict=hash_conflict,
        warnings=warnings_out,
        common_clips=common_clips,
        missing_by_method=dict(missing_by_method),
        stale_by_method=dict(stale_by_method),
    )


def parse_selection_expr(expr: str, total_count: int) -> list[int]:
    """
    Parse 1-based index/range selection strings like `"1,3,5-7"`, `"1 3 5"`, or `"all"`/`"*"`
    into ordered, deduplicated 0-based indices.
    """
    if total_count <= 0:
        raise ValueError("No items available to select from.")
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Selection cannot be empty.")
    if cleaned.lower() in ("all", "*"):
        return list(range(total_count))

    tokens = [tok for chunk in cleaned.split(",") for tok in chunk.split() if tok.strip()]
    indices: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise ValueError(f"Invalid range token `{tok}` (expected e.g. `2-5`).")
            start_i, end_i = int(parts[0]), int(parts[1])
            if start_i < 1 or end_i < 1 or start_i > total_count or end_i > total_count:
                raise ValueError(f"Range `{tok}` out of bounds [1..{total_count}].")
            step = 1 if start_i <= end_i else -1
            for one_based in range(start_i, end_i + step, step):
                z = one_based - 1
                if z not in seen:
                    seen.add(z)
                    indices.append(z)
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid index token `{tok}` (expected integer 1..{total_count}, range, or `all`).")
            one_based = int(tok)
            if one_based < 1 or one_based > total_count:
                raise ValueError(f"Index `{one_based}` out of bounds [1..{total_count}].")
            z = one_based - 1
            if z not in seen:
                seen.add(z)
                indices.append(z)
    if not indices:
        raise ValueError("No valid indices selected.")
    return indices


def match_methods_by_tokens(candidates: list[MethodCandidate], raw_tokens: list[str]) -> list[MethodCandidate]:
    flat_tokens: list[str] = []
    for item in raw_tokens:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                flat_tokens.append(tok)
    if not flat_tokens:
        raise ValueError("`--methods` cannot be empty.")

    selected: list[MethodCandidate] = []
    seen_dirs: set[str] = set()
    for tok in flat_tokens:
        if tok.lower() in ("all", "*"):
            matches = list(candidates)
        else:
            exact = [
                c
                for c in candidates
                if tok in (c.method_tag, c.display_tag, os.path.basename(c.dir), c.rel_dir)
                or os.path.abspath(tok) == c.dir
            ]
            if exact:
                matches = exact
            else:
                has_glob = any(ch in tok for ch in ("*", "?", "["))
                pat = tok.lower() if has_glob else f"*{tok.lower()}*"
                matches = [
                    c
                    for c in candidates
                    if fnmatch.fnmatch(c.method_tag.lower(), pat)
                    or fnmatch.fnmatch(c.display_tag.lower(), pat)
                    or fnmatch.fnmatch(os.path.basename(c.dir).lower(), pat)
                ]
        if not matches:
            avail = [c.display_tag for c in candidates[:12]]
            raise ValueError(f"No method matched `{tok}` (sample available: {avail}).")
        for c in matches:
            if c.dir not in seen_dirs:
                seen_dirs.add(c.dir)
                selected.append(c)
    return selected


def resolve_clip_selection(
    common_clips: list[BenchmarkClipTask],
    raw_expr: str,
) -> Optional[list[str]]:
    """
    Resolve clip selection expression (supporting `all`, 1-based indices/ranges like `1,3-5`,
    or exact/basename clip IDs like `breakdance,parkour`). Returns `None` for `all`.
    """
    cleaned = raw_expr.strip()
    if not cleaned or cleaned.lower() in ("all", "*"):
        return None

    tokens = [tok for chunk in cleaned.split(",") for tok in chunk.split() if tok.strip()]
    by_exact = {c.clip_id: c.clip_id for c in common_clips}
    selected: list[str] = []
    seen: set[str] = set()

    def _add(cid: str):
        if cid not in seen:
            seen.add(cid)
            selected.append(cid)

    for tok in tokens:
        # Check range like `2-5`
        if "-" in tok:
            parts = tok.split("-")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                for z in parse_selection_expr(tok, len(common_clips)):
                    _add(common_clips[z].clip_id)
                continue
        if tok.isdigit():
            idx = int(tok)
            if 1 <= idx <= len(common_clips):
                _add(common_clips[idx - 1].clip_id)
                continue
            raise ValueError(f"Clip index `{idx}` out of bounds [1..{len(common_clips)}].")

        norm = tok.replace("\\", "/").strip("/")
        if norm in by_exact:
            _add(by_exact[norm])
            continue
        matches = [
            c.clip_id
            for c in common_clips
            if os.path.basename(c.clip_id) == norm
            or c.clip_id.endswith("/" + norm)
            or fnmatch.fnmatch(c.clip_id.lower(), f"*{norm.lower()}*")
        ]
        if not matches:
            sample = [c.clip_id for c in common_clips[:8]]
            raise ValueError(f"Clip `{tok}` not found in common clips (sample: {sample}).")
        for cid in matches:
            _add(cid)
    return selected


def compute_default_compare_dir(
    selected: list[MethodCandidate],
    group: ComparableGroup,
    compare_name: Optional[str] = None,
) -> str:
    if len(selected) == 1:
        common_parent = os.path.dirname(selected[0].dir)
    else:
        try:
            common_parent = os.path.commonpath([c.dir for c in selected])
        except ValueError:
            common_parent = os.path.dirname(selected[0].dir)

    parent_base = os.path.basename(common_parent)
    if parent_base in SPATIAL_PROTOCOLS or parent_base == group.spatial_protocol:
        anchor_root = os.path.dirname(common_parent)
    else:
        anchor_root = common_parent

    if compare_name:
        run_name = _sanitize_filename_token(compare_name)
    else:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        proto_tok = _sanitize_filename_token(group.spatial_protocol)
        run_name = f"{ts}_{proto_tok}_{len(selected)}m"
    return os.path.abspath(os.path.join(anchor_root, "comparisons", run_name))


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    if val is None or not np.isfinite(val):
        return "-"
    return f"{float(val):.{decimals}f}"


def _display_path(path: str) -> str:
    try:
        return os.path.relpath(path).replace("\\", "/")
    except ValueError:
        return os.path.abspath(path).replace("\\", "/")


def format_groups_table(groups: list[ComparableGroup]) -> str:
    lines: list[str] = []
    header = f"  {'#':>2}  {'Manifest':<32}  {'Protocol':<17}  {'All':>4}  {'Eval✓':>5}  {'Pred✓':>5}  Manifest JSON"
    lines.append(header)
    lines.append("  " + "-" * max(88, len(header) + 12))
    for idx, g in enumerate(groups, start=1):
        if g.manifest_path:
            m_disp = f"✓ {_display_path(g.manifest_path)} ({g.manifest_match_note})"
        else:
            m_disp = "✗ not found"
        lines.append(
            f"  {idx:>2}  {g.manifest_name:<32}  {g.spatial_protocol:<17}  "
            f"{len(g.candidates):>4}  {g.eval_count:>5}  {g.pred_count:>5}  {m_disp}"
        )
    return "\n".join(lines)


def format_candidates_table(
    candidates: list[MethodCandidate],
    visible_indices: Optional[list[int]] = None,
) -> str:
    idxs = visible_indices if visible_indices is not None else list(range(len(candidates)))
    max_tag_len = max([len("Method Tag")] + [len(candidates[i].display_tag) for i in idxs]) if idxs else 12
    tag_w = min(max(max_tag_len, 16), 54)

    lines: list[str] = []
    header = (
        f"  {'#':>3}  {'Method Tag':<{tag_w}}  {'Eval':<7}  {'Pred':<6}  "
        f"{'Size':<9}  {'PSNR↑':>6}  {'LPIPS↓':>6}  {'FloLP↓':>6}  {'FVD↓':>6}  {'E2E(s)':>7}"
    )
    lines.append(header)
    lines.append("  " + "-" * len(header))
    for i in idxs:
        c = candidates[i]
        tag_str = c.display_tag
        if len(tag_str) > tag_w:
            keep = tag_w - 3
            left = max(4, (keep * 2) // 5)
            right = max(4, keep - left)
            tag_str = f"{tag_str[:left]}...{tag_str[-right:]}"
        eval_str = c.valid_str if c.has_eval else "✗"
        if not c.has_predictions:
            pred_str = "✗"
        elif c.run_status and c.run_status != "completed":
            pred_str = "⚠run"
        elif c.num_failed_clips > 0:
            pred_str = f"⚠-{c.num_failed_clips}"
        else:
            pred_str = "✓"
        lines.append(
            f"  {i + 1:>3}  {tag_str:<{tag_w}}  {eval_str:<7}  {pred_str:<6}  "
            f"{c.target_size_str:<9}  {_fmt_num(c.headline.get('psnr_interpolated'), 2):>6}  "
            f"{_fmt_num(c.headline.get('lpips_alex_interpolated'), 4):>6}  "
            f"{_fmt_num(c.headline.get('flolpips_interpolated'), 4):>6}  "
            f"{_fmt_num(c.headline.get('fvd_full'), 1):>6}  "
            f"{_fmt_num(c.e2e_s, 2):>7}"
        )
    return "\n".join(lines)


def format_clips_table(clips: list[BenchmarkClipTask]) -> str:
    lines = [f"  {'#':>3}  {'Clip ID':<42}  {'Frames':>6}  {'Factor':>6}  {'FPS':>5}"]
    lines.append("  " + "-" * 70)
    for idx, task in enumerate(clips, start=1):
        lines.append(
            f"  {idx:>3}  {task.clip_id:<42}  {task.num_frames:>6}  {task.interp_factor:>5}x  {task.fps:>5.1f}"
        )
    return "\n".join(lines)


def _compute_panel_count(num_methods: int, include_low_fps: bool, include_gt: bool) -> int:
    return int(num_methods) + (1 if include_low_fps else 0) + (1 if include_gt else 0)


def build_default_plan(
    group: ComparableGroup,
    selected: list[MethodCandidate],
    audit: SelectionAudit,
    action: str,
    args: argparse.Namespace,
) -> CompareRunPlan:
    method_tags = (
        list(args.method_tags)
        if getattr(args, "method_tags", None)
        else [c.display_tag for c in selected]
    )
    if len(method_tags) != len(selected):
        raise ValueError(
            f"`--method_tags` count ({len(method_tags)}) must match selected methods count ({len(selected)})."
        )

    if getattr(args, "output_dir", None):
        out_dir = os.path.abspath(args.output_dir)
        default_prev_dir = os.path.join(out_dir, "previews") if action == "both" else out_dir
    else:
        out_dir = compute_default_compare_dir(selected, group, compare_name=getattr(args, "compare_name", None))
        default_prev_dir = os.path.join(out_dir, "previews")

    explicit_prev_dir = getattr(args, "preview_output_dir", None)
    preview_out_dir = os.path.abspath(explicit_prev_dir) if explicit_prev_dir else default_prev_dir
    preview_out_custom = bool(explicit_prev_dir)

    # Smart default reference_method for leaderboard
    raw_ref = getattr(args, "reference_method", "auto")
    if raw_ref is None or str(raw_ref).lower() == "none":
        ref_method = None
    elif str(raw_ref).lower() == "auto":
        ref_method = "linear" if "linear" in method_tags else None
    else:
        ref_method = str(raw_ref)

    sort_by = getattr(args, "sort_by", "selection") or "selection"

    # Resolution defaults auto-parsed from `run_meta.json` (`target_480p_size`)
    default_w, default_h = audit.resolved_size if audit.resolved_size is not None else (832, 480)
    height = int(args.height) if getattr(args, "height", None) is not None else int(default_h)
    width = int(args.width) if getattr(args, "width", None) is not None else int(default_w)

    include_low_fps = not bool(getattr(args, "no_low_fps", False))
    include_gt = not bool(getattr(args, "no_gt", False))
    num_panels = _compute_panel_count(len(selected), include_low_fps, include_gt)

    raw_layout = getattr(args, "layout", "auto") or "auto"
    if raw_layout == "auto":
        layout = "grid" if num_panels >= 4 else "row"
    else:
        layout = raw_layout

    raw_add_labels = getattr(args, "add_labels", None)
    add_labels = (len(selected) > 1) if raw_add_labels is None else bool(raw_add_labels)

    # Resolve clip_ids & default max_clips
    raw_clip_ids = getattr(args, "clip_ids", None)
    clip_ids: Optional[list[str]] = None
    if raw_clip_ids:
        joined = ",".join(raw_clip_ids)
        if audit.common_clips:
            clip_ids = resolve_clip_selection(audit.common_clips, joined)
        else:
            clip_ids = [t.strip() for item in raw_clip_ids for t in item.split(",") if t.strip()]

    raw_max_clips = getattr(args, "max_clips", None)
    if raw_max_clips is not None:
        max_clips = None if int(raw_max_clips) <= 0 else int(raw_max_clips)
    else:
        max_clips = None if clip_ids is not None else 4

    return CompareRunPlan(
        group=group,
        selected=selected,
        action=action,
        output_dir=out_dir,
        preview_output_dir=preview_out_dir,
        preview_output_dir_custom=preview_out_custom,
        method_tags=method_tags,
        reference_method=ref_method,
        sort_by=sort_by,
        manifest_path=group.manifest_path,
        manifest_obj=group.manifest_obj,
        spatial_protocol=audit.spatial_protocol,
        height=height,
        width=width,
        clip_ids=clip_ids,
        max_clips=max_clips,
        layout=layout,
        grid_cols=getattr(args, "grid_cols", None),
        fps=getattr(args, "fps", None),
        quality=int(getattr(args, "quality", 7)),
        include_low_fps=include_low_fps,
        include_gt=include_gt,
        add_labels=add_labels,
        skip_existing=bool(getattr(args, "skip_existing", False)),
    )


def _shell_quote(arg: str) -> str:
    return shlex.quote(arg)


def build_reproducible_cli_command(plan: CompareRunPlan, args: argparse.Namespace) -> str:
    cmd = ["python", "examples/wanvideo/vfi/benchmark/compare_benchmarks.py"]
    if args.search_dirs != ["./outputs/vfi_benchmarks"]:
        cmd.append("--search_dirs")
        cmd.extend(args.search_dirs)
    if args.manifest_dirs != ["./outputs/vfi_manifests"]:
        cmd.append("--manifest_dirs")
        cmd.extend(args.manifest_dirs)
    cmd.extend(["--group", plan.group.group_key])
    cmd.append("--methods")
    cmd.extend(c.display_tag for c in plan.selected)
    if plan.method_tags != [c.display_tag for c in plan.selected]:
        cmd.append("--method_tags")
        cmd.extend(plan.method_tags)
    cmd.extend(["--action", plan.action])
    cmd.extend(["--output_dir", plan.output_dir])
    if plan.action in ("preview", "both") and plan.preview_output_dir_custom:
        cmd.extend(["--preview_output_dir", plan.preview_output_dir])

    if plan.action in ("leaderboard", "both"):
        cmd.extend(["--sort_by", plan.sort_by])
        cmd.extend(["--reference_method", plan.reference_method if plan.reference_method else "none"])

    if plan.action in ("preview", "both"):
        if plan.manifest_path:
            cmd.extend(["--manifest", plan.manifest_path])
        if plan.clip_ids:
            cmd.append("--clip_ids")
            cmd.extend(plan.clip_ids)
        if plan.max_clips is not None:
            cmd.extend(["--max_clips", str(plan.max_clips)])
        elif not plan.clip_ids:
            cmd.extend(["--max_clips", "0"])
        cmd.extend(["--layout", plan.layout])
        if plan.grid_cols is not None:
            cmd.extend(["--grid_cols", str(plan.grid_cols)])
        if plan.fps is not None:
            cmd.extend(["--fps", str(plan.fps)])
        cmd.extend(["--quality", str(plan.quality)])
        if plan.spatial_protocol == "resize_crop_480p":
            cmd.extend(["--height", str(plan.height), "--width", str(plan.width)])
        if not plan.include_low_fps:
            cmd.append("--no_low_fps")
        if not plan.include_gt:
            cmd.append("--no_gt")
        cmd.append("--labels" if plan.add_labels else "--no_labels")
        if plan.skip_existing:
            cmd.append("--skip_existing")

    return " ".join(_shell_quote(tok) for tok in cmd)


def execute_compare_plan(
    plan: CompareRunPlan,
    audit: SelectionAudit,
    args: argparse.Namespace,
) -> dict:
    enable_offline_environment()
    os.makedirs(plan.output_dir, exist_ok=True)
    result: dict = {
        "action": plan.action,
        "output_dir": plan.output_dir,
        "leaderboard_files": None,
        "preview_files": [],
        "compare_meta_path": None,
        "repro_command": build_reproducible_cli_command(plan, args),
    }

    if plan.action in ("leaderboard", "both"):
        missing_eval = [c.display_tag for c in plan.selected if not c.has_eval]
        if missing_eval:
            raise ValueError(
                f"Cannot export leaderboard: selected method(s) lack `eval_summary.json`: {missing_eval}."
            )
        entries = discover_method_entries([c.dir for c in plan.selected])
        by_dir = {os.path.abspath(e["dir"]): e for e in entries}
        ordered_entries: list[dict] = []
        for cand, custom_tag in zip(plan.selected, plan.method_tags):
            e = dict(by_dir[cand.dir])
            e["method_tag"] = custom_tag
            ordered_entries.append(e)

        ref_method = plan.reference_method
        if ref_method is not None and ref_method not in {e["method_tag"] for e in ordered_entries}:
            print(
                f"[Warning] reference_method `{ref_method}` is not among selected methods "
                f"{[e['method_tag'] for e in ordered_entries]}; WinRate column will be omitted."
            )
            ref_method = None

        lb_out = export_leaderboard_from_entries(
            entries=ordered_entries,
            output_dir=plan.output_dir,
            reference_method=ref_method,
            sort_by=plan.sort_by,
            print_stdout=True,
        )
        result["leaderboard_files"] = {k: lb_out[k] for k in ("md", "csv", "tex")}

    if plan.action in ("preview", "both"):
        missing_pred = [c.display_tag for c in plan.selected if not c.has_predictions]
        if missing_pred:
            raise ValueError(
                f"Cannot render preview: selected method(s) lack `predictions/`: {missing_pred}."
            )
        if not plan.manifest_path or not os.path.isfile(plan.manifest_path):
            raise FileNotFoundError(
                f"Cannot render preview without a valid manifest JSON (got `{plan.manifest_path}`). "
                f"Pass `--manifest /path/to/manifest.json` or place it under `--manifest_dirs`."
            )
        if not audit.common_clips:
            raise ValueError(
                "No common predicted clips exist across all selected methods. "
                f"Missing summary: {audit.missing_by_method}"
            )

        common_id_set = {t.clip_id for t in audit.common_clips}
        if plan.clip_ids:
            bad_ids = [cid for cid in plan.clip_ids if cid not in common_id_set]
            if bad_ids:
                raise ValueError(
                    f"Requested clip_id(s) {bad_ids} do not have complete predictions in all selected methods."
                )
            eff_clip_ids = list(plan.clip_ids)
        else:
            eff_clip_ids = [t.clip_id for t in audit.common_clips]
            if plan.max_clips is not None:
                eff_clip_ids = eff_clip_ids[: plan.max_clips]

        preview_ns = argparse.Namespace(
            manifest=plan.manifest_path,
            method_dirs=[c.dir for c in plan.selected],
            method_tags=list(plan.method_tags),
            clip_ids=eff_clip_ids,
            max_clips=plan.max_clips,
            output_dir=plan.preview_output_dir,
            spatial_protocol=plan.spatial_protocol if plan.spatial_protocol in SPATIAL_PROTOCOLS else "auto",
            height=plan.height,
            width=plan.width,
            fps=plan.fps,
            quality=plan.quality,
            layout=plan.layout,
            grid_cols=plan.grid_cols,
            no_low_fps=not plan.include_low_fps,
            no_gt=not plan.include_gt,
            add_labels=plan.add_labels,
            skip_existing=plan.skip_existing,
            offline=True,
        )
        written = render_previews_from_args(preview_ns)
        result["preview_files"] = written

    meta_payload = {
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "action": plan.action,
        "group": {
            "manifest_name": plan.group.manifest_name,
            "spatial_protocol": plan.spatial_protocol,
            "manifest_path": plan.manifest_path,
            "manifest_hash": plan.manifest_obj.manifest_hash if plan.manifest_obj else None,
        },
        "selected_methods": [
            {
                "dir": c.dir,
                "method_tag": c.method_tag,
                "display_tag": tag,
                "target_size": c.target_size_str,
                "manifest_hash": c.manifest_hash,
            }
            for c, tag in zip(plan.selected, plan.method_tags)
        ],
        "parameters": {
            "output_dir": plan.output_dir,
            "preview_output_dir": plan.preview_output_dir if plan.action in ("preview", "both") else None,
            "reference_method": plan.reference_method if plan.action in ("leaderboard", "both") else None,
            "sort_by": plan.sort_by if plan.action in ("leaderboard", "both") else None,
            "height": plan.height if plan.action in ("preview", "both") else None,
            "width": plan.width if plan.action in ("preview", "both") else None,
            "clip_ids": plan.clip_ids,
            "max_clips": plan.max_clips if plan.action in ("preview", "both") else None,
            "layout": plan.layout if plan.action in ("preview", "both") else None,
            "grid_cols": plan.grid_cols if plan.action in ("preview", "both") else None,
            "fps": plan.fps if plan.action in ("preview", "both") else None,
            "quality": plan.quality if plan.action in ("preview", "both") else None,
            "include_low_fps": plan.include_low_fps if plan.action in ("preview", "both") else None,
            "include_gt": plan.include_gt if plan.action in ("preview", "both") else None,
            "add_labels": plan.add_labels if plan.action in ("preview", "both") else None,
            "skip_existing": plan.skip_existing if plan.action in ("preview", "both") else None,
        },
        "warnings": audit.warnings,
        "outputs": {
            "leaderboard": result["leaderboard_files"],
            "previews": result["preview_files"],
        },
        "reproducible_command": result["repro_command"],
    }
    meta_path = os.path.join(plan.output_dir, "compare_meta.json")
    write_json_atomic(meta_path, meta_payload)
    result["compare_meta_path"] = meta_path

    print("\n" + "=" * 78)
    print(f"[Compare] Completed action=`{plan.action}` -> `{plan.output_dir}`")
    if result["leaderboard_files"]:
        print(f"  Leaderboard : {result['leaderboard_files']['md']}")
    if result["preview_files"]:
        print(f"  Previews    : {len(result['preview_files'])} MP4(s) under `{plan.preview_output_dir}`")
    print(f"  Metadata    : {meta_path}")
    print(f"  Reproduce   :\n    {result['repro_command']}")
    print("=" * 78)
    return result


def _parse_bool_input(raw: str, current: bool) -> bool:
    s = raw.strip().lower()
    if not s:
        return current
    if s in ("1", "y", "yes", "true", "t", "on"):
        return True
    if s in ("0", "n", "no", "false", "f", "off"):
        return False
    if s in ("toggle", "!"):
        return not current
    raise ValueError(f"Invalid boolean `{raw}` (enter y/n, true/false, 1/0).")


def _build_editable_param_items(plan: CompareRunPlan, audit: SelectionAudit) -> list[tuple[str, str, str, str]]:
    """
    Returns ordered list of `(section, key, label, display_value)` for the interactive confirmation screen.
    """
    items: list[tuple[str, str, str, str]] = [
        ("公共", "output_dir", "output_dir", plan.output_dir),
        ("公共", "method_tags", "method_tags", ", ".join(plan.method_tags)),
    ]
    if plan.action in ("leaderboard", "both"):
        ref_disp = plan.reference_method if plan.reference_method else "(无，不输出 WinRate 列)"
        items.append(("Leaderboard", "reference_method", "reference_method", ref_disp))
        items.append(("Leaderboard", "sort_by", "sort_by", f"{plan.sort_by}  (可选: {', '.join(LEADERBOARD_SORT_CHOICES)})"))

    if plan.action in ("preview", "both"):
        if plan.action == "both":
            items.append(("Render Preview", "preview_output_dir", "preview_output_dir", plan.preview_output_dir))
        n_common = len(audit.common_clips)
        if plan.clip_ids:
            clips_disp = f"{len(plan.clip_ids)} selected ({', '.join(plan.clip_ids[:4])}{'...' if len(plan.clip_ids) > 4 else ''})"
        else:
            clips_disp = f"ALL ({n_common} common clips)"
        items.append(("Render Preview", "clip_ids", "clip_ids", clips_disp))
        max_disp = "ALL (不限制)" if plan.max_clips is None else f"{plan.max_clips} (设为 0 或 all 渲染全部)"
        items.append(("Render Preview", "max_clips", "max_clips", max_disp))
        num_panels = _compute_panel_count(len(plan.selected), plan.include_low_fps, plan.include_gt)
        items.append(("Render Preview", "layout", "layout", f"{plan.layout}  (当前共 {num_panels} 个面板；可选 row | grid)"))
        items.append(("Render Preview", "grid_cols", "grid_cols", str(plan.grid_cols) if plan.grid_cols else "auto"))
        items.append(("Render Preview", "fps", "fps", f"{plan.fps:g}" if plan.fps is not None else "auto (沿用原 clip FPS)"))
        items.append(("Render Preview", "quality", "quality", f"{plan.quality} (1-10)"))
        if plan.spatial_protocol == "resize_crop_480p":
            items.append(("Render Preview", "size", "size (WxH)", f"{plan.width}x{plan.height}"))
        items.append(("Render Preview", "include_low_fps", "include_low_fps", str(plan.include_low_fps)))
        items.append(("Render Preview", "include_gt", "include_gt", str(plan.include_gt)))
        items.append(("Render Preview", "add_labels", "add_labels", str(plan.add_labels)))
        items.append(("Render Preview", "skip_existing", "skip_existing", str(plan.skip_existing)))
    return items


def _edit_single_param(
    key: str,
    plan: CompareRunPlan,
    audit: SelectionAudit,
    input_fn: Callable[[str], str],
) -> None:
    if key == "output_dir":
        val = input_fn(f"  新的 output_dir [当前: {plan.output_dir}]: ").strip()
        if val:
            plan.output_dir = os.path.abspath(val)
            if not plan.preview_output_dir_custom:
                plan.preview_output_dir = (
                    os.path.join(plan.output_dir, "previews") if plan.action == "both" else plan.output_dir
                )
    elif key == "preview_output_dir":
        val = input_fn(f"  新的 preview_output_dir [当前: {plan.preview_output_dir}]: ").strip()
        if val:
            plan.preview_output_dir = os.path.abspath(val)
            plan.preview_output_dir_custom = True
    elif key == "method_tags":
        print(f"  当前顺序 ({len(plan.method_tags)} 个): {', '.join(plan.method_tags)}")
        val = input_fn("  输入逗号分隔的新显示名（留空保持不变，输入 reset 恢复默认）: ").strip()
        if val.lower() == "reset":
            old_tags = list(plan.method_tags)
            plan.method_tags = [c.display_tag for c in plan.selected]
            if plan.reference_method in old_tags:
                plan.reference_method = plan.method_tags[old_tags.index(plan.reference_method)]
        elif val:
            parts = [p.strip() for p in val.split(",") if p.strip()]
            if len(parts) != len(plan.selected):
                raise ValueError(f"需要正好 {len(plan.selected)} 个显示名，实际收到 {len(parts)} 个。")
            old_tags = list(plan.method_tags)
            plan.method_tags = parts
            if plan.reference_method in old_tags:
                plan.reference_method = plan.method_tags[old_tags.index(plan.reference_method)]
    elif key == "reference_method":
        print("  可选参考方法: " + ", ".join(f"[{i + 1}] {t}" for i, t in enumerate(plan.method_tags)))
        val = input_fn("  输入方法编号或名称（输入 none 清除，回车保持不变）: ").strip()
        if not val:
            return
        if val.lower() in ("none", "null", "-"):
            plan.reference_method = None
        elif val.isdigit() and 1 <= int(val) <= len(plan.method_tags):
            plan.reference_method = plan.method_tags[int(val) - 1]
        elif val in plan.method_tags:
            plan.reference_method = val
        else:
            raise ValueError(f"无效参考方法 `{val}`，请输入 1..{len(plan.method_tags)}、已选方法名或 `none`。")
    elif key == "sort_by":
        val = input_fn(f"  新的 sort_by ({'/'.join(LEADERBOARD_SORT_CHOICES)}) [当前: {plan.sort_by}]: ").strip().lower()
        if val:
            if val not in LEADERBOARD_SORT_CHOICES:
                raise ValueError(f"无效 sort_by `{val}`，可选: {LEADERBOARD_SORT_CHOICES}")
            plan.sort_by = val
    elif key == "clip_ids":
        print("\n" + format_clips_table(audit.common_clips))
        val = input_fn("  输入 clip 编号/区间/名称（如 1,3-5 或 breakdance,parkour；输入 all 选全部，回车保持不变）: ").strip()
        if not val:
            return
        resolved = resolve_clip_selection(audit.common_clips, val)
        plan.clip_ids = resolved
        if resolved is not None:
            plan.max_clips = None
    elif key == "max_clips":
        val = input_fn(f"  新的 max_clips（正整数，或输入 0 / all 表示全部）[当前: {plan.max_clips or 'ALL'}]: ").strip().lower()
        if not val:
            return
        if val in ("all", "none", "0"):
            plan.max_clips = None
        elif val.isdigit() and int(val) > 0:
            plan.max_clips = int(val)
        else:
            raise ValueError(f"无效 max_clips `{val}`。")
    elif key == "layout":
        val = input_fn(f"  新的 layout (row / grid) [当前: {plan.layout}]: ").strip().lower()
        if val:
            if val not in ("row", "grid"):
                raise ValueError("layout 只能为 `row` 或 `grid`。")
            plan.layout = val
    elif key == "grid_cols":
        val = input_fn(f"  新的 grid_cols（正整数，或输入 auto）[当前: {plan.grid_cols or 'auto'}]: ").strip().lower()
        if not val:
            return
        if val in ("auto", "none", "0"):
            plan.grid_cols = None
        elif val.isdigit() and int(val) > 0:
            plan.grid_cols = int(val)
        else:
            raise ValueError(f"无效 grid_cols `{val}`。")
    elif key == "fps":
        val = input_fn(f"  新的播放 FPS（正数如 15，或输入 auto）[当前: {plan.fps or 'auto'}]: ").strip().lower()
        if not val:
            return
        if val in ("auto", "none", "0"):
            plan.fps = None
        else:
            fps_v = float(val)
            if fps_v <= 0:
                raise ValueError("FPS 必须为正数。")
            plan.fps = fps_v
    elif key == "quality":
        val = input_fn(f"  新的 MP4 quality (1-10) [当前: {plan.quality}]: ").strip()
        if val:
            qv = int(val)
            if not (1 <= qv <= 10):
                raise ValueError("quality 必须在 1..10 之间。")
            plan.quality = qv
    elif key == "size":
        val = input_fn(f"  新的目标分辨率 WxH（例如 832x480 或 832x448）[当前: {plan.width}x{plan.height}]: ").strip().lower()
        if val:
            parsed = parse_target_480p_size({"target_480p_size": val})
            if parsed is None:
                raise ValueError(f"无效分辨率 `{val}`，请输入 `宽x高` 如 `832x480`。")
            plan.width, plan.height = parsed
    elif key == "include_low_fps":
        val = input_fn(f"  是否包含 Low-FPS 面板 (y/n) [当前: {plan.include_low_fps}]: ")
        plan.include_low_fps = _parse_bool_input(val, plan.include_low_fps)
    elif key == "include_gt":
        val = input_fn(f"  是否包含 GT 面板 (y/n) [当前: {plan.include_gt}]: ")
        plan.include_gt = _parse_bool_input(val, plan.include_gt)
    elif key == "add_labels":
        val = input_fn(f"  是否绘制标题栏与 [KEY]/[INTERP] 帧标 (y/n) [当前: {plan.add_labels}]: ")
        plan.add_labels = _parse_bool_input(val, plan.add_labels)
    elif key == "skip_existing":
        val = input_fn(f"  是否跳过已存在 MP4 (y/n) [当前: {plan.skip_existing}]: ")
        plan.skip_existing = _parse_bool_input(val, plan.skip_existing)


def confirm_and_edit_params_interactive(
    plan: CompareRunPlan,
    audit: SelectionAudit,
    input_fn: Callable[[str], str] = input,
) -> str:
    """
    Display current defaults and let the user confirm with Enter or modify any parameter by number.
    Returns `"run"`, `"back"`, or `"quit"`.
    """
    while True:
        print("\n" + "=" * 78)
        print(f"执行前参数确认 | Action: `{plan.action}` | 分组: `{plan.group.manifest_name}` ({plan.spatial_protocol})")
        print(f"已选对象 ({len(plan.selected)} 个): " + ", ".join(plan.method_tags))
        if plan.action in ("preview", "both"):
            print(
                f"Manifest: `{plan.manifest_path}` ({plan.group.manifest_match_note}) | "
                f"共有预测 clips: {len(audit.common_clips)}/{len(plan.manifest_obj.clips) if plan.manifest_obj else '?'}"
            )
        if audit.warnings:
            print("⚠ 一致性提示:")
            for w in audit.warnings:
                print(f"  - {w}")
        print("-" * 78)

        items = _build_editable_param_items(plan, audit)
        last_sec = None
        for idx, (sec, _, label, val_str) in enumerate(items, start=1):
            if sec != last_sec:
                print(f" [{sec}]")
                last_sec = sec
            print(f"  [{idx:>2}] {label:<20} : {val_str}")
        print("-" * 78)

        clip_hint = "，输入 l 查看共有 clip 列表" if plan.action in ("preview", "both") else ""
        resp = input_fn(
            f"直接回车按当前默认参数执行；输入编号修改参数（可多选如 1,3）{clip_hint}，输入 r 返回重选，输入 q 取消: "
        ).strip()

        if resp == "" or resp.lower() in ("y", "yes", "run", "go"):
            return "run"
        if resp.lower() in ("q", "quit", "exit"):
            return "quit"
        if resp.lower() in ("r", "back"):
            return "back"
        if resp.lower() in ("l", "list", "clips") and plan.action in ("preview", "both"):
            print("\n" + format_clips_table(audit.common_clips))
            continue

        try:
            edit_idxs = parse_selection_expr(resp, len(items))
        except ValueError as err:
            print(f"[Error] {err}")
            continue

        for ei in edit_idxs:
            _, key, label, _ = items[ei]
            try:
                _edit_single_param(key, plan, audit, input_fn=input_fn)
            except Exception as err:
                print(f"[Error] 修改 `{label}` 失败: {err}")


def _select_group_by_arg(groups: list[ComparableGroup], group_arg: str) -> ComparableGroup:
    raw = group_arg.strip()
    if raw.isdigit():
        idx = int(raw)
        if 1 <= idx <= len(groups):
            return groups[idx - 1]
        raise ValueError(f"`--group {idx}` out of range [1..{len(groups)}].")
    exact_key = [g for g in groups if g.group_key == raw]
    if len(exact_key) == 1:
        return exact_key[0]
    by_name = [g for g in groups if g.manifest_name == raw]
    if len(by_name) == 1:
        return by_name[0]
    if len(by_name) > 1:
        avail = [g.group_key for g in by_name]
        raise ValueError(f"Ambiguous `--group {raw}`; please specify `<manifest>:<protocol>` from {avail}.")
    avail_all = [g.group_key for g in groups]
    raise ValueError(f"Group `{raw}` not found. Available groups: {avail_all}")


def run_interactive_wizard(
    groups: list[ComparableGroup],
    args: argparse.Namespace,
    input_fn: Callable[[str], str] = input,
) -> Optional[dict]:
    # Step 1: Group selection
    if args.group:
        group = _select_group_by_arg(groups, args.group)
        print(f"[Group] Selected `{group.group_key}` ({len(group.candidates)} methods).")
    elif len(groups) == 1:
        group = groups[0]
        print(f"\n[Auto-selected Group 1] `{group.group_key}` ({len(group.candidates)} methods).")
    else:
        print(f"\n=== 可供对比的 Benchmark 分组 (search_dirs: {args.search_dirs}) ===")
        print(format_groups_table(groups))
        while True:
            raw_g = input_fn(f"\n选择分组编号 [1-{len(groups)}] (输入 q 退出): ").strip()
            if raw_g.lower() in ("q", "quit", "exit"):
                print("[Compare] 已退出。")
                return None
            try:
                g_idx = parse_selection_expr(raw_g, len(groups))
                if len(g_idx) != 1:
                    print("[Error] 请每次只选择 1 个分组。")
                    continue
                group = groups[g_idx[0]]
                break
            except ValueError as err:
                print(f"[Error] {err}")

    # Apply explicit `--manifest` to the selected group if provided
    if args.manifest and (not group.manifest_path or os.path.abspath(group.manifest_path) != os.path.abspath(args.manifest)):
        m_path, m_obj, m_note, m_warns = resolve_manifest_for_group(
            group,
            manifest_dirs=args.manifest_dirs,
            search_dirs=args.search_dirs,
            explicit_manifest=args.manifest,
        )
        group.manifest_path = m_path
        group.manifest_obj = m_obj
        group.manifest_match_note = m_note
        group.manifest_warnings = m_warns

    # Step 2..5 loop (allows returning via `r`)
    candidates = list(group.candidates)
    filter_kw: Optional[str] = None
    preselected_used = False
    preselected_action_used = False

    while True:
        # Step 2: Select methods
        if not preselected_used and (args.select or args.methods):
            preselected_used = True
            if args.select:
                idxs = parse_selection_expr(args.select, len(candidates))
                selected = [candidates[i] for i in idxs]
            else:
                selected = match_methods_by_tokens(candidates, args.methods)
            print(f"[Methods] Pre-selected {len(selected)} method(s): {[c.display_tag for c in selected]}")
        else:
            while True:
                if filter_kw:
                    pat = filter_kw.lower() if any(ch in filter_kw for ch in ("*", "?", "[")) else f"*{filter_kw.lower()}*"
                    vis_idxs = [
                        i
                        for i, c in enumerate(candidates)
                        if fnmatch.fnmatch(c.display_tag.lower(), pat)
                        or fnmatch.fnmatch(os.path.basename(c.dir).lower(), pat)
                    ]
                    title_extra = f" | 过滤: `{filter_kw}` ({len(vis_idxs)}/{len(candidates)})"
                else:
                    vis_idxs = list(range(len(candidates)))
                    title_extra = ""

                print(f"\n=== 分组: {group.manifest_name} | {group.spatial_protocol} (共 {len(candidates)} 个方法{title_extra}) ===")
                if vis_idxs:
                    print(format_candidates_table(candidates, visible_indices=vis_idxs))
                else:
                    print("  (当前过滤条件下无匹配方法，请输入 `/all` 清除过滤)")

                raw_sel = input_fn(
                    "\n输入要对比的对象编号（如 1,3,5 或 2-4 或 all；输入 /关键词 过滤、/all 重置、s:lpips|psnr|fvd|e2e|name|mtime 排序、q 退出）: "
                ).strip()
                if raw_sel.lower() in ("q", "quit", "exit"):
                    print("[Compare] 已退出。")
                    return None
                if raw_sel.startswith("/"):
                    kw = raw_sel[1:].strip()
                    filter_kw = None if (not kw or kw.lower() == "all") else kw
                    continue
                if raw_sel.lower().startswith("s:"):
                    sort_key = raw_sel[2:].strip().lower()
                    if sort_key not in LIST_SORT_CHOICES:
                        print(f"[Error] 无效排序 `{sort_key}`，可选: {', '.join(LIST_SORT_CHOICES)}")
                    else:
                        candidates = sort_candidates(candidates, sort_by=sort_key)
                        print(f"[Sort] 已按 `{sort_key}` 排序。")
                    continue
                try:
                    idxs = parse_selection_expr(raw_sel, len(candidates))
                    selected = [candidates[i] for i in idxs]
                    break
                except ValueError as err:
                    print(f"[Error] {err}")

        # Step 3: Choose action
        eval_n = sum(1 for c in selected if c.has_eval)
        pred_n = sum(1 for c in selected if c.has_predictions)
        print(f"\n已选择 {len(selected)} 个方法（按选择顺序）: " + " | ".join(c.display_tag for c in selected))

        if args.action and not preselected_action_used:
            preselected_action_used = True
            action = args.action
        else:
            print(f"  [1] leaderboard    (Eval 就绪: {eval_n}/{len(selected)})")
            print(f"  [2] render_preview (Pred 就绪: {pred_n}/{len(selected)})")
            print(f"  [3] both           (同时导出排行榜与对比预览视频)")
            action_map = {
                "1": "leaderboard",
                "leaderboard": "leaderboard",
                "lb": "leaderboard",
                "2": "preview",
                "preview": "preview",
                "render_preview": "preview",
                "render_previews": "preview",
                "3": "both",
                "both": "both",
            }
            action = None
            while action is None:
                raw_act = input_fn("选择输出类型 [1-3] (r 返回重选，q 退出): ").strip().lower()
                if raw_act in ("q", "quit", "exit"):
                    print("[Compare] 已退出。")
                    return None
                if raw_act in ("r", "back"):
                    action = "__back__"
                    break
                if raw_act in action_map:
                    action = action_map[raw_act]
                else:
                    print("[Error] 请输入 1、2、3（或 leaderboard / preview / both）。")
            if action == "__back__":
                continue

        # Handle missing eval/pred artifacts cleanly before building plan
        if action in ("leaderboard", "both") and eval_n < len(selected):
            miss = [c.display_tag for c in selected if not c.has_eval]
            print(f"[Warning] 以下方法缺少 `eval_summary.json`，无法参与 leaderboard: {miss}")
            if eval_n == 0:
                print("[Error] 无任何已评测方法，请重新选择或改选 `render_preview`。")
                continue
            drop_ans = input_fn(f"是否仅对已评测的 {eval_n} 个方法继续？(y 过滤继续 / n 返回重选): ").strip().lower()
            if drop_ans not in ("y", "yes"):
                continue
            selected = [c for c in selected if c.has_eval]
            pred_n = sum(1 for c in selected if c.has_predictions)

        if action in ("preview", "both") and pred_n < len(selected):
            miss = [c.display_tag for c in selected if not c.has_predictions]
            print(f"[Warning] 以下方法缺少 `predictions/`，无法参与 render_preview: {miss}")
            if pred_n == 0:
                print("[Error] 无任何含预测帧的方法，请重新选择或改选 `leaderboard`。")
                continue
            drop_ans = input_fn(f"是否仅对含预测帧的 {pred_n} 个方法继续？(y 过滤继续 / n 返回重选): ").strip().lower()
            if drop_ans not in ("y", "yes"):
                continue
            selected = [c for c in selected if c.has_predictions]

        # Step 4: Ensure manifest is available if preview is requested
        if action in ("preview", "both") and group.manifest_obj is None:
            print(
                f"[Warning] 未在 `{args.manifest_dirs}` 中自动匹配到 `{group.manifest_name}` 对应的 manifest JSON。"
            )
            while group.manifest_obj is None:
                mp = input_fn("请输入 manifest JSON 文件路径（回车返回重选，q 退出）: ").strip()
                if not mp:
                    break
                if mp.lower() in ("q", "quit", "exit"):
                    return None
                try:
                    m_path, m_obj, m_note, m_warns = resolve_manifest_for_group(
                        group,
                        manifest_dirs=args.manifest_dirs,
                        search_dirs=args.search_dirs,
                        explicit_manifest=mp,
                    )
                    group.manifest_path = m_path
                    group.manifest_obj = m_obj
                    group.manifest_match_note = m_note
                    group.manifest_warnings = m_warns
                except Exception as err:
                    print(f"[Error] 加载 manifest 失败: {err}")
            if group.manifest_obj is None:
                continue

        audit = audit_selected_methods(selected, manifest=group.manifest_obj if action in ("preview", "both") else None)
        if action in ("preview", "both") and not audit.common_clips:
            print("[Error] 所选方法之间没有共有的完整预测 clip，无法生成对比视频。")
            for w in audit.warnings:
                print(f"  - {w}")
            continue

        plan = build_default_plan(group=group, selected=selected, audit=audit, action=action, args=args)

        # Step 5: Display default parameters and let user confirm or edit
        decision = confirm_and_edit_params_interactive(plan=plan, audit=audit, input_fn=input_fn)
        if decision == "quit":
            print("[Compare] 已取消执行。")
            return None
        if decision == "back":
            continue

        return execute_compare_plan(plan=plan, audit=audit, args=args)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect comparable VFI benchmark folders, interactively or via CLI select a subset of methods, "
            "validate manifest/protocol/clip consistency, and export isolated leaderboards and/or comparison MP4 previews."
        )
    )
    parser.add_argument(
        "--search_dirs",
        type=str,
        nargs="+",
        default=["./outputs/vfi_benchmarks"],
        help="One or more benchmark roots or method directories to scan (default: `./outputs/vfi_benchmarks`).",
    )
    parser.add_argument(
        "--manifest_dirs",
        type=str,
        nargs="+",
        default=["./outputs/vfi_manifests"],
        help="Directories to auto-match benchmark manifest JSON files (default: `./outputs/vfi_manifests`).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional explicit manifest JSON path override.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Discover and print all comparable benchmark groups and method folders, then exit.",
    )
    parser.add_argument(
        "--group",
        type=str,
        default=None,
        help="Target group selector: 1-based group index, `<manifest_name>`, or `<manifest_name>:<spatial_protocol>`.",
    )
    parser.add_argument(
        "--protocol",
        choices=SPATIAL_PROTOCOLS,
        default=None,
        help="Optional filter to keep only groups matching this spatial protocol.",
    )
    parser.add_argument(
        "--sort_list",
        choices=LIST_SORT_CHOICES,
        default="name",
        help="Order of methods shown in discovery listings (default: `name`).",
    )
    sel_grp = parser.add_mutually_exclusive_group()
    sel_grp.add_argument(
        "--select",
        type=str,
        default=None,
        help="1-based indices/ranges within the selected group (e.g. `1,3,5-7` or `all`).",
    )
    sel_grp.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=None,
        help="Method tags, folder names, or glob patterns (space- or comma-separated).",
    )
    parser.add_argument(
        "--method_tags",
        type=str,
        nargs="+",
        default=None,
        help="Optional custom display names corresponding to selected methods in order.",
    )
    parser.add_argument(
        "--action",
        choices=ACTION_CHOICES,
        default=None,
        help="Output action: `leaderboard`, `preview`, or `both`.",
    )
    parser.add_argument(
        "--compare_name",
        type=str,
        default=None,
        help="Optional comparison subfolder name under `<manifest_root>/comparisons/`.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional explicit output directory override (default: isolated `comparisons/<run_name>`).",
    )
    parser.add_argument(
        "--preview_output_dir",
        type=str,
        default=None,
        help="Optional explicit destination for preview MP4s (defaults to `<output_dir>/previews` or `<output_dir>`).",
    )
    # Leaderboard options
    parser.add_argument(
        "--reference_method",
        type=str,
        default="auto",
        help="Reference method for paired WinRate (`auto` uses `linear` if selected; `none` disables).",
    )
    parser.add_argument(
        "--sort_by",
        choices=LEADERBOARD_SORT_CHOICES,
        default="selection",
        help="Row order in exported leaderboard (default: `selection`).",
    )
    # Render preview options
    parser.add_argument(
        "--clip_ids",
        type=str,
        nargs="*",
        default=None,
        help="Specific clip IDs or 1-based common-clip indices/ranges to render (space- or comma-separated).",
    )
    parser.add_argument(
        "--max_clips",
        type=int,
        default=None,
        help="Max clips to render when `--clip_ids` is omitted (default: 4; pass 0 for all).",
    )
    parser.add_argument(
        "--layout",
        choices=("auto", "row", "grid"),
        default="auto",
        help="Preview panel layout (`auto` selects `grid` for >=4 panels else `row`).",
    )
    parser.add_argument("--grid_cols", type=int, default=None, help="Columns when `--layout grid` (default: auto).")
    parser.add_argument("--fps", type=float, default=None, help="Optional playback FPS override (e.g. 15).")
    parser.add_argument("--quality", type=int, default=7, help="MP4 encoding quality (1-10, default: 7).")
    parser.add_argument("--height", type=int, default=None, help="Override height for `resize_crop_480p` (default: auto from `run_meta.json`).")
    parser.add_argument("--width", type=int, default=None, help="Override width for `resize_crop_480p` (default: auto from `run_meta.json`).")
    parser.add_argument("--no_low_fps", action="store_true", help="Exclude the Low-FPS sample-and-hold panel.")
    parser.add_argument("--no_gt", action="store_true", help="Exclude the GT panel.")
    label_grp = parser.add_mutually_exclusive_group()
    label_grp.add_argument("--labels", dest="add_labels", action="store_true", default=None)
    label_grp.add_argument("--no_labels", dest="add_labels", action="store_false")
    parser.add_argument("--skip_existing", action="store_true", help="Skip preview MP4s that already exist.")
    parser.add_argument(
        "--allow_mismatch",
        action="store_true",
        help="Allow non-interactive execution when manifest_hash or target_480p_size conflicts are detected.",
    )
    parser.add_argument(
        "--non_interactive",
        action="store_true",
        help="Never prompt on stdin; fail fast if group/methods/action are underspecified.",
    )
    parser.add_argument("--offline", action="store_true", help="Enforce pure-offline environment variables (always safe).")
    return parser.parse_args(argv)


def run_from_args(
    args: argparse.Namespace,
    input_fn: Callable[[str], str] = input,
) -> Optional[dict]:
    enable_offline_environment()
    groups = discover_comparable_methods(args.search_dirs, sort_list=args.sort_list)
    if args.protocol:
        groups = [g for g in groups if g.spatial_protocol == args.protocol]

    if not groups:
        raise FileNotFoundError(
            f"No comparable VFI benchmark folders (`eval_summary.json`, `run_meta.json`, or `predictions/`) "
            f"found under `{args.search_dirs}`."
        )

    manifest_cache: dict[str, Optional[BenchmarkManifest]] = {}
    for g in groups:
        exp_m = args.manifest if (args.manifest and len(groups) == 1) else None
        m_path, m_obj, m_note, m_warns = resolve_manifest_for_group(
            g,
            manifest_dirs=args.manifest_dirs,
            search_dirs=args.search_dirs,
            explicit_manifest=exp_m,
            manifest_cache=manifest_cache,
        )
        g.manifest_path = m_path
        g.manifest_obj = m_obj
        g.manifest_match_note = m_note
        g.manifest_warnings = m_warns

    if args.list:
        print(f"=== Discovered Comparable Benchmark Groups ({len(groups)}) ===")
        print(format_groups_table(groups))
        for idx, g in enumerate(groups, start=1):
            print(f"\n--- Group [{idx}] {g.manifest_name} | {g.spatial_protocol} ({len(g.candidates)} methods) ---")
            print(format_candidates_table(g.candidates))
        return {"groups": groups}

    # Determine whether we have everything required for direct non-interactive execution
    has_selection = bool(args.select or args.methods)
    can_run_noninteractive = bool(has_selection and args.action and (args.group or len(groups) == 1))

    if can_run_noninteractive or args.non_interactive:
        if args.group:
            group = _select_group_by_arg(groups, args.group)
        elif len(groups) == 1:
            group = groups[0]
        else:
            avail = [g.group_key for g in groups]
            raise ValueError(
                f"Multiple benchmark groups found ({avail}); please specify `--group <manifest>:<protocol>`."
            )

        if args.manifest:
            m_path, m_obj, m_note, m_warns = resolve_manifest_for_group(
                group,
                manifest_dirs=args.manifest_dirs,
                search_dirs=args.search_dirs,
                explicit_manifest=args.manifest,
                manifest_cache=manifest_cache,
            )
            group.manifest_path = m_path
            group.manifest_obj = m_obj
            group.manifest_match_note = m_note
            group.manifest_warnings = m_warns

        if not has_selection:
            raise ValueError("Non-interactive mode requires `--select` or `--methods`.")
        if not args.action:
            raise ValueError("Non-interactive mode requires `--action {leaderboard,preview,both}`.")

        if args.select:
            idxs = parse_selection_expr(args.select, len(group.candidates))
            selected = [group.candidates[i] for i in idxs]
        else:
            selected = match_methods_by_tokens(group.candidates, args.methods)

        audit = audit_selected_methods(
            selected,
            manifest=group.manifest_obj if args.action in ("preview", "both") else None,
        )
        if not args.allow_mismatch and (audit.hash_conflict or (audit.spatial_protocol == "resize_crop_480p" and audit.size_conflict)):
            raise ValueError(
                "Consistency check failed across selected methods:\n  - "
                + "\n  - ".join(audit.warnings)
                + "\nPass `--allow_mismatch` to proceed anyway."
            )
        if audit.warnings:
            print("[Warnings]")
            for w in audit.warnings:
                print(f"  - {w}")

        plan = build_default_plan(group=group, selected=selected, audit=audit, action=args.action, args=args)
        return execute_compare_plan(plan=plan, audit=audit, args=args)

    # Interactive wizard mode
    if args.manifest and args.group:
        target_g = _select_group_by_arg(groups, args.group)
        m_path, m_obj, m_note, m_warns = resolve_manifest_for_group(
            target_g,
            manifest_dirs=args.manifest_dirs,
            search_dirs=args.search_dirs,
            explicit_manifest=args.manifest,
            manifest_cache=manifest_cache,
        )
        target_g.manifest_path = m_path
        target_g.manifest_obj = m_obj
        target_g.manifest_match_note = m_note
        target_g.manifest_warnings = m_warns

    return run_interactive_wizard(groups=groups, args=args, input_fn=input_fn)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    run_from_args(args)


if __name__ == "__main__":
    main()
