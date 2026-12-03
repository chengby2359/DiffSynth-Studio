import argparse
from collections import Counter
import faulthandler
import json
import os
import random
import signal
import sys
import threading
import time
from typing import Optional
import warnings

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation._video_decode_worker import (
    VIDEO_EXTS,
    build_basename_map as _build_basename_map,
    iter_decoded_videos_fault_tolerant,
)
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    FLOW_BACKENDS,
    VFIMotionComplexityScorer,
    _to_tchw_float255,
    compute_composite_vfi_score,
    compute_linear_interp_gain,
    compute_spatial_cleanliness_metrics,
    compute_temporal_integrity_from_signals,
    compute_temporal_integrity_metrics,
    passes_hard_quality_gates,
    segment_single_shots,
)
from examples.wanvideo.vfi.data_curation.schema import (
    DEFAULT_CAPTION_BLACKLIST_KEYWORDS,
    CuratedWindowRecord,
    CurationGateConfig,
    assign_motion_bucket,
)


def load_exclude_set(exclude_list_path: Optional[str]) -> set[str]:
    if not exclude_list_path or not os.path.isfile(exclude_list_path):
        return set()
    excluded: set[str] = set()
    with open(exclude_list_path, "r", encoding="utf-8") as f:
        for line in f:
            tok = line.strip().replace("\\", "/")
            if tok and not tok.startswith("#"):
                excluded.add(tok)
                excluded.add(os.path.basename(tok))
    return excluded


def is_path_excluded(rel_or_abs_path: str, excluded: set[str]) -> bool:
    if not excluded:
        return False
    norm = rel_or_abs_path.replace("\\", "/")
    base = os.path.basename(norm)
    return (norm in excluded) or (base in excluded)


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    norm_map = {c.strip().lower().replace("_", " "): c for c in columns}
    for cand in candidates:
        key = cand.strip().lower().replace("_", " ")
        if key in norm_map:
            return norm_map[key]
    return None


def stage0_filter_openvidhd_metadata(
    videos_dir: str,
    metadata_path: Optional[str],
    exclude_list_path: Optional[str] = None,
    min_frames: int = 65,
    min_fps: float = 20.0,
    min_aesthetic_score: float = 4.0,
    min_meta_motion_score: Optional[float] = None,
    apply_caption_blacklist: bool = True,
    max_source_videos: Optional[int] = None,
    pilot_seed: int = 42,
) -> tuple[list[dict], dict]:
    """
    Stage 0 (pure CPU, <5s for 433K rows):
      - Excludes held-out validation videos (`openvidhd_val_exclude_filenames.txt`) FIRST before any sampling;
      - Optionally subsamples `max_source_videos` deterministically for 2-minute Pilot runs;
      - Applies fast metadata gates (frame count, FPS, aesthetic score, caption blacklist).
    """
    excluded = load_exclude_set(exclude_list_path)
    stats = Counter()
    raw_items: list[dict] = []

    if metadata_path is None:
        for root, dirs, files in os.walk(videos_dir):
            dirs.sort()
            for fn in sorted(files):
                if fn.lower().endswith(VIDEO_EXTS):
                    rel = os.path.relpath(os.path.join(root, fn), videos_dir).replace("\\", "/")
                    raw_items.append({"path": rel, "caption": "", "aesthetic_score": 5.0, "temporal_consistency": 1.0, "fps": 0.0, "frames": None})
        stats["raw_total"] = len(raw_items)
    elif metadata_path.endswith((".json", ".jsonl")):
        if metadata_path.endswith(".json"):
            with open(metadata_path, "r", encoding="utf-8") as f:
                rows = json.load(f)
        else:
            rows = []
            with open(metadata_path, "r", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        rows.append(json.loads(ln))
        stats["raw_total"] = len(rows)
        for r in rows:
            vp = r.get("video") or r.get("video_path") or r.get("path") or r.get("file_name")
            if not vp:
                continue
            raw_items.append(
                {
                    "path": str(vp).strip(),
                    "caption": str(r.get("caption") or r.get("prompt") or ""),
                    "aesthetic_score": float(r.get("aesthetic_score", r.get("aesthetic score", 5.0)) or 5.0),
                    "meta_motion": r.get("motion_score", r.get("motion score", None)),
                    "temporal_consistency": float(r.get("temporal_consistency_score", r.get("temporal consistency score", 1.0)) or 1.0),
                    "fps": float(r.get("fps", 0.0) or 0.0),
                    "frames": r.get("frame", r.get("frames", r.get("num_frames", None))),
                }
            )
    else:
        import pandas as pd

        df = pd.read_csv(metadata_path)
        stats["raw_total"] = len(df)
        cols = list(df.columns)
        v_col = _find_col(cols, ("video", "video_path", "path", "file_name"))
        if v_col is None:
            raise KeyError(f"Cannot locate video path column in `{metadata_path}`. Columns={cols}")
        c_col = _find_col(cols, ("caption", "prompt", "text"))
        a_col = _find_col(cols, ("aesthetic score", "aesthetic_score"))
        m_col = _find_col(cols, ("motion score", "motion_score"))
        t_col = _find_col(cols, ("temporal consistency score", "temporal_consistency_score", "temporal consistency"))
        fps_col = _find_col(cols, ("fps",))
        fr_col = _find_col(cols, ("frame", "frames", "num_frames"))

        v_vals = df[v_col].astype(str).tolist()
        c_vals = df[c_col].fillna("").astype(str).tolist() if c_col else [""] * len(df)
        a_vals = df[a_col].fillna(5.0).astype(float).tolist() if a_col else [5.0] * len(df)
        m_vals = df[m_col].tolist() if m_col else [None] * len(df)
        t_vals = df[t_col].fillna(1.0).astype(float).tolist() if t_col else [1.0] * len(df)
        fps_vals = df[fps_col].fillna(0.0).astype(float).tolist() if fps_col else [0.0] * len(df)
        fr_vals = df[fr_col].tolist() if fr_col else [None] * len(df)

        for i in range(len(v_vals)):
            raw_items.append(
                {
                    "path": v_vals[i].strip(),
                    "caption": c_vals[i],
                    "aesthetic_score": a_vals[i],
                    "meta_motion": m_vals[i],
                    "temporal_consistency": t_vals[i],
                    "fps": fps_vals[i],
                    "frames": fr_vals[i],
                }
            )

    # Step 1: Held-out benchmark/validation exclusion (MUST happen before pilot sampling!)
    leak_free: list[dict] = []
    for item in raw_items:
        if is_path_excluded(item["path"], excluded):
            stats["rejected_excluded_val"] += 1
            continue
        fr = item.get("frames")
        if fr is not None and not (isinstance(fr, float) and np.isnan(fr)):
            if int(fr) < min_frames:
                stats["rejected_short_frames"] += 1
                continue
        leak_free.append(item)

    # Step 2: Optional Pilot deterministic subsampling (before quality filtering so Pilot measures true funnel rate!)
    if max_source_videos is not None and 0 < max_source_videos < len(leak_free):
        rng = random.Random(pilot_seed)
        pilot_pool = list(leak_free)
        rng.shuffle(pilot_pool)
        leak_free = sorted(pilot_pool[:max_source_videos], key=lambda x: x["path"])
        stats["pilot_sampled_pool"] = len(leak_free)
    else:
        stats["pilot_sampled_pool"] = len(leak_free)

    # Step 3: Fast metadata quality gates
    kept: list[dict] = []
    for item in leak_free:
        fps_v = float(item.get("fps") or 0.0)
        if fps_v > 0.0 and fps_v < min_fps:
            stats["rejected_low_fps"] += 1
            continue
        if float(item.get("aesthetic_score", 5.0)) < min_aesthetic_score:
            stats["rejected_low_aesthetic"] += 1
            continue
        mm = item.get("meta_motion")
        if min_meta_motion_score is not None and mm is not None and not (isinstance(mm, float) and np.isnan(mm)):
            if float(mm) < min_meta_motion_score:
                stats["rejected_low_meta_motion"] += 1
                continue
        if apply_caption_blacklist and item.get("caption"):
            cap_low = item["caption"].lower()
            if any(kw in cap_low for kw in DEFAULT_CAPTION_BLACKLIST_KEYWORDS):
                stats["rejected_caption_blacklist"] += 1
                continue
        kept.append(item)

    stats["stage0_kept"] = len(kept)
    return kept, dict(stats)


@torch.no_grad()
def extract_stage1_candidates_on_device(
    decoded_item: dict,
    num_frames: int,
    vfi_stride: int,
    window_step: int,
    max_windows_per_video: int,
    gates: CurationGateConfig,
    enable_hfr_stride2: bool,
    device: str | torch.device,
) -> tuple[list[dict], dict[str, int]]:
    """
    Execute Stage 1 (shot segmentation, temporal integrity, spatial cleanliness, linear VFI gain,
    hard-gate filtering & NMS window selection) directly on `device` (GPU when available).
    Reuses `segment_single_shots` transition signals for `sample_stride=1` windows and short-circuits
    early gate failures so Stage 1 runs >50x faster than single-thread CPU workers.
    """
    if not decoded_item.get("ok"):
        return [], dict(decoded_item.get("reject_counts", {"decode_error": 1}))

    proxy_frames = decoded_item["proxy_frames"]
    fps = float(decoded_item.get("fps", 24.0))
    aesthetic_score = float(decoded_item.get("aesthetic_score", 5.0))
    temporal_consistency = float(decoded_item.get("temporal_consistency", 1.0))
    reject_counts: dict[str, int] = {}

    x_dev = _to_tchw_float255(proxy_frames, device=device, assume_255=True)
    shots, sigs = segment_single_shots(
        x_dev,
        min_segment_len=num_frames,
        cut_peak_ratio_thresh=gates.max_cut_peak_ratio,
        hist_cut_thresh=gates.max_hist_cut_dist,
        device=device,
        assume_255=True,
    )
    if not shots:
        return [], {"no_cut_free_shot_65f": 1}

    l1_all = sigs["l1_diff"]
    hd_all = sigs["hist_dist"]

    strides_to_try = [1]
    if enable_hfr_stride2 and fps >= 48.0:
        strides_to_try.append(2)

    w_step = max(8, int(window_step))
    max_wins = max(1, int(max_windows_per_video))
    scored_candidates: list[dict] = []

    for s_start, s_end in shots:
        seg_len = s_end - s_start
        for sample_stride in strides_to_try:
            span = (num_frames - 1) * sample_stride + 1
            if seg_len < span:
                continue
            starts = list(range(s_start, s_end - span + 1, w_step * sample_stride))
            if not starts:
                starts = [s_start]
            for w_start in starts:
                # 1. Temporal integrity (zero-cost slice for stride=1; GPU compute for stride>1)
                if sample_stride == 1:
                    m_temp = compute_temporal_integrity_from_signals(
                        l1_all[w_start : w_start + span - 1],
                        hd_all[w_start : w_start + span - 1],
                        dup_pixel_diff_thresh=gates.dup_pixel_diff_thresh,
                    )
                    win = x_dev[w_start : w_start + span]
                else:
                    win = x_dev[w_start : w_start + span : sample_stride]
                    m_temp = compute_temporal_integrity_metrics(
                        win, dup_pixel_diff_thresh=gates.dup_pixel_diff_thresh, device=device
                    )

                # Short-circuit temporal hard gates before running spatial/linear-gain ops
                if m_temp["cut_peak_ratio"] > gates.max_cut_peak_ratio:
                    reject_counts["shot_cut_peak"] = reject_counts.get("shot_cut_peak", 0) + 1
                    continue
                if m_temp["hist_cut_max"] > gates.max_hist_cut_dist:
                    reject_counts["shot_cut_hist"] = reject_counts.get("shot_cut_hist", 0) + 1
                    continue
                if m_temp["dup_ratio"] > gates.max_dup_ratio:
                    reject_counts["duplicate_frames"] = reject_counts.get("duplicate_frames", 0) + 1
                    continue

                # 2. Spatial cleanliness & sharpness on GPU
                m_spat = compute_spatial_cleanliness_metrics(
                    win, vfi_stride=vfi_stride, device=device, assume_255=True
                )
                # 3. Linear interpolation information gain on GPU
                m_gain = compute_linear_interp_gain(
                    win, vfi_stride=vfi_stride, device=device, assume_255=True
                )

                stage1_metrics = {
                    **m_temp,
                    **m_spat,
                    **m_gain,
                    "aesthetic_score": aesthetic_score,
                    "temporal_consistency": temporal_consistency,
                }
                passed, reason = passes_hard_quality_gates(stage1_metrics, gates)
                if not passed:
                    reject_counts[reason or "gate_failed"] = reject_counts.get(reason or "gate_failed", 0) + 1
                    continue

                pre_rank = 0.4 * min(stage1_metrics["sharpness"] / 40.0, 1.0) + 0.6 * min(stage1_metrics["vfi_info_gain"] / 16.0, 1.0)
                if sample_stride > 1:
                    pre_rank += 0.08
                scored_candidates.append(
                    {
                        "start_frame": int(w_start),
                        "end_frame": int(w_start + span - 1),
                        "sample_stride": int(sample_stride),
                        "pre_rank": float(pre_rank),
                        "stage1_metrics": stage1_metrics,
                        "proxy_window": win,
                    }
                )

    # Non-maximum suppression across overlapping windows so selected clips cover distinct actions
    scored_candidates.sort(key=lambda c: c["pre_rank"], reverse=True)
    chosen: list[dict] = []
    for cand in scored_candidates:
        overlaps = any(
            not (cand["end_frame"] < prev["start_frame"] or cand["start_frame"] > prev["end_frame"])
            for prev in chosen
        )
        if not overlaps:
            chosen.append(cand)
            if len(chosen) >= max_wins:
                break

    return chosen, reject_counts


def merge_rank_score_files(output_dir: str, source_dataset: str = "openvidhd") -> tuple[str, dict]:
    rank_files = sorted(
        os.path.join(output_dir, fn)
        for fn in os.listdir(output_dir)
        if fn.startswith("scores_rank") and fn.endswith(".jsonl")
    )
    merged_by_id: dict[str, str] = {}
    bucket_counts = Counter()
    corrupted_lines = 0
    for rf in rank_files:
        with open(rf, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError:
                    corrupted_lines += 1
                    continue
                cid = obj.get("clip_id")
                if not cid:
                    continue
                if cid not in merged_by_id:
                    merged_by_id[cid] = ln
                    bucket_counts[obj.get("motion_bucket", "medium")] += 1
    if corrupted_lines > 0:
        print(f"[Merge][Warn] Skipped {corrupted_lines} truncated/malformed JSONL line(s) from interrupted rank files.")

    merged_path = os.path.join(output_dir, "window_scores.jsonl")
    tmp_path = merged_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for cid in sorted(merged_by_id.keys()):
            f.write(merged_by_id[cid] + "\n")
    os.replace(tmp_path, merged_path)

    summary = {
        "source_dataset": source_dataset,
        "total_scored_clean_windows": len(merged_by_id),
        "motion_bucket_counts": dict(bucket_counts),
        "merged_jsonl": merged_path,
    }
    return merged_path, summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Single-pass 8x A100 OpenVidHD (or general video corpus) VFI quality & SEA-RAFT motion scorer."
    )
    p.add_argument("--videos_dir", type=str, required=True, help="Root directory containing OpenVidHD MP4 files.")
    p.add_argument("--metadata_path", type=str, default=None, help="Path to `OpenVidHD.csv` (or `.json`/`.jsonl`).")
    p.add_argument("--output_dir", type=str, required=True, help="Output directory for `window_scores.jsonl` & funnel report.")
    p.add_argument("--source_dataset", type=str, default="openvidhd")
    p.add_argument("--exclude_list", type=str, default=None, help="Path to `openvidhd_val_exclude_filenames.txt`.")

    # Pilot fast testing mode
    p.add_argument("--max_source_videos", type=int, default=None, help="Pilot mode: deterministically subsample N source videos (e.g. 5000 for ~2min test).")
    p.add_argument("--pilot_seed", type=int, default=42)

    # Window & gate parameters
    p.add_argument("--num_frames", type=int, default=65)
    p.add_argument("--vfi_stride", type=int, default=4)
    p.add_argument("--window_step", type=int, default=32, help="Sliding window step inside each single-shot segment.")
    p.add_argument("--max_windows_per_video", type=int, default=2, help="Max non-overlapping candidate windows kept per video.")
    p.add_argument("--min_aesthetic_score", type=float, default=4.0)
    p.add_argument("--min_sharpness", type=float, default=8.0)
    p.add_argument("--min_blur_ratio", type=float, default=0.78)
    p.add_argument("--max_dup_ratio", type=float, default=0.02)
    p.add_argument("--max_overlay_ratio", type=float, default=0.12)
    p.add_argument("--max_linear_psnr", type=float, default=36.0)
    p.add_argument("--disable_hfr_stride2", action="store_true", help="Disable evaluating `sample_stride=2` on >=48fps videos.")

    # Optical flow backend options
    p.add_argument("--flow_backend", choices=list(FLOW_BACKENDS), default="sea_raft")
    p.add_argument("--sea_raft_repo_dir", type=str, default=None, help="Local path to `SEA-RAFT` repo (e.g. `D:\\Code\\vfi\\SEA-RAFT`).")
    p.add_argument("--sea_raft_cfg", type=str, default=None, help="SEA-RAFT config JSON (default: `config/eval/spring-M.json`).")
    p.add_argument("--sea_raft_ckpt_path", type=str, default=None, help="Local SEA-RAFT `.pth` checkpoint or snapshot dir.")
    p.add_argument("--sea_raft_iters", type=int, default=4, help="SEA-RAFT refinement iterations (default: 4).")
    p.add_argument("--metric_weights_dir", type=str, default=None, help="Offline metric weights dir when `--flow_backend pwcnet`.")
    p.add_argument("--raft_ckpt_path", type=str, default=None, help="Local torchvision `raft_small` weight path.")
    p.add_argument("--flow_batch_size", type=int, default=32)

    # Parallelism & resume
    p.add_argument("--num_workers", type=int, default=4, help="Isolated zero-PyTorch CPU decode workers per GPU rank.")
    p.add_argument("--decord_num_threads", type=int, default=1)
    p.add_argument("--decode_timeout_sec", type=int, default=60, help="Hard wall-clock decode timeout per video in seconds (kills hung C++ decoders; default: 60s).")
    p.add_argument("--max_video_size_mb", type=float, default=500.0, help="Skip oversized/raw video files larger than this MB threshold (0 disables).")
    p.add_argument("--dist_timeout_hours", type=float, default=24.0, help="Max wait hours for all ranks to finish before Rank 0 merges.")
    p.add_argument("--run_id", type=str, default=None, help="Shared launch token across ranks for lock-free file synchronization.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--merge_only", action="store_true", help="Only merge existing `scores_rank*.jsonl` files.")

    # Hang diagnostics
    p.add_argument("--heartbeat_sec", type=float, default=30.0, help="Every rank prints a status heartbeat (phase / pool state) at this interval (0 disables).")
    p.add_argument("--stall_dump_sec", type=float, default=180.0, help="Dump ALL thread stacks (faulthandler) whenever a rank makes no per-video progress for this long (0 disables).")
    p.add_argument("--skip_gpu_selfcheck", action="store_true", help="Skip the synthetic Stage-1 + flow GPU self-check before decoding real videos.")
    p.add_argument("--selfcheck_timeout_sec", type=float, default=180.0, help="Abort (with stack dump) if the GPU self-check does not finish within this time.")
    p.add_argument("--log_first_n", type=int, default=3, help="Print per-stage timing (decode / stage1 / flow) for the first N videos of each rank.")
    return p.parse_args()


# ======================================================================================
# Hang diagnostics: faulthandler stack dumps, heartbeat watchdog & synthetic GPU self-check
# ======================================================================================
def _install_hang_diagnostics() -> None:
    """`kill -USR1 <pid>` dumps all Python thread stacks of a live rank to stderr (works even when the
    main thread is blocked inside a C/CUDA call)."""
    faulthandler.enable(file=sys.stderr, all_threads=True)
    if hasattr(signal, "SIGUSR1"):
        try:
            faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False)
        except (RuntimeError, ValueError):
            pass


def _rank_log(rank: int, msg: str) -> None:
    line = f"[Rank {rank}] {msg}"
    if rank == 0:
        tqdm.write(line)
        sys.stdout.flush()
    else:
        print(line, flush=True)


class _ProgressWatchdog:
    """
    Tracks the main loop phase (`decode_wait` / `stage1_gpu` / `flow_gpu` / ...) and:
      - prints a heartbeat every `heartbeat_sec` from a daemon thread (phase, elapsed, pool in-flight items);
      - re-arms `faulthandler.dump_traceback_later(stall_dump_sec, repeat=True)` on every completed video, so
        a genuine stall prints full C-level-safe stacks of every thread without any external tool.
    """

    def __init__(self, rank: int, total: int, pool_stats: dict, heartbeat_sec: float, stall_dump_sec: float):
        self.rank = rank
        self.total = total
        self.pool_stats = pool_stats
        self.heartbeat_sec = float(heartbeat_sec)
        self.stall_dump_sec = float(stall_dump_sec)
        self.done = 0
        self.phase = "starting"
        self.item = ""
        self.phase_t0 = time.time()
        self.last_progress_t = time.time()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def set_phase(self, phase: str, item: str = "") -> None:
        self.phase = phase
        self.item = item
        self.phase_t0 = time.time()

    def progress(self) -> None:
        self.done += 1
        self.last_progress_t = time.time()
        self._arm_stack_dump()

    def _arm_stack_dump(self) -> None:
        if self.stall_dump_sec > 0:
            faulthandler.cancel_dump_traceback_later()
            faulthandler.dump_traceback_later(self.stall_dump_sec, repeat=True, file=sys.stderr, exit=False)

    def _status_line(self) -> str:
        now = time.time()
        ps = self.pool_stats
        inflight = ps.get("inflight") or []
        oldest = ""
        if inflight:
            path, t0 = min(inflight, key=lambda x: x[1])
            oldest = f" oldest_inflight={now - t0:.0f}s `{path}`"
        return (
            f"[Heartbeat] done={self.done}/{self.total} phase={self.phase} ({now - self.phase_t0:.0f}s)"
            f"{(' item=`' + self.item + '`') if self.item else ''} | since_last_progress={now - self.last_progress_t:.0f}s"
            f" | pool_phase={ps.get('phase', '-')} busy={len(inflight)} spawned={ps.get('spawned', 0)}"
            f" timeouts={ps.get('timeouts', 0)} crashes={ps.get('crashes', 0)}{oldest}"
        )

    def _loop(self) -> None:
        while not self._stop.wait(self.heartbeat_sec):
            try:
                _rank_log(self.rank, self._status_line())
            except Exception:
                pass

    def start(self) -> None:
        self._arm_stack_dump()
        if self.heartbeat_sec > 0:
            self._thread = threading.Thread(target=self._loop, name=f"heartbeat_rank{self.rank}", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        faulthandler.cancel_dump_traceback_later()


def _report_foreign_gpu_processes(rank: int, device: str) -> None:
    """Warn if other processes (zombie ranks from earlier killed runs, training jobs) still hold this GPU."""
    if not str(device).startswith("cuda"):
        return
    try:
        info = torch.cuda.list_gpu_processes(torch.device(device))
    except Exception:
        return
    lines = [ln.strip() for ln in str(info).splitlines()[1:] if ln.strip()]
    foreign = [ln for ln in lines if "process" in ln and str(os.getpid()) not in ln]
    if foreign:
        _rank_log(
            rank,
            f"[GPU][Warn] {device} is shared with {len(foreign)} other process(es): {foreign[:4]} "
            "(zombie ranks from killed runs or training jobs can stall CUDA calls; check `nvidia-smi`).",
        )


def _make_synthetic_proxy_video(num_frames: int, h: int = 240, w: int = 416, seed: int = 0) -> np.ndarray:
    """Smoothly translating random texture (no cuts, no dup frames) so every Stage-1 branch executes."""
    rng = np.random.default_rng(seed)
    big = rng.integers(0, 256, size=(h // 4 + 8, (w + 4 * num_frames) // 4 + 8, 3), dtype=np.uint8)
    big = np.repeat(np.repeat(big, 4, axis=0), 4, axis=1)
    frames = np.stack([big[:h, 4 * t // 2 : 4 * t // 2 + w] for t in range(num_frames)], axis=0)
    return np.ascontiguousarray(frames)


def _run_gpu_selfcheck(
    rank: int,
    device: str,
    motion_scorer: VFIMotionComplexityScorer,
    args,
    gates: CurationGateConfig,
) -> None:
    """
    Execute the exact consumer path (H2D copy, Stage-1 GPU metrics, SEA-RAFT flow, lstsq/quantile) on a
    synthetic clip BEFORE starting the decode pool. If it hangs -> GPU/driver/zombie-context problem
    (stacks are dumped and the rank exits); if it passes -> any later stall lies in decoding/storage.
    """
    timeout = float(args.selfcheck_timeout_sec)
    if timeout > 0:
        faulthandler.dump_traceback_later(timeout, repeat=False, file=sys.stderr, exit=True)
    try:
        t0 = time.time()
        if str(device).startswith("cuda"):
            a = torch.randn(1024, 1024, device=device)
            float((a @ a).sum().item())
            torch.cuda.synchronize(device)
        t_sync = time.time() - t0

        t1 = time.time()
        span = (args.num_frames - 1) * 2 + 1
        synth = {
            "ok": True,
            "path": "<selfcheck>",
            "fps": 50.0,
            "aesthetic_score": 6.0,
            "temporal_consistency": 1.0,
            "proxy_frames": _make_synthetic_proxy_video(span + 8),
        }
        _, _ = extract_stage1_candidates_on_device(
            decoded_item=synth,
            num_frames=args.num_frames,
            vfi_stride=args.vfi_stride,
            window_step=args.window_step,
            max_windows_per_video=args.max_windows_per_video,
            gates=gates,
            enable_hfr_stride2=True,
            device=device,
        )
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        t_stage1 = time.time() - t1

        t2 = time.time()
        win = _to_tchw_float255(synth["proxy_frames"][: args.num_frames], device=device, assume_255=True)
        motion_scorer.score_window(win, vfi_stride=args.vfi_stride, assume_255=True)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        t_flow = time.time() - t2
    finally:
        if timeout > 0:
            faulthandler.cancel_dump_traceback_later()
    _rank_log(rank, f"[SelfCheck] GPU path OK on {device}: cuda_sync={t_sync:.2f}s stage1={t_stage1:.2f}s flow={t_flow:.2f}s")


def _attach_abs_paths(items: list[dict], videos_dir: str, basename_cache_path: Optional[str]) -> None:
    """Resolve absolute video paths ONCE in the main process (decode workers then never load the basename
    index JSON, which for ~1M-file trees is ~100MB and was re-parsed by every respawned worker)."""
    index: Optional[dict[str, str]] = None
    if basename_cache_path and os.path.isfile(basename_cache_path):
        with open(basename_cache_path, "r", encoding="utf-8") as f:
            index = json.load(f)
    for it in items:
        rp = it["path"]
        if os.path.isabs(rp):
            it["abs_path"] = rp
        elif index is not None and os.path.basename(rp) in index:
            it["abs_path"] = index[os.path.basename(rp)]
        else:
            it["abs_path"] = os.path.join(videos_dir, rp)


def _resolve_run_token(explicit_run_id: Optional[str]) -> str:
    if explicit_run_id:
        return str(explicit_run_id)
    if os.environ.get("CURATION_RUN_ID"):
        return str(os.environ["CURATION_RUN_ID"])
    elastic_id = os.environ.get("TORCHELASTIC_RUN_ID", "")
    if elastic_id and elastic_id.lower() != "none":
        return f"elastic_{elastic_id}_{os.environ.get('MASTER_PORT', '0')}"
    return f"{os.environ.get('MASTER_ADDR', 'local')}_{os.environ.get('MASTER_PORT', '0')}_{os.getppid()}"


def _write_rank_done_sentinel(output_dir: str, rank: int, run_token: str, scored_cnt: int):
    done_file = os.path.join(output_dir, f".rank_done_{rank:02d}.json")
    tmp_file = f"{done_file}.{os.getpid()}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(
            {"run_token": run_token, "rank": rank, "pid": os.getpid(), "scored_windows": scored_cnt, "ts": time.time()},
            f,
        )
    os.replace(tmp_file, done_file)


def _wait_for_all_ranks_done(output_dir: str, world_size: int, run_token: str, timeout_hours: float):
    deadline = time.time() + max(0.1, float(timeout_hours)) * 3600.0
    last_log = time.time()
    while True:
        ready_ranks: list[int] = []
        for r in range(world_size):
            p = os.path.join(output_dir, f".rank_done_{r:02d}.json")
            if not os.path.isfile(p):
                continue
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if obj.get("run_token") == run_token:
                    ready_ranks.append(r)
            except Exception:
                continue
        if len(ready_ranks) == world_size:
            for r in range(world_size):
                try:
                    os.remove(os.path.join(output_dir, f".rank_done_{r:02d}.json"))
                except OSError:
                    pass
            return
        now = time.time()
        if now > deadline:
            missing = [r for r in range(world_size) if r not in ready_ranks]
            raise TimeoutError(f"Timed out after {timeout_hours}h waiting for ranks {missing} to finish.")
        if now - last_log >= 30.0:
            missing = [r for r in range(world_size) if r not in ready_ranks]
            print(f"[Rank 0] Waiting for peer ranks {missing} to finish ({len(ready_ranks)}/{world_size} done)...")
            last_log = now
        time.sleep(0.5)


def _prepare_basename_cache_if_needed(
    videos_dir: str,
    sample_items: list[dict],
    output_dir: str,
    rank: int,
    is_dist: bool,
) -> Optional[str]:
    """
    Probe up to 16 sample items to check whether `<videos_dir>/<path>` exists directly.
    If videos live inside nested subdirectories, build `<output_dir>/_video_basename_index.json`
    ONCE on Rank 0 (instead of walking 433K files inside every worker process!).
    """
    needs_index = False
    for it in sample_items[:16]:
        rp = it["path"]
        if not (os.path.isabs(rp) and os.path.isfile(rp)) and not os.path.isfile(os.path.join(videos_dir, rp)):
            needs_index = True
            break
    if not needs_index:
        return None

    cache_path = os.path.join(output_dir, "_video_basename_index.json")
    if rank == 0 and not os.path.isfile(cache_path):
        t_idx = time.time()
        print(f"[Index] Nested video subdirectories detected under `{videos_dir}`; building basename index once on Rank 0...")
        idx_map = _build_basename_map(videos_dir)
        tmp_p = f"{cache_path}.{os.getpid()}.tmp"
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(idx_map, f, ensure_ascii=False)
        os.replace(tmp_p, cache_path)
        print(f"[Index] Indexed {len(idx_map)} videos in {time.time() - t_idx:.2f}s -> `{cache_path}`")
    elif is_dist:
        wait_t0 = time.time()
        while not os.path.isfile(cache_path):
            if time.time() - wait_t0 > 600.0:
                break
            time.sleep(0.25)
    return cache_path if os.path.isfile(cache_path) else None


def main():
    warnings.filterwarnings("ignore", message="torch.meshgrid: in an upcoming release.*")
    _install_hang_diagnostics()
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.merge_only:
        merged_path, summary = merge_rank_score_files(args.output_dir, source_dataset=args.source_dataset)
        print(f"[Merge] Wrote `{merged_path}` ({summary['total_scored_clean_windows']} windows).")
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_dist = world_size > 1
    run_token = _resolve_run_token(args.run_id)

    # IMPORTANT: Do NOT initialize NCCL (`torch.distributed.init_process_group`) here!
    # Ranks require ZERO inter-GPU tensor collectives. Initializing NCCL across 8 GPUs causes
    # finished ranks (`Remaining=0`) spinning in `ncclAllReduce` (`barrier`) to deadlock NVLink P2P
    # `cudaMalloc` calls on active ranks! Each rank runs as a completely independent single-GPU worker.
    if is_dist and torch.cuda.is_available() and str(args.device).startswith("cuda"):
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = args.device

    t0 = time.time()
    kept_items, stage0_stats = stage0_filter_openvidhd_metadata(
        videos_dir=args.videos_dir,
        metadata_path=args.metadata_path,
        exclude_list_path=args.exclude_list,
        min_frames=args.num_frames,
        min_aesthetic_score=args.min_aesthetic_score,
        max_source_videos=args.max_source_videos,
        pilot_seed=args.pilot_seed,
    )
    if rank == 0:
        print(f"[Stage 0] Completed in {time.time() - t0:.2f}s | stats={stage0_stats}")
        if args.max_source_videos is not None:
            pilot_pool_path = os.path.join(args.output_dir, "pilot_candidate_pool.jsonl")
            with open(pilot_pool_path, "w", encoding="utf-8") as pf:
                for it in kept_items:
                    pf.write(json.dumps({"video": it["path"], "caption": it.get("caption", ""), "fps": it.get("fps", 24.0)}, ensure_ascii=False) + "\n")
            print(f"[Pilot] Saved candidate pool ({len(kept_items)} videos) -> `{pilot_pool_path}`")

    # Shard deterministically across ranks and skip already-processed videos for crash-safe resume
    rank_items = kept_items[rank::world_size]
    done_log_path = os.path.join(args.output_dir, f"processed_videos_rank{rank:02d}.txt")
    rank_score_path = os.path.join(args.output_dir, f"scores_rank{rank:02d}.jsonl")
    done_paths: set[str] = set()
    if os.path.isfile(done_log_path):
        with open(done_log_path, "r", encoding="utf-8") as df:
            done_paths = {ln.strip() for ln in df if ln.strip()}
    todo_items = [it for it in rank_items if it["path"] not in done_paths]
    if rank == 0 or len(done_paths) > 0:
        print(
            f"[Rank {rank}/{world_size}] Assigned={len(rank_items)}, AlreadyDone={len(done_paths)}, "
            f"Remaining={len(todo_items)} | pid={os.getpid()} (`kill -USR1 {os.getpid()}` dumps stacks)",
            flush=True,
        )

    basename_cache_path = _prepare_basename_cache_if_needed(
        videos_dir=args.videos_dir,
        sample_items=kept_items,
        output_dir=args.output_dir,
        rank=rank,
        is_dist=is_dist,
    )

    gates = CurationGateConfig(
        max_dup_ratio=args.max_dup_ratio,
        max_overlay_ratio=args.max_overlay_ratio,
        min_sharpness=args.min_sharpness,
        min_blur_ratio=args.min_blur_ratio,
        max_linear_psnr=args.max_linear_psnr,
        min_aesthetic_score=args.min_aesthetic_score,
    )

    reject_agg = Counter()
    scored_cnt = 0
    decode_err_log_path = os.path.join(args.output_dir, f"decode_errors_rank{rank:02d}.jsonl")
    decode_err_printed = 0

    if len(todo_items) > 0:
        _report_foreign_gpu_processes(rank, device)
        t_model = time.time()
        motion_scorer = VFIMotionComplexityScorer(
            backend=args.flow_backend,
            device=device,
            sea_raft_repo_dir=args.sea_raft_repo_dir,
            sea_raft_cfg=args.sea_raft_cfg,
            sea_raft_ckpt_path=args.sea_raft_ckpt_path,
            sea_raft_iters=args.sea_raft_iters,
            metric_weights_dir=args.metric_weights_dir,
            raft_ckpt_path=args.raft_ckpt_path,
            batch_size=args.flow_batch_size,
        )
        _rank_log(rank, f"Flow model `{args.flow_backend}` loaded on {device} in {time.time() - t_model:.1f}s.")
        if not args.skip_gpu_selfcheck:
            _run_gpu_selfcheck(rank, device, motion_scorer, args, gates)

        _attach_abs_paths(todo_items, args.videos_dir, basename_cache_path)
        _rank_log(
            rank,
            f"Starting decode pool (remaining={len(todo_items)}, workers={args.num_workers}, "
            f"timeout={args.decode_timeout_sec}s, first=`{todo_items[0]['abs_path']}`)...",
        )

        pool_stats: dict = {}
        decoded_stream = iter_decoded_videos_fault_tolerant(
            items=todo_items,
            videos_dir=args.videos_dir,
            basename_cache_path=None,
            num_frames=args.num_frames,
            num_workers=args.num_workers,
            decord_num_threads=args.decord_num_threads,
            decode_timeout_sec=args.decode_timeout_sec,
            max_video_size_mb=args.max_video_size_mb,
            stats=pool_stats,
        )
        watchdog = _ProgressWatchdog(rank, len(todo_items), pool_stats, args.heartbeat_sec, args.stall_dump_sec)
        watchdog.start()

        with open(rank_score_path, "a", encoding="utf-8") as sf, open(done_log_path, "a", encoding="utf-8") as pf:
            pbar = tqdm(total=len(todo_items), desc=f"Scoring [Rank {rank}]", disable=(rank != 0))
            stream_iter = iter(decoded_stream)
            idx = 0
            while True:
                watchdog.set_phase("decode_wait")
                t_wait0 = time.time()
                try:
                    res = next(stream_iter)
                except StopIteration:
                    break
                t_stage1 = time.time()
                t_wait = t_stage1 - t_wait0
                if not res.get("ok"):
                    err_msg = str(res.get("error", "unknown decode error"))
                    with open(decode_err_log_path, "a", encoding="utf-8") as ef:
                        ef.write(json.dumps({"path": res["path"], "error": err_msg}, ensure_ascii=False) + "\n")
                    if decode_err_printed < 10:
                        _rank_log(rank, f"[DecodeSkip] `{res['path']}`: {err_msg}")
                        decode_err_printed += 1

                watchdog.set_phase("stage1_gpu", res.get("path", ""))
                candidates, rej_counts = extract_stage1_candidates_on_device(
                    decoded_item=res,
                    num_frames=args.num_frames,
                    vfi_stride=args.vfi_stride,
                    window_step=args.window_step,
                    max_windows_per_video=args.max_windows_per_video,
                    gates=gates,
                    enable_hfr_stride2=not args.disable_hfr_stride2,
                    device=device,
                )
                t_flow = time.time()
                t_stage1 = t_flow - t_stage1
                for k, v in rej_counts.items():
                    reject_agg[k] += v
                watchdog.set_phase("flow_gpu", res.get("path", ""))
                for cand in candidates:
                    m_flow = motion_scorer.score_window(
                        cand["proxy_window"], vfi_stride=args.vfi_stride, assume_255=True
                    )
                    full_m = {**cand["stage1_metrics"], **m_flow}
                    q_score = compute_composite_vfi_score(full_m)
                    bucket = assign_motion_bucket(full_m["flow_p95_480p"])

                    stem = os.path.splitext(res["path"].replace("\\", "/"))[0]
                    cid = f"{args.source_dataset}/{stem}_s{cand['start_frame']:05d}_e{cand['end_frame']:05d}_st{cand['sample_stride']}"
                    rec = CuratedWindowRecord(
                        clip_id=cid,
                        source_dataset=args.source_dataset,
                        path=res["path"],
                        start_frame=cand["start_frame"],
                        end_frame=cand["end_frame"],
                        sample_stride=cand["sample_stride"],
                        num_frames=args.num_frames,
                        media_type="video",
                        fps=float(res.get("fps", 24.0)),
                        caption=res.get("caption", ""),
                        cut_peak_ratio=float(full_m["cut_peak_ratio"]),
                        hist_cut_max=float(full_m["hist_cut_max"]),
                        dup_ratio=float(full_m["dup_ratio"]),
                        sharpness=float(full_m["sharpness"]),
                        blur_ratio=float(full_m["blur_ratio"]),
                        overlay_ratio=float(full_m["overlay_ratio"]),
                        letterbox_ratio=float(full_m["letterbox_ratio"]),
                        blockiness=float(full_m["blockiness"]),
                        flow_mean_480p=float(full_m["flow_mean_480p"]),
                        flow_p95_480p=float(full_m["flow_p95_480p"]),
                        flow_residual_p95=float(full_m["flow_residual_p95"]),
                        flow_nonlinearity=float(full_m["flow_nonlinearity"]),
                        flow_uncertainty=float(full_m["flow_uncertainty"]),
                        occlusion_ratio=float(full_m["occlusion_ratio"]),
                        linear_psnr=float(full_m["linear_psnr"]),
                        vfi_info_gain=float(full_m["vfi_info_gain"]),
                        aesthetic_score=float(full_m["aesthetic_score"]),
                        temporal_consistency=float(full_m["temporal_consistency"]),
                        vfi_quality_score=q_score,
                        motion_bucket=bucket,
                        flow_backend=args.flow_backend,
                    )
                    sf.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                    scored_cnt += 1

                # Flush immediately on EVERY video so even if interrupted (`Ctrl+C`), already-scored or
                # timed-out/corrupted videos are permanently recorded and never retried on resume!
                watchdog.set_phase("write", res.get("path", ""))
                sf.flush()
                pf.write(res["path"] + "\n")
                pf.flush()
                if idx < max(0, int(args.log_first_n)):
                    _rank_log(
                        rank,
                        f"[Timing #{idx + 1}] `{res.get('path')}` ok={bool(res.get('ok'))} "
                        f"decode={float(res.get('decode_ms', 0.0)) / 1000.0:.2f}s(worker) wait={t_wait:.2f}s "
                        f"stage1={t_stage1:.2f}s flow={time.time() - t_flow:.2f}s windows={len(candidates)}",
                    )
                idx += 1
                watchdog.progress()
                pbar.update(1)
            pbar.close()
        watchdog.stop()

    rank_funnel_path = os.path.join(args.output_dir, f"funnel_rank{rank:02d}.json")
    tmp_funnel = f"{rank_funnel_path}.{os.getpid()}.tmp"
    with open(tmp_funnel, "w", encoding="utf-8") as rf:
        json.dump({"scored_windows": scored_cnt, "stage1_reject_counts": dict(reject_agg)}, rf, indent=2)
    os.replace(tmp_funnel, rank_funnel_path)

    if is_dist:
        _write_rank_done_sentinel(args.output_dir, rank, run_token, scored_cnt)
        if rank != 0:
            print(f"[Rank {rank}/{world_size}] Finished shard (scored_windows={scored_cnt}); exiting cleanly.")
            return
        _wait_for_all_ranks_done(args.output_dir, world_size, run_token, args.dist_timeout_hours)

    if rank == 0:
        merged_path, merge_summary = merge_rank_score_files(args.output_dir, source_dataset=args.source_dataset)
        total_reject = Counter()
        for fn in os.listdir(args.output_dir):
            if fn.startswith("funnel_rank") and fn.endswith(".json"):
                with open(os.path.join(args.output_dir, fn), "r", encoding="utf-8") as f:
                    d = json.load(f)
                    for k, v in d.get("stage1_reject_counts", {}).items():
                        total_reject[k] += v
        report = {
            "elapsed_seconds": round(time.time() - t0, 2),
            "flow_backend": args.flow_backend,
            "stage0_stats": stage0_stats,
            "stage1_window_reject_counts": dict(total_reject),
            **merge_summary,
        }
        report_path = os.path.join(args.output_dir, "scoring_funnel_summary.json")
        tmp_report = f"{report_path}.{os.getpid()}.tmp"
        with open(tmp_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        os.replace(tmp_report, report_path)
        print(f"[Done] Merged {merge_summary['total_scored_clean_windows']} windows -> `{merged_path}` | Report -> `{report_path}`")


if __name__ == "__main__":
    main()
