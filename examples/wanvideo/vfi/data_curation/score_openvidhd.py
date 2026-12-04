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
from typing import Callable, Optional
import warnings

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation._video_decode_worker import (
    VIDEO_EXTS,
    FaultTolerantVideoDecodePool,
    build_basename_map as _build_basename_map,
)
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    FLOW_BACKENDS,
    VFIMotionComplexityScorer,
    _to_tchw_float255,
    compute_composite_vfi_score,
    compute_linear_interp_psnr_tensor,
    compute_temporal_integrity_from_signals,
    compute_temporal_integrity_metrics,
    compute_window_overlay_and_blockiness_tensors,
    passes_hard_quality_gates,
    precompute_video_stage1_maps,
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

    # Precompute video-level spatial maps ONCE (eliminating redundant Sobel & letterbox across overlapping windows)
    vmaps = precompute_video_stage1_maps(x_dev)
    letterbox_ratio = vmaps["letterbox_ratio"]
    if letterbox_ratio > gates.max_letterbox_ratio:
        return [], {"letterbox_bars": 1}

    active_luma = vmaps["active_luma"]
    grad_mag = vmaps["grad_mag"]
    per_frame_sharp = vmaps["per_frame_sharp"]
    luma_diff = vmaps["luma_diff"]
    dh_all = vmaps["dh_all"]
    dw_all = vmaps["dw_all"]
    h_b_mask = vmaps["h_b_mask"]
    w_b_mask = vmaps["w_b_mask"]

    key_mask = torch.zeros(num_frames, dtype=torch.bool, device=x_dev.device)
    key_mask[::vfi_stride] = True
    inter_mask = ~key_mask
    has_inter = bool(inter_mask.any().item())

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

                # 2. Fast pre-sliced sharpness, blur ratio & linear interpolation PSNR (single GPU->CPU sync)
                sharp_win = per_frame_sharp[w_start : w_start + span : sample_stride]
                if grad_mag.numel() > 0 and sharp_win.shape[0] == num_frames and num_frames > vfi_stride:
                    sharpness_t = sharp_win.mean()
                    key_sharp_t = sharp_win[key_mask].mean()
                    inter_sharp_t = sharp_win[inter_mask].mean() if has_inter else key_sharp_t
                elif grad_mag.numel() > 0:
                    sharpness_t = sharp_win.mean()
                    key_sharp_t = sharpness_t
                    inter_sharp_t = sharpness_t
                else:
                    sharpness_t = x_dev.new_zeros(())
                    key_sharp_t = x_dev.new_ones(())
                    inter_sharp_t = x_dev.new_ones(())

                linear_psnr_t = compute_linear_interp_psnr_tensor(win, vfi_stride=vfi_stride)
                sharpness, key_sharp, inter_sharp, linear_psnr = (
                    torch.stack([sharpness_t, key_sharp_t, inter_sharp_t, linear_psnr_t]).cpu().tolist()
                )
                blur_ratio = (inter_sharp / max(key_sharp, 1e-3)) if (grad_mag.numel() > 0 and sharp_win.shape[0] > vfi_stride) else 1.0
                vfi_info_gain = float(np.clip(36.0 - linear_psnr, 0.0, 20.0))

                if sharpness < gates.min_sharpness:
                    reject_counts["low_sharpness"] = reject_counts.get("low_sharpness", 0) + 1
                    continue
                if blur_ratio < gates.min_blur_ratio:
                    reject_counts["midframe_motion_blur"] = reject_counts.get("midframe_motion_blur", 0) + 1
                    continue
                if linear_psnr > gates.max_linear_psnr:
                    reject_counts["trivial_static"] = reject_counts.get("trivial_static", 0) + 1
                    continue

                # 3. Remaining spatial cleanliness gates (overlay & blockiness) in ONE GPU->CPU sync
                active_luma_win = active_luma[w_start : w_start + span : sample_stride]
                grad_mag_win = grad_mag[w_start : w_start + span : sample_stride]
                luma_diff_win = luma_diff[w_start : w_start + span - 1] if sample_stride == 1 else None
                dh_win = dh_all[w_start : w_start + span : sample_stride] if dh_all is not None else None
                dw_win = dw_all[w_start : w_start + span : sample_stride] if dw_all is not None else None
                overlay_t, blockiness_t = compute_window_overlay_and_blockiness_tensors(
                    active_luma_win=active_luma_win,
                    grad_mag_win=grad_mag_win,
                    luma_diff_win=luma_diff_win,
                    dh_win=dh_win,
                    dw_win=dw_win,
                    h_b_mask=h_b_mask,
                    w_b_mask=w_b_mask,
                )
                overlay_ratio, blockiness = torch.stack([overlay_t, blockiness_t]).cpu().tolist()

                stage1_metrics = {
                    **m_temp,
                    "sharpness": float(sharpness),
                    "blur_ratio": float(blur_ratio),
                    "letterbox_ratio": float(letterbox_ratio),
                    "overlay_ratio": float(overlay_ratio),
                    "blockiness": float(blockiness),
                    "linear_psnr": float(linear_psnr),
                    "vfi_info_gain": float(vfi_info_gain),
                    "aesthetic_score": aesthetic_score,
                    "temporal_consistency": temporal_consistency,
                }
                passed, reason = passes_hard_quality_gates(stage1_metrics, gates)
                if not passed:
                    reject_counts[reason or "gate_failed"] = reject_counts.get(reason or "gate_failed", 0) + 1
                    continue

                pre_rank = (
                    0.4 * min(max((stage1_metrics["sharpness"] - 20.0) / 80.0, 0.0), 1.0)
                    + 0.6 * min(stage1_metrics["vfi_info_gain"] / 16.0, 1.0)
                )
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
    p.add_argument("--max_windows_per_video", type=int, default=4, help="Max non-overlapping candidate windows scored per video in Stage 1/2 (Stage 3 controls final diversity quota).")
    p.add_argument("--min_aesthetic_score", type=float, default=4.0)
    p.add_argument("--min_sharpness", type=float, default=15.0)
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
    p.add_argument("--max_decode_frames", type=int, default=600, help="Max frames decoded per source video (default: 600).")
    p.add_argument("--decode_timeout_sec", type=int, default=60, help="Hard wall-clock decode timeout per video in seconds (default: 60s).")
    p.add_argument("--max_video_size_mb", type=float, default=500.0, help="Skip oversized/raw video files larger than this MB threshold (0 disables).")
    p.add_argument("--dist_timeout_hours", type=float, default=24.0, help="Max wait hours for all ranks to finish before Rank 0 merges.")
    p.add_argument("--run_id", type=str, default=None, help="Shared launch token across ranks for lock-free file synchronization.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--merge_only", action="store_true", help="Only merge existing `scores_rank*.jsonl` files.")

    # Hang diagnostics & self-check
    p.add_argument("--heartbeat_sec", type=float, default=20.0, help="Print stall heartbeat every N seconds when a phase stalls (0 disables).")
    p.add_argument("--stall_dump_sec", type=float, default=60.0, help="Dump all thread stacks via faulthandler if no video finishes within N seconds (0 disables).")
    p.add_argument("--skip_gpu_selfcheck", action="store_true", help="Skip synthetic Stage-1 + flow GPU self-check before scoring real videos.")
    p.add_argument("--log_first_n", type=int, default=3, help="Print per-stage timings for the first N videos on Rank 0.")
    return p.parse_args()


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


def _install_faulthandler() -> None:
    try:
        faulthandler.enable(file=sys.stderr, all_threads=True)
    except Exception:
        pass
    if hasattr(signal, "SIGUSR1"):
        try:
            faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True, chain=False)
        except (RuntimeError, ValueError, OSError):
            pass


class _StageWatchdog:
    """
    Lightweight daemon watchdog that reports stalled phases and dumps thread stack traces
    via `faulthandler` whenever a rank stops making progress.
    """

    def __init__(
        self,
        rank: int,
        total: int,
        heartbeat_sec: float = 20.0,
        stall_dump_sec: float = 60.0,
    ):
        self.rank = int(rank)
        self.total = int(total)
        self.heartbeat_sec = max(0.0, float(heartbeat_sec))
        self.stall_dump_sec = max(0.0, float(stall_dump_sec))
        self.pool_state_fn: Optional[Callable[[], str]] = None

        now = time.monotonic()
        self._lock = threading.Lock()
        self._phase = "init"
        self._detail = ""
        self._phase_since = now
        self._last_progress = now
        self._done = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def set_phase(self, phase: str, detail: str = "") -> None:
        now = time.monotonic()
        with self._lock:
            self._phase = phase
            self._detail = detail
            self._phase_since = now

    def mark_progress(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._done += 1
            self._last_progress = now

    def _run(self) -> None:
        intervals = [v for v in (self.heartbeat_sec, self.stall_dump_sec, 5.0) if v > 0]
        poll_sec = max(0.5, min(intervals))
        last_hb = 0.0
        last_dump = 0.0

        while not self._stop_event.wait(poll_sec):
            now = time.monotonic()
            with self._lock:
                phase = self._phase
                detail = self._detail
                phase_since = self._phase_since
                last_progress = self._last_progress
                done = self._done
                pool_fn = self.pool_state_fn

            pool_state = "n/a"
            if pool_fn is not None:
                try:
                    pool_state = pool_fn()
                except Exception as exc:
                    pool_state = f"<err:{exc}>"

            if self.heartbeat_sec > 0 and (now - phase_since) >= self.heartbeat_sec and (now - last_hb) >= self.heartbeat_sec:
                print(
                    f"[Rank {self.rank}][Stall {now - phase_since:.0f}s] pid={os.getpid()} "
                    f"phase={phase} done={done}/{self.total} detail={detail} pool={pool_state}",
                    flush=True,
                )
                last_hb = now

            if self.stall_dump_sec > 0 and (now - last_progress) >= self.stall_dump_sec and (now - last_dump) >= self.stall_dump_sec:
                print(
                    f"\n[Rank {self.rank}][WatchdogDump] No progress for {now - last_progress:.0f}s "
                    f"(phase={phase}, detail={detail}, pool={pool_state}); dumping all thread stacks:",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                except Exception:
                    pass
                last_dump = now

    def __enter__(self) -> "_StageWatchdog":
        if self.heartbeat_sec > 0 or self.stall_dump_sec > 0:
            self._thread = threading.Thread(target=self._run, name=f"vfi-watchdog-r{self.rank}", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def _run_gpu_selfcheck(
    device: str | torch.device,
    motion_scorer: VFIMotionComplexityScorer,
    args,
    gates: CurationGateConfig,
    on_phase: Optional[Callable[[str], None]] = None,
) -> tuple[float, float]:
    t_len = max(int(args.num_frames), 65)
    h, w = 240, 416
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    base = np.stack(
        [
            120.0 + 50.0 * np.sin(xx * 0.14) * np.cos(yy * 0.14),
            115.0 + 50.0 * np.cos(xx * 0.11 + yy * 0.09),
            125.0 + 45.0 * np.sin(yy * 0.17 - xx * 0.07),
        ],
        axis=-1,
    ).astype(np.uint8)
    clip = np.empty((t_len, h, w, 3), dtype=np.uint8)
    for t in range(t_len):
        clip[t] = np.roll(base, shift=t * 2, axis=1)

    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if on_phase is not None:
        on_phase("gpu_selfcheck:stage1")
    t0 = time.time()
    cands, _ = extract_stage1_candidates_on_device(
        decoded_item={"ok": True, "proxy_frames": clip, "fps": 30.0},
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        window_step=args.window_step,
        max_windows_per_video=1,
        gates=gates,
        enable_hfr_stride2=False,
        device=device,
    )
    if is_cuda:
        torch.cuda.synchronize()
    stage1_s = time.time() - t0

    if on_phase is not None:
        on_phase("gpu_selfcheck:flow")
    t1 = time.time()
    win = cands[0]["proxy_window"] if cands else clip[: args.num_frames]
    _ = motion_scorer.score_window(win, vfi_stride=args.vfi_stride, assume_255=True)
    if is_cuda:
        torch.cuda.synchronize()
    flow_s = time.time() - t1
    return stage1_s, flow_s


def main():
    warnings.filterwarnings("ignore", message="torch.meshgrid: in an upcoming release.*")
    _install_faulthandler()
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

    # IMPORTANT: Do NOT initialize NCCL (`torch.distributed.init_process_group`) or touch CUDA before
    # launching decode workers! Finished ranks (`Remaining=0`) exit cleanly without ever creating a CUDA
    # context, and active ranks spawn zero-PyTorch decode workers via `posix_spawn` BEFORE `torch.cuda.set_device`.
    if is_dist and torch.cuda.is_available() and str(args.device).startswith("cuda"):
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
        print(f"[Rank {rank}/{world_size}] Assigned={len(rank_items)}, AlreadyDone={len(done_paths)}, Remaining={len(todo_items)}")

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
        with (
            _StageWatchdog(
                rank=rank,
                total=len(todo_items),
                heartbeat_sec=args.heartbeat_sec,
                stall_dump_sec=args.stall_dump_sec,
            ) as wd,
            FaultTolerantVideoDecodePool(
                videos_dir=args.videos_dir,
                basename_cache_path=basename_cache_path,
                num_frames=args.num_frames,
                num_workers=args.num_workers,
                decord_num_threads=args.decord_num_threads,
                max_decode_frames=args.max_decode_frames,
                decode_timeout_sec=args.decode_timeout_sec,
                max_video_size_mb=args.max_video_size_mb,
                allow_walk_fallback=(basename_cache_path is not None),
            ) as decode_pool,
        ):
            wd.set_phase("spawn_workers")
            if rank == 0:
                print(
                    f"[Rank 0] Pre-CUDA: starting decode pool (workers={args.num_workers}, "
                    f"remaining={len(todo_items)}, timeout={args.decode_timeout_sec}s)...",
                    flush=True,
                )
            t_spawn0 = time.time()
            decode_pool.start(max_slots=len(todo_items))
            t_spawn = time.time() - t_spawn0
            wd.pool_state_fn = decode_pool.describe_state

            wd.set_phase("init_cuda_and_flow")
            if is_dist and torch.cuda.is_available() and str(args.device).startswith("cuda"):
                torch.cuda.set_device(local_rank)
            t_model0 = time.time()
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
            t_model = time.time() - t_model0

            stage1_sc_s, flow_sc_s = 0.0, 0.0
            if not args.skip_gpu_selfcheck:
                wd.set_phase("gpu_selfcheck")
                stage1_sc_s, flow_sc_s = _run_gpu_selfcheck(
                    device,
                    motion_scorer,
                    args,
                    gates,
                    on_phase=lambda ph: wd.set_phase(ph),
                )

            if rank == 0:
                print(
                    f"[Rank 0] Flow model `{args.flow_backend}` & GPU self-check ready on {device} "
                    f"(workers={t_spawn:.2f}s, model={t_model:.2f}s, stage1={stage1_sc_s:.2f}s, flow={flow_sc_s:.2f}s); starting scoring loop...",
                    flush=True,
                )

            with (
                open(rank_score_path, "a", encoding="utf-8") as sf,
                open(done_log_path, "a", encoding="utf-8") as pf,
                tqdm(total=len(todo_items), desc=f"Scoring [Rank {rank}]", disable=(rank != 0)) as pbar,
            ):
                stream_iter = iter(decode_pool.iter_results(todo_items))
                idx = 0
                while True:
                    wd.set_phase("decode_wait")
                    t_wait0 = time.time()
                    try:
                        res = next(stream_iter)
                    except StopIteration:
                        break
                    t_wait = time.time() - t_wait0

                    if not res.get("ok"):
                        err_msg = str(res.get("error", "unknown decode error"))
                        with open(decode_err_log_path, "a", encoding="utf-8") as ef:
                            ef.write(json.dumps({"path": res["path"], "error": err_msg}, ensure_ascii=False) + "\n")
                        if decode_err_printed < 10:
                            msg = f"[Rank {rank}][DecodeSkip] `{res['path']}`: {err_msg}"
                            if rank == 0:
                                tqdm.write(msg)
                            else:
                                print(msg, flush=True)
                            decode_err_printed += 1

                    wd.set_phase("stage1_gpu", res["path"])
                    t_s1_0 = time.time()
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
                    t_s1 = time.time() - t_s1_0
                    for k, v in rej_counts.items():
                        reject_agg[k] += v

                    wd.set_phase("flow_gpu", res["path"])
                    t_fl_0 = time.time()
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
                    t_fl = time.time() - t_fl_0

                    # Flush immediately on EVERY video so even if interrupted (`Ctrl+C`), already-scored or
                    # timed-out/corrupted videos are permanently recorded and never retried on resume!
                    wd.set_phase("write_flush", res["path"])
                    sf.flush()
                    pf.write(res["path"] + "\n")
                    pf.flush()
                    wd.mark_progress()
                    pbar.update(1)
                    if rank == 0 and idx < max(0, int(args.log_first_n)):
                        tqdm.write(
                            f"[Rank 0][Timing #{idx + 1}] `{res['path']}` ok={bool(res.get('ok'))} "
                            f"wait={t_wait:.2f}s worker_decode={float(res.get('decode_ms', 0.0)) / 1000.0:.2f}s "
                            f"stage1={t_s1:.2f}s flow={t_fl:.2f}s windows={len(candidates)}"
                        )
                    idx += 1

    rank_funnel_path = os.path.join(args.output_dir, f"funnel_rank{rank:02d}.json")
    total_rank_scored = scored_cnt
    merged_reject = Counter(reject_agg)
    if len(done_paths) > 0 and os.path.isfile(rank_funnel_path):
        try:
            with open(rank_funnel_path, "r", encoding="utf-8") as prev_f:
                prev_d = json.load(prev_f)
            total_rank_scored += int(prev_d.get("scored_windows", 0))
            for k, v in (prev_d.get("stage1_reject_counts") or {}).items():
                merged_reject[k] += int(v)
        except Exception:
            pass
    tmp_funnel = f"{rank_funnel_path}.{os.getpid()}.tmp"
    with open(tmp_funnel, "w", encoding="utf-8") as rf:
        json.dump({"scored_windows": total_rank_scored, "stage1_reject_counts": dict(merged_reject)}, rf, indent=2)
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
