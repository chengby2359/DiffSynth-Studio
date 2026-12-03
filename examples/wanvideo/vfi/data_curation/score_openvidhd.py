import argparse
from collections import Counter
import contextlib
import datetime
import json
import math
import os
import random
import signal
import sys
import time
from typing import Optional
import warnings

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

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

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")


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


def _ensure_rgb_uint8_array(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        return np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        return arr[..., :3]
    return arr


def _fast_crop_and_resize_frame(frame: np.ndarray, target_h: int, target_w: int, has_cv2: bool) -> np.ndarray:
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=-1)
    elif frame.shape[-1] == 4:
        frame = frame[..., :3]
    h0, w0 = int(frame.shape[0]), int(frame.shape[1])
    if h0 == target_h and w0 == target_w:
        return np.ascontiguousarray(frame, dtype=np.uint8)
    scale = max(float(target_w) / float(w0), float(target_h) / float(h0))
    crop_h = min(h0, max(1, int(round(float(target_h) / scale))))
    crop_w = min(w0, max(1, int(round(float(target_w) / scale))))
    y0 = (h0 - crop_h) // 2
    x0 = (w0 - crop_w) // 2
    cropped = frame[y0 : y0 + crop_h, x0 : x0 + crop_w]
    if has_cv2:
        import cv2

        interp = cv2.INTER_AREA if (crop_h > target_h or crop_w > target_w) else cv2.INTER_LINEAR
        return cv2.resize(cropped, (target_w, target_h), interpolation=interp)
    return np.asarray(Image.fromarray(cropped).resize((target_w, target_h), Image.BILINEAR), dtype=np.uint8)


@contextlib.contextmanager
def _decode_timeout_guard(timeout_sec: int):
    """
    On Unix/Linux DataLoader worker main threads, enforce a per-video SIGALRM wall-clock timeout
    so corrupted/stalled MP4 files raise `TimeoutError` instead of hanging the worker forever.
    """
    if timeout_sec <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _on_timeout(signum, frame):
        raise TimeoutError(f"Video decode timed out after {timeout_sec}s")

    prev_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _on_timeout)
    signal.alarm(int(timeout_sec))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def _collate_first(batch):
    return batch[0]


def _decode_worker_init_fn(worker_id: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


class _SinglePassStage1WorkerDataset(Dataset):
    """
    CPU DataLoader worker executing fast single-pass video decoding & aspect-preserving proxy resize
    to `(T, 240, 416, 3)` uint8 (exact 1/2 scale of `480x832`):
      - With `decord`: uses FFmpeg `libswscale` native scaled decode `(width=sw, height=sh)` + zero-copy
        center-crop slice (~10x faster and ~20x lower RAM than decoding full 1080p into Python PIL loops);
      - Automatic fallback to `imageio` if `decord` is missing or errors on an unusual/damaged stream;
      - Per-video `SIGALRM` timeout + empty-file check so corrupted/unreadable videos are safely skipped.
    Stage 1 tensor metrics (shot segmentation, sharpness/blur/overlay, linear gain) are executed on the
    main process GPU (`extract_stage1_candidates_on_device`) so CPU workers never stall the GPU.
    """

    def __init__(
        self,
        items: list[dict],
        videos_dir: str,
        basename_cache_path: Optional[str] = None,
        num_frames: int = 65,
        proxy_size: tuple[int, int] = (240, 416),
        decord_num_threads: int = 1,
        max_decode_frames: int = 600,
        decode_timeout_sec: int = 30,
    ):
        self.items = items
        self.videos_dir = videos_dir
        self.basename_cache_path = basename_cache_path
        self._basename_index: Optional[dict[str, str]] = None
        self.num_frames = num_frames
        self.proxy_h, self.proxy_w = proxy_size
        self.decord_num_threads = max(1, int(decord_num_threads))
        self.max_decode_frames = max(num_frames, int(max_decode_frames))
        self.decode_timeout_sec = max(0, int(decode_timeout_sec))
        try:
            import decord  # noqa: F401
            self._has_decord = True
        except ImportError:
            self._has_decord = False
        try:
            import cv2  # noqa: F401
            self._has_cv2 = True
        except ImportError:
            self._has_cv2 = False

    def __len__(self) -> int:
        return len(self.items)

    def _get_basename_index(self) -> dict[str, str]:
        if self._basename_index is None:
            if self.basename_cache_path and os.path.isfile(self.basename_cache_path):
                with open(self.basename_cache_path, "r", encoding="utf-8") as f:
                    self._basename_index = json.load(f)
            else:
                self._basename_index = _build_basename_map(self.videos_dir)
        return self._basename_index

    def _resolve_path(self, rel_path: str) -> str:
        if os.path.isabs(rel_path) and os.path.isfile(rel_path):
            return rel_path
        direct = os.path.join(self.videos_dir, rel_path)
        if os.path.isfile(direct):
            return direct
        idx = self._get_basename_index()
        base = os.path.basename(rel_path)
        if base in idx:
            return idx[base]
        raise FileNotFoundError(f"Video file not found: `{direct}`")

    def _decode_with_decord(self, abs_path: str) -> tuple[np.ndarray, float]:
        import decord

        th, tw = self.proxy_h, self.proxy_w
        vr_probe = decord.VideoReader(abs_path, num_threads=1)
        total = min(len(vr_probe), self.max_decode_frames)
        fps = float(vr_probe.get_avg_fps() or 24.0)
        if total < self.num_frames:
            del vr_probe
            raise ValueError(f"Short video ({total} < {self.num_frames})")

        first_frame = vr_probe[0]
        h0, w0 = int(first_frame.shape[0]), int(first_frame.shape[1])
        scale = max(float(tw) / float(w0), float(th) / float(h0))
        sh = max(th, int(math.ceil(h0 * scale)))
        sw = max(tw, int(math.ceil(w0 * scale)))
        if sh % 2 != 0:
            sh += 1
        if sw % 2 != 0:
            sw += 1

        if h0 == th and w0 == tw:
            raw = vr_probe.get_batch(list(range(total))).asnumpy()
            del vr_probe
        else:
            del vr_probe
            vr = decord.VideoReader(abs_path, width=sw, height=sh, num_threads=self.decord_num_threads)
            total = min(len(vr), total)
            raw = vr.get_batch(list(range(total))).asnumpy()
            del vr

        raw = _ensure_rgb_uint8_array(raw)
        if raw.shape[1] >= th and raw.shape[2] >= tw:
            y0 = (raw.shape[1] - th) // 2
            x0 = (raw.shape[2] - tw) // 2
            return np.ascontiguousarray(raw[:, y0 : y0 + th, x0 : x0 + tw, :], dtype=np.uint8), fps

        out = np.empty((raw.shape[0], th, tw, 3), dtype=np.uint8)
        for i in range(raw.shape[0]):
            out[i] = _fast_crop_and_resize_frame(raw[i], th, tw, self._has_cv2)
        return out, fps

    def _decode_with_imageio(self, abs_path: str) -> tuple[np.ndarray, float]:
        import imageio

        th, tw = self.proxy_h, self.proxy_w
        reader = imageio.get_reader(abs_path)
        try:
            meta = reader.get_meta_data()
            fps = float(meta.get("fps", 24.0) or 24.0)
            frames = []
            for idx, frame in enumerate(reader):
                if idx >= self.max_decode_frames:
                    break
                frames.append(_fast_crop_and_resize_frame(np.asarray(frame), th, tw, self._has_cv2))
            if len(frames) < self.num_frames:
                raise ValueError(f"Short video ({len(frames)} < {self.num_frames})")
            return np.stack(frames, axis=0), fps
        finally:
            reader.close()

    def _decode_proxy_video(self, abs_path: str) -> tuple[np.ndarray, float]:
        if os.path.getsize(abs_path) < 1024:
            raise ValueError(f"Empty or truncated video file (<1KB): `{abs_path}`")
        if self._has_decord:
            try:
                return self._decode_with_decord(abs_path)
            except ValueError:
                raise
            except Exception as decord_err:
                try:
                    return self._decode_with_imageio(abs_path)
                except Exception as imgio_err:
                    raise RuntimeError(f"decord failed ({decord_err}); imageio failed ({imgio_err})") from imgio_err
        return self._decode_with_imageio(abs_path)

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        rel_path = item["path"]
        try:
            abs_path = self._resolve_path(rel_path)
            with _decode_timeout_guard(self.decode_timeout_sec):
                proxy_frames, detected_fps = self._decode_proxy_video(abs_path)
        except Exception as e:
            return {"path": rel_path, "ok": False, "error": str(e), "reject_counts": {"decode_error": 1}}

        fps = float(item.get("fps") or 0.0)
        if fps <= 0.0:
            fps = detected_fps

        return {
            "path": rel_path,
            "caption": item.get("caption", ""),
            "fps": fps,
            "aesthetic_score": float(item.get("aesthetic_score", 5.0)),
            "temporal_consistency": float(item.get("temporal_consistency", 1.0)),
            "ok": True,
            "proxy_frames": proxy_frames,
        }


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


def _build_basename_map(videos_dir: str) -> dict[str, str]:
    idx: dict[str, str] = {}
    if not os.path.isdir(videos_dir):
        return idx
    for root, _, files in os.walk(videos_dir):
        for fn in files:
            if fn.lower().endswith(VIDEO_EXTS):
                idx.setdefault(fn, os.path.join(root, fn))
    return idx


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
    p.add_argument("--num_workers", type=int, default=4, help="CPU decode workers per GPU rank.")
    p.add_argument("--decord_num_threads", type=int, default=1)
    p.add_argument("--decode_timeout_sec", type=int, default=30, help="Per-video decode timeout in seconds on Unix workers (0 disables).")
    p.add_argument("--dist_timeout_hours", type=float, default=24.0, help="Distributed process group timeout in hours (default: 24h).")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--merge_only", action="store_true", help="Only merge existing `scores_rank*.jsonl` files.")
    return p.parse_args()


def _dist_barrier(local_rank: int):
    if not torch.distributed.is_initialized():
        return
    if torch.cuda.is_available() and torch.distributed.get_backend() == "nccl":
        torch.distributed.barrier(device_ids=[local_rank])
    else:
        torch.distributed.barrier()


def _prepare_basename_cache_if_needed(
    videos_dir: str,
    sample_items: list[dict],
    output_dir: str,
    rank: int,
    local_rank: int,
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
        tmp_p = cache_path + ".tmp"
        with open(tmp_p, "w", encoding="utf-8") as f:
            json.dump(idx_map, f, ensure_ascii=False)
        os.replace(tmp_p, cache_path)
        print(f"[Index] Indexed {len(idx_map)} videos in {time.time() - t_idx:.2f}s -> `{cache_path}`")
    if is_dist and torch.distributed.is_initialized():
        _dist_barrier(local_rank)
    return cache_path if os.path.isfile(cache_path) else None


def main():
    warnings.filterwarnings("ignore", message="torch.meshgrid: in an upcoming release.*")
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
    if is_dist and not torch.distributed.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
            dist_backend = "nccl"
        else:
            device = args.device
            dist_backend = "gloo"
        torch.distributed.init_process_group(
            backend=dist_backend,
            init_method="env://",
            timeout=datetime.timedelta(hours=args.dist_timeout_hours),
        )
        # Eagerly establish communicator at startup while all ranks are synchronized,
        # preventing lazy NCCL unique-ID TCPStore timeouts after long unbalanced scoring runs.
        _dist_barrier(local_rank)
    elif is_dist and torch.cuda.is_available():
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
        print(f"[Rank {rank}/{world_size}] Assigned={len(rank_items)}, AlreadyDone={len(done_paths)}, Remaining={len(todo_items)}")

    basename_cache_path = _prepare_basename_cache_if_needed(
        videos_dir=args.videos_dir,
        sample_items=kept_items,
        output_dir=args.output_dir,
        rank=rank,
        local_rank=local_rank,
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
        worker_ds = _SinglePassStage1WorkerDataset(
            items=todo_items,
            videos_dir=args.videos_dir,
            basename_cache_path=basename_cache_path,
            num_frames=args.num_frames,
            decord_num_threads=args.decord_num_threads,
            decode_timeout_sec=args.decode_timeout_sec,
        )
        # IMPORTANT: Use `spawn` (never `fork`) when num_workers > 0 because CUDA & NCCL
        # are already initialized in the main process; `fork` after NCCL init deadlocks on Linux!
        loader_kwargs = {
            "batch_size": 1,
            "shuffle": False,
            "num_workers": args.num_workers,
            "collate_fn": _collate_first,
        }
        if args.num_workers > 0:
            loader_kwargs["prefetch_factor"] = 2
            loader_kwargs["multiprocessing_context"] = "spawn"
            loader_kwargs["worker_init_fn"] = _decode_worker_init_fn
        loader = DataLoader(worker_ds, **loader_kwargs)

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

        with open(rank_score_path, "a", encoding="utf-8") as sf, open(done_log_path, "a", encoding="utf-8") as pf:
            pbar = tqdm(loader, desc=f"Scoring [Rank {rank}]", disable=(rank != 0))
            for idx, res in enumerate(pbar):
                if not res.get("ok"):
                    err_msg = str(res.get("error", "unknown decode error"))
                    with open(decode_err_log_path, "a", encoding="utf-8") as ef:
                        ef.write(json.dumps({"path": res["path"], "error": err_msg}, ensure_ascii=False) + "\n")
                    if rank == 0 and decode_err_printed < 5:
                        tqdm.write(f"[Rank {rank}][DecodeSkip] `{res['path']}`: {err_msg}")
                        decode_err_printed += 1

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
                for k, v in rej_counts.items():
                    reject_agg[k] += v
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

                pf.write(res["path"] + "\n")
                if (idx + 1) % 10 == 0:
                    sf.flush()
                    pf.flush()
            sf.flush()
            pf.flush()

    rank_funnel_path = os.path.join(args.output_dir, f"funnel_rank{rank:02d}.json")
    tmp_funnel = rank_funnel_path + ".tmp"
    with open(tmp_funnel, "w", encoding="utf-8") as rf:
        json.dump({"scored_windows": scored_cnt, "stage1_reject_counts": dict(reject_agg)}, rf, indent=2)
    os.replace(tmp_funnel, rank_funnel_path)

    if is_dist and torch.distributed.is_initialized():
        _dist_barrier(local_rank)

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
        tmp_report = report_path + ".tmp"
        with open(tmp_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        os.replace(tmp_report, report_path)
        print(f"[Done] Merged {merge_summary['total_scored_clean_windows']} windows -> `{merged_path}` | Report -> `{report_path}`")

    if is_dist and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
