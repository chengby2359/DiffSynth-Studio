"""
Extract a clean, sharp, leak-free pool of high-resolution background images directly from
existing local HFR video corpora (e.g. Inter4K Train 1..800, BVI-HFR, BVI-VFI, Adobe240fps)
for 2.5D multi-layer parallax & thin-occlusion VFI data synthesis.

Features:
  - Zero PyTorch dependency in worker processes -> fast, deadlock-free multiprocessing on Linux & Windows;
  - Built-in split isolation (Inter4K defaults to official Train 1..800; blocks X-Test / SNU-FILM test paths)
    plus optional `--exclude_list`;
  - Fast random-access decoding via `decord` (for short-GOP MP4s) with automatic FFmpeg passthrough fallback;
  - Calibrated 240x416 Sobel sharpness, letterbox-bar, exposure, and intra-video diversity filtering;
  - Atomic image writes, `--resume` support, and structured `bg_pool_summary.json` report.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import random
import re
import sys
import time
from typing import Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.video_io import (
    count_video_frames_passthrough,
    read_video_indices_passthrough,
)

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# Built-in holdout tokens matching `ingest_external_datasets.py`
TEST_PATH_BLOCKLIST_PATTERNS: tuple[str, ...] = (
    "/x-test/",
    "/xtest/",
    "/x4k1000fps/test",
    "/snu-film/test",
    "/snu_film/test",
    "/davis/jpegimages/",
    "test01_",
    "test02_",
    "test03_",
    "test04_",
    "test05_",
    "test06_",
    "test07_",
    "test08_",
    "test09_",
    "test10_",
    "test11_",
    "test12_",
    "test13_",
    "test14_",
    "test15_",
)

INTER4K_TRAIN_MAX_ID = 800


def _sanitize_label(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw or "src").strip().lower())
    return cleaned.strip("_") or "src"


def _parse_video_dirs_spec(spec: str) -> list[tuple[str, str]]:
    """
    Parse comma-separated `label=dir` or bare `dir` entries into `[(label, abs_dir), ...]`.
    """
    out: list[tuple[str, str]] = []
    seen_labels: Counter = Counter()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            lbl, p = part.split("=", 1)
            lbl = _sanitize_label(lbl)
            abs_p = os.path.abspath(p.strip())
        else:
            abs_p = os.path.abspath(part)
            lbl = _sanitize_label(os.path.basename(abs_p) or "videos")
        seen_labels[lbl] += 1
        if seen_labels[lbl] > 1:
            lbl = f"{lbl}_{seen_labels[lbl]}"
        out.append((lbl, abs_p))
    return out


def _load_exclude_set(exclude_list_path: Optional[str]) -> set[str]:
    if not exclude_list_path or not os.path.isfile(exclude_list_path):
        return set()
    out: set[str] = set()
    with open(exclude_list_path, "r", encoding="utf-8") as f:
        for ln in f:
            tok = ln.strip().replace("\\", "/")
            if tok and not tok.startswith("#"):
                out.add(tok)
                out.add(os.path.basename(tok))
                out.add(os.path.splitext(os.path.basename(tok))[0])
    return out


def _is_blocked_video(
    source_label: str,
    rel_path: str,
    abs_path: str,
    excluded: set[str],
    include_all_splits: bool,
) -> Optional[str]:
    norm_rel = rel_path.replace("\\", "/")
    norm_abs = abs_path.replace("\\", "/")
    base = os.path.basename(norm_rel)
    stem = os.path.splitext(base)[0]

    if excluded and (norm_rel in excluded or base in excluded or stem in excluded):
        return "exclude_list"

    low_path = f"/{norm_abs.lower()}"
    for pat in TEST_PATH_BLOCKLIST_PATTERNS:
        if pat in low_path:
            return "builtin_test_blocklist"

    if not include_all_splits and "inter4k" in source_label.lower():
        m = re.fullmatch(r"(?:clip[_-]?)?0*(\d+)", stem, flags=re.IGNORECASE)
        if m is not None and int(m.group(1)) > INTER4K_TRAIN_MAX_ID:
            return "inter4k_holdout_split"

    return None


def _discover_videos_for_source(
    source_label: str,
    root_dir: str,
    excluded: set[str],
    include_all_splits: bool,
) -> tuple[list[tuple[str, str, str]], Counter]:
    """
    Walk `root_dir` and return `([(source_label, rel_path, abs_path), ...], skip_counts)`.
    """
    found: list[tuple[str, str, str]] = []
    skips: Counter = Counter()
    if not os.path.isdir(root_dir):
        skips["missing_dir"] += 1
        return found, skips

    for cur, dirs, files in os.walk(root_dir):
        dirs.sort()
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in VIDEO_EXTS:
                continue
            abs_p = os.path.join(cur, fn)
            rel_p = os.path.relpath(abs_p, root_dir).replace("\\", "/")
            reason = _is_blocked_video(source_label, rel_p, abs_p, excluded, include_all_splits)
            if reason is not None:
                skips[reason] += 1
                continue
            found.append((source_label, rel_p, abs_p))
    return found, skips


def _center_crop_resize_rgb_np(rgb_u8: np.ndarray, target_h: int = 240, target_w: int = 416) -> np.ndarray:
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    if h == target_h and w == target_w:
        return rgb_u8
    scale = max(float(target_h) / max(h, 1), float(target_w) / max(w, 1))
    new_w = max(target_w, int(round(w * scale)))
    new_h = max(target_h, int(round(h * scale)))
    im = Image.fromarray(rgb_u8)
    if (new_w, new_h) != (w, h):
        im = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
    x0 = (new_w - target_w) // 2
    y0 = (new_h - target_h) // 2
    cropped = im.crop((x0, y0, x0 + target_w, y0 + target_h))
    return np.asarray(cropped, dtype=np.uint8)


def _evaluate_frame_quality_np(rgb_u8: np.ndarray) -> dict[str, float]:
    """
    Pure-NumPy single-frame quality check calibrated to the 240x416 proxy scale used by
    `quality_metrics.py`: BT.601 luma, 3x3 Sobel Tenengrad sharpness, letterbox bar ratio,
    and exposure statistics.
    """
    proxy = _center_crop_resize_rgb_np(rgb_u8, target_h=240, target_w=416).astype(np.float32)
    luma = 0.299 * proxy[:, :, 0] + 0.587 * proxy[:, :, 1] + 0.114 * proxy[:, :, 2]
    h, w = luma.shape

    row_std = luma.std(axis=1)
    row_mean = luma.mean(axis=1)
    is_bar_row = (row_std < 2.5) & ((row_mean < 18.0) | (row_mean > 242.0))
    top_bars = 0
    while top_bars < h // 3 and bool(is_bar_row[top_bars]):
        top_bars += 1
    bot_bars = 0
    while bot_bars < h // 3 and bool(is_bar_row[h - 1 - bot_bars]):
        bot_bars += 1

    col_std = luma.std(axis=0)
    col_mean = luma.mean(axis=0)
    is_bar_col = (col_std < 2.5) & ((col_mean < 18.0) | (col_mean > 242.0))
    left_bars = 0
    while left_bars < w // 3 and bool(is_bar_col[left_bars]):
        left_bars += 1
    right_bars = 0
    while right_bars < w // 3 and bool(is_bar_col[w - 1 - right_bars]):
        right_bars += 1

    active_h = max(16, h - top_bars - bot_bars)
    active_w = max(16, w - left_bars - right_bars)
    letterbox_ratio = 1.0 - float(active_h * active_w) / float(max(h * w, 1))
    act = luma[
        top_bars : (h - bot_bars if bot_bars > 0 else h),
        left_bars : (w - right_bars if right_bars > 0 else w),
    ]

    if act.shape[0] >= 3 and act.shape[1] >= 3:
        tl = act[:-2, :-2]
        tc = act[:-2, 1:-1]
        tr = act[:-2, 2:]
        ml = act[1:-1, :-2]
        mr = act[1:-1, 2:]
        bl = act[2:, :-2]
        bc = act[2:, 1:-1]
        br = act[2:, 2:]
        gx = (tr - tl) + 2.0 * (mr - ml) + (br - bl)
        gy = (bl - tl) + 2.0 * (bc - tc) + (br - tr)
        sharpness = float(np.sqrt(gx * gx + gy * gy + 1e-6).mean())
    else:
        sharpness = 0.0

    return {
        "sharpness": sharpness,
        "letterbox_ratio": float(letterbox_ratio),
        "mean_luma": float(act.mean()),
        "std_luma": float(act.std()),
    }


def _decode_candidate_indices(video_path: str, num_candidates: int) -> tuple[list[tuple[int, np.ndarray]], int]:
    """
    Decode `num_candidates` evenly spaced frames inside `[8%, 92%]` of `video_path`.
    Uses `decord` for fast random-access seeking on short-GOP MP4s, with FFmpeg passthrough fallback.
    """
    try:
        import decord

        vr = decord.VideoReader(video_path, num_threads=1)
        total = len(vr)
        if total <= 0:
            return [], 0
        lo = min(total - 1, max(0, int(round(0.08 * (total - 1)))))
        hi = max(lo, min(total - 1, int(round(0.92 * (total - 1)))))
        n_pick = min(num_candidates, max(1, hi - lo + 1))
        idxs = sorted({int(round(v)) for v in np.linspace(lo, hi, num=n_pick).tolist()})
        batch = vr.get_batch(idxs).asnumpy()  # (K, H, W, 3) uint8
        return [(idxs[i], batch[i]) for i in range(len(idxs))], total
    except Exception:
        total = count_video_frames_passthrough(video_path)
        if total <= 0:
            return [], 0
        lo = min(total - 1, max(0, int(round(0.08 * (total - 1)))))
        hi = max(lo, min(total - 1, int(round(0.92 * (total - 1)))))
        n_pick = min(num_candidates, max(1, hi - lo + 1))
        idxs = sorted({int(round(v)) for v in np.linspace(lo, hi, num=n_pick).tolist()})
        pils, _ = read_video_indices_passthrough(video_path, idxs)
        return [(idxs[i], np.asarray(pils[i].convert("RGB"), dtype=np.uint8)) for i in range(len(idxs))], total


def _make_safe_stem(rel_path: str) -> str:
    no_ext = os.path.splitext(rel_path.replace("\\", "/"))[0]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", no_ext).strip("_")
    return cleaned or "clip"


def _save_image_atomic(
    rgb_u8: np.ndarray,
    out_path: str,
    max_long_edge: int,
    image_format: str,
    jpeg_quality: int,
) -> tuple[int, int]:
    im = Image.fromarray(rgb_u8, mode="RGB")
    w, h = im.size
    if max_long_edge > 0 and max(w, h) > max_long_edge:
        scale = float(max_long_edge) / float(max(w, h))
        new_w = max(2, int(round(w * scale)))
        new_h = max(2, int(round(h * scale)))
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        w, h = im.size

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    root, ext = os.path.splitext(out_path)
    tmp_path = f"{root}.tmp.{os.getpid()}{ext}"
    try:
        if image_format == "png":
            im.save(tmp_path, format="PNG", compress_level=3)
        else:
            im.save(tmp_path, format="JPEG", quality=int(jpeg_quality), subsampling=0)
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return w, h


def _extract_worker(task: dict) -> dict:
    source_label = task["source_label"]
    rel_path = task["rel_path"]
    abs_path = task["abs_path"]
    out_src_dir = task["out_src_dir"]
    frames_per_video = int(task["frames_per_video"])
    min_sharpness = float(task["min_sharpness"])
    max_letterbox_ratio = float(task["max_letterbox_ratio"])
    min_frame_diff = float(task["min_frame_diff"])
    min_width = int(task["min_width"])
    min_height = int(task["min_height"])
    max_long_edge = int(task["max_long_edge"])
    image_format = str(task["image_format"])
    jpeg_quality = int(task["jpeg_quality"])
    resume = bool(task["resume"])

    ext = ".png" if image_format == "png" else ".jpg"
    stem = _make_safe_stem(rel_path)

    # Check if already extracted in resume mode
    if resume and os.path.isdir(out_src_dir):
        prefix = f"{stem}_f"
        existing = [
            os.path.join(out_src_dir, fn)
            for fn in sorted(os.listdir(out_src_dir))
            if fn.startswith(prefix) and fn.lower().endswith(ext)
        ]
        if existing:
            return {
                "ok": True,
                "resumed": True,
                "source_label": source_label,
                "rel_path": rel_path,
                "saved": [{"path": p, "sharpness": None} for p in existing],
                "rejected_counts": {},
            }

    num_candidates = max(frames_per_video * 2, frames_per_video + 2)
    try:
        cand_frames, total_frames = _decode_candidate_indices(abs_path, num_candidates=num_candidates)
    except Exception as e:
        return {
            "ok": False,
            "resumed": False,
            "source_label": source_label,
            "rel_path": rel_path,
            "error": str(e),
            "saved": [],
            "rejected_counts": {"decode_error": 1},
        }

    if not cand_frames:
        return {
            "ok": False,
            "resumed": False,
            "source_label": source_label,
            "rel_path": rel_path,
            "error": "zero_frames",
            "saved": [],
            "rejected_counts": {"zero_frames": 1},
        }

    h0, w0 = int(cand_frames[0][1].shape[0]), int(cand_frames[0][1].shape[1])
    if w0 < min_width or h0 < min_height:
        return {
            "ok": True,
            "resumed": False,
            "source_label": source_label,
            "rel_path": rel_path,
            "saved": [],
            "rejected_counts": {"low_resolution": 1},
        }

    rejected = Counter()
    scored_cands: list[tuple[float, int, np.ndarray, np.ndarray]] = []
    for f_idx, rgb_u8 in cand_frames:
        q = _evaluate_frame_quality_np(rgb_u8)
        if q["letterbox_ratio"] > max_letterbox_ratio:
            rejected["letterbox"] += 1
            continue
        if q["mean_luma"] < 15.0 or q["mean_luma"] > 242.0 or q["std_luma"] < 12.0:
            rejected["bad_exposure_or_flat"] += 1
            continue
        if q["sharpness"] < min_sharpness:
            rejected["low_sharpness"] += 1
            continue
        thumb = np.asarray(
            Image.fromarray(rgb_u8).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32
        )
        scored_cands.append((q["sharpness"], int(f_idx), rgb_u8, thumb))

    # Greedily keep sharpest diverse frames from this video
    scored_cands.sort(key=lambda x: x[0], reverse=True)
    kept_thumbs: list[np.ndarray] = []
    saved_entries: list[dict] = []
    for sharp_val, f_idx, rgb_u8, thumb in scored_cands:
        if len(saved_entries) >= frames_per_video:
            break
        if min_frame_diff > 0.0 and kept_thumbs:
            min_d = min(float(np.abs(thumb - prev).mean()) for prev in kept_thumbs)
            if min_d < min_frame_diff:
                rejected["near_duplicate_frame"] += 1
                continue
        out_path = os.path.join(out_src_dir, f"{stem}_f{f_idx:05d}{ext}")
        sw, sh = _save_image_atomic(
            rgb_u8,
            out_path=out_path,
            max_long_edge=max_long_edge,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
        )
        kept_thumbs.append(thumb)
        saved_entries.append(
            {
                "path": out_path,
                "frame_idx": f_idx,
                "total_frames": total_frames,
                "width": sw,
                "height": sh,
                "sharpness": round(sharp_val, 3),
            }
        )

    return {
        "ok": True,
        "resumed": False,
        "source_label": source_label,
        "rel_path": rel_path,
        "saved": saved_entries,
        "rejected_counts": dict(rejected),
    }


def _extract_source_video_key_from_img_rel(rel_path: str) -> tuple[str, str]:
    """
    Recover `(source_label, canonical_video_key)` from `<source_label>/<video_stem>_f00012.jpg`
    so all frames extracted from the same source video stay strictly in the same train/val split.
    """
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/", 1)
    src_lbl = parts[0] if len(parts) == 2 else "default"
    fname = os.path.basename(norm)
    stem = os.path.splitext(fname)[0]
    vid_stem = re.sub(r"_f\d+$", "", stem)
    return src_lbl, f"{src_lbl}::{vid_stem}"


def write_background_train_val_split(
    output_dir: str,
    val_video_ratio: float = 0.10,
    seed: int = 42,
) -> dict:
    """
    Scan all extracted images under `output_dir`, group strictly by source video ID, and write
    disjoint `bg_train_list.txt`, `bg_val_list.txt` (relative paths), and `bg_split_manifest.json`.
    """
    abs_out = os.path.abspath(output_dir)
    by_src_vid: dict[str, dict[str, list[str]]] = {}
    for root, dirs, files in os.walk(abs_out):
        dirs.sort()
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                continue
            abs_p = os.path.join(root, fn)
            rel_p = os.path.relpath(abs_p, abs_out).replace("\\", "/")
            src_lbl, vid_key = _extract_source_video_key_from_img_rel(rel_p)
            by_src_vid.setdefault(src_lbl, {}).setdefault(vid_key, []).append(rel_p)

    rng = random.Random(seed)
    train_imgs: list[str] = []
    val_imgs: list[str] = []
    train_vids: list[str] = []
    val_vids: list[str] = []
    per_source_split: dict[str, dict[str, int]] = {}

    ratio = min(0.5, max(0.0, float(val_video_ratio)))
    for src_lbl in sorted(by_src_vid.keys()):
        vid_map = by_src_vid[src_lbl]
        vids = sorted(vid_map.keys())
        rng.shuffle(vids)
        if ratio <= 0.0 or len(vids) < 2:
            n_val = 0
        else:
            n_val = max(1, min(len(vids) - 1, int(round(len(vids) * ratio))))
        src_val_vids = sorted(vids[:n_val])
        src_train_vids = sorted(vids[n_val:])

        src_val_imgs = sorted(p for vk in src_val_vids for p in vid_map[vk])
        src_train_imgs = sorted(p for vk in src_train_vids for p in vid_map[vk])
        val_vids.extend(src_val_vids)
        train_vids.extend(src_train_vids)
        val_imgs.extend(src_val_imgs)
        train_imgs.extend(src_train_imgs)
        per_source_split[src_lbl] = {
            "train_videos": len(src_train_vids),
            "val_videos": len(src_val_vids),
            "train_images": len(src_train_imgs),
            "val_images": len(src_val_imgs),
        }

    assert set(train_vids).isdisjoint(set(val_vids)), "Source video leakage between bg train & val splits!"

    train_txt = os.path.join(abs_out, "bg_train_list.txt")
    val_txt = os.path.join(abs_out, "bg_val_list.txt")
    for target_p, lines in ((train_txt, train_imgs), (val_txt, val_imgs)):
        tmp_p = f"{target_p}.tmp.{os.getpid()}"
        with open(tmp_p, "w", encoding="utf-8") as f:
            for ln in lines:
                f.write(ln + "\n")
        os.replace(tmp_p, target_p)

    split_manifest = {
        "output_dir": abs_out,
        "val_video_ratio": ratio,
        "seed": int(seed),
        "train_list_path": train_txt,
        "val_list_path": val_txt,
        "num_train_videos": len(train_vids),
        "num_val_videos": len(val_vids),
        "num_train_images": len(train_imgs),
        "num_val_images": len(val_imgs),
        "per_source": per_source_split,
        "train_video_ids": train_vids,
        "val_video_ids": val_vids,
    }
    split_json = os.path.join(abs_out, "bg_split_manifest.json")
    tmp_j = f"{split_json}.tmp.{os.getpid()}"
    with open(tmp_j, "w", encoding="utf-8") as f:
        json.dump(split_manifest, f, indent=2, ensure_ascii=False)
    os.replace(tmp_j, split_json)
    return split_manifest


def extract_hfr_background_pool(
    video_dirs_spec: str,
    output_dir: str,
    frames_per_video: int = 4,
    max_images: int = 4000,
    min_sharpness: float = 18.0,
    max_letterbox_ratio: float = 0.08,
    min_frame_diff: float = 6.0,
    min_width: int = 960,
    min_height: int = 540,
    max_long_edge: int = 1920,
    image_format: str = "jpg",
    jpeg_quality: int = 95,
    exclude_list_path: Optional[str] = None,
    include_all_splits: bool = False,
    jobs: int = 16,
    resume: bool = False,
    seed: int = 42,
    val_video_ratio: float = 0.10,
) -> dict:
    """
    Extract clean, sharp, diverse high-resolution background photos from one or more HFR video folders.
    Returns a summary dictionary written to `<output_dir>/bg_pool_summary.json`.
    """
    t0 = time.time()
    abs_out = os.path.abspath(output_dir)
    os.makedirs(abs_out, exist_ok=True)
    excluded = _load_exclude_set(exclude_list_path)
    src_specs = _parse_video_dirs_spec(video_dirs_spec)
    if not src_specs:
        raise ValueError("`--video_dirs` must specify at least one source directory.")

    all_videos: list[tuple[str, str, str]] = []
    discovery_per_source: dict[str, dict] = {}
    for lbl, root_dir in src_specs:
        vids, skips = _discover_videos_for_source(
            lbl, root_dir, excluded=excluded, include_all_splits=include_all_splits
        )
        discovery_per_source[lbl] = {
            "root_dir": root_dir,
            "discovered_videos": len(vids),
            "skipped": dict(skips),
        }
        all_videos.extend(vids)

    if not all_videos:
        raise RuntimeError(
            f"Found 0 eligible videos across `--video_dirs={video_dirs_spec}` (discovery={discovery_per_source})."
        )

    # If `max_images` is set, cap candidate video work deterministically only when massively oversized,
    # preferring keeping all small corpora (BVI-HFR / BVI-VFI) alongside Inter4K.
    rng = random.Random(seed)
    by_source: dict[str, list[tuple[str, str, str]]] = {}
    for item in all_videos:
        by_source.setdefault(item[0], []).append(item)
    for lst in by_source.values():
        rng.shuffle(lst)

    # Interleave sources round-robin so every corpus contributes evenly even if `max_images` caps early
    ordered_videos: list[tuple[str, str, str]] = []
    src_keys = sorted(by_source.keys())
    max_len = max(len(v) for v in by_source.values())
    for i in range(max_len):
        for k in src_keys:
            if i < len(by_source[k]):
                ordered_videos.append(by_source[k][i])

    if max_images > 0:
        # Leave 1.35x video headroom for sharpness/exposure rejections
        max_vids_needed = max(len(src_keys), int(math.ceil(float(max_images) / max(frames_per_video, 1) * 1.35)))
        if len(ordered_videos) > max_vids_needed:
            ordered_videos = ordered_videos[:max_vids_needed]

    tasks = [
        {
            "source_label": lbl,
            "rel_path": rel_p,
            "abs_path": abs_p,
            "out_src_dir": os.path.join(abs_out, lbl),
            "frames_per_video": frames_per_video,
            "min_sharpness": min_sharpness,
            "max_letterbox_ratio": max_letterbox_ratio,
            "min_frame_diff": min_frame_diff,
            "min_width": min_width,
            "min_height": min_height,
            "max_long_edge": max_long_edge,
            "image_format": image_format,
            "jpeg_quality": jpeg_quality,
            "resume": resume,
        }
        for (lbl, rel_p, abs_p) in ordered_videos
    ]

    per_source_images: Counter = Counter()
    per_source_videos_ok: Counter = Counter()
    per_source_resumed: Counter = Counter()
    reject_totals: Counter = Counter()
    sharp_vals: list[float] = []
    all_saved_paths: list[str] = []
    decode_errors: list[dict] = []

    num_workers = max(1, min(int(jobs), len(tasks)))
    if num_workers == 1:
        results = [_extract_worker(t) for t in tqdm(tasks, desc="Extracting HFR backgrounds")]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = [ex.submit(_extract_worker, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Extracting HFR backgrounds ({num_workers}w)"):
                results.append(fut.result())

    for res in results:
        lbl = res["source_label"]
        for rk, rv in (res.get("rejected_counts") or {}).items():
            reject_totals[rk] += int(rv)
        if not res.get("ok"):
            decode_errors.append(
                {"source_label": lbl, "rel_path": res["rel_path"], "error": res.get("error", "")}
            )
            continue
        per_source_videos_ok[lbl] += 1
        if res.get("resumed"):
            per_source_resumed[lbl] += 1
        for entry in res.get("saved") or []:
            per_source_images[lbl] += 1
            all_saved_paths.append(entry["path"])
            if entry.get("sharpness") is not None:
                sharp_vals.append(float(entry["sharpness"]))

    # If `max_images` > 0 and we extracted slightly more than `max_images`, trim excess cleanly
    # (deterministic removal from the tail of the largest source) so folder size matches budget.
    trimmed_count = 0
    if max_images > 0 and len(all_saved_paths) > max_images:
        rng_trim = random.Random(seed + 17)
        rng_trim.shuffle(all_saved_paths)
        to_remove = all_saved_paths[max_images:]
        all_saved_paths = all_saved_paths[:max_images]
        for rm_p in to_remove:
            try:
                os.remove(rm_p)
                trimmed_count += 1
            except OSError:
                pass
        # Recount per-source files on disk for exact reporting
        per_source_images = Counter()
        for p in all_saved_paths:
            rel_s = os.path.relpath(p, abs_out).replace("\\", "/")
            per_source_images[rel_s.split("/", 1)[0]] += 1

    sharp_arr = np.asarray(sharp_vals, dtype=np.float64)
    sharp_stats = (
        {
            "mean": round(float(sharp_arr.mean()), 3),
            "p10": round(float(np.quantile(sharp_arr, 0.10)), 3),
            "p50": round(float(np.quantile(sharp_arr, 0.50)), 3),
            "p90": round(float(np.quantile(sharp_arr, 0.90)), 3),
        }
        if sharp_arr.size > 0
        else {}
    )

    split_manifest = write_background_train_val_split(
        output_dir=abs_out,
        val_video_ratio=val_video_ratio,
        seed=seed,
    )

    summary = {
        "output_dir": abs_out,
        "video_dirs_spec": video_dirs_spec,
        "total_images": len(all_saved_paths),
        "trimmed_to_max_images": trimmed_count,
        "per_source_images": dict(sorted(per_source_images.items())),
        "per_source_videos_processed": dict(sorted(per_source_videos_ok.items())),
        "per_source_videos_resumed": dict(sorted(per_source_resumed.items())),
        "discovery": discovery_per_source,
        "rejected_candidate_frames": dict(sorted(reject_totals.items())),
        "decode_error_count": len(decode_errors),
        "decode_errors_sample": decode_errors[:10],
        "sharpness_240x416": sharp_stats,
        "train_val_split": {
            "val_video_ratio": split_manifest["val_video_ratio"],
            "num_train_videos": split_manifest["num_train_videos"],
            "num_val_videos": split_manifest["num_val_videos"],
            "num_train_images": split_manifest["num_train_images"],
            "num_val_images": split_manifest["num_val_images"],
            "per_source": split_manifest["per_source"],
            "train_list_path": split_manifest["train_list_path"],
            "val_list_path": split_manifest["val_list_path"],
        },
        "config": {
            "frames_per_video": frames_per_video,
            "max_images": max_images,
            "min_sharpness": min_sharpness,
            "max_letterbox_ratio": max_letterbox_ratio,
            "min_frame_diff": min_frame_diff,
            "min_width": min_width,
            "min_height": min_height,
            "max_long_edge": max_long_edge,
            "image_format": image_format,
            "jpeg_quality": jpeg_quality,
            "include_all_splits": include_all_splits,
            "val_video_ratio": val_video_ratio,
            "seed": seed,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    summary_path = os.path.join(abs_out, "bg_pool_summary.json")
    tmp_sum = f"{summary_path}.tmp.{os.getpid()}"
    with open(tmp_sum, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    os.replace(tmp_sum, summary_path)

    print(
        f"[BG Extract] Extracted {summary['total_images']:,} clean HFR background images in "
        f"{summary['elapsed_sec']:.1f}s -> `{abs_out}` | per_source={summary['per_source_images']} | "
        f"sharpness={sharp_stats}",
        flush=True,
    )
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Extract clean, sharp high-resolution background images from local HFR video corpora (Inter4K / BVI-HFR / BVI-VFI)."
    )
    p.add_argument(
        "--video_dirs",
        type=str,
        required=True,
        help="Comma-separated `label=dir` or bare `dir` video roots, e.g. `inter4k=/DATA/cby/data/vfi_hfr/inter4k_1080p_train,bvi_hfr=/DATA/cby/data/vfi_hfr/bvi_hfr,bvi_vfi=/DATA/cby/data/vfi_hfr/bvi_vfi`.",
    )
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--frames_per_video", type=int, default=4)
    p.add_argument("--max_images", type=int, default=4000, help="Overall image cap across all sources (`0` = unlimited).")
    p.add_argument("--min_sharpness", type=float, default=18.0, help="Min 240x416 Sobel Tenengrad sharpness.")
    p.add_argument("--max_letterbox_ratio", type=float, default=0.08)
    p.add_argument("--min_frame_diff", type=float, default=6.0, help="Min 64x64 L1 diff between kept frames of the same video.")
    p.add_argument("--min_width", type=int, default=960)
    p.add_argument("--min_height", type=int, default=540)
    p.add_argument("--max_long_edge", type=int, default=1920, help="Downscale frames exceeding this long edge (`0` = keep native).")
    p.add_argument("--image_format", choices=["jpg", "png"], default="jpg")
    p.add_argument("--jpeg_quality", type=int, default=95)
    p.add_argument("--exclude_list", type=str, default=None)
    p.add_argument("--include_all_splits", action="store_true", help="Disable Inter4K 1..800 train-split guard.")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--val_video_ratio",
        type=float,
        default=0.10,
        help="Fraction of source videos held out into `bg_val_list.txt` (strict source-video isolation; default: 0.10).",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    extract_hfr_background_pool(
        video_dirs_spec=args.video_dirs,
        output_dir=args.output_dir,
        frames_per_video=args.frames_per_video,
        max_images=args.max_images,
        min_sharpness=args.min_sharpness,
        max_letterbox_ratio=args.max_letterbox_ratio,
        min_frame_diff=args.min_frame_diff,
        min_width=args.min_width,
        min_height=args.min_height,
        max_long_edge=args.max_long_edge,
        image_format=args.image_format,
        jpeg_quality=args.jpeg_quality,
        exclude_list_path=args.exclude_list,
        include_all_splits=args.include_all_splits,
        jobs=args.jobs,
        resume=args.resume,
        seed=args.seed,
        val_video_ratio=args.val_video_ratio,
    )


if __name__ == "__main__":
    main()
