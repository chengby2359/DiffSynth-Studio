import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import sys
import time
from typing import Iterable, Optional

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core.data.operators import ImageCropAndResize
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    FLOW_BACKENDS,
    VFIMotionComplexityScorer,
    compute_composite_vfi_score,
    compute_linear_interp_gain,
    compute_spatial_cleanliness_metrics,
    compute_temporal_integrity_metrics,
    passes_hard_quality_gates,
    segment_single_shots,
)
from examples.wanvideo.vfi.data_curation.schema import (
    MOTION_BUCKETS,
    CuratedWindowRecord,
    CurationGateConfig,
    assign_motion_bucket,
    load_window_records_jsonl,
    save_window_records_jsonl,
)
from examples.wanvideo.vfi.video_io import (
    open_ffmpeg_passthrough_reader,
    read_video_indices_passthrough,
    resolve_video_fps,
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")

# Hard path token blacklist preventing accidental ingestion of public benchmark evaluation splits
BENCHMARK_PATH_BLACKLIST_TOKENS: tuple[str, ...] = (
    "/x-test/",
    "/xtest/",
    "/x4k1000fps/test/",
    "/x4k1000fps/val/",
    *(f"test{i:02d}_" for i in range(1, 16)),
    "/gopro_test/",
    "/youtube_test/",
    "/snu-film/test",
)

# Default candidate temporal strides per HFR dataset family
DATASET_DEFAULT_STRIDES: dict[str, tuple[int, ...]] = {
    "x4k1000fps_train": (1,),  # Official X-TRAIN clips are exactly 65 frames
    "adobe240fps": (1, 2, 4),
    "gopro_train": (1, 2, 4),
    "bvi_dvc": (1, 2),
    "bvi_hfr": (1, 2, 4),
    "bvi_vfi": (1, 2, 4),
    "inter4k": (1, 2, 4),
    "sportsslomo": (1, 2, 4),
    "custom_hfr": (1, 2),
}

# Known native capture frame rates per dataset family (distinct from slow-motion container playback FPS)
DATASET_DEFAULT_FPS: dict[str, float] = {
    "x4k1000fps_train": 1000.0,
    "adobe240fps": 240.0,
    "gopro_train": 240.0,
    "bvi_dvc": 60.0,
    "bvi_hfr": 120.0,
    "bvi_vfi": 120.0,
    "inter4k": 60.0,
    "sportsslomo": 240.0,
    "custom_hfr": 60.0,
}

# Dataset-aware minimum container playback FPS filter.
# Slow-motion corpora (SportsSloMo / Adobe240fps / GoPro) are frequently wrapped in 24/30fps playback MP4s,
# so filtering by container FPS >= 45 would falsely reject valid 240fps footage while accepting PNG frame dirs.
SLOWMO_CONTAINER_DATASETS: frozenset[str] = frozenset({"sportsslomo", "adobe240fps", "gopro_train"})
DATASET_DEFAULT_MIN_VIDEO_FPS: dict[str, float] = {
    "x4k1000fps_train": 0.0,
    "adobe240fps": 0.0,
    "gopro_train": 0.0,
    "sportsslomo": 0.0,
    "bvi_dvc": 45.0,
    "bvi_hfr": 45.0,
    "bvi_vfi": 45.0,
    "inter4k": 45.0,
    "custom_hfr": 45.0,
}

# Inter4K official variant branch preference (prevent derived resolution/FPS duplicates bypassing video caps)
_INTER4K_VARIANT_PRIORITY: tuple[tuple[str, int], ...] = (
    ("60fps/uhd", 0),
    ("60fps/4k", 1),
    ("60fps/2k", 2),
    ("60fps/fhd", 3),
    ("60fps/1080p", 4),
    ("60fps/hd", 5),
    ("60fps/720p", 6),
    ("60fps/qhd", 7),
    ("60fps/nhd", 8),
    ("uhd", 10),
    ("4k", 11),
    ("2k", 12),
    ("fhd", 13),
    ("1080p", 14),
    ("hd", 15),
    ("720p", 16),
    ("50fps", 20),
    ("30fps", 30),
    ("24fps", 40),
    ("15fps", 50),
)
_INTER4K_OFFICIAL_TRAIN_MAX_ID = 800

# Precomputed 8-bit popcount lookup table for exact vectorized 64-bit Hamming distance
_BYTE_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_image_dhash64(img: Image.Image | np.ndarray) -> int:
    """
    Compute 64-bit horizontal gradient perceptual hash (`9x8` grayscale -> 64 bits)
    for fast near-duplicate leakage detection against benchmark evaluation manifests.
    """
    pil_img = Image.fromarray(img) if isinstance(img, np.ndarray) else img
    small = np.asarray(pil_img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    diff = small[:, 1:] > small[:, :-1]
    bits = diff.flatten()
    h_val = 0
    for b in bits:
        h_val = (h_val << 1) | int(bool(b))
    return h_val


def hamming_distance64(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def _to_uint64_hash_array(bench_hashes: Optional[np.ndarray | Iterable[int]]) -> np.ndarray:
    if bench_hashes is None:
        return np.empty((0,), dtype=np.uint64)
    if isinstance(bench_hashes, np.ndarray):
        return np.ascontiguousarray(bench_hashes, dtype=np.uint64).reshape(-1)
    vals = list(bench_hashes)
    if not vals:
        return np.empty((0,), dtype=np.uint64)
    return np.ascontiguousarray(np.fromiter((int(x) for x in vals), dtype=np.uint64, count=len(vals)))


def _uniform_sample_indices(length: int, max_points: int = 5) -> list[int]:
    if length <= 0:
        return []
    if length <= max_points:
        return list(range(length))
    return sorted({int(round(i * (length - 1) / float(max_points - 1))) for i in range(max_points)})


def _compute_manifest_dir_fingerprint(abs_dir: str, json_files: list[str], strict: bool) -> str:
    h = hashlib.sha256()
    h.update(f"v2|strict={int(bool(strict))}|".encode("utf-8"))
    for fn in json_files:
        fp = os.path.join(abs_dir, fn)
        try:
            st = os.stat(fp)
            h.update(f"{fn}:{st.st_size}:{st.st_mtime_ns};".encode("utf-8"))
        except OSError:
            h.update(f"{fn}:missing;".encode("utf-8"))
    return h.hexdigest()


def _benchmark_cache_meta_path(cache_path: str) -> str:
    stem, _ = os.path.splitext(os.path.abspath(cache_path))
    return f"{stem}_meta.json"


def _try_load_persistent_benchmark_cache(
    cache_path: Optional[str],
    expected_fp: str,
) -> Optional[tuple[np.ndarray, dict]]:
    if not cache_path:
        return None
    abs_npz = os.path.abspath(cache_path)
    meta_json = _benchmark_cache_meta_path(abs_npz)
    if not (os.path.isfile(abs_npz) and os.path.isfile(meta_json)):
        return None
    try:
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("manifest_dir_fingerprint") != expected_fp:
            return None
        with np.load(abs_npz) as z:
            arr = np.ascontiguousarray(z["hashes"], dtype=np.uint64)
        report = dict(meta.get("report") or {})
        report["cache_hit"] = True
        report["cache_path"] = abs_npz
        print(
            f"[Benchmark Anti-Leakage] Loaded cached index ({arr.size} unique 64-bit dHashes, "
            f"{report.get('indexed_clips', '?')}/{report.get('expected_clips', '?')} clips) from `{abs_npz}`.",
            flush=True,
        )
        return arr, report
    except Exception:
        return None


def _save_persistent_benchmark_cache(
    cache_path: Optional[str],
    expected_fp: str,
    hash_arr: np.ndarray,
    report: dict,
) -> None:
    if not cache_path:
        return
    abs_npz = os.path.abspath(cache_path)
    os.makedirs(os.path.dirname(abs_npz), exist_ok=True)
    tmp_npz = f"{abs_npz}.tmp.{os.getpid()}.npz"
    np.savez(tmp_npz, hashes=hash_arr)
    os.replace(tmp_npz, abs_npz)
    _atomic_write_json(
        _benchmark_cache_meta_path(abs_npz),
        {
            "manifest_dir_fingerprint": expected_fp,
            "report": report,
        },
    )


def build_benchmark_dhash_index(
    manifest_dir: Optional[str],
    resizer: Optional[ImageCropAndResize] = None,
    strict: bool = False,
    cache_path: Optional[str] = None,
    num_workers: int = 8,
) -> tuple[np.ndarray, dict]:
    """
    Scan benchmark manifest JSON files (`outputs/vfi_manifests/*.json`) and compute 64-bit dHashes
    for ALL ground-truth frames of every benchmark clip (supporting both `gt_frame_paths` and
    video-backed manifests using `source_video_path` + `gt_frame_indices`, e.g. OpenVidHD-Val).

    Indexing every GT frame eliminates stride/parity blind spots (e.g. a stride=2 candidate sharing
    32 frames with a benchmark clip while missing 5 sparse reference points).

    Performance & caching:
      - Deduplicates identical image paths and `(source_video_path, gt_frame_indices)` tasks shared
        across multiple manifests before decoding.
      - Uses a `ThreadPoolExecutor` (`num_workers`) to parallelize image/video decoding.
      - Supports an optional persistent `cache_path` (`.npz` + fingerprinted `_meta.json`) so
        multiple HFR dataset runs reuse the same index in <50ms unless manifests change.

    Error handling:
      - If `manifest_dir` is None/empty: anti-leakage indexing is disabled.
      - If `manifest_dir` is explicitly given but does not exist or contains 0 valid clip manifests:
        raises `FileNotFoundError` / `ValueError`.
      - If individual clips have missing media paths or decode failures: by default skips those clips,
        prints a clear warning summary, and records full details in `report` (set `strict=True` to
        fail fast on any partial failure).
    """
    if not manifest_dir or not str(manifest_dir).strip():
        return np.empty((0,), dtype=np.uint64), {"enabled": False}

    abs_dir = os.path.abspath(manifest_dir)
    if not os.path.isdir(abs_dir):
        raise FileNotFoundError(
            f"Explicitly specified `--benchmark_manifest_dir` does not exist: `{abs_dir}`."
        )

    json_files = [fn for fn in sorted(os.listdir(abs_dir)) if fn.endswith(".json")]
    if not json_files:
        raise ValueError(f"No `.json` files found under `--benchmark_manifest_dir`: `{abs_dir}`.")

    manifest_fp = _compute_manifest_dir_fingerprint(abs_dir, json_files, strict=strict)
    cached = _try_load_persistent_benchmark_cache(cache_path, manifest_fp)
    if cached is not None:
        return cached

    def _hash_pil(im: Image.Image) -> int:
        rgb = im.convert("RGB")
        if resizer is not None:
            rgb = resizer(rgb)
        return compute_image_dhash64(rgb)

    # Pass 1: parse manifest JSONs and collect deduplicated media decode tasks
    t_start = time.monotonic()
    manifests_with_clips = 0
    expected_clips = 0
    failed_manifests: list[dict] = []
    parsed_manifests: list[tuple[str, list[dict]]] = []
    unique_img_paths: set[str] = set()
    unique_video_tasks: dict[tuple[str, tuple[int, ...]], float] = {}

    for fn in json_files:
        fpath = os.path.join(abs_dir, fn)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            failed_manifests.append({"manifest": fn, "error": f"json_parse_error: {e}"})
            continue

        if not isinstance(data, dict) or not isinstance(data.get("clips"), list):
            continue

        manifests_with_clips += 1
        valid_clips = [c for c in data["clips"] if isinstance(c, dict)]
        expected_clips += len(valid_clips)
        parsed_manifests.append((fn, valid_clips))

        for clip in valid_clips:
            gpaths = clip.get("gt_frame_paths") or []
            if gpaths:
                for gp in gpaths:
                    if isinstance(gp, str) and os.path.isfile(gp):
                        unique_img_paths.add(gp)
                continue
            src_video = clip.get("source_video_path")
            if src_video and isinstance(src_video, str) and os.path.isfile(src_video):
                raw_indices = clip.get("gt_frame_indices") or []
                if not raw_indices:
                    nf = int(clip.get("num_frames") or 0)
                    raw_indices = list(range(nf)) if nf > 0 else []
                wanted_indices = tuple(sorted({int(x) for x in raw_indices if int(x) >= 0}))
                if wanted_indices:
                    vkey = (src_video, wanted_indices)
                    if vkey not in unique_video_tasks:
                        unique_video_tasks[vkey] = float(clip.get("fps") or 24.0)

    if manifests_with_clips == 0:
        raise ValueError(
            f"No valid benchmark clip manifests (JSON dicts containing `clips` list) found under `{abs_dir}` "
            f"(failed_manifests={failed_manifests})."
        )

    workers = max(1, min(int(num_workers), os.cpu_count() or 1))
    print(
        f"[Benchmark Anti-Leakage] Building dHash index across {manifests_with_clips} manifest(s) "
        f"({expected_clips} clips, {len(unique_img_paths)} unique images, "
        f"{len(unique_video_tasks)} unique video tasks, workers={workers})...",
        flush=True,
    )

    # Pass 2: decode & hash deduplicated images in parallel
    def _hash_image_file(gp: str) -> tuple[str, Optional[int]]:
        try:
            with Image.open(gp) as im:
                return gp, _hash_pil(im)
        except Exception:
            return gp, None

    img_hash_map: dict[str, Optional[int]] = {}
    sorted_imgs = sorted(unique_img_paths)
    if sorted_imgs:
        if workers > 1 and len(sorted_imgs) > 16:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, (gp, hv) in enumerate(pool.map(_hash_image_file, sorted_imgs), start=1):
                    img_hash_map[gp] = hv
                    if idx % 1000 == 0:
                        print(
                            f"[Benchmark Anti-Leakage] Hashed {idx}/{len(sorted_imgs)} unique images "
                            f"({time.monotonic() - t_start:.1f}s)...",
                            flush=True,
                        )
        else:
            for gp in sorted_imgs:
                _, hv = _hash_image_file(gp)
                img_hash_map[gp] = hv

    # Pass 3: decode & hash deduplicated video-backed benchmark clips
    def _hash_video_task(
        item: tuple[tuple[str, tuple[int, ...]], float],
    ) -> tuple[tuple[str, tuple[int, ...]], Optional[list[int]], Optional[str]]:
        (src_video, wanted_tuple), default_fps = item
        try:
            frames, _ = read_video_indices_passthrough(
                src_video,
                list(wanted_tuple),
                default_fps=default_fps,
            )
            return (src_video, wanted_tuple), [_hash_pil(im) for im in frames], None
        except Exception as e:
            return (src_video, wanted_tuple), None, str(e)

    video_hash_map: dict[tuple[str, tuple[int, ...]], tuple[Optional[list[int]], Optional[str]]] = {}
    sorted_vtasks = sorted(unique_video_tasks.items(), key=lambda kv: kv[0])
    if sorted_vtasks:
        vid_workers = max(1, min(4, workers))
        if vid_workers > 1 and len(sorted_vtasks) > 2:
            with ThreadPoolExecutor(max_workers=vid_workers) as pool:
                for idx, (vkey, hvals, err) in enumerate(pool.map(_hash_video_task, sorted_vtasks), start=1):
                    video_hash_map[vkey] = (hvals, err)
                    if idx % 50 == 0:
                        print(
                            f"[Benchmark Anti-Leakage] Decoded {idx}/{len(sorted_vtasks)} unique benchmark videos "
                            f"({time.monotonic() - t_start:.1f}s)...",
                            flush=True,
                        )
        else:
            for item in sorted_vtasks:
                vkey, hvals, err = _hash_video_task(item)
                video_hash_map[vkey] = (hvals, err)

    # Pass 4: assemble exact per-manifest accounting and aggregate hash bank
    hashes: set[int] = set()
    indexed_clips = 0
    indexed_frames = 0
    failed_clips_count = 0
    failed_clip_samples: list[dict] = []
    per_manifest: dict[str, dict] = {}

    for fn, valid_clips in parsed_manifests:
        m_expected = len(valid_clips)
        m_indexed = 0
        m_frames = 0
        m_failed = 0

        for clip_idx, clip in enumerate(valid_clips):
            clip_id = str(clip.get("clip_id") or f"clip_{clip_idx}")
            try:
                gpaths = clip.get("gt_frame_paths") or []
                if gpaths:
                    clip_ok_frames = 0
                    missing_paths = 0
                    open_errors = 0
                    for gp in gpaths:
                        if not isinstance(gp, str) or gp not in img_hash_map:
                            missing_paths += 1
                            continue
                        hv = img_hash_map[gp]
                        if hv is None:
                            open_errors += 1
                        else:
                            hashes.add(hv)
                            clip_ok_frames += 1

                    m_frames += clip_ok_frames
                    indexed_frames += clip_ok_frames
                    if missing_paths == 0 and open_errors == 0 and clip_ok_frames > 0:
                        m_indexed += 1
                        indexed_clips += 1
                    else:
                        m_failed += 1
                        failed_clips_count += 1
                        if len(failed_clip_samples) < 25:
                            failed_clip_samples.append(
                                {
                                    "manifest": fn,
                                    "clip_id": clip_id,
                                    "reason": (
                                        f"gt_frame_paths incomplete: ok={clip_ok_frames}/{len(gpaths)}, "
                                        f"missing={missing_paths}, open_errors={open_errors}"
                                    ),
                                }
                            )
                    continue

                src_video = clip.get("source_video_path")
                if src_video:
                    if not isinstance(src_video, str) or not os.path.isfile(src_video):
                        m_failed += 1
                        failed_clips_count += 1
                        if len(failed_clip_samples) < 25:
                            failed_clip_samples.append(
                                {
                                    "manifest": fn,
                                    "clip_id": clip_id,
                                    "reason": f"missing source_video_path: `{src_video}`",
                                }
                            )
                        continue

                    raw_indices = clip.get("gt_frame_indices") or []
                    if not raw_indices:
                        nf = int(clip.get("num_frames") or 0)
                        raw_indices = list(range(nf)) if nf > 0 else []
                    wanted_tuple = tuple(sorted({int(x) for x in raw_indices if int(x) >= 0}))
                    if not wanted_tuple:
                        m_failed += 1
                        failed_clips_count += 1
                        if len(failed_clip_samples) < 25:
                            failed_clip_samples.append(
                                {
                                    "manifest": fn,
                                    "clip_id": clip_id,
                                    "reason": "empty gt_frame_indices and num_frames",
                                }
                            )
                        continue

                    hvals, err = video_hash_map.get((src_video, wanted_tuple), (None, "video task missing"))
                    if hvals is None:
                        m_failed += 1
                        failed_clips_count += 1
                        if len(failed_clip_samples) < 25:
                            failed_clip_samples.append(
                                {"manifest": fn, "clip_id": clip_id, "reason": f"decode_error: {err}"}
                            )
                        continue

                    for hv in hvals:
                        hashes.add(hv)
                    m_frames += len(hvals)
                    indexed_frames += len(hvals)
                    m_indexed += 1
                    indexed_clips += 1
                    continue

                m_failed += 1
                failed_clips_count += 1
                if len(failed_clip_samples) < 25:
                    failed_clip_samples.append(
                        {
                            "manifest": fn,
                            "clip_id": clip_id,
                            "reason": "clip has neither `gt_frame_paths` nor `source_video_path`",
                        }
                    )
            except Exception as e:
                m_failed += 1
                failed_clips_count += 1
                if len(failed_clip_samples) < 25:
                    failed_clip_samples.append(
                        {"manifest": fn, "clip_id": clip_id, "reason": f"decode_error: {e}"}
                    )

        per_manifest[fn] = {
            "expected_clips": m_expected,
            "indexed_clips": m_indexed,
            "failed_clips": m_failed,
            "indexed_frames": m_frames,
        }

    hash_arr = (
        np.ascontiguousarray(np.fromiter(sorted(hashes), dtype=np.uint64, count=len(hashes)))
        if hashes
        else np.empty((0,), dtype=np.uint64)
    )
    elapsed_s = round(time.monotonic() - t_start, 2)
    report = {
        "enabled": True,
        "cache_hit": False,
        "manifest_dir": abs_dir,
        "manifests_scanned": manifests_with_clips,
        "expected_clips": expected_clips,
        "indexed_clips": indexed_clips,
        "failed_clips_count": failed_clips_count,
        "indexed_frames": indexed_frames,
        "unique_images_decoded": len(unique_img_paths),
        "unique_videos_decoded": len(unique_video_tasks),
        "unique_hashes": int(hash_arr.size),
        "build_seconds": elapsed_s,
        "failed_manifests": failed_manifests,
        "failed_clip_samples": failed_clip_samples,
        "per_manifest": per_manifest,
    }

    print(
        f"[Benchmark Anti-Leakage] Indexed {indexed_clips}/{expected_clips} clips "
        f"({indexed_frames} GT frames -> {hash_arr.size} unique 64-bit dHashes, "
        f"{len(unique_img_paths)} unique imgs + {len(unique_video_tasks)} unique vids) "
        f"across {manifests_with_clips} manifest(s) in {elapsed_s:.1f}s.",
        flush=True,
    )
    if failed_manifests or failed_clips_count > 0:
        print(
            f"[Benchmark Anti-Leakage][WARN] Skipped {failed_clips_count} clip(s) and "
            f"{len(failed_manifests)} malformed manifest(s) due to missing/unreadable benchmark media:",
            flush=True,
        )
        for fm in failed_manifests[:5]:
            print(f"  - manifest `{fm['manifest']}`: {fm['error']}", flush=True)
        for fc in failed_clip_samples[:10]:
            print(f"  - [{fc['manifest']}] {fc['clip_id']}: {fc['reason']}", flush=True)
        if failed_clips_count > 10:
            print(f"  ... ({failed_clips_count - 10} more skipped clip(s); full list in ingest summary JSON)", flush=True)
        if strict:
            raise RuntimeError(
                f"Strict benchmark indexing failed: {failed_clips_count} failed clip(s) and "
                f"{len(failed_manifests)} failed manifest(s) under `{abs_dir}`."
            )

    _save_persistent_benchmark_cache(cache_path, manifest_fp, hash_arr, report)
    return hash_arr, report


def build_benchmark_dhash_set(
    manifest_dir: Optional[str],
    resizer: Optional[ImageCropAndResize] = None,
    strict: bool = False,
) -> set[int]:
    """
    Backward-compatible wrapper returning a Python `set[int]` of full-GT-frame 64-bit dHashes.
    """
    arr, _ = build_benchmark_dhash_index(manifest_dir, resizer=resizer, strict=strict)
    return {int(x) for x in arr.tolist()}


def _compute_sequence_dhashes_u64(frames_uint8: np.ndarray) -> np.ndarray:
    n_frames = int(frames_uint8.shape[0])
    if n_frames == 0:
        return np.empty((0,), dtype=np.uint64)
    out = np.empty((n_frames,), dtype=np.uint64)
    for idx in range(n_frames):
        out[idx] = compute_image_dhash64(frames_uint8[idx])
    return out


def _match_hashes_against_bank(
    query_u64: np.ndarray,
    bank_u64: np.ndarray,
    max_hamming: int = 5,
    query_chunk: int = 256,
    bank_chunk: int = 4096,
) -> np.ndarray:
    n_q = int(query_u64.size)
    hit = np.zeros((n_q,), dtype=bool)
    if n_q == 0 or bank_u64.size == 0:
        return hit

    for i0 in range(0, n_q, query_chunk):
        i1 = min(n_q, i0 + query_chunk)
        q_blk = query_u64[i0:i1]
        blk_hit = np.zeros((i1 - i0,), dtype=bool)
        for j0 in range(0, int(bank_u64.size), bank_chunk):
            j1 = min(int(bank_u64.size), j0 + bank_chunk)
            b_blk = bank_u64[j0:j1]
            xor_mat = np.bitwise_xor(q_blk[:, None], b_blk[None, :])
            xor_bytes = xor_mat.view(np.uint8).reshape(xor_mat.shape[0], xor_mat.shape[1], 8)
            dist = _BYTE_POPCOUNT_LUT[xor_bytes].sum(axis=2)
            blk_hit |= (dist <= max_hamming).any(axis=1)
            if blk_hit.all():
                break
        hit[i0:i1] = blk_hit
    return hit


def compute_sequence_benchmark_hit_mask(
    frames_uint8: np.ndarray,
    bench_hashes: Optional[np.ndarray | set[int] | Iterable[int]],
    max_hamming: int = 5,
) -> np.ndarray:
    """
    Compute a per-frame boolean mask indicating whether each frame in `frames_uint8`
    is within `max_hamming` of any 64-bit dHash in `bench_hashes` using exact vectorized
    `uint64` XOR + byte popcount lookup.
    """
    n_frames = int(frames_uint8.shape[0])
    bank_u64 = _to_uint64_hash_array(bench_hashes)
    if bank_u64.size == 0 or n_frames == 0:
        return np.zeros((n_frames,), dtype=bool)
    seq_u64 = _compute_sequence_dhashes_u64(frames_uint8)
    return _match_hashes_against_bank(seq_u64, bank_u64, max_hamming=max_hamming)


def is_near_duplicate_of_benchmark(
    sample_frames_uint8: np.ndarray,
    bench_hashes: Optional[np.ndarray | set[int] | Iterable[int]],
    max_hamming: int = 5,
    num_samples: Optional[int] = 5,
) -> bool:
    bank_u64 = _to_uint64_hash_array(bench_hashes)
    n_frames = int(sample_frames_uint8.shape[0])
    if bank_u64.size == 0 or n_frames == 0:
        return False
    if num_samples is None or int(num_samples) <= 0:
        check_ids = list(range(n_frames))
    else:
        check_ids = _uniform_sample_indices(n_frames, max_points=max(3, int(num_samples)))
    sub_u64 = np.fromiter(
        (compute_image_dhash64(sample_frames_uint8[idx]) for idx in check_ids),
        dtype=np.uint64,
        count=len(check_ids),
    )
    return bool(_match_hashes_against_bank(sub_u64, bank_u64, max_hamming=max_hamming).any())


def _load_filter_token_set(list_path: Optional[str]) -> set[str]:
    if not list_path:
        return set()
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"Filter list file not found: `{list_path}`.")
    tokens: set[str] = set()
    with open(list_path, "r", encoding="utf-8") as f:
        for ln in f:
            tok = ln.strip().replace("\\", "/")
            if not tok or tok.startswith("#"):
                continue
            low = tok.lstrip("./").lower()
            tokens.add(low)
            base = os.path.basename(low)
            if base:
                tokens.add(base)
                stem = os.path.splitext(base)[0]
                if stem:
                    tokens.add(stem)
    return tokens


def _matches_filter_tokens(rel_path: str, tokens: set[str]) -> bool:
    if not tokens:
        return False
    norm = rel_path.replace("\\", "/").lstrip("./").lower()
    base = os.path.basename(norm)
    stem_full = os.path.splitext(norm)[0]
    stem_base = os.path.splitext(base)[0]
    return any(cand in tokens for cand in (norm, base, stem_full, stem_base) if cand)


def _extract_inter4k_clip_num(rel_path: str) -> Optional[int]:
    base = os.path.basename(rel_path.replace("\\", "/"))
    stem = os.path.splitext(base)[0]
    m = re.fullmatch(r"(?:clip[_-]?)?0*(\d+)", stem, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _classify_inter4k_variant(rel_path: str) -> Optional[tuple[int, str]]:
    norm = rel_path.replace("\\", "/").lower()
    parent = os.path.dirname(norm)
    if not parent:
        return None
    parts = [p for p in parent.split("/") if p]
    if not parts:
        return None
    joined = "/".join(parts)
    for token, prio in _INTER4K_VARIANT_PRIORITY:
        if token in joined:
            return prio, joined
    return None


def _discover_sources(data_root: str, min_frames: int) -> list[tuple[str, str, str]]:
    """
    Discover both leaf frame-sequence directories (`frame_dir`) and standalone video files (`video`)
    under `data_root`, returning `(media_type, rel_path, abs_path)`.

    Preserves `rel_path = "."` when `data_root` itself is a single leaf frame directory so downstream
    `OpenVidHDVFIDataset` resolves `os.path.join(data_root, ".") == data_root`.
    """
    abs_root = os.path.abspath(data_root)
    if not os.path.isdir(abs_root):
        raise FileNotFoundError(f"Dataset `--data_root` does not exist: `{abs_root}`.")

    discovered: list[tuple[str, str, str]] = []
    for cur_root, dirs, files in os.walk(abs_root):
        dirs.sort()
        norm_root = cur_root.replace("\\", "/").lower() + "/"
        if any(tok in norm_root for tok in BENCHMARK_PATH_BLACKLIST_TOKENS):
            dirs[:] = []
            continue

        img_files = [f for f in sorted(files) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        if len(img_files) >= min_frames:
            rel = os.path.relpath(cur_root, abs_root).replace("\\", "/")
            discovered.append(("frame_dir", rel, cur_root))
            continue

        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in VIDEO_EXTS:
                abs_v = os.path.join(cur_root, fn)
                norm_v = abs_v.replace("\\", "/").lower()
                if any(tok in norm_v for tok in BENCHMARK_PATH_BLACKLIST_TOKENS):
                    continue
                rel_v = os.path.relpath(abs_v, abs_root).replace("\\", "/")
                discovered.append(("video", rel_v, abs_v))

    discovered.sort(key=lambda x: (x[0], x[1]))
    return discovered


def _filter_discovered_sources(
    sources: list[tuple[str, str, str]],
    dataset_name: str,
    include_list_path: Optional[str] = None,
    exclude_list_path: Optional[str] = None,
    include_all_splits: bool = False,
) -> tuple[list[tuple[str, str, str]], dict]:
    """
    Apply dataset split allow/deny lists and Inter4K master-variant / official train-split guards.
    """
    ds_low = dataset_name.strip().lower()
    include_tokens = _load_filter_token_set(include_list_path)
    exclude_tokens = _load_filter_token_set(exclude_list_path)

    stats = {
        "raw_discovered": len(sources),
        "excluded_by_include_list": 0,
        "excluded_by_exclude_list": 0,
        "excluded_inter4k_derived_variant": 0,
        "excluded_inter4k_official_holdout": 0,
        "selected_inter4k_variant_branch": None,
        "final_sources": 0,
    }

    working = list(sources)

    # Inter4K multi-resolution / multi-FPS derived directory guard (keep only the single highest master branch)
    if ds_low == "inter4k" and working:
        variant_groups: dict[str, tuple[int, list[tuple[str, str, str]]]] = {}
        unclassified: list[tuple[str, str, str]] = []
        for item in working:
            cls_v = _classify_inter4k_variant(item[1])
            if cls_v is None:
                unclassified.append(item)
            else:
                prio, branch = cls_v
                if branch not in variant_groups:
                    variant_groups[branch] = (prio, [])
                variant_groups[branch][1].append(item)

        if len(variant_groups) >= 2:
            best_branch = min(variant_groups.keys(), key=lambda b: (variant_groups[b][0], b))
            kept_branch_items = variant_groups[best_branch][1]
            dropped_cnt = sum(len(v[1]) for k, v in variant_groups.items() if k != best_branch)
            stats["excluded_inter4k_derived_variant"] = dropped_cnt
            stats["selected_inter4k_variant_branch"] = best_branch
            working = sorted(kept_branch_items + unclassified, key=lambda x: (x[0], x[1]))
            print(
                f"[External Ingest][Inter4K] Detected {len(variant_groups)} resolution/FPS variant branches; "
                f"kept master branch `{best_branch}` ({len(kept_branch_items)} files) and skipped "
                f"{dropped_cnt} derived variant duplicate(s).",
                flush=True,
            )

    filtered: list[tuple[str, str, str]] = []
    for media_type, rel_path, abs_path in working:
        if include_tokens and not _matches_filter_tokens(rel_path, include_tokens):
            stats["excluded_by_include_list"] += 1
            continue
        if exclude_tokens and _matches_filter_tokens(rel_path, exclude_tokens):
            stats["excluded_by_exclude_list"] += 1
            continue
        if ds_low == "inter4k" and not include_all_splits and not include_tokens:
            clip_num = _extract_inter4k_clip_num(rel_path)
            if clip_num is not None and clip_num > _INTER4K_OFFICIAL_TRAIN_MAX_ID:
                stats["excluded_inter4k_official_holdout"] += 1
                continue
        filtered.append((media_type, rel_path, abs_path))

    if stats["excluded_inter4k_official_holdout"] > 0:
        print(
            f"[External Ingest][Inter4K] Enforced official 80/10/10 train split (1..{_INTER4K_OFFICIAL_TRAIN_MAX_ID}): "
            f"excluded {stats['excluded_inter4k_official_holdout']} held-out val/test clip(s) "
            "(pass `--include_all_splits` to override).",
            flush=True,
        )

    stats["final_sources"] = len(filtered)
    return filtered, stats


def _load_proxy_sequence(
    media_type: str,
    abs_path: str,
    resizer: ImageCropAndResize,
    default_fps: float,
    max_frames: int = 0,
) -> tuple[np.ndarray, float]:
    """
    Load proxy `240x416` RGB uint8 frames from either a `frame_dir` or `video` source.
    `max_frames <= 0` decodes the full sequence without truncation.
    """
    cap = int(max_frames) if (max_frames is not None and int(max_frames) > 0) else None
    if media_type == "frame_dir":
        files = [
            os.path.join(abs_path, f)
            for f in sorted(os.listdir(abs_path))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ]
        if cap is not None:
            files = files[:cap]
        if not files:
            return np.empty((0, 0, 0, 3), dtype=np.uint8), float(default_fps)
        arrs = []
        for fp in files:
            with Image.open(fp) as im:
                arrs.append(np.asarray(resizer(im.convert("RGB")), dtype=np.uint8))
        return np.stack(arrs, axis=0), float(default_fps)

    reader = open_ffmpeg_passthrough_reader(abs_path)
    try:
        meta = reader.get_meta_data()
        arrs = []
        reached_eof = True
        for frame in reader:
            arrs.append(np.asarray(resizer(Image.fromarray(frame).convert("RGB")), dtype=np.uint8))
            if cap is not None and len(arrs) >= cap:
                reached_eof = False
                break
        if not arrs:
            return np.empty((0, 0, 0, 3), dtype=np.uint8), float(default_fps)
        fps = resolve_video_fps(
            meta, default_fps=default_fps, num_frames=len(arrs), reached_eof=reached_eof
        )
        return np.stack(arrs, axis=0), float(fps)
    finally:
        reader.close()


def _resolve_fps_metadata(
    dataset_name: str,
    media_type: str,
    decoded_fps: float,
    capture_fps_override: Optional[float] = None,
) -> tuple[float, dict]:
    """
    Decouple container playback FPS from capture FPS so slow-motion MP4 containers
    (e.g. SportsSloMo 240fps stored as 30fps MP4) and PNG frame dirs record consistent FPS semantics.
    """
    ds_low = dataset_name.strip().lower()
    default_cap_fps = float(DATASET_DEFAULT_FPS.get(ds_low, 60.0))
    container_fps = float(decoded_fps) if media_type == "video" else None

    if capture_fps_override is not None and float(capture_fps_override) > 0.0:
        eff_fps = float(capture_fps_override)
        fps_source = "cli_capture_fps"
    elif media_type == "frame_dir":
        eff_fps = default_cap_fps
        fps_source = "dataset_default_capture_fps"
    elif ds_low in SLOWMO_CONTAINER_DATASETS and decoded_fps < 45.0:
        eff_fps = default_cap_fps
        fps_source = "dataset_capture_fps_slowmo_container"
    else:
        eff_fps = float(decoded_fps)
        fps_source = "container_metadata"

    return eff_fps, {
        "container_fps": container_fps,
        "capture_fps": eff_fps,
        "fps_source": fps_source,
    }


def _build_record_identity(
    dataset_name: str,
    media_type: str,
    rel_path: str,
    abs_root: str,
    w_start: int,
    w_end: int,
    sample_stride: int,
) -> tuple[str, str]:
    """
    Build collision-free `(clip_id, source_video_id)`:
      - For `frame_dir`, NEVER strip dotted suffixes via `os.path.splitext` (fixes X-TRAIN
        `002/occ008.320` vs `002/occ008.322` collisions).
      - When `rel_path == "."` (single leaf dir as `data_root`), keep `record.path = "."`
        while using `os.path.basename(abs_root)` for human-readable IDs.
      - For `inter4k` numeric clips, canonicalize `source_video_id` to `inter4k::<num>` so
        cross-directory resolution variants cannot bypass `max_windows_per_video`.
    """
    norm_rel = rel_path.replace("\\", "/")
    ds_low = dataset_name.strip().lower()
    if media_type == "frame_dir":
        id_stem = os.path.basename(abs_root) if norm_rel == "." else norm_rel
        src_vid_id = f"{dataset_name}::{id_stem}"
    else:
        id_stem = os.path.splitext(norm_rel)[0]
        if ds_low == "inter4k":
            clip_num = _extract_inter4k_clip_num(norm_rel)
            src_vid_id = f"{dataset_name}::{clip_num}" if clip_num is not None else f"{dataset_name}::{norm_rel}"
        else:
            src_vid_id = f"{dataset_name}::{norm_rel}"
    cid = f"{dataset_name}/{id_stem}_s{w_start:05d}_e{w_end:05d}_st{sample_stride}"
    return cid, src_vid_id


def _new_stride_stats_dict(strides: list[int]) -> dict[str, dict[str, int]]:
    return {
        str(st): {
            "length_eligible_sources": 0,
            "candidate_windows": 0,
            "dhash_blocked": 0,
            "stage1_passed": 0,
            "selected": 0,
        }
        for st in strides
    }


def _score_single_source(
    media_type: str,
    rel_path: str,
    abs_path: str,
    abs_root: str,
    dataset_name: str,
    resizer: ImageCropAndResize,
    motion_scorer: VFIMotionComplexityScorer,
    bench_u64: np.ndarray,
    num_frames: int,
    vfi_stride: int,
    strides: list[int],
    max_windows_per_source: int,
    window_step: int,
    gates: CurationGateConfig,
    min_fps_for_video: float,
    max_frames: int,
    capture_fps: Optional[float],
    source_counters: Counter,
    gate_reject_counts: Counter,
    per_stride_stats: dict[str, dict[str, int]],
) -> list[CuratedWindowRecord]:
    default_fps = float(DATASET_DEFAULT_FPS.get(dataset_name.strip().lower(), 60.0))
    try:
        proxy_seq, decoded_fps = _load_proxy_sequence(
            media_type, abs_path, resizer, default_fps=default_fps, max_frames=max_frames
        )
    except Exception:
        source_counters["decode_error"] += 1
        return []

    if media_type == "video" and min_fps_for_video > 0.0 and decoded_fps > 0.0 and decoded_fps < min_fps_for_video:
        source_counters["skipped_low_fps"] += 1
        return []

    if len(proxy_seq) < num_frames:
        source_counters["skipped_too_short"] += 1
        return []

    eff_fps, fps_extra = _resolve_fps_metadata(
        dataset_name=dataset_name,
        media_type=media_type,
        decoded_fps=decoded_fps,
        capture_fps_override=capture_fps,
    )

    seg_device = str(motion_scorer.device) if motion_scorer.device.type == "cuda" else "cpu"
    shots, _ = segment_single_shots(proxy_seq, min_segment_len=num_frames, device=seg_device, assume_255=True)
    if not shots:
        source_counters["skipped_no_valid_shot"] += 1
        return []

    frame_hit_mask = compute_sequence_benchmark_hit_mask(proxy_seq, bench_u64) if bench_u64.size > 0 else None
    source_counters["decoded_ok"] += 1

    max_shot_len = max(s_end - s_start for s_start, s_end in shots)
    for st in strides:
        span = (num_frames - 1) * st + 1
        if max_shot_len >= span:
            per_stride_stats[str(st)]["length_eligible_sources"] += 1

    s1_device = str(motion_scorer.device) if motion_scorer.device.type == "cuda" else "cpu"
    source_cands: list[CuratedWindowRecord] = []

    for s_start, s_end in shots:
        seg_len = s_end - s_start
        for st in strides:
            span = (num_frames - 1) * st + 1
            if seg_len < span:
                continue
            st_key = str(st)
            for w_start in range(s_start, s_end - span + 1, max(16, window_step * st)):
                per_stride_stats[st_key]["candidate_windows"] += 1
                w_end = int(w_start + span - 1)

                # Continuous span check `[w_start, w_start + span)` blocks any temporal overlap with
                # benchmark clips regardless of stride parity or frame shift.
                if frame_hit_mask is not None and bool(frame_hit_mask[w_start : w_start + span].any()):
                    per_stride_stats[st_key]["dhash_blocked"] += 1
                    gate_reject_counts["benchmark_dhash_overlap"] += 1
                    continue

                win = proxy_seq[w_start : w_start + span : st]
                # Stage 1 hard gates BEFORE Stage 2 optical flow (2-4x speedup + exact rejection stats)
                s1_metrics = {
                    **compute_temporal_integrity_metrics(
                        win, dup_pixel_diff_thresh=gates.dup_pixel_diff_thresh, device=s1_device
                    ),
                    **compute_spatial_cleanliness_metrics(win, vfi_stride=vfi_stride, device=s1_device, assume_255=True),
                    **compute_linear_interp_gain(win, vfi_stride=vfi_stride, device=s1_device, assume_255=True),
                    "aesthetic_score": 5.5,
                }
                passed, reject_reason = passes_hard_quality_gates(s1_metrics, gates)
                if not passed:
                    gate_reject_counts[reject_reason or "stage1_failed"] += 1
                    continue

                per_stride_stats[st_key]["stage1_passed"] += 1
                flow_metrics = motion_scorer.score_window(win, vfi_stride=vfi_stride, assume_255=True)
                full_m = {**s1_metrics, **flow_metrics}
                q_score = float(compute_composite_vfi_score(full_m))
                bucket = assign_motion_bucket(full_m["flow_p95_480p"])

                cid, src_vid_id = _build_record_identity(
                    dataset_name=dataset_name,
                    media_type=media_type,
                    rel_path=rel_path,
                    abs_root=abs_root,
                    w_start=int(w_start),
                    w_end=w_end,
                    sample_stride=int(st),
                )
                source_cands.append(
                    CuratedWindowRecord(
                        clip_id=cid,
                        source_dataset=dataset_name,
                        path=rel_path,
                        start_frame=int(w_start),
                        end_frame=w_end,
                        sample_stride=int(st),
                        num_frames=num_frames,
                        media_type=media_type,
                        source_video_id=src_vid_id,
                        fps=float(eff_fps),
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
                        aesthetic_score=5.5,
                        vfi_quality_score=q_score,
                        motion_bucket=str(bucket),
                        flow_backend=motion_scorer.backend,
                        extra=dict(fps_extra),
                    )
                )

    source_cands.sort(key=lambda r: (r.vfi_quality_score, r.flow_residual_p95, r.clip_id), reverse=True)
    chosen: list[CuratedWindowRecord] = []
    for c in source_cands:
        overlaps = any(
            c.sample_stride == p.sample_stride
            and not (c.end_frame < p.start_frame or c.start_frame > p.end_frame)
            for p in chosen
        )
        if not overlaps:
            chosen.append(c)
            per_stride_stats[str(c.sample_stride)]["selected"] += 1
            if len(chosen) >= max_windows_per_source:
                break
    return chosen


def _record_identity_tuple(rec: CuratedWindowRecord) -> tuple:
    return (
        rec.source_dataset,
        rec.path.replace("\\", "/"),
        int(rec.start_frame),
        int(rec.end_frame),
        int(rec.sample_stride),
        rec.media_type,
    )


def _merge_rank_ingest_outputs(
    work_dir: str,
    world_size: int,
    strides: list[int],
    resume: bool = False,
) -> tuple[list[CuratedWindowRecord], dict]:
    merged_by_id: dict[str, CuratedWindowRecord] = {}
    corrupted_lines = 0

    if resume:
        score_files = sorted(
            os.path.join(work_dir, fn)
            for fn in os.listdir(work_dir)
            if fn.startswith("scores_rank") and fn.endswith(".jsonl")
        )
        stats_files = sorted(
            os.path.join(work_dir, fn)
            for fn in os.listdir(work_dir)
            if fn.startswith("stats_rank") and fn.endswith(".json")
        )
    else:
        score_files = [
            os.path.join(work_dir, f"scores_rank{r_idx:02d}.jsonl")
            for r_idx in range(world_size)
            if os.path.isfile(os.path.join(work_dir, f"scores_rank{r_idx:02d}.jsonl"))
        ]
        stats_files = [
            os.path.join(work_dir, f"stats_rank{r_idx:02d}.json")
            for r_idx in range(world_size)
            if os.path.isfile(os.path.join(work_dir, f"stats_rank{r_idx:02d}.json"))
        ]

    for sf in score_files:
        with open(sf, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    raw = json.loads(ln)
                    rec = CuratedWindowRecord.from_dict(raw)
                except Exception:
                    corrupted_lines += 1
                    continue
                if rec.clip_id in merged_by_id:
                    prev = merged_by_id[rec.clip_id]
                    if _record_identity_tuple(prev) != _record_identity_tuple(rec):
                        raise ValueError(
                            f"Duplicate `clip_id` collision detected during rank merge: `{rec.clip_id}` "
                            f"points to both {_record_identity_tuple(prev)} and {_record_identity_tuple(rec)}."
                        )
                    continue
                merged_by_id[rec.clip_id] = rec

    merged_records = [merged_by_id[cid] for cid in sorted(merged_by_id.keys())]

    agg_source_counters = Counter()
    agg_gate_rejects = Counter()
    agg_per_stride = _new_stride_stats_dict(strides)
    for st_path in stats_files:
        with open(st_path, "r", encoding="utf-8") as f:
            st_data = json.load(f)
        for k, v in (st_data.get("source_counters") or {}).items():
            agg_source_counters[k] += int(v)
        for k, v in (st_data.get("gate_reject_counts") or {}).items():
            agg_gate_rejects[k] += int(v)
        for st_k, d in (st_data.get("per_stride_stats") or {}).items():
            if st_k not in agg_per_stride:
                agg_per_stride[st_k] = {mk: 0 for mk in d}
            for mk, mv in d.items():
                agg_per_stride[st_k][mk] = agg_per_stride[st_k].get(mk, 0) + int(mv)

    if corrupted_lines > 0:
        print(f"[External Ingest][Merge][WARN] Skipped {corrupted_lines} malformed line(s) from interrupted rank files.", flush=True)

    return merged_records, {
        "source_counters": dict(agg_source_counters),
        "gate_reject_counts": dict(agg_gate_rejects),
        "per_stride_stats": agg_per_stride,
        "corrupted_rank_lines": corrupted_lines,
    }


def _atomic_write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _load_completed_source_keys(work_dir: str) -> set[str]:
    done: set[str] = set()
    if not os.path.isdir(work_dir):
        return done
    for fn in sorted(os.listdir(work_dir)):
        if fn.startswith("processed_rank") and fn.endswith(".txt"):
            fp = os.path.join(work_dir, fn)
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    for ln in f:
                        key = ln.strip()
                        if key:
                            done.add(key)
            except Exception:
                continue
    return done


def _wait_for_benchmark_cache_from_rank0(
    cache_npz: str,
    report_json: str,
    error_json: str,
    timeout_sec: float = 3600.0,
) -> tuple[np.ndarray, dict]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        if os.path.isfile(error_json):
            with open(error_json, "r", encoding="utf-8") as f:
                err_payload = json.load(f)
            raise RuntimeError(f"Rank 0 failed building benchmark dHash index: {err_payload.get('error')}")
        if os.path.isfile(cache_npz) and os.path.isfile(report_json):
            with np.load(cache_npz) as z:
                arr = np.ascontiguousarray(z["hashes"], dtype=np.uint64)
            with open(report_json, "r", encoding="utf-8") as f:
                rep = json.load(f)
            return arr, rep
        time.sleep(0.5)
    raise TimeoutError(
        f"Timed out after {timeout_sec:.0f}s waiting for Rank 0 benchmark dHash cache `{cache_npz}`. "
        f"Check Rank 0 logs or disable optional dHash anti-leakage (omit `--benchmark_manifest_dir` / set `ENABLE_BENCHMARK_DHASH=0`)."
    )


def _wait_for_all_ranks_done(
    work_dir: str,
    world_size: int,
    run_id: str,
    timeout_sec: float,
) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        all_ok = True
        for r_idx in range(world_size):
            done_path = os.path.join(work_dir, f".rank_done_{r_idx:02d}.json")
            if not os.path.isfile(done_path):
                all_ok = False
                continue
            try:
                with open(done_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                all_ok = False
                continue
            if meta.get("run_id") != run_id:
                all_ok = False
                continue
            if meta.get("status") != "ok":
                raise RuntimeError(
                    f"Worker rank {r_idx} failed during multi-GPU ingest: {meta.get('error', 'unknown error')}"
                )
        if all_ok:
            return
        time.sleep(1.0)
    raise TimeoutError(f"Timed out after {timeout_sec:.0f}s waiting for all {world_size} ingest ranks to finish.")


def _balance_sources_for_sharding(sources: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """
    Sort largest files first so stride-sharding (`sources[rank::world_size]`) distributes heavy
    long videos evenly across all GPU ranks.
    """
    def _sort_key(item: tuple[str, str, str]) -> tuple[int, str, str]:
        media_type, rel_path, abs_path = item
        sz = 0
        if media_type == "video":
            try:
                sz = int(os.path.getsize(abs_path))
            except OSError:
                sz = 0
        return (-sz, media_type, rel_path)

    return sorted(sources, key=_sort_key)


def _format_ingest_summary_text(summary: dict) -> str:
    lines = [
        f"[External Ingest Summary] dataset=`{summary['dataset_name']}` | "
        f"saved={summary['total_selected_windows']} windows -> `{summary['output_jsonl']}`",
        f"  Sources: discovered={summary['discovery']['raw_discovered']} -> "
        f"after_split_filter={summary['discovery']['final_sources']} | "
        f"counters={summary['source_counters']}",
        f"  Buckets: {summary['motion_bucket_counts']}",
        "  Per-Stride Breakdown:",
    ]
    for st_k, d in summary["per_stride_stats"].items():
        lines.append(
            f"    stride={st_k}: eligible_sources={d['length_eligible_sources']}, "
            f"candidates={d['candidate_windows']}, dhash_blocked={d['dhash_blocked']}, "
            f"stage1_passed={d['stage1_passed']}, selected={d['selected']}"
        )
    if summary["gate_reject_counts"]:
        top_rej = sorted(summary["gate_reject_counts"].items(), key=lambda kv: kv[1], reverse=True)[:8]
        lines.append(f"  Gate Rejections: {dict(top_rej)}")
    return "\n".join(lines)


def _summary_path_for_output(output_jsonl: str) -> str:
    stem, _ = os.path.splitext(os.path.abspath(output_jsonl))
    return f"{stem}_ingest_summary.json"


def ingest_and_score_external_dataset(
    data_root: str,
    dataset_name: str,
    output_jsonl: str,
    motion_scorer: VFIMotionComplexityScorer,
    num_frames: int = 65,
    vfi_stride: int = 4,
    sample_strides: Optional[list[int]] = None,
    max_windows_per_source: int = 8,
    window_step: int = 32,
    gates: CurationGateConfig = CurationGateConfig(),
    benchmark_manifest_dir: Optional[str] = None,
    benchmark_dhash_cache: Optional[str] = None,
    benchmark_dhash_workers: int = 8,
    min_fps_for_video: Optional[float] = None,
    max_frames: int = 0,
    capture_fps: Optional[float] = None,
    include_list_path: Optional[str] = None,
    exclude_list_path: Optional[str] = None,
    include_all_splits: bool = False,
    strict_benchmark_index: bool = False,
    allow_empty_output: bool = True,
    resume: bool = False,
    work_dir: Optional[str] = None,
    rank: int = 0,
    world_size: int = 1,
    run_id: Optional[str] = None,
    dist_timeout_hours: float = 24.0,
) -> list[CuratedWindowRecord]:
    """
    Scan an external HFR or self-collected dataset, enforce split isolation + full-GT-frame
    vectorized 64-bit dHash anti-leakage, expand multi-stride windows, apply Stage-1 hard gates
    before Stage-2 SEA-RAFT scoring, and save curated JSONL + audit summary.

    Supports both single-GPU execution and lock-free `torchrun` multi-GPU sharding + `--resume`.
    """
    if num_frames < vfi_stride + 1 or (num_frames - 1) % vfi_stride != 0:
        raise ValueError(
            f"`num_frames` ({num_frames}) must be >= vfi_stride + 1 and satisfy `(num_frames - 1) % {vfi_stride} == 0`."
        )

    ds_low = dataset_name.strip().lower()
    strides = list(sample_strides) if sample_strides else list(DATASET_DEFAULT_STRIDES.get(ds_low, (1, 2)))
    eff_min_fps = (
        float(min_fps_for_video)
        if min_fps_for_video is not None
        else float(DATASET_DEFAULT_MIN_VIDEO_FPS.get(ds_low, 45.0))
    )
    abs_root = os.path.abspath(data_root)
    resizer = ImageCropAndResize(height=240, width=416, height_division_factor=8, width_division_factor=8)

    use_sharded_state = (world_size > 1) or bool(resume) or bool(work_dir)
    te_run_id = os.environ.get("TORCHELASTIC_RUN_ID", "").strip()
    if te_run_id.lower() in ("", "none"):
        te_run_id = ""
    resolved_run_id = (
        run_id
        or os.environ.get("INGEST_RUN_ID")
        or te_run_id
        or (f"ppid_{os.getppid()}_{os.environ.get('MASTER_PORT', '0')}" if world_size > 1 else f"{int(time.time())}_{os.getpid()}")
    )
    resolved_work_dir = None
    if use_sharded_state:
        if work_dir:
            resolved_work_dir = os.path.abspath(work_dir)
        else:
            out_dir = os.path.dirname(os.path.abspath(output_jsonl))
            out_stem = os.path.splitext(os.path.basename(output_jsonl))[0]
            resolved_work_dir = os.path.join(out_dir, f".ingest_work_{out_stem}")
        os.makedirs(resolved_work_dir, exist_ok=True)

    # Benchmark anti-leakage index (optional; shared via persistent cache + Rank-0 handoff to avoid redundant I/O)
    if benchmark_manifest_dir and str(benchmark_manifest_dir).strip():
        if world_size > 1 and resolved_work_dir is not None:
            cache_npz = os.path.join(resolved_work_dir, f"benchmark_dhashes_{resolved_run_id}.npz")
            rep_json = os.path.join(resolved_work_dir, f"benchmark_report_{resolved_run_id}.json")
            err_json = os.path.join(resolved_work_dir, f"benchmark_error_{resolved_run_id}.json")
            if rank == 0:
                try:
                    bench_u64, bench_report = build_benchmark_dhash_index(
                        benchmark_manifest_dir,
                        resizer=resizer,
                        strict=strict_benchmark_index,
                        cache_path=benchmark_dhash_cache,
                        num_workers=benchmark_dhash_workers,
                    )
                    tmp_npz = cache_npz + f".tmp.{os.getpid()}.npz"
                    np.savez(tmp_npz, hashes=bench_u64)
                    os.replace(tmp_npz, cache_npz)
                    _atomic_write_json(rep_json, bench_report)
                except Exception as e:
                    _atomic_write_json(err_json, {"error": str(e)})
                    raise
            else:
                bench_u64, bench_report = _wait_for_benchmark_cache_from_rank0(cache_npz, rep_json, err_json)
        else:
            bench_u64, bench_report = build_benchmark_dhash_index(
                benchmark_manifest_dir,
                resizer=resizer,
                strict=strict_benchmark_index,
                cache_path=benchmark_dhash_cache,
                num_workers=benchmark_dhash_workers,
            )
    else:
        bench_u64 = np.empty((0,), dtype=np.uint64)
        bench_report = {"enabled": False}
        if rank == 0:
            print(
                "[Benchmark Anti-Leakage] Disabled (optional `--benchmark_manifest_dir` not set).",
                flush=True,
            )

    raw_sources = _discover_sources(abs_root, min_frames=num_frames)
    sources, discovery_stats = _filter_discovered_sources(
        raw_sources,
        dataset_name=dataset_name,
        include_list_path=include_list_path,
        exclude_list_path=exclude_list_path,
        include_all_splits=include_all_splits,
    )

    if ds_low == "sportsslomo" and not include_list_path and rank == 0:
        print(
            "[External Ingest][Notice] Ingesting `sportsslomo` without an official split `--include_list` "
            "(full corpus mode). Models trained on this manifest must NOT report SportsSloMo test benchmark metrics.",
            flush=True,
        )
    if ds_low in ("bvi_hfr", "bvi_vfi") and rank == 0:
        print(
            f"[External Ingest][Notice] Ingesting `{ds_low}` into training pool. "
            "Models trained on this manifest must NOT report test benchmark metrics on BVI-HFR / BVI-VFI / UVG.",
            flush=True,
        )

    source_counters: Counter = Counter()
    gate_reject_counts: Counter = Counter()
    per_stride_stats = _new_stride_stats_dict(strides)

    if not use_sharded_state:
        all_records: list[CuratedWindowRecord] = []
        for media_type, rel_path, abs_path in tqdm(sources, desc=f"Ingesting {dataset_name}"):
            chosen = _score_single_source(
                media_type=media_type,
                rel_path=rel_path,
                abs_path=abs_path,
                abs_root=abs_root,
                dataset_name=dataset_name,
                resizer=resizer,
                motion_scorer=motion_scorer,
                bench_u64=bench_u64,
                num_frames=num_frames,
                vfi_stride=vfi_stride,
                strides=strides,
                max_windows_per_source=max_windows_per_source,
                window_step=window_step,
                gates=gates,
                min_fps_for_video=eff_min_fps,
                max_frames=max_frames,
                capture_fps=capture_fps,
                source_counters=source_counters,
                gate_reject_counts=gate_reject_counts,
                per_stride_stats=per_stride_stats,
            )
            all_records.extend(chosen)

        # Verify unique clip_id integrity
        seen_ids: dict[str, tuple] = {}
        for rec in all_records:
            ident = _record_identity_tuple(rec)
            if rec.clip_id in seen_ids and seen_ids[rec.clip_id] != ident:
                raise ValueError(
                    f"Duplicate `clip_id` collision detected: `{rec.clip_id}` -> {seen_ids[rec.clip_id]} vs {ident}"
                )
            seen_ids[rec.clip_id] = ident

        bucket_counts = {b: 0 for b in MOTION_BUCKETS}
        for rec in all_records:
            bucket_counts[rec.motion_bucket] = bucket_counts.get(rec.motion_bucket, 0) + 1

        summary = {
            "dataset_name": dataset_name,
            "data_root": abs_root,
            "output_jsonl": os.path.abspath(output_jsonl),
            "num_frames": num_frames,
            "vfi_stride": vfi_stride,
            "sample_strides": strides,
            "min_fps_for_video": eff_min_fps,
            "max_frames": max_frames,
            "world_size": 1,
            "discovery": discovery_stats,
            "benchmark_index_report": bench_report,
            "source_counters": dict(source_counters),
            "gate_reject_counts": dict(gate_reject_counts),
            "per_stride_stats": per_stride_stats,
            "motion_bucket_counts": bucket_counts,
            "total_selected_windows": len(all_records),
        }
        summary_path = _summary_path_for_output(output_jsonl)
        _atomic_write_json(summary_path, summary)
        print(_format_ingest_summary_text(summary), flush=True)

        if len(all_records) == 0 and not allow_empty_output:
            raise RuntimeError(
                f"Ingesting `{dataset_name}` from `{abs_root}` produced 0 valid {num_frames}-frame windows! "
                f"See `{summary_path}` for breakdown (discovery={discovery_stats}, "
                f"source_counters={dict(source_counters)}, gate_rejects={dict(gate_reject_counts)}). "
                "Pass `--allow_empty_output` to allow empty manifests."
            )

        save_window_records_jsonl(all_records, output_jsonl)
        return all_records

    # Sharded multi-GPU and/or resumable execution path (lock-free, zero NCCL)
    assert resolved_work_dir is not None
    rank_scores_path = os.path.join(resolved_work_dir, f"scores_rank{rank:02d}.jsonl")
    rank_proc_path = os.path.join(resolved_work_dir, f"processed_rank{rank:02d}.txt")
    rank_stats_path = os.path.join(resolved_work_dir, f"stats_rank{rank:02d}.json")
    rank_done_path = os.path.join(resolved_work_dir, f".rank_done_{rank:02d}.json")

    if not resume:
        for p_clean in (rank_scores_path, rank_proc_path, rank_stats_path):
            if os.path.isfile(p_clean):
                os.remove(p_clean)
        completed_keys: set[str] = set()
    else:
        completed_keys = _load_completed_source_keys(resolved_work_dir)
        # Preserve prior rank stats if resuming same rank
        if os.path.isfile(rank_stats_path):
            try:
                with open(rank_stats_path, "r", encoding="utf-8") as f:
                    prev_st = json.load(f)
                for k, v in (prev_st.get("source_counters") or {}).items():
                    source_counters[k] += int(v)
                for k, v in (prev_st.get("gate_reject_counts") or {}).items():
                    gate_reject_counts[k] += int(v)
                for st_k, d in (prev_st.get("per_stride_stats") or {}).items():
                    if st_k in per_stride_stats:
                        for mk, mv in d.items():
                            per_stride_stats[st_k][mk] = per_stride_stats[st_k].get(mk, 0) + int(mv)
            except Exception:
                pass

    balanced = _balance_sources_for_sharding(sources) if world_size > 1 else sources
    my_sources = balanced[rank::world_size]
    pending_sources = [
        item for item in my_sources if f"{item[0]}::{item[1]}" not in completed_keys
    ]
    skipped_resume = len(my_sources) - len(pending_sources)
    if skipped_resume > 0:
        print(
            f"[External Ingest][Rank {rank}/{world_size}] Resume mode: skipping {skipped_resume} already-completed "
            f"source(s); {len(pending_sources)} remaining.",
            flush=True,
        )

    try:
        mode = "a" if resume else "w"
        with (
            open(rank_scores_path, mode, encoding="utf-8") as f_sc,
            open(rank_proc_path, mode, encoding="utf-8") as f_pr,
        ):
            pbar = tqdm(
                pending_sources,
                desc=f"Ingesting {dataset_name} [R{rank}/{world_size}]",
                disable=(rank != 0),
            )
            for media_type, rel_path, abs_path in pbar:
                chosen = _score_single_source(
                    media_type=media_type,
                    rel_path=rel_path,
                    abs_path=abs_path,
                    abs_root=abs_root,
                    dataset_name=dataset_name,
                    resizer=resizer,
                    motion_scorer=motion_scorer,
                    bench_u64=bench_u64,
                    num_frames=num_frames,
                    vfi_stride=vfi_stride,
                    strides=strides,
                    max_windows_per_source=max_windows_per_source,
                    window_step=window_step,
                    gates=gates,
                    min_fps_for_video=eff_min_fps,
                    max_frames=max_frames,
                    capture_fps=capture_fps,
                    source_counters=source_counters,
                    gate_reject_counts=gate_reject_counts,
                    per_stride_stats=per_stride_stats,
                )
                for rec in chosen:
                    f_sc.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                f_sc.flush()
                f_pr.write(f"{media_type}::{rel_path}\n")
                f_pr.flush()

        _atomic_write_json(
            rank_stats_path,
            {
                "rank": rank,
                "world_size": world_size,
                "source_counters": dict(source_counters),
                "gate_reject_counts": dict(gate_reject_counts),
                "per_stride_stats": per_stride_stats,
            },
        )
        _atomic_write_json(
            rank_done_path,
            {
                "run_id": resolved_run_id,
                "rank": rank,
                "world_size": world_size,
                "status": "ok",
                "finished_at": time.time(),
            },
        )
    except Exception as e:
        _atomic_write_json(
            rank_done_path,
            {
                "run_id": resolved_run_id,
                "rank": rank,
                "world_size": world_size,
                "status": "error",
                "error": str(e),
            },
        )
        raise

    if rank != 0:
        return []

    if world_size > 1:
        _wait_for_all_ranks_done(
            resolved_work_dir,
            world_size=world_size,
            run_id=resolved_run_id,
            timeout_sec=max(60.0, float(dist_timeout_hours) * 3600.0),
        )

    merged_records, merge_stats = _merge_rank_ingest_outputs(
        resolved_work_dir, world_size=world_size, strides=strides, resume=resume
    )
    bucket_counts = {b: 0 for b in MOTION_BUCKETS}
    for rec in merged_records:
        bucket_counts[rec.motion_bucket] = bucket_counts.get(rec.motion_bucket, 0) + 1

    summary = {
        "dataset_name": dataset_name,
        "data_root": abs_root,
        "output_jsonl": os.path.abspath(output_jsonl),
        "work_dir": resolved_work_dir,
        "num_frames": num_frames,
        "vfi_stride": vfi_stride,
        "sample_strides": strides,
        "min_fps_for_video": eff_min_fps,
        "max_frames": max_frames,
        "world_size": world_size,
        "resume": bool(resume),
        "discovery": discovery_stats,
        "benchmark_index_report": bench_report,
        "source_counters": merge_stats["source_counters"],
        "gate_reject_counts": merge_stats["gate_reject_counts"],
        "per_stride_stats": merge_stats["per_stride_stats"],
        "motion_bucket_counts": bucket_counts,
        "total_selected_windows": len(merged_records),
    }
    summary_path = _summary_path_for_output(output_jsonl)
    _atomic_write_json(summary_path, summary)
    print(_format_ingest_summary_text(summary), flush=True)

    if len(merged_records) == 0 and not allow_empty_output:
        raise RuntimeError(
            f"Ingesting `{dataset_name}` from `{abs_root}` produced 0 valid {num_frames}-frame windows! "
            f"See `{summary_path}` for breakdown (discovery={discovery_stats}, "
            f"source_counters={merge_stats['source_counters']}, gate_rejects={merge_stats['gate_reject_counts']}). "
            "Pass `--allow_empty_output` to allow empty manifests."
        )

    save_window_records_jsonl(merged_records, output_jsonl)
    return merged_records


def _resolve_dist_rank_world() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Ingest & score external high-frame-rate datasets (Inter4K, X-TRAIN, SportsSloMo, "
            "Adobe240fps, BVI-HFR, BVI-VFI, custom HFR) with full-GT-frame dHash anti-leakage and optional "
            "lock-free `torchrun` multi-GPU sharding + resume."
        )
    )
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="e.g. `inter4k`, `x4k1000fps_train`, `sportsslomo`, `adobe240fps`, `bvi_hfr`, `bvi_vfi`, `custom_hfr`",
    )
    p.add_argument("--output_jsonl", type=str, required=True)
    p.add_argument("--num_frames", type=int, default=65, help="Target GT clip length (default: 65).")
    p.add_argument("--vfi_stride", type=int, default=4, help="VFI keyframe interval (default: 4).")
    p.add_argument("--sample_strides", type=str, default=None, help="Optional comma-separated strides, e.g. `1,2,4`.")
    p.add_argument("--max_windows_per_source", type=int, default=8, help="Max non-overlapping windows kept per source file (default: 8).")
    p.add_argument("--window_step", type=int, default=32, help="Sliding window step inside each single-shot segment.")
    p.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="Max proxy frames decoded per source (`0` = full sequence without truncation; default: 0).",
    )
    p.add_argument(
        "--min_fps_for_video",
        type=float,
        default=None,
        help=(
            "Optional minimum container FPS for video files. If omitted, uses dataset-aware default "
            "(0.0 for slow-mo container datasets like `sportsslomo`/`adobe240fps`; 45.0 for `inter4k`/`custom_hfr`)."
        ),
    )
    p.add_argument(
        "--capture_fps",
        type=float,
        default=None,
        help="Optional explicit native capture FPS override recorded into `fps` and `extra.capture_fps`.",
    )

    # Split governance & anti-leakage
    p.add_argument("--include_list", type=str, default=None, help="Optional allowlist file (one relative path, filename, or stem per line).")
    p.add_argument("--exclude_list", type=str, default=None, help="Optional denylist file (one relative path, filename, or stem per line).")
    p.add_argument(
        "--include_all_splits",
        action="store_true",
        help="Disable built-in dataset holdout guards (e.g. Inter4K default `1..800` official train split).",
    )
    p.add_argument(
        "--benchmark_manifest_dir",
        type=str,
        default=None,
        help="Optional `outputs/vfi_manifests` dir for full-GT-frame 64-bit dHash anti-leakage check (omit to disable).",
    )
    p.add_argument(
        "--benchmark_dhash_cache",
        type=str,
        default=None,
        help="Optional persistent `.npz` cache path for benchmark dHashes shared across datasets/runs.",
    )
    p.add_argument(
        "--benchmark_dhash_workers",
        type=int,
        default=8,
        help="Worker threads used on Rank 0 when building the benchmark dHash index (default: 8).",
    )
    p.add_argument(
        "--strict_benchmark_index",
        action="store_true",
        help="Fail fast if any individual benchmark clip has missing media or decode errors (default: skip failed clips & print warning).",
    )
    p.add_argument(
        "--allow_empty_output",
        action="store_true",
        help="Allow writing an empty JSONL without raising an error when 0 windows survive (default: fail fast).",
    )

    # Optical flow backend
    p.add_argument("--flow_backend", choices=list(FLOW_BACKENDS), default="sea_raft")
    p.add_argument("--sea_raft_repo_dir", type=str, default=None)
    p.add_argument("--sea_raft_cfg", type=str, default=None)
    p.add_argument("--sea_raft_ckpt_path", type=str, default=None)
    p.add_argument("--sea_raft_iters", type=int, default=4)
    p.add_argument("--metric_weights_dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None, help="Device override (auto-binds `cuda:{LOCAL_RANK}` under torchrun).")

    # Multi-GPU sharding & resume
    p.add_argument("--resume", action="store_true", help="Resume from completed per-rank records in `--work_dir`.")
    p.add_argument("--work_dir", type=str, default=None, help="Shared sidecar directory for multi-GPU sharding / resume.")
    p.add_argument("--run_id", type=str, default=None, help="Shared launch token across ranks for lock-free synchronization.")
    p.add_argument("--dist_timeout_hours", type=float, default=24.0)
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size = _resolve_dist_rank_world()

    if args.device is not None:
        device_str = args.device
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device_str = f"cuda:{local_rank}"
    else:
        device_str = "cpu"

    strides = [int(x) for x in args.sample_strides.split(",") if x.strip()] if args.sample_strides else None
    scorer = VFIMotionComplexityScorer(
        backend=args.flow_backend,
        device=device_str,
        sea_raft_repo_dir=args.sea_raft_repo_dir,
        sea_raft_cfg=args.sea_raft_cfg,
        sea_raft_ckpt_path=args.sea_raft_ckpt_path,
        sea_raft_iters=args.sea_raft_iters,
        metric_weights_dir=args.metric_weights_dir,
    )
    recs = ingest_and_score_external_dataset(
        data_root=args.data_root,
        dataset_name=args.dataset_name,
        output_jsonl=args.output_jsonl,
        motion_scorer=scorer,
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        sample_strides=strides,
        max_windows_per_source=args.max_windows_per_source,
        window_step=args.window_step,
        benchmark_manifest_dir=args.benchmark_manifest_dir,
        benchmark_dhash_cache=args.benchmark_dhash_cache,
        benchmark_dhash_workers=args.benchmark_dhash_workers,
        min_fps_for_video=args.min_fps_for_video,
        max_frames=args.max_frames,
        capture_fps=args.capture_fps,
        include_list_path=args.include_list,
        exclude_list_path=args.exclude_list,
        include_all_splits=args.include_all_splits,
        strict_benchmark_index=args.strict_benchmark_index,
        allow_empty_output=args.allow_empty_output,
        resume=args.resume,
        work_dir=args.work_dir,
        rank=rank,
        world_size=world_size,
        run_id=args.run_id,
        dist_timeout_hours=args.dist_timeout_hours,
    )
    if rank == 0:
        print(f"[External Ingest] Saved {len(recs)} scored HFR windows -> `{args.output_jsonl}`.", flush=True)


if __name__ == "__main__":
    main()
