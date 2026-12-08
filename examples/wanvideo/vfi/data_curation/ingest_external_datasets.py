import argparse
import json
import os
import sys
from typing import Optional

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
    evaluate_full_window_metrics,
    passes_hard_quality_gates,
    segment_single_shots,
)
from examples.wanvideo.vfi.data_curation.schema import (
    CuratedWindowRecord,
    CurationGateConfig,
    save_window_records_jsonl,
)
from examples.wanvideo.vfi.video_io import (
    open_ffmpeg_passthrough_reader,
    read_video_indices_passthrough,
    resolve_video_fps,
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")

# Hard path token blacklist preventing accidental ingestion of public benchmark evaluation splits
BENCHMARK_PATH_BLACKLIST_TOKENS: tuple[str, ...] = (
    "/x-test/",
    "/xtest/",
    "test01_",
    "test02_",
    "test03_",
    "test04_",
    "test05_",
    "/gopro_test/",
    "/youtube_test/",
    "/snu-film/test",
)

# Default candidate temporal strides per HFR dataset family
DATASET_DEFAULT_STRIDES: dict[str, tuple[int, ...]] = {
    "x4k1000fps_train": (1, 2, 4, 8),
    "adobe240fps": (1, 2, 4),
    "gopro_train": (1, 2, 4),
    "bvi_dvc": (1, 2),
    "inter4k": (1, 2),
    "sportsslomo": (1, 2),
    "custom_hfr": (1, 2),
}

DATASET_DEFAULT_FPS: dict[str, float] = {
    "x4k1000fps_train": 1000.0,
    "adobe240fps": 240.0,
    "gopro_train": 240.0,
    "bvi_dvc": 60.0,
    "inter4k": 60.0,
    "sportsslomo": 120.0,
    "custom_hfr": 60.0,
}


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
    return (a ^ b).bit_count()


def _uniform_sample_indices(length: int, max_points: int = 5) -> list[int]:
    if length <= 0:
        return []
    if length <= max_points:
        return list(range(length))
    return sorted({int(round(i * (length - 1) / float(max_points - 1))) for i in range(max_points)})


def build_benchmark_dhash_set(
    manifest_dir: Optional[str],
    resizer: Optional[ImageCropAndResize] = None,
) -> set[int]:
    """
    Scan benchmark manifest JSON files (`outputs/vfi_manifests/*.json`) and compute 64-bit dHashes
    of representative frames (endpoints + interior quartiles) of every benchmark clip (supporting
    both `gt_frame_paths` and video-backed manifests using `source_video_path` + `gt_frame_indices`,
    e.g. OpenVidHD-Val) to guarantee zero near-duplicate data leakage.

    When `resizer` is provided, applies the exact same spatial crop/resize used for candidate
    training proxy sequences so non-16:9 videos produce aligned perceptual hashes.
    """
    hashes: set[int] = set()
    if not manifest_dir or not os.path.isdir(manifest_dir):
        return hashes

    def _hash_pil(im: Image.Image) -> int:
        rgb = im.convert("RGB")
        if resizer is not None:
            rgb = resizer(rgb)
        return compute_image_dhash64(rgb)

    for fn in sorted(os.listdir(manifest_dir)):
        if not fn.endswith(".json"):
            continue
        fpath = os.path.join(manifest_dir, fn)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for clip in data.get("clips", []):
            if not isinstance(clip, dict):
                continue
            try:
                gpaths = clip.get("gt_frame_paths") or []
                if gpaths:
                    sample_idxs = _uniform_sample_indices(len(gpaths), max_points=5)
                    for idx in sample_idxs:
                        if 0 <= idx < len(gpaths) and os.path.isfile(gpaths[idx]):
                            with Image.open(gpaths[idx]) as im:
                                hashes.add(_hash_pil(im))
                    continue

                src_video = clip.get("source_video_path")
                if src_video and os.path.isfile(src_video):
                    raw_indices = clip.get("gt_frame_indices") or []
                    if not raw_indices:
                        nf = int(clip.get("num_frames") or 0)
                        raw_indices = list(range(nf)) if nf > 0 else []
                    if raw_indices:
                        pick_pos = _uniform_sample_indices(len(raw_indices), max_points=5)
                        wanted_indices = sorted(
                            {int(raw_indices[p]) for p in pick_pos if 0 <= p < len(raw_indices)}
                        )
                        if wanted_indices:
                            frames, _ = read_video_indices_passthrough(
                                src_video,
                                wanted_indices,
                                default_fps=float(clip.get("fps") or 24.0),
                            )
                            for im in frames:
                                hashes.add(_hash_pil(im))
            except Exception:
                continue
    return hashes


def compute_sequence_benchmark_hit_mask(
    frames_uint8: np.ndarray,
    bench_hashes: set[int],
    max_hamming: int = 5,
) -> np.ndarray:
    """
    Compute a per-frame boolean mask indicating whether each frame in `frames_uint8`
    is within `max_hamming` of any 64-bit dHash in `bench_hashes`. Precomputing once per
    proxy sequence enables O(1) full-window checks that catch arbitrary temporal shifts
    (including 1-frame shifts) without redundant per-window hashing.
    """
    n_frames = int(frames_uint8.shape[0])
    hit = np.zeros(n_frames, dtype=bool)
    if not bench_hashes or n_frames == 0:
        return hit
    for idx in range(n_frames):
        h = compute_image_dhash64(frames_uint8[idx])
        for bh in bench_hashes:
            if hamming_distance64(h, bh) <= max_hamming:
                hit[idx] = True
                break
    return hit


def is_near_duplicate_of_benchmark(
    sample_frames_uint8: np.ndarray,
    bench_hashes: set[int],
    max_hamming: int = 5,
    num_samples: Optional[int] = 5,
) -> bool:
    if not bench_hashes or sample_frames_uint8.shape[0] == 0:
        return False
    n_frames = int(sample_frames_uint8.shape[0])
    if num_samples is None or int(num_samples) <= 0:
        check_ids = list(range(n_frames))
    else:
        check_ids = _uniform_sample_indices(n_frames, max_points=max(3, int(num_samples)))
    for idx in check_ids:
        h = compute_image_dhash64(sample_frames_uint8[idx])
        for bh in bench_hashes:
            if hamming_distance64(h, bh) <= max_hamming:
                return True
    return False


def _discover_sources(data_root: str, min_frames: int) -> list[tuple[str, str, str]]:
    """
    Discover both leaf frame-sequence directories (`frame_dir`) and standalone video files (`video`)
    under `data_root`, returning `(media_type, rel_path, abs_path)`.
    """
    abs_root = os.path.abspath(data_root)
    discovered: list[tuple[str, str, str]] = []
    for cur_root, dirs, files in os.walk(abs_root):
        dirs.sort()
        norm_root = cur_root.replace("\\", "/").lower() + "/"
        if any(tok in norm_root for tok in BENCHMARK_PATH_BLACKLIST_TOKENS):
            continue

        img_files = [f for f in sorted(files) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        if len(img_files) >= min_frames:
            rel = os.path.relpath(cur_root, abs_root).replace("\\", "/")
            if rel == ".":
                rel = os.path.basename(abs_root)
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


def _load_proxy_sequence(
    media_type: str,
    abs_path: str,
    resizer: ImageCropAndResize,
    default_fps: float,
    max_frames: int = 800,
) -> tuple[np.ndarray, float]:
    if media_type == "frame_dir":
        files = [
            os.path.join(abs_path, f)
            for f in sorted(os.listdir(abs_path))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        ][:max_frames]
        arrs = []
        for fp in files:
            with Image.open(fp) as im:
                arrs.append(np.asarray(resizer(im.convert("RGB")), dtype=np.uint8))
        return np.stack(arrs, axis=0), default_fps

    reader = open_ffmpeg_passthrough_reader(abs_path)
    try:
        meta = reader.get_meta_data()
        arrs = []
        reached_eof = True
        for frame in reader:
            arrs.append(np.asarray(resizer(Image.fromarray(frame).convert("RGB")), dtype=np.uint8))
            if len(arrs) >= max_frames:
                reached_eof = False
                break
        fps = resolve_video_fps(
            meta, default_fps=default_fps, num_frames=len(arrs), reached_eof=reached_eof
        )
        return np.stack(arrs, axis=0), fps
    finally:
        reader.close()


def ingest_and_score_external_dataset(
    data_root: str,
    dataset_name: str,
    output_jsonl: str,
    motion_scorer: VFIMotionComplexityScorer,
    num_frames: int = 65,
    vfi_stride: int = 4,
    sample_strides: Optional[list[int]] = None,
    max_windows_per_source: int = 3,
    window_step: int = 32,
    gates: CurationGateConfig = CurationGateConfig(),
    benchmark_manifest_dir: Optional[str] = None,
    min_fps_for_video: float = 45.0,
) -> list[CuratedWindowRecord]:
    """
    Scan an external HFR or self-collected dataset, enforce benchmark anti-leakage (path blacklist +
    64-bit perceptual dHash check), expand multi-stride windows, score with 6D VFI metrics, and save JSONL.
    """
    strides = sample_strides or list(DATASET_DEFAULT_STRIDES.get(dataset_name, (1, 2)))
    default_fps = DATASET_DEFAULT_FPS.get(dataset_name, 60.0)
    resizer = ImageCropAndResize(height=240, width=416, height_division_factor=8, width_division_factor=8)
    bench_hashes = build_benchmark_dhash_set(benchmark_manifest_dir, resizer=resizer)

    sources = _discover_sources(data_root, min_frames=num_frames)
    all_records: list[CuratedWindowRecord] = []

    for media_type, rel_path, abs_path in tqdm(sources, desc=f"Ingesting {dataset_name}"):
        try:
            proxy_seq, fps = _load_proxy_sequence(media_type, abs_path, resizer, default_fps=default_fps)
        except Exception:
            continue

        if media_type == "video" and fps > 0.0 and fps < min_fps_for_video:
            continue
        if len(proxy_seq) < num_frames:
            continue
        if is_near_duplicate_of_benchmark(proxy_seq, bench_hashes):
            continue

        shots, _ = segment_single_shots(proxy_seq, min_segment_len=num_frames, device="cpu")
        if not shots:
            continue

        frame_hit_mask = compute_sequence_benchmark_hit_mask(proxy_seq, bench_hashes) if bench_hashes else None

        source_cands: list[CuratedWindowRecord] = []
        for s_start, s_end in shots:
            seg_len = s_end - s_start
            for st in strides:
                span = (num_frames - 1) * st + 1
                if seg_len < span:
                    continue
                for w_start in range(s_start, s_end - span + 1, max(16, window_step * st)):
                    if frame_hit_mask is not None and bool(frame_hit_mask[w_start : w_start + span : st].any()):
                        continue
                    win = proxy_seq[w_start : w_start + span : st]
                    metrics = evaluate_full_window_metrics(
                        win,
                        motion_scorer=motion_scorer,
                        vfi_stride=vfi_stride,
                        aesthetic_score=5.5,
                    )
                    passed, _ = passes_hard_quality_gates(metrics, gates)  # type: ignore[arg-type]
                    if not passed:
                        continue
                    stem = os.path.splitext(rel_path)[0].replace("\\", "/")
                    cid = f"{dataset_name}/{stem}_s{w_start:05d}_e{w_start + span - 1:05d}_st{st}"
                    source_cands.append(
                        CuratedWindowRecord(
                            clip_id=cid,
                            source_dataset=dataset_name,
                            path=rel_path,
                            start_frame=int(w_start),
                            end_frame=int(w_start + span - 1),
                            sample_stride=int(st),
                            num_frames=num_frames,
                            media_type=media_type,
                            fps=float(fps),
                            cut_peak_ratio=float(metrics["cut_peak_ratio"]),
                            hist_cut_max=float(metrics["hist_cut_max"]),
                            dup_ratio=float(metrics["dup_ratio"]),
                            sharpness=float(metrics["sharpness"]),
                            blur_ratio=float(metrics["blur_ratio"]),
                            overlay_ratio=float(metrics["overlay_ratio"]),
                            letterbox_ratio=float(metrics["letterbox_ratio"]),
                            blockiness=float(metrics["blockiness"]),
                            flow_mean_480p=float(metrics["flow_mean_480p"]),
                            flow_p95_480p=float(metrics["flow_p95_480p"]),
                            flow_residual_p95=float(metrics["flow_residual_p95"]),
                            flow_nonlinearity=float(metrics["flow_nonlinearity"]),
                            flow_uncertainty=float(metrics["flow_uncertainty"]),
                            occlusion_ratio=float(metrics["occlusion_ratio"]),
                            linear_psnr=float(metrics["linear_psnr"]),
                            vfi_info_gain=float(metrics["vfi_info_gain"]),
                            aesthetic_score=5.5,
                            vfi_quality_score=float(metrics["vfi_quality_score"]),
                            motion_bucket=str(metrics["motion_bucket"]),
                            flow_backend=motion_scorer.backend,
                        )
                    )

        source_cands.sort(key=lambda r: r.vfi_quality_score, reverse=True)
        chosen: list[CuratedWindowRecord] = []
        for c in source_cands:
            # Allow distinct strides on the same high-speed sequence if motion bucket differs, otherwise avoid overlap
            overlaps = any(
                c.sample_stride == p.sample_stride
                and not (c.end_frame < p.start_frame or c.start_frame > p.end_frame)
                for p in chosen
            )
            if not overlaps:
                chosen.append(c)
                if len(chosen) >= max_windows_per_source:
                    break
        all_records.extend(chosen)

    save_window_records_jsonl(all_records, output_jsonl)
    return all_records


def parse_args():
    p = argparse.ArgumentParser(
        description="Ingest & score external high-frame-rate datasets (X-TRAIN, BVI-DVC, SportsSloMo, Inter4K, custom HFR)."
    )
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--dataset_name", type=str, required=True, help="e.g. `x4k1000fps_train`, `bvi_dvc`, `sportsslomo`, `inter4k`, `custom_hfr`")
    p.add_argument("--output_jsonl", type=str, required=True)
    p.add_argument("--sample_strides", type=str, default=None, help="Optional comma-separated strides, e.g. `1,2,4,8`.")
    p.add_argument("--max_windows_per_source", type=int, default=3)
    p.add_argument("--min_fps_for_video", type=float, default=45.0, help="Minimum FPS required when scanning MP4 files (e.g. 50/60fps self-collected).")
    p.add_argument("--benchmark_manifest_dir", type=str, default=None, help="Optional `outputs/vfi_manifests` dir for dHash anti-leakage check.")

    p.add_argument("--flow_backend", choices=list(FLOW_BACKENDS), default="sea_raft")
    p.add_argument("--sea_raft_repo_dir", type=str, default=None)
    p.add_argument("--sea_raft_cfg", type=str, default=None)
    p.add_argument("--sea_raft_ckpt_path", type=str, default=None)
    p.add_argument("--sea_raft_iters", type=int, default=4)
    p.add_argument("--metric_weights_dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    strides = [int(x) for x in args.sample_strides.split(",") if x.strip()] if args.sample_strides else None
    scorer = VFIMotionComplexityScorer(
        backend=args.flow_backend,
        device=args.device,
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
        sample_strides=strides,
        max_windows_per_source=args.max_windows_per_source,
        benchmark_manifest_dir=args.benchmark_manifest_dir,
        min_fps_for_video=args.min_fps_for_video,
    )
    print(f"[External Ingest] Saved {len(recs)} scored HFR windows -> `{args.output_jsonl}`.")


if __name__ == "__main__":
    main()
