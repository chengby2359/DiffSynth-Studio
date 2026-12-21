import argparse
import csv
import os
import random
import re
import sys
from typing import Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.manifest_schema import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    BenchmarkClipTask,
    BenchmarkManifest,
    build_uniform_positions,
)
from examples.wanvideo.vfi.video_io import (
    probe_video_info_passthrough,
    probe_video_min_frames_passthrough,
)


def _parse_int_list(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def _list_sorted_frames_in_dir(seq_dir: str) -> list[str]:
    if not os.path.isdir(seq_dir):
        return []
    files = [
        os.path.abspath(os.path.join(seq_dir, f))
        for f in sorted(os.listdir(seq_dir))
        if os.path.isfile(os.path.join(seq_dir, f)) and os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]
    return files


def _discover_leaf_frame_sequences(root_dir: str) -> list[tuple[str, list[str]]]:
    """
    Recursively discover leaf directories containing >= 2 image frames, returning `(rel_id, sorted_frame_paths)`.
    """
    abs_root = os.path.abspath(root_dir)
    sequences: list[tuple[str, list[str]]] = []
    for cur_root, dirs, _ in os.walk(abs_root):
        dirs.sort()
        frames = _list_sorted_frames_in_dir(cur_root)
        if len(frames) >= 2:
            rel = os.path.relpath(cur_root, abs_root).replace("\\", "/")
            if rel == ".":
                rel = os.path.basename(abs_root)
            sequences.append((rel, frames))
    sequences.sort(key=lambda item: item[0])
    return sequences


def _slice_sequence_for_factor(
    frames: list[str],
    interp_factor: int,
    clip_length: int,
) -> Optional[list[str]]:
    """
    If `clip_length > 0`: take the first `clip_length` frames if available (must satisfy `(clip_length - 1) % interp_factor == 0`).
    If `clip_length <= 0` (`entire` mode): take the longest prefix `k * interp_factor + 1` (require at least `interp_factor + 1`).
    """
    if clip_length > 0:
        if len(frames) < clip_length:
            return None
        if (clip_length - 1) % interp_factor != 0:
            raise ValueError(
                f"Requested clip_length={clip_length} is incompatible with interp_factor={interp_factor} "
                f"((clip_length - 1) % interp_factor != 0)."
            )
        return frames[:clip_length]

    if len(frames) < interp_factor + 1:
        return None
    valid_len = ((len(frames) - 1) // interp_factor) * interp_factor + 1
    return frames[:valid_len]


# ======================================================================================
# 1. DAVIS-2017 (`davis-seq`: 65f / 33f / entire)
# ======================================================================================
def build_davis_seq_manifests(
    data_root: str,
    output_dir: str,
    interp_factors: list[int],
    clip_lengths: list[int],
    resolution_variant: str = "auto",
    split: str = "all",
) -> list[str]:
    """
    Build sequence-centric DAVIS manifests (`65f` SpeedVFI main protocol, `33f` fast ablation, or `0` entire).
    Accepts `data_root` pointing either to `<benchmarks>/DAVIS` or directly to `JPEGImages/480p` / `Full-Resolution`.
    """
    abs_root = os.path.abspath(data_root)
    jpeg_root = abs_root
    chosen_variant = resolution_variant

    if os.path.isdir(os.path.join(abs_root, "JPEGImages")):
        cand_map = {
            "480p": os.path.join(abs_root, "JPEGImages", "480p"),
            "full": os.path.join(abs_root, "JPEGImages", "Full-Resolution"),
        }
        if resolution_variant == "auto":
            if os.path.isdir(cand_map["full"]):
                jpeg_root = cand_map["full"]
                chosen_variant = "full"
            elif os.path.isdir(cand_map["480p"]):
                jpeg_root = cand_map["480p"]
                chosen_variant = "480p"
            else:
                sub = sorted(os.listdir(os.path.join(abs_root, "JPEGImages")))
                if not sub:
                    raise FileNotFoundError(f"No subfolders under `{os.path.join(abs_root, 'JPEGImages')}`.")
                jpeg_root = os.path.join(abs_root, "JPEGImages", sub[0])
                chosen_variant = sub[0]
        else:
            target = cand_map.get(resolution_variant.lower())
            if target is None or not os.path.isdir(target):
                raise FileNotFoundError(
                    f"Requested DAVIS resolution variant `{resolution_variant}` not found under `{abs_root}`."
                )
            jpeg_root = target
            chosen_variant = resolution_variant.lower()

    allowed_names: Optional[set[str]] = None
    if split.lower() != "all":
        split_candidates = [
            os.path.join(abs_root, "ImageSets", "2017", f"{split}.txt"),
            os.path.join(os.path.dirname(os.path.dirname(jpeg_root)), "ImageSets", "2017", f"{split}.txt"),
        ]
        split_file = next((p for p in split_candidates if os.path.isfile(p)), None)
        if split_file is None:
            raise FileNotFoundError(
                f"Could not locate DAVIS split file `{split}.txt` under `{abs_root}/ImageSets/2017/`. "
                f"Use `--split all` to include all available sequences."
            )
        with open(split_file, "r", encoding="utf-8") as f:
            allowed_names = {line.strip() for line in f if line.strip()}

    raw_seqs = _discover_leaf_frame_sequences(jpeg_root)
    if allowed_names is not None:
        raw_seqs = [(rel, frames) for rel, frames in raw_seqs if os.path.basename(rel) in allowed_names]
    if not raw_seqs:
        raise ValueError(f"No valid DAVIS frame sequences discovered under `{jpeg_root}` (split={split}).")

    saved_paths: list[str] = []
    for clip_len in clip_lengths:
        len_tag = f"{clip_len}f" if clip_len > 0 else "entire"
        for factor in interp_factors:
            clips: list[BenchmarkClipTask] = []
            for rel, frames in raw_seqs:
                sliced = _slice_sequence_for_factor(frames, interp_factor=factor, clip_length=clip_len)
                if sliced is None:
                    continue
                key_pos, interp_pos = build_uniform_positions(len(sliced), factor)
                clips.append(
                    BenchmarkClipTask(
                        clip_id=f"{rel}_{len_tag}_{factor}x",
                        dataset="davis_seq",
                        subset=f"{split}_{chosen_variant}_{len_tag}_{factor}x",
                        interp_factor=factor,
                        num_frames=len(sliced),
                        keyframe_positions=key_pos,
                        interp_positions=interp_pos,
                        gt_frame_paths=sliced,
                        fps=24.0,
                        metadata={"sequence": rel, "variant": chosen_variant, "split": split},
                    )
                )
            if not clips:
                print(f"[Manifest] Warning: 0 DAVIS sequences matched clip_length={clip_len}, factor={factor}x.")
                continue
            m_name = f"davis_{split}_{chosen_variant}_{len_tag}_{factor}x"
            manifest = BenchmarkManifest(
                name=m_name,
                dataset="davis_seq",
                subset=f"{split}_{chosen_variant}_{len_tag}_{factor}x",
                interp_factor=factor,
                clips=clips,
                description=f"DAVIS-2017 ({split}, {chosen_variant}) {len_tag} {factor}x sequence VFI benchmark ({len(clips)} clips).",
            )
            out_path = manifest.save(os.path.join(output_dir, f"{m_name}.json"))
            print(f"[Manifest] Saved `{out_path}` ({len(clips)} clips, hash={manifest.manifest_hash}).")
            saved_paths.append(out_path)
    return saved_paths


# ======================================================================================
# 2. SNU-FILM Entire (`snu-film-entire`: full 240fps sequences or 65f clips @ 4x/8x/16x)
# ======================================================================================
def build_snu_film_entire_manifests(
    data_root: str,
    output_dir: str,
    interp_factors: list[int],
    clip_lengths: list[int],
) -> list[str]:
    """
    Build video-centric `SNU-FILM-Entire` manifests (following LDF-VFI CVPR'26) over `GOPRO_test` + `YouTube_test`.
    """
    abs_root = os.path.abspath(data_root)
    test_root = os.path.join(abs_root, "test") if os.path.isdir(os.path.join(abs_root, "test")) else abs_root
    raw_seqs = _discover_leaf_frame_sequences(test_root)
    if not raw_seqs:
        raise ValueError(f"No SNU-FILM frame sequences found under `{test_root}`.")

    saved_paths: list[str] = []
    for clip_len in clip_lengths:
        len_tag = f"{clip_len}f" if clip_len > 0 else "entire"
        for factor in interp_factors:
            clips: list[BenchmarkClipTask] = []
            for rel, frames in raw_seqs:
                sliced = _slice_sequence_for_factor(frames, interp_factor=factor, clip_length=clip_len)
                if sliced is None:
                    continue
                key_pos, interp_pos = build_uniform_positions(len(sliced), factor)
                clips.append(
                    BenchmarkClipTask(
                        clip_id=f"{rel}_{len_tag}_{factor}x",
                        dataset="snu_film_entire",
                        subset=f"{len_tag}_{factor}x",
                        interp_factor=factor,
                        num_frames=len(sliced),
                        keyframe_positions=key_pos,
                        interp_positions=interp_pos,
                        gt_frame_paths=sliced,
                        fps=30.0,
                        metadata={"sequence": rel},
                    )
                )
            if not clips:
                continue
            m_name = f"snu_film_{len_tag}_{factor}x"
            manifest = BenchmarkManifest(
                name=m_name,
                dataset="snu_film_entire",
                subset=f"{len_tag}_{factor}x",
                interp_factor=factor,
                clips=clips,
                description=f"SNU-FILM video-centric ({len_tag}, {factor}x) benchmark ({len(clips)} sequences).",
            )
            out_path = manifest.save(os.path.join(output_dir, f"{m_name}.json"))
            print(f"[Manifest] Saved `{out_path}` ({len(clips)} clips, hash={manifest.manifest_hash}).")
            saved_paths.append(out_path)
    return saved_paths


# ======================================================================================
# 3. SNU-FILM 4-Splits (`snu-film-splits`: Easy / Medium / Hard / Extreme triplets)
# ======================================================================================
def _resolve_snu_film_entry_path(abs_root: str, raw_token: str) -> str:
    norm = raw_token.strip().replace("\\", "/").lstrip("/")
    candidates = [os.path.join(abs_root, norm)]
    for prefix in ("data/SNU-FILM/", "SNU-FILM/"):
        if norm.startswith(prefix):
            candidates.append(os.path.join(abs_root, norm[len(prefix) :]))
    idx_test = norm.find("test/")
    if idx_test >= 0:
        candidates.append(os.path.join(abs_root, norm[idx_test:]))
        if os.path.basename(abs_root).lower() == "test":
            candidates.append(os.path.join(abs_root, norm[idx_test + len("test/") :]))
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"Cannot resolve SNU-FILM frame path `{raw_token}` under `{abs_root}`.")


def build_snu_film_splits_manifests(
    data_root: str,
    output_dir: str,
    splits: list[str] = None,
) -> list[str]:
    if splits is None:
        splits = ["easy", "medium", "hard", "extreme"]
    abs_root = os.path.abspath(data_root)
    saved_paths: list[str] = []

    for sp in splits:
        sp_low = sp.lower().strip()
        txt_candidates = [
            os.path.join(abs_root, f"test-{sp_low}.txt"),
            os.path.join(abs_root, "eval_modes", f"test-{sp_low}.txt"),
        ]
        txt_path = next((p for p in txt_candidates if os.path.isfile(p)), None)
        if txt_path is None:
            raise FileNotFoundError(
                f"Missing `test-{sp_low}.txt` in `{abs_root}` or `{abs_root}/eval_modes/`."
            )
        clips: list[BenchmarkClipTask] = []
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        for idx, line in enumerate(lines):
            parts = line.split()
            if len(parts) < 3:
                continue
            triplet_paths = [_resolve_snu_film_entry_path(abs_root, tok) for tok in parts[:3]]
            seq_parent = os.path.basename(os.path.dirname(triplet_paths[1]))
            mid_stem = os.path.splitext(os.path.basename(triplet_paths[1]))[0]
            clips.append(
                BenchmarkClipTask(
                    clip_id=f"{sp_low}/{idx:04d}_{seq_parent}_{mid_stem}",
                    dataset="snu_film_splits",
                    subset=sp_low,
                    interp_factor=2,
                    num_frames=3,
                    keyframe_positions=[0, 2],
                    interp_positions=[1],
                    gt_frame_paths=triplet_paths,
                    fps=30.0,
                    metadata={"split": sp_low, "triplet_index": idx},
                )
            )
        m_name = f"snu_film_split_{sp_low}_2x"
        manifest = BenchmarkManifest(
            name=m_name,
            dataset="snu_film_splits",
            subset=sp_low,
            interp_factor=2,
            clips=clips,
            description=f"SNU-FILM official `{sp_low}` triplet benchmark ({len(clips)} triplets).",
        )
        out_path = manifest.save(os.path.join(output_dir, f"{m_name}.json"))
        print(f"[Manifest] Saved `{out_path}` ({len(clips)} triplets, hash={manifest.manifest_hash}).")
        saved_paths.append(out_path)
    return saved_paths


# ======================================================================================
# 4. X4K1000FPS / X-Test (`xtest`: 15 x 33f @ 4x / 8x / 16x)
# ======================================================================================
def build_xtest_manifests(
    data_root: str,
    output_dir: str,
    interp_factors: list[int],
    clip_length: int = 33,
) -> list[str]:
    """
    Build `X-Test` (X4K1000FPS) 33-frame manifests (supports both `test/Type1/TEST01` and flat `test/TEST01` layouts).
    """
    abs_root = os.path.abspath(data_root)
    search_root = os.path.join(abs_root, "test") if os.path.isdir(os.path.join(abs_root, "test")) else abs_root
    raw_seqs = _discover_leaf_frame_sequences(search_root)
    if not raw_seqs:
        raise ValueError(f"No X-Test frame sequences found under `{search_root}`.")

    saved_paths: list[str] = []
    for factor in interp_factors:
        clips: list[BenchmarkClipTask] = []
        for rel, frames in raw_seqs:
            sliced = _slice_sequence_for_factor(frames, interp_factor=factor, clip_length=clip_length)
            if sliced is None:
                continue
            key_pos, interp_pos = build_uniform_positions(len(sliced), factor)
            motion_type = rel.split("/")[0] if "/" in rel else "all"
            clips.append(
                BenchmarkClipTask(
                    clip_id=f"{rel}_{len(sliced)}f_{factor}x",
                    dataset="xtest",
                    subset=f"{len(sliced)}f_{factor}x",
                    interp_factor=factor,
                    num_frames=len(sliced),
                    keyframe_positions=key_pos,
                    interp_positions=interp_pos,
                    gt_frame_paths=sliced,
                    fps=30.0,
                    metadata={"sequence": rel, "motion_type": motion_type},
                )
            )
        if not clips:
            raise ValueError(f"0 X-Test sequences had >= {clip_length} frames under `{search_root}`.")
        m_name = f"xtest_{clip_length}f_{factor}x"
        manifest = BenchmarkManifest(
            name=m_name,
            dataset="xtest",
            subset=f"{clip_length}f_{factor}x",
            interp_factor=factor,
            clips=clips,
            description=f"X4K1000FPS (X-Test) {clip_length}f {factor}x benchmark ({len(clips)} sequences).",
        )
        out_path = manifest.save(os.path.join(output_dir, f"{m_name}.json"))
        print(f"[Manifest] Saved `{out_path}` ({len(clips)} clips, hash={manifest.manifest_hash}).")
        saved_paths.append(out_path)
    return saved_paths


# ======================================================================================
# 5. OpenVidHD Held-Out Validation (`openvidhd-val`: source-isolated MP4 split)
# ======================================================================================
def _probe_video_min_frames_and_fps(video_path: str, required_frames: int) -> tuple[bool, float]:
    return probe_video_min_frames_passthrough(video_path, required_frames=required_frames, default_fps=24.0)


def build_openvidhd_val_manifests(
    videos_dir: str,
    output_dir: str,
    interp_factors: list[int],
    num_videos: int = 50,
    clip_length: int = 65,
    seed: int = 42,
    metadata_csv: Optional[str] = None,
) -> list[str]:
    abs_vdir = os.path.abspath(videos_dir)
    if not os.path.isdir(abs_vdir):
        raise FileNotFoundError(f"Videos directory not found: `{abs_vdir}`")

    candidates: list[str] = []
    if metadata_csv is not None and os.path.isfile(metadata_csv):
        with open(metadata_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            col = "video" if reader.fieldnames and "video" in reader.fieldnames else (reader.fieldnames[0] if reader.fieldnames else "video")
            for row in reader:
                vp = os.path.join(abs_vdir, row[col].strip())
                if os.path.isfile(vp):
                    candidates.append(os.path.abspath(vp))
        candidates = sorted(set(candidates))
    else:
        for root, dirs, files in os.walk(abs_vdir):
            dirs.sort()
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in VIDEO_EXTENSIONS:
                    candidates.append(os.path.abspath(os.path.join(root, fn)))

    if not candidates:
        raise ValueError(f"No candidate videos found in `{abs_vdir}`.")

    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)

    selected: list[tuple[str, float]] = []
    for vp in shuffled:
        ok, fps = _probe_video_min_frames_and_fps(vp, required_frames=clip_length)
        if ok:
            selected.append((vp, fps))
            if len(selected) >= num_videos:
                break

    if not selected:
        raise ValueError(f"No videos with >= {clip_length} frames found in `{abs_vdir}`.")

    selected.sort(key=lambda item: item[0])
    os.makedirs(output_dir, exist_ok=True)
    exclude_path = os.path.join(output_dir, "openvidhd_val_exclude_filenames.txt")
    with open(exclude_path, "w", encoding="utf-8") as f:
        for vp, _ in selected:
            f.write(os.path.basename(vp) + "\n")
    print(f"[Manifest] Wrote {len(selected)} held-out video basenames to `{exclude_path}`.")

    saved_paths: list[str] = []
    for factor in interp_factors:
        key_pos, interp_pos = build_uniform_positions(clip_length, factor)
        clips: list[BenchmarkClipTask] = []
        for vp, fps in selected:
            stem = os.path.splitext(os.path.relpath(vp, abs_vdir))[0].replace("\\", "/")
            clips.append(
                BenchmarkClipTask(
                    clip_id=f"{stem}_{clip_length}f_{factor}x",
                    dataset="openvidhd_val",
                    subset=f"{clip_length}f_{factor}x",
                    interp_factor=factor,
                    num_frames=clip_length,
                    keyframe_positions=key_pos,
                    interp_positions=interp_pos,
                    source_video_path=vp,
                    gt_frame_indices=list(range(clip_length)),
                    fps=fps,
                )
            )
        m_name = f"openvidhd_val_{clip_length}f_{factor}x"
        manifest = BenchmarkManifest(
            name=m_name,
            dataset="openvidhd_val",
            subset=f"{clip_length}f_{factor}x",
            interp_factor=factor,
            clips=clips,
            description=f"Held-out OpenVidHD validation split ({len(clips)} clips, seed={seed}, {clip_length}f {factor}x).",
        )
        out_path = manifest.save(os.path.join(output_dir, f"{m_name}.json"))
        print(f"[Manifest] Saved `{out_path}` ({len(clips)} clips, hash={manifest.manifest_hash}).")
        saved_paths.append(out_path)
    return saved_paths


# ======================================================================================
# 6. Generic Frame-Sequence Folder (`frame-folder`: VFITex / BVI-DVC / DAVIS-7 / Custom)
# ======================================================================================
def build_generic_frame_folder_manifests(
    data_root: str,
    dataset_name: str,
    output_dir: str,
    interp_factors: list[int],
    clip_lengths: list[int],
) -> list[str]:
    raw_seqs = _discover_leaf_frame_sequences(data_root)
    if not raw_seqs:
        raise ValueError(f"No frame sequences found under `{data_root}`.")

    saved_paths: list[str] = []
    for clip_len in clip_lengths:
        len_tag = f"{clip_len}f" if clip_len > 0 else "entire"
        for factor in interp_factors:
            clips: list[BenchmarkClipTask] = []
            for rel, frames in raw_seqs:
                sliced = _slice_sequence_for_factor(frames, interp_factor=factor, clip_length=clip_len)
                if sliced is None:
                    continue
                key_pos, interp_pos = build_uniform_positions(len(sliced), factor)
                clips.append(
                    BenchmarkClipTask(
                        clip_id=f"{rel}_{len_tag}_{factor}x",
                        dataset=dataset_name,
                        subset=f"{len_tag}_{factor}x",
                        interp_factor=factor,
                        num_frames=len(sliced),
                        keyframe_positions=key_pos,
                        interp_positions=interp_pos,
                        gt_frame_paths=sliced,
                        fps=30.0,
                    )
                )
            if not clips:
                continue
            m_name = f"{dataset_name}_{len_tag}_{factor}x"
            manifest = BenchmarkManifest(
                name=m_name,
                dataset=dataset_name,
                subset=f"{len_tag}_{factor}x",
                interp_factor=factor,
                clips=clips,
                description=f"{dataset_name} ({len_tag}, {factor}x) benchmark ({len(clips)} sequences).",
            )
            out_path = manifest.save(os.path.join(output_dir, f"{m_name}.json"))
            print(f"[Manifest] Saved `{out_path}` ({len(clips)} clips, hash={manifest.manifest_hash}).")
            saved_paths.append(out_path)
    return saved_paths


# ======================================================================================
# 7. Custom Low-FPS Input Video Folder (`low-fps-videos`: no GT, first-window or full)
# ======================================================================================
def _sanitize_dataset_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("._-")
    return cleaned or "custom_low_fps"


def build_low_fps_video_folder_manifests(
    videos_dir: str,
    output_dir: str,
    dataset_name: Optional[str] = None,
    interp_factor: int = 4,
    first_window_only: bool = True,
    window_low_frames: int = 17,
    allow_short_clips: bool = False,
    clip_modes: Optional[list[str]] = None,
    default_input_fps: float = 16.0,
    max_videos: Optional[int] = None,
) -> list[str]:
    """
    Build deterministic no-GT (`task_mode="low_fps_input"`) manifests from a folder of low-FPS
    test videos (audio tracks ignored during passthrough frame probing).

    Supported modes:
      - `first_window`: takes the first `window_low_frames` (default 17 -> 65 frames at 4x) of
        each video. By default strictly requires `>= window_low_frames` frames (skipping shorter
        videos and printing a summary so latency averages stay strictly apples-to-apples); pass
        `allow_short_clips=True` to keep shorter videos (`2 <= K < window_low_frames`) as
        `K -> (K - 1) * interp_factor + 1`.
      - `full`: takes all decoded bitstream frames `K >= 2` of each video (`K -> (K - 1) * R + 1`).
    """
    abs_vdir = os.path.abspath(videos_dir)
    if not os.path.isdir(abs_vdir):
        raise FileNotFoundError(f"Videos directory not found: `{abs_vdir}`")
    if int(interp_factor) < 2:
        raise ValueError(f"`interp_factor` must be >= 2, got {interp_factor}.")
    if int(window_low_frames) < 2:
        raise ValueError(f"`window_low_frames` must be >= 2, got {window_low_frames}.")

    ds_name = _sanitize_dataset_name(dataset_name or os.path.basename(abs_vdir.rstrip("\\/")))
    if clip_modes is not None and len(clip_modes) > 0:
        eff_modes = [str(m).strip().lower() for m in clip_modes if str(m).strip()]
    else:
        eff_modes = ["first_window"] if first_window_only else ["full"]
    for m in eff_modes:
        if m not in ("first_window", "full"):
            raise ValueError(f"Unsupported clip mode `{m}`. Expected `first_window` or `full`.")

    video_entries: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(abs_vdir):
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".")]
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            stem, ext = os.path.splitext(fn)
            if ext.lower() not in VIDEO_EXTENSIONS:
                continue
            full_path = os.path.abspath(os.path.join(root, fn))
            rel_dir = os.path.relpath(root, abs_vdir).replace("\\", "/")
            rel_stem = stem if rel_dir == "." else f"{rel_dir}/{stem}"
            video_entries.append((full_path, rel_stem))

    if not video_entries:
        raise ValueError(f"No video files ({VIDEO_EXTENSIONS}) found under `{abs_vdir}`.")
    if max_videos is not None and int(max_videos) > 0:
        video_entries = video_entries[: int(max_videos)]

    need_full_count = "full" in eff_modes
    probe_limit = None if need_full_count else int(window_low_frames)

    probed: list[tuple[str, str, dict]] = []
    unreadable: list[str] = []
    for vpath, rel_stem in video_entries:
        info = probe_video_info_passthrough(
            vpath,
            max_probe_frames=probe_limit,
            default_fps=float(default_input_fps),
        )
        if not info.get("ok") or int(info.get("num_frames", 0)) < 2:
            unreadable.append(f"{rel_stem} (frames={info.get('num_frames', 0)})")
            continue
        probed.append((vpath, rel_stem, info))

    if unreadable:
        print(
            f"[Manifest] Warning: skipped {len(unreadable)} unreadable or <2-frame video(s): "
            f"{', '.join(unreadable[:10])}{' ...' if len(unreadable) > 10 else ''}"
        )
    if not probed:
        raise ValueError(f"No readable videos with >= 2 frames found under `{abs_vdir}`.")

    saved_paths: list[str] = []
    for mode in eff_modes:
        clips: list[BenchmarkClipTask] = []
        skipped_short: list[str] = []
        for vpath, rel_stem, info in probed:
            n_avail = int(info["num_frames"])
            in_fps = float(info["fps"])
            src_w = int(info["width"])
            src_h = int(info["height"])

            if mode == "first_window":
                if n_avail < int(window_low_frames):
                    if not allow_short_clips:
                        skipped_short.append(f"{rel_stem} ({n_avail}f < {window_low_frames}f)")
                        continue
                    k_frames = n_avail
                else:
                    k_frames = int(window_low_frames)
                subset_tag = f"first{window_low_frames}_{interp_factor}x"
                window_mode_meta = "first_window"
            else:
                k_frames = n_avail
                subset_tag = f"full_{interp_factor}x"
                window_mode_meta = "full_video"

            out_frames = (k_frames - 1) * int(interp_factor) + 1
            key_pos, interp_pos = build_uniform_positions(out_frames, int(interp_factor))
            out_fps = in_fps * float(interp_factor)
            clips.append(
                BenchmarkClipTask(
                    clip_id=rel_stem,
                    dataset=ds_name,
                    subset=subset_tag,
                    interp_factor=int(interp_factor),
                    num_frames=out_frames,
                    keyframe_positions=key_pos,
                    interp_positions=interp_pos,
                    source_video_path=vpath,
                    fps=out_fps,
                    task_mode="low_fps_input",
                    input_frame_indices=list(range(k_frames)),
                    metadata={
                        "input_fps": in_fps,
                        "output_fps": out_fps,
                        "num_input_frames": k_frames,
                        "num_output_frames": out_frames,
                        "source_num_frames_probed": n_avail,
                        "source_reached_eof": bool(info.get("reached_eof", False)),
                        "source_width": src_w,
                        "source_height": src_h,
                        "window_mode": window_mode_meta,
                        "window_low_frames": int(window_low_frames) if mode == "first_window" else None,
                    },
                )
            )

        if skipped_short:
            print(
                f"[Manifest] Skipped {len(skipped_short)} short video(s) (< {window_low_frames} frames) "
                f"in strict first-window mode (pass `--allow_short_clips` to include them): "
                f"{', '.join(skipped_short[:10])}{' ...' if len(skipped_short) > 10 else ''}"
            )
        if not clips:
            raise ValueError(
                f"0 videos matched mode=`{mode}` (window_low_frames={window_low_frames}, "
                f"allow_short_clips={allow_short_clips}) under `{abs_vdir}`."
            )

        subset_tag = f"first{window_low_frames}_{interp_factor}x" if mode == "first_window" else f"full_{interp_factor}x"
        m_name = f"{ds_name}_{subset_tag}"
        desc = (
            f"Custom low-FPS input videos `{ds_name}` ({subset_tag}, no GT, audio discarded, "
            f"{len(clips)} clips; skipped_short={len(skipped_short)})."
        )
        manifest = BenchmarkManifest(
            name=m_name,
            dataset=ds_name,
            subset=subset_tag,
            interp_factor=int(interp_factor),
            clips=clips,
            description=desc,
            task_mode="low_fps_input",
        )
        out_path = manifest.save(os.path.join(output_dir, f"{m_name}.json"))
        print(
            f"[Manifest] Saved `{out_path}` ({len(clips)} low-FPS clips, mode={mode}, "
            f"{interp_factor}x, hash={manifest.manifest_hash})."
        )
        saved_paths.append(out_path)
    return saved_paths


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build deterministic JSON manifests for public VFI benchmarks without duplicating raw frames."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_davis = sub.add_parser("davis-seq", help="Build DAVIS-2017 sequence manifests (65f / 33f / entire).")
    p_davis.add_argument("--data_root", type=str, required=True, help="Path to `DAVIS/` root or `JPEGImages/...`")
    p_davis.add_argument("--output_dir", type=str, default="./outputs/vfi_manifests")
    p_davis.add_argument("--interp_factors", type=str, default="4,8", help="Comma-separated factors (default: 4,8)")
    p_davis.add_argument("--clip_lengths", type=str, default="65,33", help="Comma-separated lengths; use 0 for entire")
    p_davis.add_argument("--resolution_variant", choices=["auto", "480p", "full"], default="auto")
    p_davis.add_argument("--split", type=str, default="val", help="`val`, `train`, `test-dev`, or `all`")

    p_snu_ent = sub.add_parser("snu-film-entire", help="Build SNU-FILM full-sequence / 65f manifests.")
    p_snu_ent.add_argument("--data_root", type=str, required=True, help="Path to `SNU-FILM/` root")
    p_snu_ent.add_argument("--output_dir", type=str, default="./outputs/vfi_manifests")
    p_snu_ent.add_argument("--interp_factors", type=str, default="4,8,16")
    p_snu_ent.add_argument("--clip_lengths", type=str, default="65,0", help="65 for single-window, 0 for entire video")

    p_snu_sp = sub.add_parser("snu-film-splits", help="Build SNU-FILM Easy/Medium/Hard/Extreme 2x triplet manifests.")
    p_snu_sp.add_argument("--data_root", type=str, required=True, help="Path to `SNU-FILM/` root")
    p_snu_sp.add_argument("--output_dir", type=str, default="./outputs/vfi_manifests")
    p_snu_sp.add_argument("--splits", type=str, default="easy,medium,hard,extreme")

    p_xtest = sub.add_parser("xtest", help="Build X4K1000FPS (X-Test) 33-frame manifests.")
    p_xtest.add_argument("--data_root", type=str, required=True, help="Path to `X4K1000FPS/` or `X4K1000FPS/test`")
    p_xtest.add_argument("--output_dir", type=str, default="./outputs/vfi_manifests")
    p_xtest.add_argument("--interp_factors", type=str, default="4,8,16")
    p_xtest.add_argument("--clip_length", type=int, default=33)

    p_ovid = sub.add_parser("openvidhd-val", help="Build source-isolated OpenVidHD validation manifest.")
    p_ovid.add_argument("--videos_dir", type=str, required=True, help="Path to `OpenVidHD/videos`")
    p_ovid.add_argument("--metadata_csv", type=str, default=None, help="Optional `OpenVidHD.csv`")
    p_ovid.add_argument("--output_dir", type=str, default="./outputs/vfi_manifests")
    p_ovid.add_argument("--interp_factors", type=str, default="4,8")
    p_ovid.add_argument("--num_videos", type=int, default=50)
    p_ovid.add_argument("--clip_length", type=int, default=65)
    p_ovid.add_argument("--seed", type=int, default=42)

    p_gen = sub.add_parser("frame-folder", help="Build manifests from any frame-sequence dataset (VFITex, DAVIS-7, etc.).")
    p_gen.add_argument("--data_root", type=str, required=True)
    p_gen.add_argument("--dataset_name", type=str, required=True, help="e.g. `vfitex`, `davis7`, `bvi_dvc`")
    p_gen.add_argument("--output_dir", type=str, default="./outputs/vfi_manifests")
    p_gen.add_argument("--interp_factors", type=str, default="4,8")
    p_gen.add_argument("--clip_lengths", type=str, default="65,0")

    p_low = sub.add_parser(
        "low-fps-videos",
        help="Build no-GT (`low_fps_input`) manifests from a folder of custom low-FPS test videos (audio ignored).",
    )
    p_low.add_argument("--videos_dir", type=str, required=True, help="Folder of low-FPS input videos (recursively scanned).")
    p_low.add_argument("--output_dir", type=str, default="./outputs/vfi_manifests")
    p_low.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Manifest prefix / dataset name (defaults to sanitized folder basename).",
    )
    p_low.add_argument("--interp_factor", type=int, default=4, help="Interpolation multiplier (default: 4).")
    p_low.add_argument(
        "--first_window_only",
        action="store_true",
        help="Only include the first window of `--window_low_frames` frames per video (default: 17 -> 65 frames at 4x).",
    )
    p_low.add_argument(
        "--clip_mode",
        choices=["first_window", "full", "both"],
        default=None,
        help="Explicit clip mode (`first_window`, `full`, or `both`; overrides `--first_window_only` if provided).",
    )
    p_low.add_argument(
        "--window_low_frames",
        type=int,
        default=17,
        help="Number of low-FPS input frames in first-window mode (default: 17 -> 65 output frames at 4x).",
    )
    p_low.add_argument(
        "--allow_short_clips",
        action="store_true",
        help="In first-window mode, keep videos shorter than `--window_low_frames` (`>=2` frames) instead of skipping them.",
    )
    p_low.add_argument(
        "--default_input_fps",
        type=float,
        default=16.0,
        help="Fallback input FPS when container metadata has no valid FPS (default: 16.0).",
    )
    p_low.add_argument("--max_videos", type=int, default=None, help="Optional cap on number of videos scanned.")

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "davis-seq":
        build_davis_seq_manifests(
            data_root=args.data_root,
            output_dir=args.output_dir,
            interp_factors=_parse_int_list(args.interp_factors),
            clip_lengths=_parse_int_list(args.clip_lengths),
            resolution_variant=args.resolution_variant,
            split=args.split,
        )
    elif args.command == "snu-film-entire":
        build_snu_film_entire_manifests(
            data_root=args.data_root,
            output_dir=args.output_dir,
            interp_factors=_parse_int_list(args.interp_factors),
            clip_lengths=_parse_int_list(args.clip_lengths),
        )
    elif args.command == "snu-film-splits":
        build_snu_film_splits_manifests(
            data_root=args.data_root,
            output_dir=args.output_dir,
            splits=[s.strip() for s in args.splits.split(",") if s.strip()],
        )
    elif args.command == "xtest":
        build_xtest_manifests(
            data_root=args.data_root,
            output_dir=args.output_dir,
            interp_factors=_parse_int_list(args.interp_factors),
            clip_length=args.clip_length,
        )
    elif args.command == "openvidhd-val":
        build_openvidhd_val_manifests(
            videos_dir=args.videos_dir,
            output_dir=args.output_dir,
            interp_factors=_parse_int_list(args.interp_factors),
            num_videos=args.num_videos,
            clip_length=args.clip_length,
            seed=args.seed,
            metadata_csv=args.metadata_csv,
        )
    elif args.command == "frame-folder":
        build_generic_frame_folder_manifests(
            data_root=args.data_root,
            dataset_name=args.dataset_name,
            output_dir=args.output_dir,
            interp_factors=_parse_int_list(args.interp_factors),
            clip_lengths=_parse_int_list(args.clip_lengths),
        )
    elif args.command == "low-fps-videos":
        if args.clip_mode == "both":
            modes = ["first_window", "full"]
        elif args.clip_mode in ("first_window", "full"):
            modes = [args.clip_mode]
        else:
            modes = ["first_window"] if args.first_window_only else ["full"]
        build_low_fps_video_folder_manifests(
            videos_dir=args.videos_dir,
            output_dir=args.output_dir,
            dataset_name=args.dataset_name,
            interp_factor=args.interp_factor,
            first_window_only=("first_window" in modes),
            window_low_frames=args.window_low_frames,
            allow_short_clips=args.allow_short_clips,
            clip_modes=modes,
            default_input_fps=args.default_input_fps,
            max_videos=args.max_videos,
        )


if __name__ == "__main__":
    main()
