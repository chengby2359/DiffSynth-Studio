import json
import os
import warnings
from typing import Optional

import numpy as np
import torch
from PIL import Image

from diffsynth.core.data.operators import ImageCropAndResize, LoadTorchPickle
from diffsynth.models.wan_video_vfi import DEFAULT_VFI_FIXED_PROMPT

try:
    from examples.wanvideo.vfi.video_io import (
        count_video_frames_passthrough,
        open_ffmpeg_passthrough_reader,
    )
except ImportError:
    from video_io import (
        count_video_frames_passthrough,
        open_ffmpeg_passthrough_reader,
    )

try:
    from examples.wanvideo.vfi.vfi_buckets import VFIBucketSpec, decode_bucket_task_id
except ImportError:
    from vfi_buckets import VFIBucketSpec, decode_bucket_task_id

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")
OPENVIDHD_SOURCE_NAMES = frozenset({"", "openvidhd", "openvid", "openvid_1m"})


def _parse_base_paths(base_path_spec: str) -> tuple[str, dict[str, str]]:
    """
    Parse `base_path` supporting BOTH:
      1) Legacy single directory string: `"/data/OpenVidHD/videos"`
      2) Multi-source comma-separated mapping:
         `"openvidhd=/data/OpenVidHD/videos,x4k1000fps_train=/data/X4K1000FPS/train,synth_parallax=./outputs/synth"`
    Returns `(default_root, source_map)`.
    """
    if "=" not in base_path_spec:
        return base_path_spec, {}

    source_map: dict[str, str] = {}
    default_root: Optional[str] = None
    for part in base_path_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            k_clean = k.strip().lower()
            v_clean = v.strip()
            source_map[k_clean] = v_clean
            if default_root is None:
                default_root = v_clean
        elif default_root is None:
            default_root = part
    return (default_root or ""), source_map


def _load_exclude_set(exclude_list_path: Optional[str]) -> set[str]:
    if not exclude_list_path or not os.path.isfile(exclude_list_path):
        return set()
    excluded: set[str] = set()
    with open(exclude_list_path, "r", encoding="utf-8") as f:
        for ln in f:
            tok = ln.strip().replace("\\", "/")
            if tok and not tok.startswith("#"):
                excluded.add(tok)
                excluded.add(os.path.basename(tok))
    return excluded


class OpenVidHDVFIDataset(torch.utils.data.Dataset):
    """
    Dataset for Video Frame Interpolation (VFI) training on OpenVidHD, multi-source HFR datasets,
    and synthetic frame-directory sequences.

    Tailored for 8x A100 multi-worker training at 480p (480 x 832, 65 GT frames -> 17 low-FPS frames):
      - Stores slim metadata arrays (`video_paths`, compact NumPy window bounds `_win_starts`, `_win_ends`,
        `_win_strides`, `_media_types`, `_source_ids`) rather than Python dicts to prevent Linux fork
        Copy-on-Write memory amplification across 8 GPUs x N DataLoader workers.
      - Fully backward-compatible with raw `OpenVidHD.csv` whole-video random cropping AND natively supports
        window-pinned curated JSONL manifests (`start_frame`, `end_frame`, `sample_stride`, `media_type`
        in `{"video", "frame_dir"}`, `source_dataset`, `sampling_weight`).
      - Supports held-out benchmark exclusion (`exclude_list_path`, e.g. `openvidhd_val_exclude_filenames.txt`).
    """

    def __init__(
        self,
        base_path: str,
        metadata_path: Optional[str] = None,
        repeat: int = 1,
        num_frames: int = 65,
        vfi_stride: int = 4,
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        max_pixels: int = 480 * 832,
        min_pixels: Optional[int] = None,
        video_key: str = "video",
        prompt_key: Optional[str] = None,
        random_temporal_crop: bool = True,
        temporal_sample_stride: int = 1,
        use_fixed_prompt: bool = True,
        fixed_prompt: str = DEFAULT_VFI_FIXED_PROMPT,
        prompt_drop_prob: float = 0.0,
        max_data_items: Optional[int] = None,
        max_retries: int = 10,
        decord_num_threads: int = 1,
        exclude_list_path: Optional[str] = None,
        spatial_divisor: int = 16,
        allow_variable_buckets: bool = False,
        min_num_frames: Optional[int] = None,
    ):
        super().__init__()
        self.allow_variable_buckets = bool(allow_variable_buckets)
        self.spatial_divisor = max(1, int(spatial_divisor))
        if self.allow_variable_buckets:
            if num_frames < 5 or (num_frames - 1) % 4 != 0:
                raise ValueError(
                    f"For WanVideoVAE (temporal factor 4), `num_frames` must satisfy `4m + 1` (>= 5), "
                    f"got num_frames={num_frames}."
                )
        else:
            if num_frames < vfi_stride + 1 or (num_frames - 1) % (4 * vfi_stride) != 0:
                raise ValueError(
                    f"For WanVideoVAE (temporal factor 4) with vfi_stride={vfi_stride}, "
                    f"`num_frames` must satisfy `4 * {vfi_stride} * k + 1` (e.g., 17, 33, 49, 65, 81), "
                    f"got num_frames={num_frames}."
                )

        self.base_path, self.source_base_map = _parse_base_paths(base_path)
        self.metadata_path = metadata_path
        self.repeat = repeat
        self.num_frames = num_frames
        self.min_num_frames = int(min_num_frames) if min_num_frames is not None else int(num_frames)
        self.vfi_stride = vfi_stride
        self.height = height
        self.width = width
        self.video_key = video_key
        self.prompt_key = prompt_key
        self.random_temporal_crop = random_temporal_crop
        self.temporal_sample_stride = max(1, int(temporal_sample_stride))
        self.use_fixed_prompt = use_fixed_prompt
        self.fixed_prompt = fixed_prompt
        self.prompt_drop_prob = float(prompt_drop_prob)
        self.max_data_items = max_data_items
        self.max_retries = max_retries
        self.decord_num_threads = max(1, int(decord_num_threads))
        self.exclude_list_path = exclude_list_path

        self.frame_processor = ImageCropAndResize(
            height=height,
            width=width,
            max_pixels=max_pixels,
            min_pixels=min_pixels,
            height_division_factor=spatial_divisor,
            width_division_factor=spatial_divisor,
        )
        self.cached_data_operator = LoadTorchPickle()
        self.video_paths: list[str] = []
        self.prompts: Optional[list[str]] = None
        self.cached_data: list[str] = []

        # Compact NumPy arrays for window-pinned & multi-source curated manifests (0 dict CoW overhead)
        self._win_starts: Optional[np.ndarray] = None
        self._win_ends: Optional[np.ndarray] = None
        self._win_strides: Optional[np.ndarray] = None
        self._media_types: Optional[np.ndarray] = None  # 0 = video, 1 = frame_dir
        self._source_ids: Optional[np.ndarray] = None
        self._source_names: tuple[str, ...] = ("",)
        self._orig_widths: Optional[np.ndarray] = None
        self._orig_heights: Optional[np.ndarray] = None
        self._max_avail_frames: Optional[np.ndarray] = None
        self.sampling_weights: Optional[np.ndarray] = None
        self.has_custom_weights: bool = False

        # Optional synchronized multi-resolution / multi-stride / variable-length buckets
        self._bucket_specs: Optional[list[VFIBucketSpec]] = None
        self._bucket_pools: Optional[dict[int, np.ndarray]] = None
        self._bucket_processors: Optional[list[ImageCropAndResize]] = None

        self._basename_index_by_root: dict[str, dict[str, str]] = {}
        self.load_from_cache = metadata_path is None

        try:
            import decord  # noqa: F401
            self._has_decord = True
        except ImportError:
            self._has_decord = False

        self._load_metadata(metadata_path)

    def _search_cached_files(self, path: str):
        for file_name in sorted(os.listdir(path)):
            subpath = os.path.join(path, file_name)
            if os.path.isdir(subpath):
                self._search_cached_files(subpath)
            elif subpath.endswith(".pth"):
                self.cached_data.append(subpath)

    def _extract_field(self, rec: dict, candidates: tuple[str, ...]) -> Optional[str]:
        for k in candidates:
            if k and k in rec and isinstance(rec[k], str) and rec[k].strip():
                return rec[k].strip()
        return None

    @staticmethod
    def _is_excluded(vpath: str, excluded: set[str]) -> bool:
        if not excluded:
            return False
        norm = vpath.replace("\\", "/")
        return (norm in excluded) or (os.path.basename(norm) in excluded)

    def _load_metadata(self, metadata_path: Optional[str]):
        if metadata_path is None:
            print(f"[OpenVidHDVFIDataset] No metadata_path provided; scanning cached .pth files under `{self.base_path}`.")
            self._search_cached_files(self.base_path)
            if len(self.cached_data) == 0:
                raise ValueError(f"No cached `.pth` files found in `{self.base_path}`.")
            print(f"[OpenVidHDVFIDataset] Found {len(self.cached_data)} cached data items.")
            return

        excluded = _load_exclude_set(self.exclude_list_path)
        excluded_cnt = 0

        default_min_raw_frames = (self.min_num_frames - 1) * self.temporal_sample_stride + 1
        video_candidates = (self.video_key, "path", "video", "video_path", "file_name")
        prompt_candidates = (self.prompt_key,) if self.prompt_key else ("prompt", "caption", "text")

        if metadata_path.endswith((".json", ".jsonl")):
            if metadata_path.endswith(".json"):
                with open(metadata_path, "r", encoding="utf-8") as f:
                    raw_records = json.load(f)
            else:
                raw_records = []
                with open(metadata_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            raw_records.append(json.loads(line))

            video_list: list[str] = []
            prompt_list: Optional[list[str]] = [] if not self.use_fixed_prompt else None
            starts_list: list[int] = []
            ends_list: list[int] = []
            strides_list: list[int] = []
            mtypes_list: list[int] = []
            src_ids_list: list[int] = []
            weights_list: list[float] = []
            orig_w_list: list[int] = []
            orig_h_list: list[int] = []
            avail_f_list: list[int] = []
            src_name_to_id: dict[str, int] = {"": 0}
            saw_curated_fields = False
            saw_non_unit_weight = False

            for rec in raw_records:
                vpath = self._extract_field(rec, video_candidates)
                if vpath is None:
                    continue
                if self._is_excluded(vpath, excluded):
                    excluded_cnt += 1
                    continue

                rec_stride = int(rec.get("sample_stride", self.temporal_sample_stride) or self.temporal_sample_stride)
                min_req = (self.min_num_frames - 1) * rec_stride + 1

                w_start = int(rec["start_frame"]) if ("start_frame" in rec and rec["start_frame"] is not None) else -1
                w_end = int(rec["end_frame"]) if ("end_frame" in rec and rec["end_frame"] is not None) else -1
                avail_f = int(self.num_frames)
                if w_start >= 0 and w_end >= 0:
                    saw_curated_fields = True
                    span = w_end - w_start + 1
                    if span < min_req:
                        continue
                    avail_f = (span - 1) // max(1, rec_stride) + 1
                else:
                    frame_cnt = rec.get("frame", rec.get("frames", rec.get("num_frames", None)))
                    if isinstance(frame_cnt, (int, float)) and not np.isnan(frame_cnt):
                        if int(frame_cnt) < min_req:
                            continue
                        avail_f = (int(frame_cnt) - 1) // max(1, rec_stride) + 1

                mtype_str = str(rec.get("media_type", "video")).strip().lower()
                mtype_code = 1 if mtype_str == "frame_dir" else 0
                if mtype_code == 1 or rec_stride != self.temporal_sample_stride:
                    saw_curated_fields = True

                src_ds = str(rec.get("source_dataset", "")).strip().lower()
                if src_ds not in src_name_to_id:
                    src_name_to_id[src_ds] = len(src_name_to_id)
                    saw_curated_fields = True

                w_val = float(rec.get("sampling_weight", 1.0) or 1.0)
                if abs(w_val - 1.0) > 1e-6:
                    saw_non_unit_weight = True

                ow_val = int(rec.get("orig_width") or 0)
                oh_val = int(rec.get("orig_height") or 0)

                video_list.append(vpath)
                starts_list.append(w_start)
                ends_list.append(w_end)
                strides_list.append(rec_stride)
                mtypes_list.append(mtype_code)
                src_ids_list.append(src_name_to_id[src_ds])
                weights_list.append(w_val)
                orig_w_list.append(ow_val)
                orig_h_list.append(oh_val)
                avail_f_list.append(int(avail_f))

                if prompt_list is not None:
                    prompt_list.append(self._extract_field(rec, prompt_candidates) or "")

            if saw_curated_fields and len(video_list) > 0:
                self._win_starts = np.asarray(starts_list, dtype=np.int32)
                self._win_ends = np.asarray(ends_list, dtype=np.int32)
                self._win_strides = np.asarray(strides_list, dtype=np.int16)
                self._media_types = np.asarray(mtypes_list, dtype=np.uint8)
                self._source_ids = np.asarray(src_ids_list, dtype=np.int16)
                id_to_name = [""] * len(src_name_to_id)
                for k, idx_v in src_name_to_id.items():
                    id_to_name[idx_v] = k
                self._source_names = tuple(id_to_name)
                if len(self.source_base_map) > 0:
                    missing_sources = [s for s in self._source_names if s and s not in self.source_base_map]
                    if missing_sources:
                        raise KeyError(
                            f"Multi-source `base_path` is missing root mapping(s) for manifest `source_dataset` "
                            f"key(s): {missing_sources}. Configured keys: {sorted(self.source_base_map.keys())}."
                        )

            if len(video_list) > 0:
                self.sampling_weights = np.asarray(weights_list, dtype=np.float32)
                self.has_custom_weights = saw_non_unit_weight
                self._orig_widths = np.asarray(orig_w_list, dtype=np.int32)
                self._orig_heights = np.asarray(orig_h_list, dtype=np.int32)
                self._max_avail_frames = np.asarray(avail_f_list, dtype=np.int32)
        else:
            import pandas as pd

            df = pd.read_csv(metadata_path)
            for frame_col in ("frame", "frames", "num_frames"):
                if frame_col in df.columns:
                    before_cnt = len(df)
                    df = df[df[frame_col] >= default_min_raw_frames]
                    if len(df) < before_cnt:
                        print(
                            f"[OpenVidHDVFIDataset] Filtered {before_cnt - len(df)} clips with `{frame_col} < {default_min_raw_frames}`."
                        )
                    break

            v_col = next((c for c in video_candidates if c and c in df.columns), None)
            if v_col is None:
                raise KeyError(
                    f"Could not find video path column ({video_candidates}) in `{metadata_path}`. Columns: {list(df.columns)}"
                )
            df = df[df[v_col].notna()]
            raw_vlist = df[v_col].astype(str).tolist()

            if not self.use_fixed_prompt:
                p_col = next((c for c in prompt_candidates if c and c in df.columns), None)
                raw_plist = df[p_col].fillna("").astype(str).tolist() if p_col is not None else [""] * len(raw_vlist)
            else:
                raw_plist = None

            if excluded:
                video_list = []
                prompt_list = [] if raw_plist is not None else None
                for i, vp in enumerate(raw_vlist):
                    if self._is_excluded(vp, excluded):
                        excluded_cnt += 1
                        continue
                    video_list.append(vp)
                    if prompt_list is not None and raw_plist is not None:
                        prompt_list.append(raw_plist[i])
            else:
                video_list = raw_vlist
                prompt_list = raw_plist

        if excluded_cnt > 0:
            print(f"[OpenVidHDVFIDataset] Excluded {excluded_cnt} held-out benchmark/validation entries via `{self.exclude_list_path}`.")

        if len(video_list) == 0:
            raise ValueError(
                f"No valid video records (>= {default_min_raw_frames} frames) found in `{metadata_path}`."
            )
        self.video_paths = video_list
        self.prompts = prompt_list
        if self._orig_widths is None and len(video_list) > 0:
            self._orig_widths = np.zeros((len(video_list),), dtype=np.int32)
            self._orig_heights = np.zeros((len(video_list),), dtype=np.int32)
        if self._max_avail_frames is None and len(video_list) > 0:
            self._max_avail_frames = np.full((len(video_list),), int(self.num_frames), dtype=np.int32)
        mode_tag = "window-pinned curated" if self._win_starts is not None else "whole-video"
        print(f"[OpenVidHDVFIDataset] Loaded {len(self.video_paths)} valid ({mode_tag}) entries from `{metadata_path}`.")

    def set_native_resolutions(self, widths: list[int] | np.ndarray, heights: list[int] | np.ndarray) -> None:
        if len(widths) != len(self.video_paths) or len(heights) != len(self.video_paths):
            raise ValueError(
                f"Resolution array length mismatch: got ({len(widths)}, {len(heights)}) vs dataset {len(self.video_paths)}."
            )
        self._orig_widths = np.asarray(widths, dtype=np.int32)
        self._orig_heights = np.asarray(heights, dtype=np.int32)

    def get_native_resolutions(self) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.video_paths)
        if self._orig_widths is None or self._orig_heights is None:
            return np.zeros((n,), dtype=np.int32), np.zeros((n,), dtype=np.int32)
        return self._orig_widths, self._orig_heights

    def get_max_avail_frames(self) -> np.ndarray:
        n = len(self.video_paths)
        if self._max_avail_frames is None:
            return np.full((n,), int(self.num_frames), dtype=np.int32)
        return self._max_avail_frames

    def get_source_names_per_entry(self) -> list[str]:
        return [self._get_source_name_for_idx(i) for i in range(len(self.video_paths))]

    def get_is_frame_dir_per_entry(self) -> list[bool]:
        if self._media_types is None:
            return [False] * len(self.video_paths)
        return [int(self._media_types[i]) == 1 for i in range(len(self.video_paths))]

    def resolve_entry_media_path(self, idx: int) -> str:
        is_dir = bool(self._media_types is not None and int(self._media_types[idx]) == 1)
        return self._resolve_media_path(idx, self.video_paths[idx], is_frame_dir=is_dir)

    def configure_buckets(
        self,
        bucket_specs: list[VFIBucketSpec],
        bucket_pools: dict[int, np.ndarray],
    ) -> None:
        """Attach synchronized multi-res/multi-stride/variable-length buckets and per-bucket resizers."""
        if not bucket_specs:
            raise ValueError("`bucket_specs` must be non-empty.")
        self._bucket_specs = list(bucket_specs)
        self._bucket_pools = {int(k): np.asarray(v, dtype=np.int64) for k, v in bucket_pools.items()}
        self._bucket_processors = [
            ImageCropAndResize(
                height=int(b.height),
                width=int(b.width),
                max_pixels=int(b.height) * int(b.width),
                min_pixels=None,
                height_division_factor=int(b.spatial_divisor),
                width_division_factor=int(b.spatial_divisor),
            )
            for b in self._bucket_specs
        ]

    def _build_basename_index(self, root_dir: str) -> dict[str, str]:
        index: dict[str, str] = {}
        if not root_dir or not os.path.isdir(root_dir):
            return index
        for root, _, files in os.walk(root_dir):
            for fname in files:
                if fname.lower().endswith(VIDEO_EXTS):
                    index.setdefault(fname, os.path.join(root, fname))
        return index

    def _get_source_name_for_idx(self, idx: int) -> str:
        if self._source_ids is not None:
            return self._source_names[int(self._source_ids[idx])]
        return ""

    def _get_root_for_idx(self, idx: int) -> str:
        sname = self._get_source_name_for_idx(idx)
        if sname and len(self.source_base_map) > 0:
            if sname not in self.source_base_map:
                raise KeyError(
                    f"Missing `source_base_map` root for `source_dataset='{sname}'`. "
                    f"Configured keys: {sorted(self.source_base_map.keys())}."
                )
            return self.source_base_map[sname]
        return self.base_path

    def _resolve_media_path(self, idx: int, rel_path: str, is_frame_dir: bool) -> str:
        if os.path.isabs(rel_path):
            if os.path.exists(rel_path):
                return rel_path
            raise FileNotFoundError(f"Absolute media path not found: `{rel_path}`.")

        sname = self._get_source_name_for_idx(idx)
        root_dir = self._get_root_for_idx(idx)
        direct_path = os.path.join(root_dir, rel_path)
        if os.path.exists(direct_path):
            return direct_path

        # Cross-root fallback is strictly forbidden once a curated record specifies `source_dataset`,
        # preventing silent substitution of same-named media from another corpus.
        if not sname and len(self.source_base_map) > 0:
            for alt_root in self.source_base_map.values():
                alt_cand = os.path.join(alt_root, rel_path)
                if os.path.exists(alt_cand):
                    return alt_cand

        # Intra-root basename lookup is retained ONLY for bare filenames in legacy/OpenVidHD video
        # manifests (where OpenVidHD.csv stores `foo.mp4` while videos may live in shard subdirs).
        norm_rel = rel_path.replace("\\", "/")
        allow_basename_lookup = (
            (not is_frame_dir)
            and ("/" not in norm_rel)
            and (sname in OPENVIDHD_SOURCE_NAMES)
        )
        if allow_basename_lookup:
            if root_dir not in self._basename_index_by_root:
                self._basename_index_by_root[root_dir] = self._build_basename_index(root_dir)
            basename = os.path.basename(norm_rel)
            if basename in self._basename_index_by_root[root_dir]:
                return self._basename_index_by_root[root_dir][basename]

        raise FileNotFoundError(
            f"Media path not found for source `{sname or 'default'}`: `{direct_path}`."
        )

    def _resolve_prompt(self, idx: int) -> str:
        if self.use_fixed_prompt:
            return self.fixed_prompt
        if self.prompt_drop_prob > 0.0 and float(torch.rand(1).item()) < self.prompt_drop_prob:
            return ""
        return self.prompts[idx] if self.prompts is not None else ""

    def _choose_window_start(self, total_frames: int, required_span: int, idx: int) -> int:
        if total_frames < required_span:
            raise ValueError(f"Sequence has {total_frames} frames < required {required_span}.")

        if self._win_starts is not None:
            w_start = int(self._win_starts[idx])
            w_end = int(self._win_ends[idx])
            if w_start >= 0 and w_end >= w_start:
                if w_end >= total_frames:
                    raise ValueError(
                        f"Pinned window [{w_start}, {w_end}] exceeds decoded total_frames={total_frames} "
                        f"(required_span={required_span}); refusing to shift outside audited bounds."
                    )
                max_valid_start = w_end - required_span + 1
                if max_valid_start < w_start:
                    raise ValueError(
                        f"Pinned window [{w_start}, {w_end}] is shorter than required_span={required_span} "
                        f"(decoded total_frames={total_frames}); refusing to shift outside audited bounds."
                    )
                if self.random_temporal_crop and max_valid_start > w_start:
                    return int(torch.randint(w_start, max_valid_start + 1, (1,)).item())
                return w_start

        max_start = total_frames - required_span
        if self.random_temporal_crop and max_start > 0:
            return int(torch.randint(0, max_start + 1, (1,)).item())
        return 0

    def _decode_frame_dir(
        self,
        seq_dir: str,
        idx: int,
        sample_stride: int,
        num_frames: Optional[int] = None,
        frame_processor: Optional[ImageCropAndResize] = None,
    ) -> list[Image.Image]:
        eff_nf = self.num_frames if num_frames is None else int(num_frames)
        proc = self.frame_processor if frame_processor is None else frame_processor
        required_span = (eff_nf - 1) * sample_stride + 1
        files = [
            os.path.join(seq_dir, fn)
            for fn in sorted(os.listdir(seq_dir))
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
        ]
        start_idx = self._choose_window_start(len(files), required_span, idx)
        out: list[Image.Image] = []
        for i in range(eff_nf):
            fpath = files[start_idx + i * sample_stride]
            with Image.open(fpath) as im:
                out.append(proc(im.convert("RGB")))
        return out

    def _decode_video_frames(
        self,
        video_path: str,
        idx: int,
        sample_stride: int,
        num_frames: Optional[int] = None,
        frame_processor: Optional[ImageCropAndResize] = None,
    ) -> list[Image.Image]:
        eff_nf = self.num_frames if num_frames is None else int(num_frames)
        proc = self.frame_processor if frame_processor is None else frame_processor
        required_span = (eff_nf - 1) * sample_stride + 1

        if self._has_decord:
            import decord

            vr = decord.VideoReader(video_path, num_threads=self.decord_num_threads)
            total_frames = len(vr)
            start_idx = self._choose_window_start(total_frames, required_span, idx)
            frame_indices = [start_idx + i * sample_stride for i in range(eff_nf)]
            raw_frames = vr.get_batch(frame_indices).asnumpy()  # (T, H, W, 3) uint8
            return [proc(Image.fromarray(raw_frames[i]).convert("RGB")) for i in range(eff_nf)]

        total_frames = count_video_frames_passthrough(video_path)
        start_idx = self._choose_window_start(total_frames, required_span, idx)
        frame_indices = [start_idx + i * sample_stride for i in range(eff_nf)]
        wanted = set(frame_indices)
        max_needed = frame_indices[-1]
        collected: dict[int, Image.Image] = {}

        reader = open_ffmpeg_passthrough_reader(video_path)
        try:
            for fid, raw in enumerate(reader):
                if fid in wanted:
                    collected[fid] = proc(Image.fromarray(raw).convert("RGB"))
                if fid >= max_needed:
                    break
        finally:
            reader.close()

        if len(collected) < len(wanted):
            missing = [fid for fid in frame_indices if fid not in collected]
            raise ValueError(
                f"Video `{video_path}` ended early during passthrough decode; missing frame indices {missing[:5]}."
            )
        return [collected[fid] for fid in frame_indices]

    def __len__(self) -> int:
        if self.max_data_items is not None:
            return self.max_data_items
        if self.load_from_cache:
            return len(self.cached_data) * self.repeat
        return len(self.video_paths) * self.repeat

    def __getitem__(self, data_id: int) -> dict:
        if self.load_from_cache:
            cache_path = self.cached_data[data_id % len(self.cached_data)]
            return self.cached_data_operator(cache_path)

        last_err = None
        num_entries = len(self.video_paths)
        bucket: Optional[VFIBucketSpec] = None
        bucket_pool: Optional[np.ndarray] = None
        eff_nf = self.num_frames
        eff_stride = self.vfi_stride
        eff_proc = self.frame_processor

        if self._bucket_specs is not None:
            sample_idx, bucket_id = decode_bucket_task_id(int(data_id), len(self._bucket_specs))
            bucket = self._bucket_specs[bucket_id]
            bucket_pool = self._bucket_pools[bucket_id] if self._bucket_pools is not None else None
            eff_nf = int(bucket.num_frames)
            eff_stride = int(bucket.vfi_stride)
            eff_proc = self._bucket_processors[bucket_id]
            base_idx = sample_idx
        else:
            base_idx = int(data_id)

        for attempt in range(self.max_retries):
            if attempt == 0:
                idx = base_idx % num_entries
            elif bucket_pool is not None and len(bucket_pool) > 0:
                # Stay strictly inside the SAME bucket's eligible pool on retry so cross-rank
                # `(H, W, num_frames, vfi_stride)` synchronization is never broken.
                idx = int(bucket_pool[(base_idx + attempt * 9973) % len(bucket_pool)])
            else:
                idx = (base_idx + attempt) % num_entries
            try:
                is_frame_dir = bool(self._media_types is not None and int(self._media_types[idx]) == 1)
                sample_stride = (
                    int(self._win_strides[idx])
                    if self._win_strides is not None
                    else self.temporal_sample_stride
                )
                media_path = self._resolve_media_path(idx, self.video_paths[idx], is_frame_dir=is_frame_dir)
                if is_frame_dir:
                    gt_frames = self._decode_frame_dir(
                        media_path,
                        idx=idx,
                        sample_stride=sample_stride,
                        num_frames=eff_nf,
                        frame_processor=eff_proc,
                    )
                else:
                    gt_frames = self._decode_video_frames(
                        media_path,
                        idx=idx,
                        sample_stride=sample_stride,
                        num_frames=eff_nf,
                        frame_processor=eff_proc,
                    )

                vfi_frames = gt_frames[::eff_stride]
                prompt = self._resolve_prompt(idx)
                sample = {
                    "video": gt_frames,
                    "vfi_video": vfi_frames,
                    "vfi_stride": int(eff_stride),
                    "prompt": prompt,
                    "video_path": media_path,
                }
                if bucket is not None:
                    sample["vfi_bucket_name"] = bucket.name
                    sample["vfi_res_tier"] = bucket.res_tier
                    sample["vfi_est_tokens"] = int(bucket.est_tokens)
                return sample
            except Exception as e:
                last_err = e
                b_tag = f" bucket={bucket.name}" if bucket is not None else ""
                warnings.warn(
                    f"[OpenVidHDVFIDataset] Skipping sample idx={idx}{b_tag} due to error ({e}); retry {attempt + 1}/{self.max_retries}."
                )
        raise RuntimeError(f"Failed to load any valid video after {self.max_retries} retries. Last error: {last_err}")
