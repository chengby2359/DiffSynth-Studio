import json
import os
import warnings
from typing import Optional

import numpy as np
import torch
from PIL import Image

from diffsynth.core.data.operators import ImageCropAndResize, LoadTorchPickle
from diffsynth.models.wan_video_vfi import DEFAULT_VFI_FIXED_PROMPT


class OpenVidHDVFIDataset(torch.utils.data.Dataset):
    """
    Dataset for Video Frame Interpolation (VFI) training on OpenVidHD (or any video dataset).

    Tailored for 8x A100 multi-worker training at 480p (480 x 832, 65 GT frames -> 17 low-FPS frames):
      - Stores slim metadata arrays (`video_paths` and optional `prompts`) rather than full dicts to
        prevent Linux fork Copy-on-Write memory amplification across 8 GPUs x N DataLoader workers.
      - Uses PyTorch worker-seeded RNG (`torch.randint` / `torch.rand`) for reproducible multi-worker
        random temporal window sampling.
      - Decodes a contiguous `num_frames` window (default: 65, satisfying `num_frames = 16*k + 1`
        for `vfi_stride == 4`), center-crops & resizes to `(height, width)` (default: 480 x 832),
        and extracts `vfi_video = gt_frames[::vfi_stride]` (17 frames) from the exact same cropped frames.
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
    ):
        super().__init__()
        if num_frames < vfi_stride + 1 or (num_frames - 1) % (4 * vfi_stride) != 0:
            raise ValueError(
                f"For WanVideoVAE (temporal factor 4) with vfi_stride={vfi_stride}, "
                f"`num_frames` must satisfy `4 * {vfi_stride} * k + 1` (e.g., 17, 33, 49, 65, 81), "
                f"got num_frames={num_frames}."
            )

        self.base_path = base_path
        self.metadata_path = metadata_path
        self.repeat = repeat
        self.num_frames = num_frames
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

        self.frame_processor = ImageCropAndResize(
            height=height,
            width=width,
            max_pixels=max_pixels,
            min_pixels=min_pixels,
            height_division_factor=16,
            width_division_factor=16,
        )
        self.cached_data_operator = LoadTorchPickle()
        self.video_paths: list[str] = []
        self.prompts: Optional[list[str]] = None
        self.cached_data: list[str] = []
        self._basename_index: Optional[dict[str, str]] = None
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
            if k and k in rec and isinstance(rec[k], str):
                return rec[k]
        return None

    def _load_metadata(self, metadata_path: Optional[str]):
        if metadata_path is None:
            print(f"[OpenVidHDVFIDataset] No metadata_path provided; scanning cached .pth files under `{self.base_path}`.")
            self._search_cached_files(self.base_path)
            if len(self.cached_data) == 0:
                raise ValueError(f"No cached `.pth` files found in `{self.base_path}`.")
            print(f"[OpenVidHDVFIDataset] Found {len(self.cached_data)} cached data items.")
            return

        min_raw_frames = (self.num_frames - 1) * self.temporal_sample_stride + 1
        video_candidates = (self.video_key, "video", "video_path", "file_name", "path")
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

            video_list = []
            prompt_list = [] if not self.use_fixed_prompt else None
            for rec in raw_records:
                frame_cnt = rec.get("frame", rec.get("frames", rec.get("num_frames", None)))
                if isinstance(frame_cnt, (int, float)) and not np.isnan(frame_cnt):
                    if int(frame_cnt) < min_raw_frames:
                        continue
                vpath = self._extract_field(rec, video_candidates)
                if vpath is None:
                    continue
                video_list.append(vpath)
                if prompt_list is not None:
                    prompt_list.append(self._extract_field(rec, prompt_candidates) or "")
        else:
            import pandas as pd
            df = pd.read_csv(metadata_path)
            for frame_col in ("frame", "frames", "num_frames"):
                if frame_col in df.columns:
                    before_cnt = len(df)
                    df = df[df[frame_col] >= min_raw_frames]
                    if len(df) < before_cnt:
                        print(
                            f"[OpenVidHDVFIDataset] Filtered {before_cnt - len(df)} clips with `{frame_col} < {min_raw_frames}`."
                        )
                    break

            v_col = next((c for c in video_candidates if c and c in df.columns), None)
            if v_col is None:
                raise KeyError(
                    f"Could not find video path column ({video_candidates}) in `{metadata_path}`. Columns: {list(df.columns)}"
                )
            df = df[df[v_col].notna()]
            video_list = df[v_col].astype(str).tolist()

            if not self.use_fixed_prompt:
                p_col = next((c for c in prompt_candidates if c and c in df.columns), None)
                if p_col is not None:
                    prompt_list = df[p_col].fillna("").astype(str).tolist()
                else:
                    prompt_list = [""] * len(video_list)
            else:
                prompt_list = None

        if len(video_list) == 0:
            raise ValueError(
                f"No valid video records (>= {min_raw_frames} frames) found in `{metadata_path}`."
            )
        self.video_paths = video_list
        self.prompts = prompt_list
        print(f"[OpenVidHDVFIDataset] Loaded {len(self.video_paths)} valid entries from `{metadata_path}`.")

    def _build_basename_index(self) -> dict[str, str]:
        index = {}
        for root, _, files in os.walk(self.base_path):
            for fname in files:
                if fname.lower().endswith((".mp4", ".mkv", ".mov", ".avi", ".webm")):
                    index.setdefault(fname, os.path.join(root, fname))
        return index

    def _resolve_video_path(self, rel_path: str) -> str:
        if os.path.isabs(rel_path) and os.path.exists(rel_path):
            return rel_path
        direct_path = os.path.join(self.base_path, rel_path)
        if os.path.exists(direct_path):
            return direct_path

        # Fallback for multi-part extracted OpenVidHD subdirectories where CSV stores bare filenames
        if self._basename_index is None:
            self._basename_index = self._build_basename_index()
        basename = os.path.basename(rel_path)
        if basename in self._basename_index:
            return self._basename_index[basename]
        raise FileNotFoundError(f"Video file not found: `{direct_path}`.")

    def _resolve_prompt(self, idx: int) -> str:
        if self.use_fixed_prompt:
            return self.fixed_prompt
        if self.prompt_drop_prob > 0.0 and float(torch.rand(1).item()) < self.prompt_drop_prob:
            return ""
        return self.prompts[idx] if self.prompts is not None else ""

    def _sample_start_index(self, max_start: int) -> int:
        if self.random_temporal_crop and max_start > 0:
            return int(torch.randint(0, max_start + 1, (1,)).item())
        return 0

    def _decode_frames(self, video_path: str) -> list[Image.Image]:
        required_span = (self.num_frames - 1) * self.temporal_sample_stride + 1

        if self._has_decord:
            import decord
            vr = decord.VideoReader(video_path, num_threads=self.decord_num_threads)
            total_frames = len(vr)
            if total_frames < required_span:
                raise ValueError(f"Video `{video_path}` has {total_frames} frames < required {required_span}.")
            start_idx = self._sample_start_index(total_frames - required_span)
            frame_indices = [start_idx + i * self.temporal_sample_stride for i in range(self.num_frames)]
            raw_frames = vr.get_batch(frame_indices).asnumpy()  # (T, H, W, 3) uint8
            return [self.frame_processor(Image.fromarray(raw_frames[i]).convert("RGB")) for i in range(self.num_frames)]

        import imageio
        reader = imageio.get_reader(video_path)
        try:
            total_frames = reader.count_frames()
            if total_frames < required_span:
                raise ValueError(f"Video `{video_path}` has {total_frames} frames < required {required_span}.")
            start_idx = self._sample_start_index(total_frames - required_span)
            frames = []
            for i in range(self.num_frames):
                fid = start_idx + i * self.temporal_sample_stride
                frame = Image.fromarray(reader.get_data(fid)).convert("RGB")
                frames.append(self.frame_processor(frame))
            return frames
        finally:
            reader.close()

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
        for attempt in range(self.max_retries):
            idx = (data_id + attempt) % num_entries
            try:
                video_path = self._resolve_video_path(self.video_paths[idx])
                gt_frames = self._decode_frames(video_path)
                vfi_frames = gt_frames[::self.vfi_stride]
                prompt = self._resolve_prompt(idx)
                return {
                    "video": gt_frames,
                    "vfi_video": vfi_frames,
                    "prompt": prompt,
                    "video_path": video_path,
                }
            except Exception as e:
                last_err = e
                warnings.warn(
                    f"[OpenVidHDVFIDataset] Skipping sample idx={idx} due to error ({e}); retry {attempt + 1}/{self.max_retries}."
                )
        raise RuntimeError(f"Failed to load any valid video after {self.max_retries} retries. Last error: {last_err}")
