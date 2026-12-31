from dataclasses import asdict, dataclass, field
import json
import os
from typing import Iterable, Optional


MOTION_BUCKETS: tuple[str, ...] = ("easy", "medium", "hard", "extreme")

# Motion bucket thresholds on 480x832 pixel grid (keyframe interval = 4 frames, flow p95 magnitude)
DEFAULT_BUCKET_THRESHOLDS_480P: tuple[float, float, float] = (8.0, 20.0, 45.0)

# Caption blacklist patterns for Stage-0 metadata pre-filtering on web/stock video corpora
DEFAULT_CAPTION_BLACKLIST_KEYWORDS: tuple[str, ...] = (
    "slideshow",
    "slide show",
    "split screen",
    "split-screen",
    "collage",
    "screen recording",
    "screencast",
    "powerpoint",
    "whiteboard animation",
    "logo animation",
    "title card",
    "lyric video",
    "static image",
    "still photograph",
)


@dataclass
class CurationGateConfig:
    """
    Hard quality gates applied before soft ranking and stratified motion bucketing.
    """

    max_cut_peak_ratio: float = 6.0
    max_hist_cut_dist: float = 0.42
    max_dup_ratio: float = 0.02
    dup_pixel_diff_thresh: float = 0.55
    max_overlay_ratio: float = 0.12
    max_letterbox_ratio: float = 0.18
    min_sharpness: float = 15.0
    min_blur_ratio: float = 0.78
    max_blockiness: float = 1.65
    max_linear_psnr: float = 36.0
    min_aesthetic_score: float = 4.0


@dataclass(frozen=True)
class PresetSpec:
    """
    Standardized training manifest preset specification.
    """

    name: str
    target_size: int
    bucket_ratios: dict[str, float]
    source_ratios: dict[str, float]
    min_sharpness_quantile: float = 0.10
    min_blur_ratio: float = 0.78
    nested_parent: Optional[str] = None
    description: str = ""


PRESET_SPECS: dict[str, PresetSpec] = {
    "ablation_50k": PresetSpec(
        name="ablation_50k",
        target_size=50_000,
        bucket_ratios={"easy": 0.10, "medium": 0.30, "hard": 0.40, "extreme": 0.20},
        source_ratios={"openvidhd": 0.80, "hfr": 0.15, "synthetic": 0.05},
        min_sharpness_quantile=0.15,
        min_blur_ratio=0.78,
        nested_parent="main_100k",
        description=(
            "50K stratified high-motion subset strictly nested inside `main_100k` "
            "for rapid architecture, conditioning, and loss ablations."
        ),
    ),
    "main_100k": PresetSpec(
        name="main_100k",
        target_size=100_000,
        bucket_ratios={"easy": 0.10, "medium": 0.30, "hard": 0.40, "extreme": 0.20},
        source_ratios={"openvidhd": 0.80, "hfr": 0.15, "synthetic": 0.05},
        min_sharpness_quantile=0.15,
        min_blur_ratio=0.78,
        nested_parent=None,
        description=(
            "100K primary Stage-1 training set balancing semantic diversity and "
            "camera-decoupled non-linear foreground motion."
        ),
    ),
    "anneal_20k": PresetSpec(
        name="anneal_20k",
        target_size=20_000,
        bucket_ratios={"easy": 0.00, "medium": 0.15, "hard": 0.50, "extreme": 0.35},
        source_ratios={"openvidhd": 0.50, "hfr": 0.35, "synthetic": 0.15},
        min_sharpness_quantile=0.70,
        min_blur_ratio=0.90,
        nested_parent=None,
        description=(
            "20K ultra-sharp, zero-easy Stage-2 annealing set heavily enriched with "
            "shutter-blur-free HFR and 2.5D occlusion sequences for PSNR/Hard-motion refinement."
        ),
    ),
}


def classify_source_group(source_dataset: str) -> str:
    s = (source_dataset or "").strip().lower()
    if s.startswith("synth") or "parallax" in s or "blender" in s or "kubric" in s or "spring" in s:
        return "synthetic"
    if s in ("openvidhd", "openvid", "openvid_1m"):
        return "openvidhd"
    return "hfr"


def assign_motion_bucket(
    flow_p95_480p: float,
    thresholds: tuple[float, float, float] = DEFAULT_BUCKET_THRESHOLDS_480P,
) -> str:
    t_easy, t_med, t_hard = thresholds
    val = float(flow_p95_480p)
    if val < t_easy:
        return "easy"
    if val < t_med:
        return "medium"
    if val < t_hard:
        return "hard"
    return "extreme"


@dataclass
class CuratedWindowRecord:
    """
    Window-pinned VFI training record storing exact cut-free frame bounds `[start_frame, end_frame]`,
    per-clip `sample_stride`, media backend (`video` vs `frame_dir`), and 6D quality/motion metrics.
    """

    clip_id: str
    source_dataset: str
    path: str
    start_frame: int
    end_frame: int
    sample_stride: int = 1
    num_frames: int = 65
    media_type: str = "video"           # "video" or "frame_dir"
    source_group: str = ""              # "openvidhd" | "hfr" | "synthetic"
    source_video_id: str = ""           # canonical source ID for max_windows_per_video deduplication
    fps: float = 24.0
    orig_width: int = 0
    orig_height: int = 0
    caption: str = ""

    # D1: Temporal integrity
    cut_peak_ratio: float = 1.0
    hist_cut_max: float = 0.0
    dup_ratio: float = 0.0

    # D2: Spatial cleanliness & sharpness
    sharpness: float = 0.0
    blur_ratio: float = 1.0
    overlay_ratio: float = 0.0
    letterbox_ratio: float = 0.0
    blockiness: float = 1.0

    # D3: Motion magnitude (normalized to 480x832 pixel coordinates at stride=4)
    flow_mean_480p: float = 0.0
    flow_p95_480p: float = 0.0

    # D4: Camera-decoupled foreground residual, Lagrangian acceleration & occlusion uncertainty
    flow_residual_p95: float = 0.0
    flow_nonlinearity: float = 0.0
    flow_uncertainty: float = 0.0
    occlusion_ratio: float = 0.0

    # D5: Linear interpolation information gain
    linear_psnr: float = 25.0
    vfi_info_gain: float = 11.0

    # D6: Aesthetic & semantic metadata
    aesthetic_score: float = 5.0
    temporal_consistency: float = 1.0

    # Aggregated ranking & bucket metadata
    vfi_quality_score: float = 0.0
    motion_bucket: str = "medium"
    sampling_weight: float = 1.0
    flow_backend: str = "sea_raft"
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.source_group:
            self.source_group = classify_source_group(self.source_dataset)
        if not self.source_video_id:
            norm_p = self.path.replace("\\", "/")
            self.source_video_id = f"{self.source_dataset}::{norm_p}"

    def to_dict(self) -> dict:
        d = asdict(self)
        # Alias `video` -> `path` so legacy CSV/JSONL readers expecting `video` also work seamlessly
        d["video"] = self.path
        return d

    @classmethod
    def from_dict(cls, raw: dict) -> "CuratedWindowRecord":
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {}
        extra = dict(raw.get("extra") or {})
        for k, v in raw.items():
            if k == "extra":
                continue
            if k in valid_keys:
                filtered[k] = v
            elif k != "video":
                extra[k] = v
        if "path" not in filtered and "video" in raw:
            filtered["path"] = raw["video"]
        filtered["extra"] = extra
        return cls(**filtered)


def save_window_records_jsonl(records: Iterable[CuratedWindowRecord], output_path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    tmp_path = output_path + ".tmp"
    count = 0
    with open(tmp_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp_path, output_path)
    return count


def load_window_records_jsonl(input_path: str) -> list[CuratedWindowRecord]:
    records: list[CuratedWindowRecord] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(CuratedWindowRecord.from_dict(json.loads(line)))
    return records
