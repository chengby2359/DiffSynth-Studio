"""
Research-grade data curation, quality quantification, multi-source HFR ingestion,
and 2.5D parallax occlusion synthesis pipeline for Wan2.1-VFI.
"""

from .schema import (
    MOTION_BUCKETS,
    PRESET_SPECS,
    CuratedWindowRecord,
    CurationGateConfig,
    PresetSpec,
    assign_motion_bucket,
    classify_source_group,
    load_window_records_jsonl,
    save_window_records_jsonl,
)

__all__ = [
    "MOTION_BUCKETS",
    "PRESET_SPECS",
    "CuratedWindowRecord",
    "CurationGateConfig",
    "PresetSpec",
    "assign_motion_bucket",
    "classify_source_group",
    "load_window_records_jsonl",
    "save_window_records_jsonl",
]
