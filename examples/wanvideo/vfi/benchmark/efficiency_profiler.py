import os
import time
from typing import Callable, Optional

import numpy as np
import torch


def sync_and_perf_counter(device: torch.device | str) -> float:
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    return time.perf_counter()


def reset_device_peak_memory(device: torch.device | str) -> None:
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)


def query_device_memory_gib(device: torch.device | str) -> dict[str, Optional[float]]:
    dev = torch.device(device)
    rss_gib: Optional[float] = None
    try:
        import psutil

        rss_gib = float(psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 3))
    except Exception:
        rss_gib = None

    if dev.type == "cuda" and torch.cuda.is_available():
        alloc = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
        resv = float(torch.cuda.max_memory_reserved(dev) / (1024.0 ** 3))
        return {
            "peak_allocated_gib": round(alloc, 4),
            "peak_reserved_gib": round(resv, 4),
            "process_rss_gib": round(rss_gib, 4) if rss_gib is not None else None,
        }
    return {
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "process_rss_gib": round(rss_gib, 4) if rss_gib is not None else None,
    }


def measure_task_tflops_once(fn: Callable[[], object]) -> Optional[float]:
    """
    Measure total task FLOPs (in TFLOPs, 10^12 FLOPs) for one full interpolation call
    using PyTorch's built-in `FlopCounterMode` (requires no third-party profiler packages).
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as flop_counter:
            _ = fn()
        total_flops = int(flop_counter.get_total_flops())
        return float(total_flops / 1e12)
    except Exception:
        return None


class TaskEfficiencyProfiler:
    """
    Collects per-clip task-level inference efficiency metrics (separating generation from metric scoring,
    and separating initial cold-start clips from steady-state clips).
    """

    def __init__(self, device: torch.device | str = "cpu"):
        self.device = device
        self.records: list[dict] = []
        self.measured_task_tflops: Optional[float] = None

    def record_clip(
        self,
        clip_id: str,
        e2e_s: float,
        num_input_frames: int,
        num_output_frames: int,
        num_interpolated_frames: int,
        resolution: tuple[int, int],  # (W, H)
        total_nfe: int,
        is_steady_state: bool,
        stage_stats: Optional[dict] = None,
        mem_stats: Optional[dict] = None,
    ) -> dict:
        w, h = resolution
        rec = {
            "clip_id": clip_id,
            "is_steady_state": bool(is_steady_state),
            "e2e_s": float(e2e_s),
            "ms_per_output_frame": float(1000.0 * e2e_s / max(1, num_output_frames)),
            "ms_per_interpolated_frame": float(1000.0 * e2e_s / max(1, num_interpolated_frames)),
            "num_input_frames": int(num_input_frames),
            "num_output_frames": int(num_output_frames),
            "num_interpolated_frames": int(num_interpolated_frames),
            "resolution": f"{w}x{h}",
            "total_nfe": int(total_nfe),
        }
        if stage_stats:
            for k in ("encoder_s", "dit_s", "dit_per_step_s", "decoder_s"):
                if k in stage_stats and stage_stats[k] is not None:
                    rec[k] = float(stage_stats[k])
        if mem_stats:
            rec.update(mem_stats)
        self.records.append(rec)
        return rec

    @staticmethod
    def summarize_records(
        records: list[dict],
        measured_task_tflops: Optional[float] = None,
    ) -> dict:
        if not records:
            return {"num_clips": 0}

        def _agg(subset: list[dict]) -> dict:
            out: dict = {"num_clips": len(subset)}
            timing_keys = (
                "e2e_s",
                "ms_per_output_frame",
                "ms_per_interpolated_frame",
                "encoder_s",
                "dit_s",
                "dit_per_step_s",
                "decoder_s",
            )
            for k in timing_keys:
                vals = [r[k] for r in subset if r.get(k) is not None]
                if vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    out[f"mean_{k}"] = float(np.mean(arr))
                    out[f"median_{k}"] = float(np.median(arr))
                    out[f"std_{k}"] = float(np.std(arr))

            mean_e2e = out.get("mean_e2e_s", 0.0)
            if mean_e2e and mean_e2e > 0:
                mean_out_f = float(np.mean([r["num_output_frames"] for r in subset]))
                out["effective_output_fps"] = float(mean_out_f / mean_e2e)
                if "mean_encoder_s" in out and "mean_dit_s" in out and "mean_decoder_s" in out:
                    out["stage_share_pct"] = {
                        "encoder_pct": round(100.0 * out["mean_encoder_s"] / mean_e2e, 2),
                        "dit_pct": round(100.0 * out["mean_dit_s"] / mean_e2e, 2),
                        "decoder_pct": round(100.0 * out["mean_decoder_s"] / mean_e2e, 2),
                    }

            nfes = [r["total_nfe"] for r in subset if r.get("total_nfe") is not None]
            if nfes:
                out["mean_total_nfe"] = float(np.mean(nfes))

            allocs = [r["peak_allocated_gib"] for r in subset if r.get("peak_allocated_gib") is not None]
            resvs = [r["peak_reserved_gib"] for r in subset if r.get("peak_reserved_gib") is not None]
            rss_vals = [r["process_rss_gib"] for r in subset if r.get("process_rss_gib") is not None]
            out["max_peak_allocated_gib"] = float(np.max(allocs)) if allocs else None
            out["max_peak_reserved_gib"] = float(np.max(resvs)) if resvs else None
            out["max_process_rss_gib"] = float(np.max(rss_vals)) if rss_vals else None
            return out

        steady = [r for r in records if r.get("is_steady_state", False)]
        primary = steady if steady else records
        gpu_name = None
        if torch.cuda.is_available():
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = None

        return {
            "gpu_name": gpu_name,
            "sample_resolution": records[0].get("resolution"),
            "task_tflops": measured_task_tflops,
            "primary_steady_state": _agg(primary),
            "all_clips": _agg(records),
            "used_steady_state_subset": len(steady) > 0,
        }
