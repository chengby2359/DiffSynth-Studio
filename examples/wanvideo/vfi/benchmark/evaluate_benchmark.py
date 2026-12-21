import argparse
import datetime
import json
import os
import sys
import traceback
from typing import Optional

os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

import numpy as np
import torch
import torch.distributed as dist

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.manifest_schema import (
    SPATIAL_PROTOCOLS,
    BenchmarkManifest,
    apply_eval_spatial_protocol,
    compute_infer_config_hash,
    enable_offline_environment,
    has_complete_prediction_pngs,
    is_offline_mode,
    load_prediction_frames_png,
    load_task_raw_gt_frames,
    should_allow_legacy_unmarked_clips,
    write_json_atomic,
)
from examples.wanvideo.vfi.benchmark.metrics.distortion import (
    compute_psnr_per_frame,
    compute_ssim_per_frame,
    compute_temporal_boundary_jump,
    frames_to_uint8_array,
    partition_frame_scores,
)
from examples.wanvideo.vfi.benchmark.metrics.perceptual import (
    OfflineFloLPIPSEvaluator,
    OfflineLPIPSEvaluator,
)
from examples.wanvideo.vfi.benchmark.metrics.video_realism import (
    OfflineFIDEvaluator,
    OfflineFVDEvaluator,
)

DEFAULT_METRIC_LIST = "psnr,ssim,boundary_jump,lpips_alex,flolpips,fid,fvd"


def init_distributed(args) -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
        # Pure CPU-side `barrier` / `all_gather_object` only: use `gloo` to avoid NCCL's 480s watchdog abort.
        backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=datetime.timedelta(hours=12),
            )
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def _stat_dict(values: list[float]) -> Optional[dict]:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "count": int(len(arr)),
    }


def validate_eval_provenance(
    run_meta: dict,
    manifest: BenchmarkManifest,
    spatial_protocol: str,
    target_height: int,
    target_width: int,
    explicit_spatial_protocol: Optional[str],
    pred_dir: str,
) -> None:
    """
    Fail-fast provenance verification before loading metric models or overwriting `eval_summary.json`:
    ensures the prediction directory's recorded `manifest_hash`, `spatial_protocol`, `target_480p_size`,
    and `interp_factor` match the evaluation manifest and CLI settings.
    """
    if not isinstance(run_meta, dict) or not run_meta:
        return
    mismatches: list[str] = []

    meta_hash = run_meta.get("manifest_hash")
    if meta_hash and str(meta_hash) != str(manifest.manifest_hash):
        mismatches.append(f"manifest_hash: pred={meta_hash!r} vs eval={manifest.manifest_hash!r}")

    meta_proto = run_meta.get("spatial_protocol")
    if meta_proto and explicit_spatial_protocol is not None and str(meta_proto) != str(spatial_protocol):
        mismatches.append(f"spatial_protocol: pred={meta_proto!r} vs eval={spatial_protocol!r}")

    if spatial_protocol == "resize_crop_480p":
        meta_size = run_meta.get("target_480p_size")
        expected_size = f"{int(target_width)}x{int(target_height)}"
        if meta_size and str(meta_size) != "native" and str(meta_size) != expected_size:
            mismatches.append(f"target_480p_size: pred={meta_size!r} vs eval={expected_size!r}")

    meta_factor = run_meta.get("interp_factor")
    if meta_factor is not None and int(meta_factor) != int(manifest.interp_factor):
        mismatches.append(f"interp_factor: pred={meta_factor!r} vs eval={manifest.interp_factor!r}")

    if mismatches:
        raise ValueError(
            f"Prediction directory `{pred_dir}` metadata does not match evaluation manifest/protocol "
            f"({'; '.join(mismatches)}). Refusing to overwrite `eval_summary.json` — check `--manifest`, "
            f"`--spatial_protocol`, `--height`/`--width`, or pass `--allow_meta_mismatch` to override."
        )


def evaluate_single_method_dir(
    manifest: BenchmarkManifest,
    pred_dir: str,
    requested_metrics: set[str],
    args,
    is_dist: bool,
    rank: int,
    world_size: int,
) -> dict:
    if not manifest.has_gt:
        raise ValueError(
            f"Cannot run GT quality evaluation (`evaluate_benchmark.py`) on manifest `{manifest.name}` "
            f"because `task_mode='{manifest.task_mode}'` has no ground-truth frames. "
            "Use `export_latency_report.py` for cross-method latency summaries and `render_previews.py` "
            "for multi-method visual comparison videos."
        )
    abs_pred_dir = os.path.abspath(pred_dir)
    if not os.path.isdir(abs_pred_dir):
        raise FileNotFoundError(f"Prediction directory not found: `{abs_pred_dir}`")

    run_meta_path = os.path.join(abs_pred_dir, "run_meta.json")
    run_meta = {}
    if os.path.isfile(run_meta_path):
        with open(run_meta_path, "r", encoding="utf-8") as f:
            run_meta = json.load(f)

    spatial_protocol = args.spatial_protocol or run_meta.get("spatial_protocol", "resize_crop_480p")
    method_tag = run_meta.get("method_tag") or os.path.basename(abs_pred_dir.rstrip("\\/"))
    offline = is_offline_mode(args.offline)

    if not getattr(args, "allow_meta_mismatch", False):
        validate_eval_provenance(
            run_meta=run_meta,
            manifest=manifest,
            spatial_protocol=spatial_protocol,
            target_height=args.height,
            target_width=args.width,
            explicit_spatial_protocol=args.spatial_protocol,
            pred_dir=abs_pred_dir,
        )

    all_clips = manifest.clips[: args.max_clips] if args.max_clips is not None else manifest.clips
    my_clips = all_clips[rank::world_size]

    # Instantiate metric engines once per GPU
    lpips_alex = (
        OfflineLPIPSEvaluator(
            net="alex",
            metric_weights_dir=args.metric_weights_dir,
            offline=offline,
            device=args.device,
            batch_size=args.batch_size,
        )
        if ("lpips_alex" in requested_metrics or "flolpips" in requested_metrics)
        else None
    )
    lpips_vgg = (
        OfflineLPIPSEvaluator(
            net="vgg",
            metric_weights_dir=args.metric_weights_dir,
            offline=offline,
            device=args.device,
            batch_size=args.batch_size,
        )
        if "lpips_vgg" in requested_metrics
        else None
    )
    flolpips_eval = (
        OfflineFloLPIPSEvaluator(
            metric_weights_dir=args.metric_weights_dir,
            lpips_alex_evaluator=lpips_alex,
            offline=offline,
            device=args.device,
            batch_size=max(1, args.batch_size // 2),
        )
        if "flolpips" in requested_metrics
        else None
    )
    fid_eval = (
        OfflineFIDEvaluator(
            metric_weights_dir=args.metric_weights_dir,
            offline=offline,
            device=args.device,
            batch_size=args.batch_size,
        )
        if "fid" in requested_metrics
        else None
    )
    fvd_eval = (
        OfflineFVDEvaluator(
            metric_weights_dir=args.metric_weights_dir,
            offline=offline,
            device=args.device,
        )
        if "fvd" in requested_metrics
        else None
    )

    enforce_clip_provenance = not getattr(args, "allow_meta_mismatch", False)
    failed_clip_ids: set[str] = set()
    expected_config_hash: Optional[str] = None
    allow_legacy_unmarked = True
    if enforce_clip_provenance and isinstance(run_meta, dict) and run_meta:
        failed_clip_ids = {
            str(fc.get("clip_id"))
            for fc in (run_meta.get("failed_clips") or [])
            if isinstance(fc, dict) and fc.get("clip_id")
        }
        if run_meta.get("infer_config_hash"):
            expected_config_hash = str(run_meta["infer_config_hash"])
        elif isinstance(run_meta.get("infer_config"), dict):
            expected_config_hash = compute_infer_config_hash(run_meta["infer_config"])
        allow_legacy_unmarked = should_allow_legacy_unmarked_clips(run_meta)

    local_clip_records: list[dict] = []
    local_missing_or_failed: list[dict] = []

    for idx, task in enumerate(my_clips):
        rank_tag = f"[Eval `{method_tag}` | GPU {rank}/{world_size} | {idx + 1}/{len(my_clips)}]"
        if enforce_clip_provenance and task.clip_id in failed_clip_ids:
            local_missing_or_failed.append(
                {"clip_id": task.clip_id, "reason": "failed_in_inference_run"}
            )
            print(f"{rank_tag} INVALID `{task.clip_id}` (listed in run_meta.failed_clips).")
            continue
        if not has_complete_prediction_pngs(
            abs_pred_dir,
            task.clip_id,
            task.num_frames,
            expected_config_hash=expected_config_hash if enforce_clip_provenance else None,
            allow_legacy_unmarked=allow_legacy_unmarked,
        ):
            has_raw_pngs = has_complete_prediction_pngs(abs_pred_dir, task.clip_id, task.num_frames)
            reason = (
                "stale_or_uncommitted_prediction_config_hash"
                if (enforce_clip_provenance and has_raw_pngs)
                else "missing_or_incomplete_prediction_pngs"
            )
            local_missing_or_failed.append({"clip_id": task.clip_id, "reason": reason})
            print(f"{rank_tag} MISSING/INVALID predictions for `{task.clip_id}` ({reason}).")
            continue

        try:
            raw_gt, _ = load_task_raw_gt_frames(task)
            eval_gt = apply_eval_spatial_protocol(
                raw_gt,
                spatial_protocol=spatial_protocol,
                target_height=args.height,
                target_width=args.width,
            )
            pred_frames = load_prediction_frames_png(abs_pred_dir, task.clip_id, task.num_frames)

            if pred_frames[0].size != eval_gt[0].size:
                raise ValueError(
                    f"Resolution mismatch on `{task.clip_id}`: pred {pred_frames[0].size} vs eval_gt {eval_gt[0].size} "
                    f"under spatial_protocol=`{spatial_protocol}`."
                )

            pred_np = frames_to_uint8_array(pred_frames)
            gt_np = frames_to_uint8_array(eval_gt)

            rec: dict = {
                "clip_id": task.clip_id,
                "dataset": task.dataset,
                "subset": task.subset,
                "interp_factor": task.interp_factor,
                "num_frames": task.num_frames,
                "num_keyframes": len(task.keyframe_positions),
                "num_interpolated": len(task.interp_positions),
                "resolution": f"{eval_gt[0].size[0]}x{eval_gt[0].size[1]}",
            }

            if "psnr" in requested_metrics:
                psnr_pf = compute_psnr_per_frame(pred_np, gt_np)
                p_part = partition_frame_scores(psnr_pf, task.keyframe_positions, task.interp_positions)
                rec["psnr_interpolated"] = p_part["interpolated"]
                rec["psnr_keyframes"] = p_part["keyframes"]
                rec["psnr_all"] = p_part["all"]

            if "ssim" in requested_metrics:
                ssim_pf = compute_ssim_per_frame(pred_np, gt_np, device=args.device, batch_size=args.batch_size)
                s_part = partition_frame_scores(ssim_pf, task.keyframe_positions, task.interp_positions)
                rec["ssim_interpolated"] = s_part["interpolated"]
                rec["ssim_keyframes"] = s_part["keyframes"]
                rec["ssim_all"] = s_part["all"]

            if "boundary_jump" in requested_metrics:
                jump = compute_temporal_boundary_jump(pred_np, gt_np, task.keyframe_positions)
                rec.update(jump)

            if "lpips_alex" in requested_metrics and lpips_alex is not None:
                la_pf = lpips_alex.evaluate_sequence(pred_np, gt_np)
                if la_pf is not None:
                    la_part = partition_frame_scores(la_pf, task.keyframe_positions, task.interp_positions)
                    rec["lpips_alex_interpolated"] = la_part["interpolated"]
                    rec["lpips_alex_keyframes"] = la_part["keyframes"]
                    rec["lpips_alex_all"] = la_part["all"]

            if "lpips_vgg" in requested_metrics and lpips_vgg is not None:
                lv_pf = lpips_vgg.evaluate_sequence(pred_np, gt_np)
                if lv_pf is not None:
                    lv_part = partition_frame_scores(lv_pf, task.keyframe_positions, task.interp_positions)
                    rec["lpips_vgg_interpolated"] = lv_part["interpolated"]
                    rec["lpips_vgg_keyframes"] = lv_part["keyframes"]
                    rec["lpips_vgg_all"] = lv_part["all"]

            if "flolpips" in requested_metrics and flolpips_eval is not None:
                rec["flolpips_interpolated"] = flolpips_eval.evaluate_interpolated_frames(
                    pred_np, gt_np, task.interp_positions
                )

            if fid_eval is not None and fid_eval.available:
                fid_eval.update(pred_frames, eval_gt, task.interp_positions)

            if fvd_eval is not None and fvd_eval.available:
                fvd_eval.update(pred_np, gt_np)

            local_clip_records.append(rec)
            psnr_str = f"{rec['psnr_interpolated']:.2f}dB" if rec.get("psnr_interpolated") is not None else "n/a"
            lpips_str = f"{rec['lpips_alex_interpolated']:.4f}" if rec.get("lpips_alex_interpolated") is not None else "n/a"
            print(f"{rank_tag} `{task.clip_id}` -> PSNR(inter)={psnr_str}, LPIPS(inter)={lpips_str}")
        except Exception as e:
            local_missing_or_failed.append({"clip_id": task.clip_id, "reason": str(e)})
            print(f"{rank_tag} ERROR evaluating `{task.clip_id}`: {e}\n{traceback.format_exc()}")

    # Gather per-clip metrics and distribution activations across ranks
    if is_dist:
        g_recs = [None for _ in range(world_size)]
        g_miss = [None for _ in range(world_size)]
        dist.all_gather_object(g_recs, local_clip_records)
        dist.all_gather_object(g_miss, local_missing_or_failed)
        all_recs = [item for sub in g_recs for item in sub]
        all_miss = [item for sub in g_miss for item in sub]

        if fid_eval is not None and fid_eval.available:
            local_fid_pair = fid_eval.export_activations()
            g_fid = [None for _ in range(world_size)]
            dist.all_gather_object(g_fid, local_fid_pair)
            if rank == 0:
                fid_eval._gt_acts.clear()
                fid_eval._pred_acts.clear()
                for gt_a, pred_a in g_fid:
                    fid_eval.merge_serialized_activations(gt_a, pred_a)

        if fvd_eval is not None and fvd_eval.available:
            local_fvd_bundle = fvd_eval.export_features()
            g_fvd = [None for _ in range(world_size)]
            dist.all_gather_object(g_fvd, local_fvd_bundle)
            if rank == 0:
                fvd_eval._gt_full.clear()
                fvd_eval._pred_full.clear()
                fvd_eval._gt_16f.clear()
                fvd_eval._pred_16f.clear()
                for b in g_fvd:
                    fvd_eval.merge_serialized_features(b)
    else:
        all_recs = local_clip_records
        all_miss = local_missing_or_failed

    if rank != 0:
        return {}

    all_recs.sort(key=lambda d: d["clip_id"])
    all_miss.sort(key=lambda d: d["clip_id"])

    # Persist per-clip paired JSONL atomically for fine-grained analysis & paired win-rate computation
    jsonl_path = os.path.join(abs_pred_dir, "per_clip_metrics.jsonl")
    tmp_jsonl = f"{jsonl_path}.tmp.{os.getpid()}"
    with open(tmp_jsonl, "w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_jsonl, jsonl_path)

    scalar_keys = (
        "psnr_interpolated",
        "psnr_keyframes",
        "psnr_all",
        "ssim_interpolated",
        "ssim_keyframes",
        "ssim_all",
        "lpips_alex_interpolated",
        "lpips_alex_keyframes",
        "lpips_alex_all",
        "lpips_vgg_interpolated",
        "lpips_vgg_keyframes",
        "lpips_vgg_all",
        "flolpips_interpolated",
        "temporal_diff_mae",
        "boundary_jump_ratio",
        "norm_boundary_jump_ratio",
    )
    aggregated_metrics: dict = {}
    headline: dict = {}
    for k in scalar_keys:
        vals = [float(r[k]) for r in all_recs if r.get(k) is not None and np.isfinite(r[k])]
        st = _stat_dict(vals)
        if st is not None:
            aggregated_metrics[k] = st
            headline[k] = st["mean"]

    fid_res = fid_eval.compute() if fid_eval is not None else {"fid": None, "note": "not_requested"}
    fvd_res = fvd_eval.compute() if fvd_eval is not None else {"fvd_full": None, "fvd_16f": None, "note": "not_requested"}
    headline["fid"] = fid_res.get("fid")
    headline["fvd_full"] = fvd_res.get("fvd_full")
    headline["fvd_16f"] = fvd_res.get("fvd_16f")

    summary = {
        "method_tag": method_tag,
        "manifest_name": manifest.name,
        "manifest_hash": manifest.manifest_hash,
        "dataset": manifest.dataset,
        "subset": manifest.subset,
        "interp_factor": manifest.interp_factor,
        "spatial_protocol": spatial_protocol,
        "offline": offline,
        "num_manifest_clips": len(all_clips),
        "num_valid_clips": len(all_recs),
        "num_missing_or_failed_clips": len(all_miss),
        "completion_rate": float(len(all_recs) / max(1, len(all_clips))),
        "headline_metrics": headline,
        "detailed_statistics": aggregated_metrics,
        "distribution_metrics": {
            "fid": fid_res,
            "fvd": fvd_res,
        },
        "metric_engine_status": {
            "lpips_alex": lpips_alex.status_reason if lpips_alex is not None else "not_requested",
            "lpips_vgg": lpips_vgg.status_reason if lpips_vgg is not None else "not_requested",
            "flolpips": flolpips_eval.status_reason if flolpips_eval is not None else "not_requested",
            "fid": fid_eval.status_reason if fid_eval is not None else "not_requested",
            "fvd": fvd_eval.status_reason if fvd_eval is not None else "not_requested",
        },
        "missing_or_failed_clips": all_miss,
        "evaluated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    summary_path = os.path.join(abs_pred_dir, "eval_summary.json")
    write_json_atomic(summary_path, summary)
    print(f"\n[Eval] Saved `{summary_path}` ({len(all_recs)}/{len(all_clips)} valid clips):")
    print(json.dumps(headline, indent=2, ensure_ascii=False))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified offline multi-metric evaluator for VFI benchmark predictions."
    )
    parser.add_argument("--manifest", type=str, required=True, help="Path to benchmark manifest JSON.")
    parser.add_argument(
        "--pred_dirs",
        type=str,
        nargs="+",
        required=True,
        help="One or more method prediction directories (containing `predictions/<clip_id>/*.png`).",
    )
    parser.add_argument(
        "--spatial_protocol",
        choices=SPATIAL_PROTOCOLS,
        default=None,
        help="Spatial protocol override (auto-detected from `<pred_dir>/run_meta.json` if omitted).",
    )
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument(
        "--metrics",
        type=str,
        default=DEFAULT_METRIC_LIST,
        help=f"Comma-separated metrics (default: `{DEFAULT_METRIC_LIST}`; optional: `lpips_vgg`).",
    )
    parser.add_argument(
        "--metric_weights_dir",
        type=str,
        default=None,
        help="Local directory created by `prepare_metric_weights.py` for 100%% offline evaluation.",
    )
    parser.add_argument("--offline", action="store_true", help="Enforce 100%% pure-offline evaluation (zero network calls).")
    parser.add_argument(
        "--allow_meta_mismatch",
        action="store_true",
        help="Bypass manifest_hash / spatial_protocol / target size provenance check against `<pred_dir>/run_meta.json`.",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_clips", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.offline:
        enable_offline_environment()

    is_dist, rank, world_size, _ = init_distributed(args)
    manifest = BenchmarkManifest.load(args.manifest)
    if not manifest.has_gt:
        if is_dist and dist.is_initialized():
            dist.destroy_process_group()
        raise ValueError(
            f"Cannot run GT quality evaluation (`evaluate_benchmark.py`) on manifest `{manifest.name}` "
            f"because `task_mode='{manifest.task_mode}'` has no ground-truth frames. "
            "Use `export_latency_report.py` for cross-method latency summaries and `render_previews.py` "
            "for multi-method visual comparison videos."
        )
    requested_metrics = {m.strip().lower() for m in args.metrics.split(",") if m.strip()}

    for pdir in args.pred_dirs:
        evaluate_single_method_dir(
            manifest=manifest,
            pred_dir=pdir,
            requested_metrics=requested_metrics,
            args=args,
            is_dist=is_dist,
            rank=rank,
            world_size=world_size,
        )
        if is_dist:
            dist.barrier()

    if is_dist and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
