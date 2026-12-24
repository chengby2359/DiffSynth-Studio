"""
Unified Post-Encode MP4 Readback 6D VFI Scorer & Geometric Diagnostics Aggregator
for Synthetic Corpora (`synth_parallax` and `synth_blender3d`).

Eliminates scoring-parity drift between 2.5D, Blender 3D, HFR, and OpenVidHD by:
  1) Validating every final MP4 container (`fast_validate_video_container`) & exact frame count;
  2) Decoding the final encoded MP4 (`decord` with FFmpeg passthrough fallback) and downscaling
     to `(240, 416)` using the exact `fast_crop_and_resize_frame` (`cv2.INTER_AREA`) pipeline
     used by `score_openvidhd.py`;
  3) Scoring on GPU with identical `SEA-RAFT` (`spring-M`, `iters=4`, `bf16`), identical
     `CurationGateConfig`, and neutral `aesthetic_score = 5.5` (matching `ingest_external_datasets.py`);
  4) Merging per-clip generation metadata (`meta/<clip>.json`) and optional geometric masks/aux
     buffers (`aux/<clip>.npz`) to compute independent foreground/boundary motion & real occlusion
     diagnostics (`extra.geom_diag`) that expose global P95 & SEA-RAFT uncertainty blind spots;
  5) Supporting lock-free `torchrun` 8-GPU sharding, strict `score_config_fingerprint` resume
     guarding, and transparent `scoring_parity_notes` reporting.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation._video_decode_worker import (
    fast_crop_and_resize_frame,
    fast_validate_video_container,
)
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    FLOW_BACKENDS,
    VFIMotionComplexityScorer,
    compute_composite_vfi_score,
    compute_linear_interp_gain,
    compute_spatial_cleanliness_metrics,
    compute_temporal_integrity_metrics,
    passes_hard_quality_gates,
)
from examples.wanvideo.vfi.data_curation.schema import (
    MOTION_BUCKETS,
    CuratedWindowRecord,
    CurationGateConfig,
    assign_motion_bucket,
    classify_source_group,
    load_window_records_jsonl,
    save_window_records_jsonl,
)
from examples.wanvideo.vfi.video_io import read_video_frames_passthrough

SYNTH_DEFAULT_AESTHETIC_SCORE = 5.5
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")


def _has_cv2() -> bool:
    try:
        import cv2  # noqa: F401

        return True
    except ImportError:
        return False


def _atomic_write_json(path: str, payload: dict) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_p, abs_p)


def compute_score_config_fingerprint(
    source_dataset: str,
    num_frames: int,
    vfi_stride: int,
    flow_backend: str,
    sea_raft_cfg: Optional[str],
    sea_raft_ckpt_path: Optional[str],
    sea_raft_iters: int,
    proxy_size: tuple[int, int] = (240, 416),
    aesthetic_score: float = SYNTH_DEFAULT_AESTHETIC_SCORE,
) -> str:
    payload = {
        "scorer_version": "v2_post_encode_mp4_area",
        "source_dataset": str(source_dataset).strip().lower(),
        "num_frames": int(num_frames),
        "vfi_stride": int(vfi_stride),
        "flow_backend": str(flow_backend),
        "sea_raft_cfg": os.path.basename(sea_raft_cfg) if sea_raft_cfg else "",
        "sea_raft_ckpt": os.path.basename(sea_raft_ckpt_path) if sea_raft_ckpt_path else "",
        "sea_raft_iters": int(sea_raft_iters),
        "proxy_size": [int(proxy_size[0]), int(proxy_size[1])],
        "aesthetic_score": round(float(aesthetic_score), 3),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def decode_media_to_proxy_u8(
    abs_path: str,
    media_type: str,
    expected_num_frames: int,
    proxy_h: int = 240,
    proxy_w: int = 416,
    has_cv2: Optional[bool] = None,
) -> tuple[np.ndarray, float]:
    """
    Decode final encoded MP4 (`video`) or PNG folder (`frame_dir`) and resize every frame to
    `(proxy_h, proxy_w)` using `fast_crop_and_resize_frame` (`cv2.INTER_AREA` when available),
    strictly enforcing container validity and exact frame count.
    """
    use_cv2 = _has_cv2() if has_cv2 is None else bool(has_cv2)

    if media_type == "frame_dir":
        from PIL import Image

        files = [
            os.path.join(abs_path, fn)
            for fn in sorted(os.listdir(abs_path))
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS
        ]
        if len(files) != expected_num_frames:
            raise ValueError(f"Frame dir `{abs_path}` has {len(files)} frames != expected {expected_num_frames}.")
        out = np.empty((expected_num_frames, proxy_h, proxy_w, 3), dtype=np.uint8)
        for i, fp in enumerate(files):
            with Image.open(fp) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            out[i] = fast_crop_and_resize_frame(arr, proxy_h, proxy_w, has_cv2=use_cv2)
        return out, 60.0

    # Video path: run fast MP4 container check first
    fast_validate_video_container(abs_path)
    fps = 60.0
    raw_frames: Optional[np.ndarray] = None

    try:
        import decord

        vr = decord.VideoReader(abs_path, num_threads=1)
        total = len(vr)
        if total != expected_num_frames:
            raise ValueError(f"MP4 `{abs_path}` has {total} frames != expected {expected_num_frames}.")
        try:
            fps_val = float(vr.get_avg_fps())
            if np.isfinite(fps_val) and fps_val > 0.0:
                fps = fps_val
        except Exception:
            pass
        raw_frames = vr.get_batch(list(range(total))).asnumpy()
    except ValueError:
        raise
    except Exception:
        pils, decoded_fps = read_video_frames_passthrough(abs_path, max_frames=expected_num_frames + 1, default_fps=60.0)
        if len(pils) != expected_num_frames:
            raise ValueError(f"MP4 `{abs_path}` decoded {len(pils)} frames != expected {expected_num_frames}.")
        fps = float(decoded_fps)
        raw_frames = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in pils], axis=0)

    out = np.empty((expected_num_frames, proxy_h, proxy_w, 3), dtype=np.uint8)
    for i in range(expected_num_frames):
        out[i] = fast_crop_and_resize_frame(raw_frames[i], proxy_h, proxy_w, has_cv2=use_cv2)
    return out, fps


def _compute_masked_geom_flow_diag(
    proxy_u8: np.ndarray,
    motion_scorer: VFIMotionComplexityScorer,
    aux_npz_path: Optional[str],
    vfi_stride: int,
) -> dict:
    """
    When geometric instance/occlusion masks exist in `aux/<clip>.npz`, compute independent
    foreground-only & silhouette-boundary motion diagnostics (preventing global P95 from
    missing small thin structures or spinning wheels covering <5% of pixels).
    """
    if not aux_npz_path or not os.path.isfile(aux_npz_path):
        return {}
    try:
        data = np.load(aux_npz_path)
    except Exception:
        return {}

    diag: dict = {}
    t_len = int(proxy_u8.shape[0])
    num_intervals = (t_len - 1) // max(1, vfi_stride)
    key_idx = [k * vfi_stride for k in range(num_intervals)]

    inst_mask = data["instance_mask"] if "instance_mask" in data else None
    if inst_mask is not None and inst_mask.ndim == 3 and inst_mask.shape[0] == t_len:
        fg_bin = inst_mask > 0  # (T, H, W)
        fg_ratio = float(fg_bin.mean())
        diag["fg_area_ratio_mean"] = round(fg_ratio, 5)

        # Compute per-instance visible area fluctuation across frames
        unique_ids = [int(uid) for uid in np.unique(inst_mask) if int(uid) > 0]
        diag["num_visible_instances"] = len(unique_ids)

        # If geometric visibility / occlusion masks were saved directly, summarize them
        if "occlusion_mask" in data:
            occ_m = data["occlusion_mask"]
            diag["true_occlusion_ratio"] = round(float((occ_m > 0).mean()), 5)
        if "disocclusion_mask" in data:
            dis_m = data["disocclusion_mask"]
            diag["true_disocclusion_ratio"] = round(float((dis_m > 0).mean()), 5)

        # If exact dense 4-frame or adjacent flow was saved, compute true foreground & boundary speeds
        flow_key = None
        for cand_k in ("flow_fwd_4f", "flow_fwd"):
            if cand_k in data:
                flow_key = cand_k
                break

        if flow_key is not None:
            fl = data[flow_key].astype(np.float32)  # (N, H, W, 2) or (N, 2, H, W)
            if fl.ndim == 4 and fl.shape[1] == 2 and fl.shape[-1] != 2:
                fl = np.transpose(fl, (0, 2, 3, 1))
            mag = np.linalg.norm(fl, axis=-1)  # (N, H, W)
            scale_step = 4.0 if flow_key == "flow_fwd" else 1.0
            h_f, w_f = int(mag.shape[1]), int(mag.shape[2])
            res_scale = 480.0 / float(max(h_f, 1))
            mag_480_4f = mag * scale_step * res_scale

            # Match mask frame axis
            if flow_key == "flow_fwd_4f" and mag_480_4f.shape[0] == len(key_idx):
                fg_sub = fg_bin[key_idx]
            else:
                fg_sub = fg_bin[: mag_480_4f.shape[0]]

            if fg_sub.shape[1:] != (h_f, w_f):
                fg_t = F.interpolate(
                    torch.from_numpy(fg_sub.astype(np.float32)).unsqueeze(1),
                    size=(h_f, w_f),
                    mode="nearest",
                ).squeeze(1).numpy() > 0.5
            else:
                fg_t = fg_sub

            fg_vals = mag_480_4f[fg_t]
            if fg_vals.size > 0:
                diag["fg_flow_mean_480p"] = round(float(fg_vals.mean()), 3)
                diag["fg_flow_p95_480p"] = round(float(np.quantile(fg_vals, 0.95)), 3)
                diag["fg_flow_max_480p"] = round(float(fg_vals.max()), 3)

            # Silhouette boundary pixels (dilate - erode via 3x3 max/min pool)
            fg_flt = torch.from_numpy(fg_t.astype(np.float32)).unsqueeze(1)
            dil = F.max_pool2d(fg_flt, kernel_size=5, stride=1, padding=2)
            ero = -F.max_pool2d(-fg_flt, kernel_size=5, stride=1, padding=2)
            bnd = ((dil - ero) > 0.5).squeeze(1).numpy()
            bnd_vals = mag_480_4f[bnd]
            if bnd_vals.size > 0:
                diag["boundary_flow_p95_480p"] = round(float(np.quantile(bnd_vals, 0.95)), 3)

    return diag


@torch.no_grad()
def score_single_synth_clip(
    abs_root: str,
    rel_path: str,
    media_type: str,
    clip_name: str,
    source_dataset: str,
    motion_scorer: VFIMotionComplexityScorer,
    num_frames: int = 65,
    vfi_stride: int = 4,
    aesthetic_score: float = SYNTH_DEFAULT_AESTHETIC_SCORE,
    device: str = "cpu",
    has_cv2: Optional[bool] = None,
    score_config_fingerprint: str = "",
) -> tuple[CuratedWindowRecord, bool, Optional[str]]:
    """
    Decode a finalized synthetic MP4/frame_dir clip, score on GPU at exact `240x416` proxy scale,
    merge `meta/<clip_name>.json` and optional `aux/<clip_name>.npz` geometric diagnostics, and
    return `(CuratedWindowRecord, gate_passed, gate_reject_reason)`.
    """
    abs_path = os.path.join(abs_root, rel_path)
    proxy_h = int(getattr(motion_scorer, "proxy_h", 240))
    proxy_w = int(getattr(motion_scorer, "proxy_w", 416))

    proxy_u8, decoded_fps = decode_media_to_proxy_u8(
        abs_path=abs_path,
        media_type=media_type,
        expected_num_frames=num_frames,
        proxy_h=proxy_h,
        proxy_w=proxy_w,
        has_cv2=has_cv2,
    )

    dev = torch.device(device)
    proxy_tchw = torch.from_numpy(proxy_u8).to(device=dev, dtype=torch.float32).permute(0, 3, 1, 2)

    m_temp = compute_temporal_integrity_metrics(proxy_tchw, device=str(dev))
    m_spat = compute_spatial_cleanliness_metrics(proxy_tchw, vfi_stride=vfi_stride, device=str(dev), assume_255=True)
    m_gain = compute_linear_interp_gain(proxy_tchw, vfi_stride=vfi_stride, device=str(dev), assume_255=True)
    m_flow = motion_scorer.score_window(proxy_tchw, vfi_stride=vfi_stride, assume_255=True)

    metrics: dict[str, float | str] = {
        **m_temp,
        **m_spat,
        **m_gain,
        **m_flow,
        "aesthetic_score": float(aesthetic_score),
        "temporal_consistency": 1.0,
    }
    q_score = float(compute_composite_vfi_score(metrics))
    bucket = assign_motion_bucket(float(metrics["flow_p95_480p"]))
    passed_gate, reject_reason = passes_hard_quality_gates(metrics, CurationGateConfig())

    # Load optional per-clip generation metadata & aux diagnostics
    extra: dict = {
        "scoring_mode": "post_encode_mp4_cv2_area_240x416",
        "aesthetic_score_source": "synthetic_fixed_anchor",
        "score_config_fingerprint": score_config_fingerprint,
        "gate_passed": bool(passed_gate),
    }
    if reject_reason:
        extra["gate_reject_reason"] = reject_reason

    meta_path = os.path.join(abs_root, "meta", f"{clip_name}.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                clip_meta = json.load(mf)
            # Keep compact summary fields in JSONL (avoid stuffing 65-frame pose matrices into JSONL)
            for keep_k in (
                "schema_version",
                "render_config_fingerprint",
                "seed",
                "template",
                "ambiguity_tier",
                "bg_source",
                "bg_video_id",
                "hdri_source",
                "asset_ids",
                "num_fg_layers",
                "occluder_type",
                "shutter_subframes",
                "use_motion_blur",
                "use_dof",
                "samples",
                "denoiser",
                "view_transform",
                "difficulty_target",
                "output_format",
                "crf",
                "gop",
                "geom_diag",
                "aux_npz_rel_path",
                "flow_verification_status",
            ):
                if keep_k in clip_meta:
                    extra[keep_k] = clip_meta[keep_k]
            extra["meta_rel_path"] = f"meta/{clip_name}.json"
        except Exception:
            pass

    aux_npz_path = os.path.join(abs_root, "aux", f"{clip_name}.npz")
    aux_diag = _compute_masked_geom_flow_diag(proxy_u8, motion_scorer, aux_npz_path, vfi_stride=vfi_stride)
    if aux_diag:
        existing_gd = dict(extra.get("geom_diag") or {})
        existing_gd.update(aux_diag)
        extra["geom_diag"] = existing_gd
        extra["aux_npz_rel_path"] = f"aux/{clip_name}.npz"

    ds_clean = source_dataset.strip().lower()
    clip_id = f"{ds_clean}/{clip_name}_s00000_e{num_frames - 1:05d}_st1"
    rec = CuratedWindowRecord(
        clip_id=clip_id,
        source_dataset=ds_clean,
        source_group=classify_source_group(ds_clean),
        path=rel_path.replace("\\", "/"),
        start_frame=0,
        end_frame=num_frames - 1,
        sample_stride=1,
        num_frames=num_frames,
        media_type=media_type,
        fps=float(decoded_fps),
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
        aesthetic_score=float(aesthetic_score),
        vfi_quality_score=q_score,
        motion_bucket=str(bucket),
        flow_backend=motion_scorer.backend,
        extra=extra,
    )
    return rec, bool(passed_gate), reject_reason


def _discover_synth_clips(synth_dir: str) -> list[tuple[str, str, str]]:
    """
    Discover rendered clips under `<synth_dir>/clips/` returning `[(clip_name, media_type, rel_path), ...]`.
    """
    clips_dir = os.path.join(os.path.abspath(synth_dir), "clips")
    if not os.path.isdir(clips_dir):
        return []
    found: list[tuple[str, str, str]] = []
    for entry in sorted(os.listdir(clips_dir)):
        abs_e = os.path.join(clips_dir, entry)
        if os.path.isfile(abs_e) and os.path.splitext(entry)[1].lower() in VIDEO_EXTS:
            if ".tmp." in entry:
                continue
            clip_name = os.path.splitext(entry)[0]
            found.append((clip_name, "video", f"clips/{entry}"))
        elif os.path.isdir(abs_e):
            imgs = [f for f in os.listdir(abs_e) if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
            if imgs:
                found.append((entry, "frame_dir", f"clips/{entry}"))
    return found


def _wait_for_all_ranks_done(work_dir: str, world_size: int, run_id: str, timeout_sec: float = 86400.0) -> None:
    deadline = time.time() + max(60.0, float(timeout_sec))
    while True:
        ready = 0
        for r in range(world_size):
            done_p = os.path.join(work_dir, f".rank_done_{r:02d}.json")
            if not os.path.isfile(done_p):
                continue
            try:
                with open(done_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                continue
            if str(meta.get("run_id")) != str(run_id):
                continue
            if meta.get("status") == "error":
                raise RuntimeError(f"Score rank {r} failed: {meta.get('error')}")
            if meta.get("status") == "ok":
                ready += 1
        if ready >= world_size:
            return
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for {world_size} score ranks in `{work_dir}` (ready={ready}).")
        time.sleep(1.0)


def score_synth_directory(
    synth_dir: str,
    source_dataset: str = "synth_blender3d",
    output_jsonl: Optional[str] = None,
    num_frames: int = 65,
    vfi_stride: int = 4,
    aesthetic_score: float = SYNTH_DEFAULT_AESTHETIC_SCORE,
    motion_scorer: Optional[VFIMotionComplexityScorer] = None,
    flow_backend: str = "sea_raft",
    sea_raft_cfg: Optional[str] = None,
    sea_raft_ckpt_path: Optional[str] = None,
    sea_raft_iters: int = 4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    rank: int = 0,
    world_size: int = 1,
    resume: bool = False,
    allow_mixed_resume: bool = False,
    run_id: Optional[str] = None,
    dist_timeout_hours: float = 24.0,
) -> tuple[str, list[CuratedWindowRecord]]:
    """
    Score all rendered clips under `<synth_dir>/clips/` using unified post-encode MP4 readback
    at `240x416` proxy resolution with strict config fingerprint guarding and optional 8-GPU sharding.
    """
    t0 = time.time()
    abs_root = os.path.abspath(synth_dir)
    ds_clean = source_dataset.strip().lower()
    default_name = "synth_blender_window_scores.jsonl" if "blender" in ds_clean else "synth_window_scores.jsonl"
    out_jsonl = os.path.abspath(output_jsonl or os.path.join(abs_root, default_name))
    score_manifest_path = os.path.join(abs_root, "score_manifest.json")

    eff_backend = motion_scorer.backend if motion_scorer is not None else flow_backend
    score_fp = compute_score_config_fingerprint(
        source_dataset=ds_clean,
        num_frames=num_frames,
        vfi_stride=vfi_stride,
        flow_backend=eff_backend,
        sea_raft_cfg=sea_raft_cfg,
        sea_raft_ckpt_path=sea_raft_ckpt_path,
        sea_raft_iters=sea_raft_iters,
        aesthetic_score=aesthetic_score,
    )

    render_manifest_fp = ""
    render_manifest_path = os.path.join(abs_root, "run_manifest.json")
    if os.path.isfile(render_manifest_path):
        try:
            with open(render_manifest_path, "r", encoding="utf-8") as rf:
                render_manifest_fp = str(json.load(rf).get("render_config_fingerprint") or "")
        except Exception:
            pass

    # Fingerprint guard on resume: refuse silently mixing scores from different flow/proxy configs
    if resume and os.path.isfile(score_manifest_path) and not allow_mixed_resume:
        try:
            with open(score_manifest_path, "r", encoding="utf-8") as sf:
                prev_sm = json.load(sf)
            prev_sfp = str(prev_sm.get("score_config_fingerprint") or "")
            prev_rfp = str(prev_sm.get("render_config_fingerprint") or "")
            if prev_sfp and prev_sfp != score_fp:
                raise ValueError(
                    f"Refusing `--resume` due to `score_config_fingerprint` mismatch: existing `{prev_sfp}` != "
                    f"current `{score_fp}` in `{score_manifest_path}`. Use a new versioned output dir or pass `--allow_mixed_resume`."
                )
            if render_manifest_fp and prev_rfp and prev_rfp != render_manifest_fp:
                raise ValueError(
                    f"Refusing `--resume` due to `render_config_fingerprint` mismatch: existing `{prev_rfp}` != "
                    f"current `{render_manifest_fp}`. Re-score without `--resume` or use a new versioned dir."
                )
        except ValueError:
            raise
        except Exception:
            pass

    clips = _discover_synth_clips(abs_root)
    if not clips:
        raise RuntimeError(f"No clips found under `{os.path.join(abs_root, 'clips')}`.")

    if motion_scorer is None:
        motion_scorer = VFIMotionComplexityScorer(backend=flow_backend, device=device)

    use_sharded = (world_size > 1) or bool(resume)
    work_dir = os.path.join(abs_root, ".score_work") if use_sharded else None
    if work_dir is not None:
        os.makedirs(work_dir, exist_ok=True)

    te_run_id = os.environ.get("TORCHELASTIC_RUN_ID", "").strip()
    if te_run_id.lower() in ("", "none"):
        te_run_id = ""
    resolved_run_id = (
        run_id
        or os.environ.get("SCORE_RUN_ID")
        or te_run_id
        or (f"ppid_{os.getppid()}_{os.environ.get('MASTER_PORT', '0')}" if world_size > 1 else f"{int(time.time())}_{os.getpid()}")
    )

    existing_by_cid: dict[str, CuratedWindowRecord] = {}
    if resume:
        cand_files = [out_jsonl] if os.path.isfile(out_jsonl) else []
        if work_dir and os.path.isdir(work_dir):
            cand_files.extend(
                os.path.join(work_dir, fn)
                for fn in sorted(os.listdir(work_dir))
                if fn.startswith("scores_rank") and fn.endswith(".jsonl")
            )
        for cf in cand_files:
            try:
                for rec in load_window_records_jsonl(cf):
                    rec_fp = str((rec.extra or {}).get("score_config_fingerprint") or "")
                    if allow_mixed_resume or (not rec_fp) or (rec_fp == score_fp):
                        existing_by_cid[rec.clip_id] = rec
            except Exception:
                continue

    my_clips = clips[rank::max(1, world_size)]
    rank_scores_path = os.path.join(work_dir, f"scores_rank{rank:02d}.jsonl") if work_dir else None
    rank_stats_path = os.path.join(work_dir, f"stats_rank{rank:02d}.json") if work_dir else None
    rank_done_path = os.path.join(work_dir, f".rank_done_{rank:02d}.json") if work_dir else None
    if work_dir and not resume and rank_scores_path and os.path.isfile(rank_scores_path):
        os.remove(rank_scores_path)

    has_cv2_flag = _has_cv2()
    rank_records: list[CuratedWindowRecord] = []
    decode_errors: list[dict] = []
    gate_rejects: Counter = Counter()
    resumed_cnt = 0

    f_rank = open(rank_scores_path, "a" if resume else "w", encoding="utf-8") if rank_scores_path else None
    try:
        pbar = tqdm(my_clips, desc=f"Scoring {ds_clean} [R{rank}/{world_size}]", disable=(rank != 0))
        for clip_name, media_type, rel_path in pbar:
            cid = f"{ds_clean}/{clip_name}_s00000_e{num_frames - 1:05d}_st1"
            if resume and cid in existing_by_cid:
                abs_p = os.path.join(abs_root, rel_path)
                try:
                    if media_type == "video":
                        fast_validate_video_container(abs_p)
                    elif not os.path.isdir(abs_p):
                        raise FileNotFoundError(abs_p)
                    rank_records.append(existing_by_cid[cid])
                    resumed_cnt += 1
                    continue
                except Exception:
                    pass

            try:
                rec, passed, reason = score_single_synth_clip(
                    abs_root=abs_root,
                    rel_path=rel_path,
                    media_type=media_type,
                    clip_name=clip_name,
                    source_dataset=ds_clean,
                    motion_scorer=motion_scorer,
                    num_frames=num_frames,
                    vfi_stride=vfi_stride,
                    aesthetic_score=aesthetic_score,
                    device=device,
                    has_cv2=has_cv2_flag,
                    score_config_fingerprint=score_fp,
                )
            except Exception as e:
                decode_errors.append({"clip_name": clip_name, "rel_path": rel_path, "error": str(e)})
                continue

            if not passed:
                gate_rejects[reason or "gate_failed"] += 1
            rank_records.append(rec)
            if f_rank is not None:
                f_rank.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                f_rank.flush()

        if f_rank is not None:
            f_rank.close()
            f_rank = None

        if rank_stats_path is not None:
            _atomic_write_json(
                rank_stats_path,
                {
                    "rank": rank,
                    "processed": len(rank_records),
                    "resumed": resumed_cnt,
                    "decode_errors": decode_errors,
                    "gate_rejects": dict(gate_rejects),
                },
            )
        if rank_done_path is not None:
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
        if f_rank is not None:
            try:
                f_rank.close()
            except Exception:
                pass
        if rank_done_path is not None:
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
        return out_jsonl, []

    if work_dir is not None:
        if world_size > 1:
            _wait_for_all_ranks_done(
                work_dir,
                world_size=world_size,
                run_id=resolved_run_id,
                timeout_sec=max(60.0, float(dist_timeout_hours) * 3600.0),
            )
        merged_by_cid: dict[str, CuratedWindowRecord] = dict(existing_by_cid) if resume else {}
        for fn in sorted(os.listdir(work_dir)):
            if fn.startswith("scores_rank") and fn.endswith(".jsonl"):
                for rec in load_window_records_jsonl(os.path.join(work_dir, fn)):
                    merged_by_cid[rec.clip_id] = rec
        valid_cids = {f"{ds_clean}/{cn}_s00000_e{num_frames - 1:05d}_st1" for cn, _, _ in clips}
        final_records = [merged_by_cid[cid] for cid in sorted(valid_cids) if cid in merged_by_cid]

        all_decode_errs = []
        for fn in sorted(os.listdir(work_dir)):
            if fn.startswith("stats_rank") and fn.endswith(".json"):
                with open(os.path.join(work_dir, fn), "r", encoding="utf-8") as stf:
                    st = json.load(stf)
                all_decode_errs.extend(st.get("decode_errors") or [])
    else:
        final_records = sorted(rank_records, key=lambda r: r.clip_id)
        all_decode_errs = decode_errors

    save_window_records_jsonl(final_records, out_jsonl)

    bkt_cnt = Counter(r.motion_bucket for r in final_records)
    tpl_cnt = Counter(str((r.extra or {}).get("template", "unknown")) for r in final_records)
    occ_cnt = Counter(str((r.extra or {}).get("occluder_type", "unknown")) for r in final_records)
    amb_cnt = Counter(str((r.extra or {}).get("ambiguity_tier", "identifiable")) for r in final_records)
    gate_pass_cnt = sum(1 for r in final_records if bool((r.extra or {}).get("gate_passed", True)))
    gate_rej_all = Counter(
        str((r.extra or {}).get("gate_reject_reason"))
        for r in final_records
        if not bool((r.extra or {}).get("gate_passed", True))
    )

    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    summary = {
        "source_dataset": ds_clean,
        "synth_dir": abs_root,
        "output_jsonl": out_jsonl,
        "score_config_fingerprint": score_fp,
        "render_config_fingerprint": render_manifest_fp,
        "discovered_clips": len(clips),
        "scored_clips": len(final_records),
        "decode_error_count": len(all_decode_errs),
        "decode_errors_sample": all_decode_errs[:15],
        "gate_pass_count": gate_pass_cnt,
        "gate_pass_ratio": round(float(gate_pass_cnt) / max(len(final_records), 1), 4),
        "gate_reject_counts": dict(sorted(gate_rej_all.items())),
        "motion_bucket_counts": {b: int(bkt_cnt.get(b, 0)) for b in MOTION_BUCKETS},
        "template_counts": dict(sorted(tpl_cnt.items())),
        "occluder_type_counts": dict(sorted(occ_cnt.items())),
        "ambiguity_tier_counts": dict(sorted(amb_cnt.items())),
        "metrics_mean": {
            "vfi_quality_score": _mean([r.vfi_quality_score for r in final_records]),
            "sharpness": _mean([r.sharpness for r in final_records]),
            "blur_ratio": _mean([r.blur_ratio for r in final_records]),
            "flow_p95_480p": _mean([r.flow_p95_480p for r in final_records]),
            "flow_residual_p95": _mean([r.flow_residual_p95 for r in final_records]),
            "flow_nonlinearity": _mean([r.flow_nonlinearity for r in final_records]),
            "occlusion_ratio": _mean([r.occlusion_ratio for r in final_records]),
            "vfi_info_gain": _mean([r.vfi_info_gain for r in final_records]),
            "linear_psnr": _mean([r.linear_psnr for r in final_records]),
        },
        "scoring_parity_notes": {
            "readback_source": "final_encoded_mp4_or_frame_dir",
            "proxy_resize": "fast_crop_and_resize_frame(240x416, cv2.INTER_AREA)" if has_cv2_flag else "PIL_BILINEAR(240x416)",
            "aesthetic_score_policy": f"fixed_anchor={aesthetic_score} (matches HFR; OpenVidHD uses real CSV scores)",
            "occlusion_metric_caveat": "quality_metrics.occlusion_ratio is SEA-RAFT MoL uncertainty>1.5 proxy; see extra.geom_diag for true geometric occlusion.",
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "world_size": int(world_size),
        "flow_backend": motion_scorer.backend,
    }
    _atomic_write_json(score_manifest_path, summary)
    sum_path = os.path.splitext(out_jsonl)[0] + "_summary.json"
    _atomic_write_json(sum_path, summary)

    print(
        f"[Synth Scorer] Scored {len(final_records):,}/{len(clips):,} clips ({ds_clean}) in {summary['elapsed_sec']:.1f}s "
        f"-> `{out_jsonl}` | gate_pass={gate_pass_cnt}/{len(final_records)} | "
        f"Q={summary['metrics_mean']['vfi_quality_score']:.3f} | sharp={summary['metrics_mean']['sharpness']:.1f} | "
        f"flow_p95={summary['metrics_mean']['flow_p95_480p']:.1f}px | buckets={summary['motion_bucket_counts']}",
        flush=True,
    )
    return out_jsonl, final_records


def _resolve_dist_rank_world() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def parse_args():
    p = argparse.ArgumentParser(
        description="Unified post-encode MP4 readback 6D VFI scorer for `synth_parallax` and `synth_blender3d`."
    )
    p.add_argument("--synth_dir", type=str, required=True, help="Root directory containing `clips/` and optional `meta/` & `aux/`.")
    p.add_argument("--source_dataset", type=str, default="synth_blender3d")
    p.add_argument("--output_jsonl", type=str, default=None)
    p.add_argument("--num_frames", type=int, default=65)
    p.add_argument("--vfi_stride", type=int, default=4)
    p.add_argument("--aesthetic_score", type=float, default=SYNTH_DEFAULT_AESTHETIC_SCORE)
    p.add_argument("--flow_backend", choices=list(FLOW_BACKENDS), default="sea_raft")
    p.add_argument("--sea_raft_repo_dir", type=str, default=None)
    p.add_argument("--sea_raft_cfg", type=str, default=None)
    p.add_argument("--sea_raft_ckpt_path", type=str, default=None)
    p.add_argument("--sea_raft_iters", type=int, default=4)
    p.add_argument("--metric_weights_dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow_mixed_resume", action="store_true")
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--dist_timeout_hours", type=float, default=24.0)
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size = _resolve_dist_rank_world()
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"

    scorer = VFIMotionComplexityScorer(
        backend=args.flow_backend,
        device=device,
        sea_raft_repo_dir=args.sea_raft_repo_dir,
        sea_raft_cfg=args.sea_raft_cfg,
        sea_raft_ckpt_path=args.sea_raft_ckpt_path,
        sea_raft_iters=args.sea_raft_iters,
        metric_weights_dir=args.metric_weights_dir,
    )
    score_synth_directory(
        synth_dir=args.synth_dir,
        source_dataset=args.source_dataset,
        output_jsonl=args.output_jsonl,
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        aesthetic_score=args.aesthetic_score,
        motion_scorer=scorer,
        flow_backend=args.flow_backend,
        sea_raft_cfg=args.sea_raft_cfg,
        sea_raft_ckpt_path=args.sea_raft_ckpt_path,
        sea_raft_iters=args.sea_raft_iters,
        device=device,
        rank=rank,
        world_size=world_size,
        resume=args.resume,
        allow_mixed_resume=args.allow_mixed_resume,
        run_id=args.run_id,
        dist_timeout_hours=args.dist_timeout_hours,
    )


if __name__ == "__main__":
    main()
