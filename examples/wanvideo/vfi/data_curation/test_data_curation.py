"""
Self-contained unit & integration test suite for the Wan2.1-VFI research data curation,
quality quantification, SEA-RAFT offline integration, multi-source HFR ingestion,
and 2.5D parallax occlusion synthesis pipeline.
"""

import csv
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile

import imageio
import numpy as np
from PIL import Image
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
VFI_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if VFI_DIR not in sys.path:
    sys.path.insert(0, VFI_DIR)

from dataset import OpenVidHDVFIDataset
from examples.wanvideo.vfi.data_curation._video_decode_worker import (
    FaultTolerantVideoDecodePool,
    SingleProcessVideoDecoder,
    fast_crop_and_resize_frame,
    fast_validate_video_container,
)
from examples.wanvideo.vfi.data_curation.build_curated_manifest import (
    compute_bucket_entropy_bits,
    export_random_unfiltered_baseline,
    select_stratified_subset,
    subsample_nested_half,
)
from examples.wanvideo.vfi.data_curation.ingest_external_datasets import (
    DATASET_DEFAULT_FPS,
    DATASET_DEFAULT_MIN_VIDEO_FPS,
    DATASET_DEFAULT_STRIDES,
    build_benchmark_dhash_set,
    compute_image_dhash64,
    hamming_distance64,
    ingest_and_score_external_dataset,
)
from examples.wanvideo.vfi.data_curation.prep_bvi_datasets import (
    canonicalize_bvi_scene_name,
    compute_yuv_frame_bytes,
    parse_yuv_spec_from_name,
    prepare_bvi_datasets,
)
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    DEFAULT_LOCAL_SEA_RAFT_REPO,
    VFIMotionComplexityScorer,
    _sobel_3x3_valid,
    _to_tchw_float255,
    compute_frame_transition_signals,
    compute_linear_interp_gain,
    compute_spatial_cleanliness_metrics,
    compute_temporal_integrity_metrics,
    evaluate_full_window_metrics,
    extract_sea_raft_uncertainty_heatmap,
    passes_hard_quality_gates,
    remove_affine_camera_flow,
    segment_single_shots,
)
from examples.wanvideo.vfi.data_curation.score_openvidhd import extract_stage1_candidates_on_device
from examples.wanvideo.vfi.data_curation.schema import (
    PRESET_SPECS,
    CuratedWindowRecord,
    CurationGateConfig,
    load_window_records_jsonl,
    save_window_records_jsonl,
)
from examples.wanvideo.vfi.data_curation.extract_hfr_backgrounds import (
    extract_hfr_background_pool,
    write_background_train_val_split,
)
from examples.wanvideo.vfi.data_curation.prep_gso_assets import (
    _compute_2d_rgb_grid_std_255,
    build_asset_catalog,
    discover_3d_assets,
)
from examples.wanvideo.vfi.data_curation.score_synth_clips import (
    SYNTH_DEFAULT_AESTHETIC_SCORE,
    score_synth_directory,
)
from examples.wanvideo.vfi.data_curation.synthesize_parallax_vfi import (
    OCCLUDER_TYPES,
    SPRITE_SHAPE_FAMILIES,
    compute_nyquist_safe_max_4f_rot_deg,
    render_single_parallax_clip,
    synthesize_parallax_dataset,
)
from examples.wanvideo.vfi.data_curation import blender_scene_worker as b3d_worker
from examples.wanvideo.vfi.video_io import count_video_frames_passthrough


def _make_textured_moving_clip(
    t_len: int = 65,
    h: int = 240,
    w: int = 416,
    mode: str = "clean_fg_accel",
) -> np.ndarray:
    """
    Create synthetic `(T, H, W, 3)` uint8 clips targeting specific failure/motion regimes.
    """
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    bg_base = np.stack(
        [
            120.0 + 55.0 * np.sin(xx * 0.14) * np.cos(yy * 0.14),
            115.0 + 50.0 * np.cos(xx * 0.11 + yy * 0.09),
            125.0 + 45.0 * np.sin(yy * 0.17 - xx * 0.07),
        ],
        axis=-1,
    )
    # Add sharp checkerboard micro-detail so Tenengrad sharpness is realistic
    checker = (((xx.astype(np.int32) // 6) + (yy.astype(np.int32) // 6)) % 2).astype(np.float32) * 28.0 - 14.0
    bg_base = np.clip(bg_base + checker[..., None], 0.0, 255.0)

    frames = []
    for t in range(t_len):
        tau = float(t) / max(t_len - 1, 1)
        if mode == "shot_cut" and t >= t_len // 2:
            # Completely unrelated bright warm scene after hard cut
            alt = np.stack(
                [
                    220.0 - 40.0 * np.cos(xx * 0.25),
                    60.0 + 35.0 * np.sin(yy * 0.22),
                    30.0 + 25.0 * np.cos((xx + yy) * 0.15),
                ],
                axis=-1,
            )
            frames.append(np.clip(alt, 0, 255).astype(np.uint8))
            continue

        if mode == "pulldown_dup" and t > 0 and (t % 5 == 0):
            # 3:2 pulldown duplicate frame
            frames.append(frames[-1].copy())
            continue

        if mode == "camera_pan":
            # Pure constant-velocity rigid translation (dx = 2.5 px/frame -> 10 px per 4f -> 20 px at 480p)
            shift_x = int(round(2.5 * t))
            f = np.roll(bg_base, shift=-shift_x, axis=1).copy()
        else:
            # Slight camera drift + accelerating/oscillating foreground object
            f = np.roll(bg_base, shift=-int(round(0.5 * t)), axis=1).copy()
            cx = 60.0 + 40.0 * tau + 210.0 * (tau ** 2)
            cy = 120.0 + 45.0 * np.sin(3.0 * np.pi * tau)
            mask = ((xx - cx) ** 2) / (36.0 ** 2) + ((yy - cy) ** 2) / (42.0 ** 2) <= 1.0
            fg_tex = np.stack(
                [
                    210.0 - 60.0 * np.sin((xx - cx) * 0.35),
                    55.0 + 70.0 * np.cos((yy - cy) * 0.35),
                    190.0 + 50.0 * np.sin((xx + yy) * 0.25),
                ],
                axis=-1,
            )
            f[mask] = np.clip(fg_tex[mask], 0.0, 255.0)

        if mode == "letterbox_and_logo":
            # Heavy top/bottom black bars + static high-contrast white/black subtitle grid
            f[:36, :, :] = 4.0
            f[-36:, :, :] = 4.0
            for by in range(150, 195, 6):
                for bx in range(70, 345, 6):
                    f[by : by + 3, bx : bx + 3, :] = 252.0
                    f[by + 3 : by + 6, bx + 3 : bx + 6, :] = 8.0

        frames.append(np.clip(f, 0, 255).astype(np.uint8))

    return np.stack(frames, axis=0)


def test_hard_defect_gates_and_shot_segmentation():
    print("[Test 1] Verifying shot-cut segmentation, 3:2 pulldown duplicate gate, and OCR-free overlay/letterbox gate...")
    gates = CurationGateConfig()

    clean_clip = _make_textured_moving_clip(65, mode="clean_fg_accel")
    cut_clip = _make_textured_moving_clip(140, mode="shot_cut")
    dup_clip = _make_textured_moving_clip(65, mode="pulldown_dup")
    logo_clip = _make_textured_moving_clip(65, mode="letterbox_and_logo")

    # 1. Shot segmentation splits 140-frame cut video around frame 70 into two >=65f clean shots
    shots, _ = segment_single_shots(cut_clip, min_segment_len=65)
    assert len(shots) == 2, f"Expected 2 single-shot segments around hard cut at t=70, got {shots}"
    assert shots[0][1] <= 71 and shots[1][0] >= 69

    # Cross-cut 65-frame window spanning t=40..105 must be rejected by temporal integrity gate
    cross_cut_win = cut_clip[40:105]
    m_cut = {
        **compute_temporal_integrity_metrics(cross_cut_win),
        **compute_spatial_cleanliness_metrics(cross_cut_win),
        **compute_linear_interp_gain(cross_cut_win),
    }
    ok_cut, reason_cut = passes_hard_quality_gates(m_cut, gates)
    assert not ok_cut and "shot_cut" in str(reason_cut), f"Expected shot cut rejection, got {(ok_cut, reason_cut, m_cut)}"

    # 2. 3:2 pulldown duplicate frames rejected
    m_dup = {
        **compute_temporal_integrity_metrics(dup_clip),
        **compute_spatial_cleanliness_metrics(dup_clip),
        **compute_linear_interp_gain(dup_clip),
    }
    assert m_dup["dup_ratio"] >= 0.15, f"Expected dup_ratio >= 0.15, got {m_dup['dup_ratio']}"
    ok_dup, reason_dup = passes_hard_quality_gates(m_dup, gates)
    assert not ok_dup and reason_dup == "duplicate_frames"

    # 3. Letterbox + static subtitle overlay rejected
    m_logo = {
        **compute_temporal_integrity_metrics(logo_clip),
        **compute_spatial_cleanliness_metrics(logo_clip),
        **compute_linear_interp_gain(logo_clip),
    }
    assert m_logo["letterbox_ratio"] > 0.25 and m_logo["overlay_ratio"] > 0.05, f"Unexpected spatial metrics: {m_logo}"
    ok_logo, _ = passes_hard_quality_gates(m_logo, gates)
    assert not ok_logo

    # 4. Clean foreground clip passes all gates
    m_clean = {
        **compute_temporal_integrity_metrics(clean_clip),
        **compute_spatial_cleanliness_metrics(clean_clip),
        **compute_linear_interp_gain(clean_clip),
    }
    ok_clean, reason_clean = passes_hard_quality_gates(m_clean, gates)
    assert ok_clean, f"Clean clip unexpectedly failed gate `{reason_clean}`: {m_clean}"
    print("  -> Passed!")


def test_camera_decoupling_and_nonlinearity():
    print("[Test 2] Verifying affine camera-flow subtraction & Lagrangian trajectory non-linearity...")
    # Synthetic exact flow test: constant affine pan+zoom vs localized foreground motion
    b, h, w = 1, 120, 208
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, h), torch.linspace(-1.0, 1.0, w), indexing="ij")
    cam_u = 18.0 + 3.0 * xx - 1.5 * yy
    cam_v = -6.0 + 1.0 * xx + 2.5 * yy
    pure_cam_flow = torch.stack([cam_u, cam_v], dim=0).unsqueeze(0)  # (1, 2, H, W)
    res_cam = remove_affine_camera_flow(pure_cam_flow)
    assert float(res_cam.abs().max().item()) < 1e-3, f"Expected ~0 residual for pure affine camera flow, got {res_cam.abs().max()}"

    fg_flow = pure_cam_flow.clone()
    fg_mask = (xx.abs() < 0.25) & (yy.abs() < 0.25)
    fg_flow[0, 0, fg_mask] += 32.0
    res_fg = remove_affine_camera_flow(fg_flow)
    res_p95 = float(torch.quantile(torch.norm(res_fg, dim=1).reshape(-1), 0.95).item())
    assert res_p95 > 25.0, f"Expected foreground p95 residual > 25 px, got {res_p95}"

    # End-to-end scorer comparison between constant camera pan and accelerating foreground clip
    scorer = VFIMotionComplexityScorer(backend="diff_proxy", device="cpu")
    pan_clip = _make_textured_moving_clip(65, mode="camera_pan")
    fg_clip = _make_textured_moving_clip(65, mode="clean_fg_accel")
    m_pan = evaluate_full_window_metrics(pan_clip, scorer)
    m_fg = evaluate_full_window_metrics(fg_clip, scorer)
    assert float(m_fg["flow_residual_p95"]) > float(m_pan["flow_residual_p95"]) * 2.0, (
        f"Expected foreground clip residual ({m_fg['flow_residual_p95']}) >> camera pan ({m_pan['flow_residual_p95']})"
    )
    assert float(m_fg["vfi_quality_score"]) > float(m_pan["vfi_quality_score"]), (
        f"Expected higher VFI quality score on non-linear foreground clip: {m_fg['vfi_quality_score']} vs {m_pan['vfi_quality_score']}"
    )
    print("  -> Passed!")


def test_offline_sea_raft_and_pwcnet_backends():
    print("[Test 3] Verifying offline SEA-RAFT (real local repo + DataParallel `module.` ckpt + MoL uncertainty) & PWC-Net...")
    # Verify Mixture-of-Laplace uncertainty extraction math
    dummy_info = torch.zeros((2, 4, 30, 52))
    dummy_info[:, 0] = 5.0   # weight -> ~1.0 on large-variance component
    dummy_info[:, 2] = 4.5   # log_b_0 = 4.5
    unc_map = extract_sea_raft_uncertainty_heatmap(dummy_info, var_min=0.0, var_max=10.0)
    assert unc_map.shape == (2, 1, 30, 52)
    assert abs(float(unc_map.mean().item()) - 4.5) < 0.05

    # Test real SEA-RAFT repository if available at `D:\Code\vfi\SEA-RAFT` (100% offline, no internet download!)
    if os.path.isdir(DEFAULT_LOCAL_SEA_RAFT_REPO):
        with tempfile.TemporaryDirectory() as tmpdir:
            scorer_init = VFIMotionComplexityScorer(
                backend="sea_raft",
                device="cpu",
                proxy_size=(128, 208),
                sea_raft_repo_dir=DEFAULT_LOCAL_SEA_RAFT_REPO,
                sea_raft_cfg="config/eval/spring-S.json",
                sea_raft_iters=2,
                allow_random_init_for_test=True,
            )
            # Save with `module.` prefix to verify DataParallel checkpoint stripping & offline reload
            fake_ckpt = os.path.join(tmpdir, "sea_raft_dp.pth")
            dp_sd = {f"module.{k}": v for k, v in scorer_init.model.state_dict().items()}
            torch.save(dp_sd, fake_ckpt)

            scorer_loaded = VFIMotionComplexityScorer(
                backend="sea_raft",
                device="cpu",
                proxy_size=(128, 208),
                sea_raft_repo_dir=DEFAULT_LOCAL_SEA_RAFT_REPO,
                sea_raft_cfg="config/eval/spring-S.json",
                sea_raft_ckpt_path=fake_ckpt,
                sea_raft_iters=2,
                batch_size=16,
            )
            mini_clip = _make_textured_moving_clip(17, h=128, w=208, mode="clean_fg_accel")
            flow_stats = scorer_loaded.score_window(mini_clip, vfi_stride=4)
            assert set(flow_stats.keys()) == {
                "flow_mean_480p",
                "flow_p95_480p",
                "flow_residual_p95",
                "flow_nonlinearity",
                "flow_uncertainty",
                "occlusion_ratio",
            }
            for v in flow_stats.values():
                assert np.isfinite(v), f"Non-finite SEA-RAFT stat: {flow_stats}"
            print(f"  -> Verified real SEA-RAFT (`{DEFAULT_LOCAL_SEA_RAFT_REPO}`) offline init, `module.` ckpt reload & forward!")

    # Also verify built-in PurePyTorchPWCNet scorer path (both random-init and offline `flolpips/pwc_net.pth` discovery)
    pwc_scorer = VFIMotionComplexityScorer(
        backend="pwcnet", device="cpu", proxy_size=(128, 192), allow_random_init_for_test=True
    )
    pwc_stats = pwc_scorer.score_window(_make_textured_moving_clip(17, h=128, w=192), vfi_stride=4)
    assert all(np.isfinite(v) for v in pwc_stats.values())

    # P2-7: Verify offline discovery of `flolpips/pwc_net.pth` via `metric_weights_dir` (including `module.` prefix)
    with tempfile.TemporaryDirectory() as pwc_tmp:
        pwc_path = os.path.join(pwc_tmp, "flolpips", "pwc_net.pth")
        os.makedirs(os.path.dirname(pwc_path), exist_ok=True)
        dp_pwc_sd = {f"module.{k}": v for k, v in pwc_scorer.model.state_dict().items()}
        torch.save(dp_pwc_sd, pwc_path)
        pwc_offline = VFIMotionComplexityScorer(
            backend="pwcnet",
            device="cpu",
            proxy_size=(128, 192),
            metric_weights_dir=pwc_tmp,
            allow_random_init_for_test=False,
        )
        pwc_off_stats = pwc_offline.score_window(_make_textured_moving_clip(17, h=128, w=192), vfi_stride=4)
        assert all(np.isfinite(v) for v in pwc_off_stats.values())
    print("  -> Passed!")


def test_presets_nesting_and_end_to_end_cli():
    print("[Test 4] Verifying 3-tier preset strict nesting (`ablation ⊂ main`), zero-easy `anneal`, Pilot CLI & exclude list...")
    rng = np.random.default_rng(123)
    synthetic_records: list[CuratedWindowRecord] = []
    buckets = ("easy", "medium", "hard", "extreme")
    b_flows = {"easy": 4.0, "medium": 14.0, "hard": 30.0, "extreme": 58.0}
    sources = ("openvidhd", "x4k1000fps_train", "synth_parallax")

    for i in range(240):
        b = buckets[i % 4]
        src = sources[0] if i % 5 < 3 else (sources[1] if i % 5 == 3 else sources[2])
        sharp = float(rng.uniform(12.0, 45.0))
        blur_r = float(rng.uniform(0.80, 1.02))
        q = float(rng.uniform(0.35, 0.95))
        synthetic_records.append(
            CuratedWindowRecord(
                clip_id=f"{src}/vid_{i:04d}_s00000_e00064_st1",
                source_dataset=src,
                path=f"vid_{i:04d}.mp4",
                start_frame=0,
                end_frame=64,
                sample_stride=1,
                sharpness=sharp,
                blur_ratio=blur_r,
                flow_p95_480p=b_flows[b],
                flow_residual_p95=b_flows[b] * 0.8,
                flow_nonlinearity=0.35,
                vfi_info_gain=12.0,
                linear_psnr=24.0,
                vfi_quality_score=q,
                motion_bucket=b,
            )
        )

    main_sel = select_stratified_subset(synthetic_records, PRESET_SPECS["main_100k"], target_size_override=120)
    abl_sel = subsample_nested_half(main_sel, child_target_size=60)
    ann_sel = select_stratified_subset(synthetic_records, PRESET_SPECS["anneal_20k"], target_size_override=40)

    assert len(main_sel) == 120 and len(abl_sel) == 60
    assert {r.clip_id for r in abl_sel}.issubset({r.clip_id for r in main_sel}), "ablation subset MUST be strictly nested inside main!"
    assert all(r.motion_bucket != "easy" for r in ann_sel), "anneal_20k MUST exclude easy motion clips!"
    assert all(r.blur_ratio >= 0.90 for r in ann_sel), "anneal_20k MUST enforce blur_ratio >= 0.90!"
    ent = compute_bucket_entropy_bits({b: sum(1 for r in main_sel if r.motion_bucket == b) for b in buckets})
    assert ent > 1.75, f"Expected high stratified bucket entropy (>1.75 bits), got {ent}"

    # Run `score_openvidhd.py` + `build_curated_manifest.py` on real MP4 files in a temp workspace
    with tempfile.TemporaryDirectory() as tmpdir:
        vdir = os.path.join(tmpdir, "videos")
        os.makedirs(vdir, exist_ok=True)
        csv_path = os.path.join(tmpdir, "OpenVidHD.csv")
        excl_path = os.path.join(tmpdir, "openvidhd_val_exclude_filenames.txt")

        # Write 3 videos: 1 clean 60fps clip (135f -> supports stride=1 and stride=2!), 1 pulldown clip, 1 held-out val clip
        clean_135 = _make_textured_moving_clip(135, h=240, w=416, mode="clean_fg_accel")
        dup_70 = _make_textured_moving_clip(70, h=240, w=416, mode="pulldown_dup")
        val_70 = _make_textured_moving_clip(70, h=240, w=416, mode="clean_fg_accel")

        imageio.mimwrite(os.path.join(vdir, "train_good_60fps.mp4"), clean_135, fps=60)
        imageio.mimwrite(os.path.join(vdir, "train_bad_dup.mp4"), dup_70, fps=30)
        imageio.mimwrite(os.path.join(vdir, "val_heldout.mp4"), val_70, fps=30)

        with open(excl_path, "w", encoding="utf-8") as ef:
            ef.write("val_heldout.mp4\n")

        with open(csv_path, "w", encoding="utf-8", newline="") as cf:
            writer = csv.writer(cf)
            writer.writerow(["video", "caption", "aesthetic score", "fps", "frame"])
            writer.writerow(["train_good_60fps.mp4", "A runner sprinting across a park", "5.4", "60", "135"])
            writer.writerow(["train_bad_dup.mp4", "A moving street scene", "5.1", "30", "70"])
            writer.writerow(["val_heldout.mp4", "Held out validation video", "5.8", "30", "70"])
            writer.writerow(["slideshow_junk.mp4", "A static slideshow presentation", "5.0", "30", "90"])

        score_out = os.path.join(tmpdir, "scores")
        cmd_score = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "score_openvidhd.py"),
            "--videos_dir", vdir,
            "--metadata_path", csv_path,
            "--output_dir", score_out,
            "--exclude_list", excl_path,
            "--flow_backend", "diff_proxy",
            "--num_workers", "0",
            "--max_source_videos", "10",
        ]
        subprocess.run(cmd_score, check=True)

        scored_recs = load_window_records_jsonl(os.path.join(score_out, "window_scores.jsonl"))
        assert len(scored_recs) >= 1, "Expected clean windows from `train_good_60fps.mp4`"
        assert all("val_heldout" not in r.path for r in scored_recs), "Validation video leaked into scores!"
        assert all("train_bad_dup" not in r.path for r in scored_recs), "Duplicate-frame video was not rejected!"
        assert any(r.sample_stride == 2 for r in scored_recs), "Expected 60fps 135-frame video to yield a `sample_stride=2` window!"

        # Build curated + random baseline manifests
        man_out = os.path.join(tmpdir, "manifests")
        cmd_man = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "build_curated_manifest.py"),
            "--score_jsonl", os.path.join(score_out, "window_scores.jsonl"),
            "--output_dir", man_out,
            "--preset", "custom",
            "--target_size", "2",
            "--export_random_baseline",
            "--videos_dir", vdir,
            "--pilot_pool_jsonl", os.path.join(score_out, "pilot_candidate_pool.jsonl"),
            "--exclude_list", excl_path,
        ]
        subprocess.run(cmd_man, check=True)
        assert os.path.isfile(os.path.join(man_out, "curation_audit_report.json"))
        assert os.path.isfile(os.path.join(man_out, "curation_summary.md"))
        with open(os.path.join(man_out, "random_baseline_2.jsonl"), "r", encoding="utf-8") as rf:
            rand_lines = [json.loads(x) for x in rf if x.strip()]
        assert all("val_heldout" not in r["video"] for r in rand_lines)
    print("  -> Passed!")


def test_parallax_synth_hfr_ingest_and_multisource_dataset():
    print("[Test 5] Verifying 2.5D parallax synthesizer, HFR dHash anti-leakage ingestor & multi-source OpenVidHDVFIDataset...")
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Generate 2 synthetic 2.5D parallax occlusion clips (at 160x272 -> resized to 480x832 by Dataset)
        synth_dir = os.path.join(tmpdir, "synth_root")
        scorer = VFIMotionComplexityScorer(backend="diff_proxy", device="cpu", proxy_size=(120, 208))
        synth_jsonl, synth_recs = synthesize_parallax_dataset(
            output_dir=synth_dir,
            num_clips=2,
            height=160,
            width=272,
            num_frames=65,
            occluder_prob=1.0,
            shutter_subframes=2,
            motion_scorer=scorer,
            device="cpu",
        )
        assert len(synth_recs) == 2 and os.path.isfile(synth_jsonl)

        # 2. Verify dHash perceptual duplicate detector & external HFR ingestion (`X-TEST` path auto-blocked!)
        hfr_root = os.path.join(tmpdir, "x4k_mock")
        train_seq = os.path.join(hfr_root, "train", "seqA")
        leak_seq = os.path.join(hfr_root, "X-TEST", "TEST01_leak")
        os.makedirs(train_seq, exist_ok=True)
        os.makedirs(leak_seq, exist_ok=True)

        clip_arr = render_single_parallax_clip([], height=160, width=272, num_frames=130, seed=77, device="cpu")
        for idx in range(130):
            im = Image.fromarray(clip_arr[idx])
            im.save(os.path.join(train_seq, f"{idx:05d}.png"))
            if idx < 65:
                im.save(os.path.join(leak_seq, f"{idx:05d}.png"))

        h0 = compute_image_dhash64(clip_arr[0])
        h0_copy = compute_image_dhash64(Image.fromarray(clip_arr[0]))
        assert hamming_distance64(h0, h0_copy) == 0

        hfr_jsonl = os.path.join(tmpdir, "hfr_scores.jsonl")
        hfr_recs = ingest_and_score_external_dataset(
            data_root=hfr_root,
            dataset_name="x4k1000fps_train",
            output_jsonl=hfr_jsonl,
            motion_scorer=scorer,
            sample_strides=[1, 2],
        )
        assert len(hfr_recs) >= 2, "Expected stride=1 and stride=2 windows from 130-frame HFR sequence"
        assert all("test01" not in r.path.lower() for r in hfr_recs), "X-TEST sequence must be blocked!"

        # 3. Also create a 135-frame MP4 video for multi-source `video` + `frame_dir` mixed loading
        vid_root = os.path.join(tmpdir, "vid_root")
        os.makedirs(vid_root, exist_ok=True)
        mp4_path = os.path.join(vid_root, "clip60.mp4")
        imageio.mimwrite(mp4_path, clip_arr, fps=60)

        # P2-6: Verify video-backed benchmark manifests (OpenVidHD-Val style: `source_video_path` + `gt_frame_indices`)
        # produce non-empty perceptual dHashes and block renamed external duplicates from ingestion.
        val_manifest_dir = os.path.join(tmpdir, "val_manifests")
        os.makedirs(val_manifest_dir, exist_ok=True)
        with open(os.path.join(val_manifest_dir, "openvidhd_val_65f_4x.json"), "w", encoding="utf-8") as vf:
            json.dump(
                {
                    "name": "openvidhd_val_65f_4x",
                    "clips": [
                        {
                            "clip_id": "clip60_65f_4x",
                            "source_video_path": mp4_path,
                            "gt_frame_indices": list(range(65)),
                            "num_frames": 65,
                            "fps": 60.0,
                        }
                    ],
                },
                vf,
            )
        vid_hashes = build_benchmark_dhash_set(val_manifest_dir)
        assert len(vid_hashes) >= 1, "Expected non-empty dHash set for video-backed OpenVidHD-Val manifest!"

        ext_dup_root = os.path.join(tmpdir, "ext_renamed_dup")
        os.makedirs(ext_dup_root, exist_ok=True)
        imageio.mimwrite(os.path.join(ext_dup_root, "totally_different_name.mp4"), clip_arr, fps=60)
        dup_recs = ingest_and_score_external_dataset(
            data_root=ext_dup_root,
            dataset_name="custom_hfr",
            output_jsonl=os.path.join(tmpdir, "dup_check.jsonl"),
            motion_scorer=scorer,
            sample_strides=[1],
            benchmark_manifest_dir=val_manifest_dir,
        )
        assert len(dup_recs) == 0, f"Expected video-backed dHash dedup to block renamed duplicate, got {len(dup_recs)}"
        mp4_rec = CuratedWindowRecord(
            clip_id="openvidhd/clip60_s00001_e00129_st2",
            source_dataset="openvidhd",
            path="clip60.mp4",
            start_frame=1,
            end_frame=129,
            sample_stride=2,
            num_frames=65,
            media_type="video",
            sampling_weight=2.5,
        )

        mixed_jsonl = os.path.join(tmpdir, "mixed_manifest.jsonl")
        save_window_records_jsonl([mp4_rec] + synth_recs + hfr_recs[:1], mixed_jsonl)

        multi_base = f"openvidhd={vid_root},synth_parallax={synth_dir},x4k1000fps_train={hfr_root}"
        ds = OpenVidHDVFIDataset(
            base_path=multi_base,
            metadata_path=mixed_jsonl,
            num_frames=65,
            vfi_stride=4,
            height=480,
            width=832,
            random_temporal_crop=False,
        )
        assert len(ds) == 4
        assert ds.has_custom_weights and ds._win_starts is not None

        for i in range(len(ds)):
            sample = ds[i]
            assert len(sample["video"]) == 65, f"Expected 65 GT frames, got {len(sample['video'])}"
            assert len(sample["vfi_video"]) == 17, f"Expected 17 VFI keyframes, got {len(sample['vfi_video'])}"
            assert sample["video"][0].size == (832, 480)
            # Verify exact `[::4]` keyframe alignment
            assert np.array_equal(np.asarray(sample["video"][0]), np.asarray(sample["vfi_video"][0]))
            assert np.array_equal(np.asarray(sample["video"][64]), np.asarray(sample["vfi_video"][16]))
    print("  -> Passed!")


def _reference_scatter_hist_dist(frames_u8: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    x = _to_tchw_float255(frames_u8, device=device, assume_255=True)
    t_len, _, h, w = x.shape
    l1_diff = (x[1:] - x[:-1]).abs().mean(dim=(1, 2, 3))
    gh, gw = 4, 4
    crop_h = (h // gh) * gh
    crop_w = (w // gw) * gw
    xg = x[:, :, :crop_h, :crop_w].reshape(t_len, 3, gh, crop_h // gh, gw, crop_w // gw)
    xg = xg.permute(0, 1, 2, 4, 3, 5).reshape(t_len, 3 * gh * gw, -1)
    bins = torch.clamp((xg / 16.0).long(), 0, 15)
    hist = torch.zeros((t_len, 3 * gh * gw, 16), device=x.device, dtype=torch.float32)
    hist.scatter_add_(2, bins, torch.ones_like(xg, dtype=torch.float32))
    hist = hist / max(float(xg.shape[-1]), 1.0)
    hist_dist = 0.5 * (hist[1:] - hist[:-1]).abs().sum(dim=-1).mean(dim=-1)
    return l1_diff.cpu().numpy().astype(np.float32), hist_dist.cpu().numpy().astype(np.float32)


def test_fault_tolerant_decode_pool_and_gpu_stage1():
    print("[Test 6] Verifying container validator, FaultTolerantVideoDecodePool fault recovery, chunked hist equivalence & CUDA Stage-1...")
    with tempfile.TemporaryDirectory() as tmpdir:
        vdir = os.path.join(tmpdir, "videos")
        os.makedirs(vdir, exist_ok=True)
        clip_135 = _make_textured_moving_clip(135, h=240, w=416, mode="clean_fg_accel")
        valid_mp4 = os.path.join(vdir, "valid_135.mp4")
        imageio.mimwrite(valid_mp4, clip_135, fps=60)

        # 1. fast_validate_video_container checks
        fast_validate_video_container(valid_mp4, max_video_size_mb=500.0)

        empty_mp4 = os.path.join(vdir, "empty.mp4")
        with open(empty_mp4, "wb") as f:
            f.write(b"0" * 128)
        for bad_fn, expected_substr in [
            (empty_mp4, "Empty or truncated"),
        ]:
            try:
                fast_validate_video_container(bad_fn)
                raise AssertionError(f"Expected ValueError for `{bad_fn}`")
            except ValueError as e:
                assert expected_substr in str(e), f"Unexpected error: {e}"

        garbage_mp4 = os.path.join(vdir, "garbage.mp4")
        with open(garbage_mp4, "wb") as f:
            f.write(b"\xff\x00\xfe\x80ABCD" + b"x" * 2048)
        try:
            fast_validate_video_container(garbage_mp4)
            raise AssertionError("Expected ValueError for non-ASCII header")
        except ValueError:
            pass

        trunc_mp4 = os.path.join(vdir, "trunc.mp4")
        with open(trunc_mp4, "wb") as f:
            f.write(struct.pack(">I4s", 24, b"ftyp") + b"isom" + b"\x00" * 12)
            f.write(struct.pack(">I4s", 999999, b"mdat") + b"\x00" * 2048)
        try:
            fast_validate_video_container(trunc_mp4)
            raise AssertionError("Expected ValueError for truncated MP4 box")
        except ValueError as e:
            assert "Truncated MP4 box" in str(e), f"Unexpected error: {e}"

        no_moov_mp4 = os.path.join(vdir, "no_moov.mp4")
        with open(no_moov_mp4, "wb") as f:
            f.write(struct.pack(">I4s", 24, b"ftyp") + b"isom" + b"\x00" * 12)
            f.write(struct.pack(">I4s", 2048, b"mdat") + b"\x00" * 2040)
        try:
            fast_validate_video_container(no_moov_mp4)
            raise AssertionError("Expected ValueError for missing moov")
        except ValueError as e:
            assert "moov" in str(e), f"Unexpected error: {e}"

        try:
            fast_validate_video_container(valid_mp4, max_video_size_mb=0.0001)
            raise AssertionError("Expected ValueError for oversized threshold")
        except ValueError as e:
            assert "max_video_size_mb" in str(e), f"Unexpected error: {e}"

        # 2. SingleProcessVideoDecoder vs decord.get_batch consistency & FaultTolerantVideoDecodePool recovery
        inline_dec = SingleProcessVideoDecoder(videos_dir=vdir, num_frames=65, allow_walk_fallback=False)
        ref_res = inline_dec.decode_item({"path": "valid_135.mp4", "fps": 60.0})
        assert ref_res["ok"] and ref_res["proxy_frames"].shape == (135, 240, 416, 3)

        try:
            import decord

            vr = decord.VideoReader(valid_mp4, num_threads=1)
            raw_batch = vr.get_batch(list(range(len(vr)))).asnumpy()
            del vr
            expected_batch = np.stack(
                [fast_crop_and_resize_frame(raw_batch[i], 240, 416, inline_dec._has_cv2) for i in range(len(raw_batch))],
                axis=0,
            )
            assert np.array_equal(ref_res["proxy_frames"], expected_batch), "vr.next() vs get_batch frame mismatch!"
        except ImportError:
            pass

        fault_items = [
            {"path": "valid_135.mp4", "fps": 60.0, "aesthetic_score": float("nan")},
            {"path": "fault_segfault.mp4", "_test_fault_mode": "segfault"},
            {"path": "fault_hang.mp4", "_test_fault_mode": "hang"},
            {"path": "fault_partial.mp4", "_test_fault_mode": "partial_result"},
            {"path": "missing_file.mp4"},
            {"path": "valid_135.mp4", "fps": 60.0},
        ]
        results_by_idx: list[dict] = []
        t_miss_check0 = time.time()
        with FaultTolerantVideoDecodePool(
            videos_dir=vdir,
            num_frames=65,
            num_workers=2,
            decode_timeout_sec=3,
            allow_walk_fallback=False,
        ) as pool:
            pool.start(max_slots=len(fault_items))
            for r in pool.iter_results(fault_items):
                results_by_idx.append(r)
        elapsed_pool = time.time() - t_miss_check0
        assert len(results_by_idx) == len(fault_items), f"Expected {len(fault_items)} results, got {len(results_by_idx)}"
        ok_items = [r for r in results_by_idx if r.get("ok")]
        bad_items = {r["path"]: r for r in results_by_idx if not r.get("ok")}
        assert len(ok_items) == 2, f"Expected 2 valid decodes despite faults, got {len(ok_items)} ({results_by_idx})"
        for ok_r in ok_items:
            assert np.array_equal(ok_r["proxy_frames"], ref_res["proxy_frames"]), "Pool decoded frames mismatch inline decoder!"
        assert "fault_segfault.mp4" in bad_items
        assert "fault_hang.mp4" in bad_items
        assert "fault_partial.mp4" in bad_items
        assert "missing_file.mp4" in bad_items and "not found" in bad_items["missing_file.mp4"]["error"].lower()
        assert elapsed_pool < 25.0, f"Fault recovery took unexpectedly long ({elapsed_pool:.1f}s)"

        # 3. Chunked histogram & Sobel slicing numerical equivalence + CUDA Stage-1 verification
        rng = np.random.default_rng(7)
        rand_clip = rng.integers(0, 256, size=(120, 240, 416, 3), dtype=np.uint8)
        black_clip = np.zeros((120, 240, 416, 3), dtype=np.uint8)
        devices_to_check = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for dev in devices_to_check:
            for clip_arr in (rand_clip, black_clip):
                ref_l1, ref_hd = _reference_scatter_hist_dist(clip_arr, device=dev)
                got = compute_frame_transition_signals(clip_arr, device=dev, assume_255=True)
                assert np.max(np.abs(got["l1_diff"] - ref_l1)) < 1e-6
                assert np.max(np.abs(got["hist_dist"] - ref_hd)) < 1e-6

            x_sobel = torch.randn((16, 1, 240, 416), device=dev, dtype=torch.float32) * 50.0 + 128.0
            sx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev).view(1, 1, 3, 3)
            sy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev).view(1, 1, 3, 3)
            ref_gx = torch.nn.functional.conv2d(x_sobel, sx, padding=0)
            ref_gy = torch.nn.functional.conv2d(x_sobel, sy, padding=0)
            got_gx, got_gy = _sobel_3x3_valid(x_sobel)
            assert float((got_gx - ref_gx).abs().max().item()) < 1e-3
            assert float((got_gy - ref_gy).abs().max().item()) < 1e-3

        x_sobel_64 = torch.randn((4, 1, 120, 208), dtype=torch.float64) * 50.0 + 128.0
        sx_64 = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float64).view(1, 1, 3, 3)
        sy_64 = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float64).view(1, 1, 3, 3)
        got_gx_64, got_gy_64 = _sobel_3x3_valid(x_sobel_64)
        assert float((got_gx_64 - torch.nn.functional.conv2d(x_sobel_64, sx_64, padding=0)).abs().max().item()) < 1e-11
        assert float((got_gy_64 - torch.nn.functional.conv2d(x_sobel_64, sy_64, padding=0)).abs().max().item()) < 1e-11

        for dev_s1 in (["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])):
            cands, rej = extract_stage1_candidates_on_device(
                decoded_item={"ok": True, "proxy_frames": clip_135, "fps": 60.0},
                num_frames=65,
                vfi_stride=4,
                window_step=32,
                max_windows_per_video=4,
                gates=CurationGateConfig(),
                enable_hfr_stride2=True,
                device=dev_s1,
            )
            assert len(cands) >= 1, f"Expected {dev_s1} Stage-1 candidates, got rej={rej}"
            for c in cands:
                sm = c["stage1_metrics"]
                assert all(np.isfinite(float(v)) for v in sm.values())
                win_sub = clip_135[c["start_frame"] : c["start_frame"] + (65 - 1) * c["sample_stride"] + 1 : c["sample_stride"]]
                ref_sp = compute_spatial_cleanliness_metrics(win_sub, vfi_stride=4, device=dev_s1, assume_255=True)
                ref_gn = compute_linear_interp_gain(win_sub, vfi_stride=4, device=dev_s1, assume_255=True)
                for k_m in ("sharpness", "blur_ratio", "letterbox_ratio", "overlay_ratio", "blockiness"):
                    assert abs(sm[k_m] - ref_sp[k_m]) < 1e-3, f"{dev_s1} {k_m} mismatch: {sm[k_m]} vs {ref_sp[k_m]}"
                assert abs(sm["linear_psnr"] - ref_gn["linear_psnr"]) < 1e-3

        # 4. End-to-end `score_openvidhd.py` CLI test with `--num_workers 2` + resume (`Remaining=0`)
        csv_path = os.path.join(tmpdir, "OpenVidHD.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as cf:
            writer = csv.writer(cf)
            writer.writerow(["video", "caption", "aesthetic score", "fps", "frame"])
            writer.writerow(["valid_135.mp4", "Clean moving scene", "5.4", "60", "135"])
            writer.writerow(["missing_in_csv.mp4", "Missing file", "5.2", "30", "80"])

        score_out = os.path.join(tmpdir, "scores_mp")
        cmd_base = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "score_openvidhd.py"),
            "--videos_dir", vdir,
            "--metadata_path", csv_path,
            "--output_dir", score_out,
            "--flow_backend", "diff_proxy",
            "--num_workers", "2",
            "--decode_timeout_sec", "10",
            "--heartbeat_sec", "5",
            "--stall_dump_sec", "30",
        ]
        subprocess.run(cmd_base, check=True)
        recs = load_window_records_jsonl(os.path.join(score_out, "window_scores.jsonl"))
        assert len(recs) >= 1, "Expected scored windows from `--num_workers 2` CLI run"
        with open(os.path.join(score_out, "processed_videos_rank00.txt"), "r", encoding="utf-8") as df:
            done_set = {ln.strip() for ln in df if ln.strip()}
        assert done_set == {"valid_135.mp4", "missing_in_csv.mp4"}, f"Unexpected done_set={done_set}"
        assert os.path.isfile(os.path.join(score_out, "scoring_funnel_summary.json"))

        # Re-run on same output_dir -> Remaining=0 clean exit & preserve cumulative funnel_rank00.json
        with open(os.path.join(score_out, "funnel_rank00.json"), "r", encoding="utf-8") as ff:
            prev_funnel = json.load(ff)
        subprocess.run(cmd_base, check=True)
        with open(os.path.join(score_out, "funnel_rank00.json"), "r", encoding="utf-8") as ff:
            after_funnel = json.load(ff)
        assert after_funnel == prev_funnel and after_funnel["scored_windows"] >= 1, (
            f"Expected resume to preserve funnel counts: prev={prev_funnel}, after={after_funnel}"
        )
    print("  -> Passed!")


def test_visualize_curation_and_resume_funnel():
    print("[Test 7] Verifying visualize_curation.py SVG/PNG/MP4/HTML report generation & diagnostics...")
    with tempfile.TemporaryDirectory() as tmpdir:
        pilot_dir = os.path.join(tmpdir, "pilot_5000")
        scores_dir = os.path.join(pilot_dir, "scores")
        man_dir = os.path.join(pilot_dir, "manifests")
        vdir = os.path.join(tmpdir, "videos")
        os.makedirs(scores_dir, exist_ok=True)
        os.makedirs(man_dir, exist_ok=True)
        os.makedirs(vdir, exist_ok=True)

        clip_135 = _make_textured_moving_clip(135, h=240, w=416, mode="clean_fg_accel")
        imageio.mimwrite(os.path.join(vdir, "sample_clip.mp4"), clip_135, fps=60)

        pool_recs = [
            CuratedWindowRecord(
                clip_id="openvidhd/sample_easy",
                source_dataset="openvidhd",
                path="sample_clip.mp4",
                start_frame=0,
                end_frame=64,
                sample_stride=1,
                sharpness=58.0,
                blur_ratio=0.95,
                flow_p95_480p=5.0,
                flow_residual_p95=4.0,
                flow_nonlinearity=0.18,
                occlusion_ratio=0.04,
                linear_psnr=31.0,
                vfi_info_gain=5.0,
                vfi_quality_score=0.48,
                motion_bucket="easy",
            ),
            CuratedWindowRecord(
                clip_id="openvidhd/sample_med",
                source_dataset="openvidhd",
                path="sample_clip.mp4",
                start_frame=16,
                end_frame=80,
                sample_stride=1,
                sharpness=64.0,
                blur_ratio=0.96,
                flow_p95_480p=15.0,
                flow_residual_p95=12.0,
                flow_nonlinearity=0.28,
                occlusion_ratio=0.08,
                linear_psnr=26.5,
                vfi_info_gain=9.5,
                vfi_quality_score=0.66,
                motion_bucket="medium",
            ),
            CuratedWindowRecord(
                clip_id="openvidhd/sample_hard",
                source_dataset="openvidhd",
                path="sample_clip.mp4",
                start_frame=32,
                end_frame=96,
                sample_stride=1,
                sharpness=70.0,
                blur_ratio=0.97,
                flow_p95_480p=28.0,
                flow_residual_p95=24.0,
                flow_nonlinearity=0.42,
                occlusion_ratio=0.12,
                linear_psnr=22.5,
                vfi_info_gain=13.5,
                vfi_quality_score=0.81,
                motion_bucket="hard",
            ),
            CuratedWindowRecord(
                clip_id="openvidhd/sample_ext",
                source_dataset="openvidhd",
                path="sample_clip.mp4",
                start_frame=0,
                end_frame=128,
                sample_stride=2,
                sharpness=72.0,
                blur_ratio=0.98,
                flow_p95_480p=48.0,
                flow_residual_p95=40.0,
                flow_nonlinearity=0.55,
                occlusion_ratio=0.16,
                linear_psnr=19.5,
                vfi_info_gain=16.5,
                vfi_quality_score=0.91,
                motion_bucket="extreme",
            ),
            CuratedWindowRecord(
                clip_id="openvidhd/sample_pan_drop",
                source_dataset="openvidhd",
                path="sample_clip.mp4",
                start_frame=64,
                end_frame=128,
                sample_stride=1,
                sharpness=22.0,
                blur_ratio=0.82,
                flow_p95_480p=30.0,
                flow_residual_p95=2.0,
                flow_nonlinearity=0.05,
                occlusion_ratio=0.01,
                linear_psnr=34.0,
                vfi_info_gain=2.0,
                vfi_quality_score=0.21,
                motion_bucket="hard",
            ),
        ]
        save_window_records_jsonl(pool_recs, os.path.join(scores_dir, "window_scores.jsonl"))
        save_window_records_jsonl(pool_recs[:4], os.path.join(man_dir, "curated_custom_4.jsonl"))
        with open(os.path.join(scores_dir, "scoring_funnel_summary.json"), "w", encoding="utf-8") as ff:
            json.dump(
                {
                    "stage0_stats": {"raw_total": 1000, "pilot_sampled_pool": 100, "stage0_kept": 95},
                    "stage1_window_reject_counts": {"duplicate_frames": 10, "static_overlay": 8},
                    "total_scored_clean_windows": len(pool_recs),
                },
                ff,
            )

        cmd_vis = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "visualize_curation.py"),
            "--pilot_dir", pilot_dir,
            "--videos_dir", vdir,
            "--samples_per_bucket", "1",
            "--export_preview_videos",
        ]
        subprocess.run(cmd_vis, check=True)

        vis_dir = os.path.join(pilot_dir, "visuals")
        for expected in (
            "01_funnel_and_buckets.svg",
            "02_metric_distributions.svg",
            "03_camera_decoupling_scatter.svg",
            "04_diversity_and_quality.svg",
            "05_samples_by_bucket.png",
            "06_top_vs_dropped_samples.png",
            "07_preview_buckets_2x2.mp4",
            "08_preview_top_vs_dropped.mp4",
            "diagnostics.json",
            "curation_report.html",
        ):
            fp = os.path.join(vis_dir, expected)
            assert os.path.isfile(fp) and os.path.getsize(fp) > 0, f"Missing or empty visualization output: {fp}"

        with open(os.path.join(vis_dir, "diagnostics.json"), "r", encoding="utf-8") as df:
            diag = json.load(df)
        assert diag["pool"]["num_windows"] == 5 and "custom_4" in diag["curated_splits"]
        assert len(diag["alerts"]) >= 1

        with open(os.path.join(vis_dir, "curation_report.html"), "r", encoding="utf-8") as hf:
            html_txt = hf.read()
        assert "<svg" in html_txt and "data:image/png;base64," in html_txt

        # Verify `build_curated_manifest.py --recompute_composite_score` updates Q_VFI cleanly
        recomp_src = os.path.join(tmpdir, "recomp_scores.jsonl")
        distinct_recs = [
            CuratedWindowRecord.from_dict({**r.to_dict(), "path": f"vid_{i}.mp4", "source_video_id": f"openvidhd::vid_{i}.mp4"})
            for i, r in enumerate(pool_recs[:4])
        ]
        save_window_records_jsonl(distinct_recs, recomp_src)
        recomp_out = os.path.join(tmpdir, "recomp_manifests")
        cmd_recomp = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "build_curated_manifest.py"),
            "--score_jsonl", recomp_src,
            "--output_dir", recomp_out,
            "--preset", "custom",
            "--target_size", "4",
            "--recompute_composite_score",
            "--sharpness_norm_range", "20.0,100.0",
        ]
        subprocess.run(cmd_recomp, check=True)
        recomp_recs = load_window_records_jsonl(os.path.join(recomp_out, "curated_custom_4.jsonl"))
        assert len(recomp_recs) == 4, f"Expected 4 recomputed records, got {len(recomp_recs)}"
        by_cid = {r.clip_id: r for r in recomp_recs}
        assert by_cid["openvidhd/sample_easy"].vfi_quality_score != 0.48, "Expected recomputed Q_VFI!"
    print("  -> Passed!")


def test_window_level_dhash_dedup_in_long_video():
    print("[Test 8] Verifying #4 window-level dHash anti-leakage inside a long non-16:9 external video...")
    from examples.wanvideo.vfi.data_curation.ingest_external_datasets import (
        _load_proxy_sequence,
        is_near_duplicate_of_benchmark,
    )
    from diffsynth.core.data.operators import ImageCropAndResize

    with tempfile.TemporaryDirectory() as tmpdir:
        # Build a 360-frame 4:3 (240x320) multi-shot sequence:
        #   - Shot 0 [0..14]   (15f): distinct visual scene (seed=11)
        #   - Shot 1 [15..79]  (65f): held-out benchmark clip (seed=99)
        #   - Shot 2 [80..359] (280f): clean training scene (seed=42)
        # Source-level 5-point sampling on 360f inspects {0, 90, 180, 270, 359} — NONE in [15..79]!
        # So source-level check passes, while window-level dHash MUST block [15..79] and keep Shot 2 windows.
        h, w = 240, 320
        shot0 = render_single_parallax_clip([], height=h, width=w, num_frames=15, seed=11, device="cpu")
        shot_val = render_single_parallax_clip([], height=h, width=w, num_frames=65, seed=99, device="cpu")
        shot_clean = render_single_parallax_clip([], height=h, width=w, num_frames=280, seed=42, device="cpu")
        frames_arr = np.concatenate([shot0, shot_val, shot_clean], axis=0)
        assert frames_arr.shape[0] == 360

        ext_root = os.path.join(tmpdir, "ext_hfr")
        seq_dir = os.path.join(ext_root, "long_seq")
        os.makedirs(seq_dir, exist_ok=True)
        for idx in range(frames_arr.shape[0]):
            Image.fromarray(frames_arr[idx]).save(os.path.join(seq_dir, f"{idx:05d}.png"))

        # Benchmark validation clip is frames [15..79] (65 frames)
        val_clip_dir = os.path.join(tmpdir, "val_clip")
        os.makedirs(val_clip_dir, exist_ok=True)
        val_paths = []
        for k, f_idx in enumerate(range(15, 80)):
            vp = os.path.join(val_clip_dir, f"{k:05d}.png")
            Image.fromarray(frames_arr[f_idx]).save(vp)
            val_paths.append(vp)

        man_dir = os.path.join(tmpdir, "val_manifests")
        os.makedirs(man_dir, exist_ok=True)
        with open(os.path.join(man_dir, "val_subclip.json"), "w", encoding="utf-8") as vf:
            json.dump(
                {
                    "name": "val_subclip",
                    "clips": [
                        {
                            "clip_id": "subclip_15_79",
                            "gt_frame_paths": val_paths,
                            "num_frames": 65,
                            "fps": 60.0,
                        }
                    ],
                },
                vf,
            )

        resizer = ImageCropAndResize(height=240, width=416, height_division_factor=8, width_division_factor=8)
        bench_hashes = build_benchmark_dhash_set(man_dir, resizer=resizer)
        proxy_seq, _ = _load_proxy_sequence("frame_dir", seq_dir, resizer, default_fps=60.0)
        assert not is_near_duplicate_of_benchmark(proxy_seq, bench_hashes), (
            "Test setup requires source-level 5-point check to miss [15..79] so window-level check is exercised!"
        )
        assert is_near_duplicate_of_benchmark(proxy_seq[15:80], bench_hashes), (
            "Window-level dHash check MUST catch exact validation window [15..79] even on 4:3 cropped input!"
        )

        scorer = VFIMotionComplexityScorer(backend="diff_proxy", device="cpu", proxy_size=(120, 208))
        permissive_gates = CurationGateConfig(
            max_cut_peak_ratio=100.0,
            max_hist_cut_dist=1.0,
            max_dup_ratio=1.0,
            max_overlay_ratio=1.0,
            max_letterbox_ratio=1.0,
            min_sharpness=0.0,
            min_blur_ratio=0.0,
            max_blockiness=100.0,
            max_linear_psnr=100.0,
            min_aesthetic_score=0.0,
        )
        out_jsonl = os.path.join(tmpdir, "ingested.jsonl")
        recs = ingest_and_score_external_dataset(
            data_root=ext_root,
            dataset_name="custom_hfr",
            output_jsonl=out_jsonl,
            motion_scorer=scorer,
            sample_strides=[1],
            max_windows_per_source=10,
            window_step=32,
            gates=permissive_gates,
            benchmark_manifest_dir=man_dir,
        )
        assert len(recs) >= 1, "Expected clean non-overlapping windows from Shot 2 [80..359] to be kept!"
        for r in recs:
            assert r.end_frame < 15 or r.start_frame > 79, (
                f"Candidate window [{r.start_frame}..{r.end_frame}] overlaps validation clip [15..79]!"
            )

        # #9: Verify 1-frame-shifted 65-frame window (`[1..65]` vs validation `[0..64]`, sharing 64 frames)
        #     on a fast-changing sequence is 100% caught by `compute_sequence_benchmark_hit_mask`.
        from examples.wanvideo.vfi.data_curation.ingest_external_datasets import (
            compute_sequence_benchmark_hit_mask,
        )
        rng_shift = np.random.default_rng(777)
        # Random distinct textures per frame so adjacent frames have large dHash distance (> 5)
        seq_66 = rng_shift.integers(0, 256, size=(66, 240, 416, 3), dtype=np.uint8)
        val_shift_dir = os.path.join(tmpdir, "val_shift")
        os.makedirs(val_shift_dir, exist_ok=True)
        val_shift_paths = []
        for k in range(65):
            vp = os.path.join(val_shift_dir, f"{k:05d}.png")
            Image.fromarray(seq_66[k]).save(vp)
            val_shift_paths.append(vp)
        man_shift_dir = os.path.join(tmpdir, "man_shift")
        os.makedirs(man_shift_dir, exist_ok=True)
        with open(os.path.join(man_shift_dir, "val_65.json"), "w", encoding="utf-8") as vf:
            json.dump(
                {
                    "name": "val_65",
                    "clips": [
                        {
                            "clip_id": "shift_0_64",
                            "gt_frame_paths": val_shift_paths,
                            "num_frames": 65,
                            "fps": 60.0,
                        }
                    ],
                },
                vf,
            )
        shift_hashes = build_benchmark_dhash_set(man_shift_dir, resizer=resizer)
        hit_mask = compute_sequence_benchmark_hit_mask(seq_66, shift_hashes)
        assert bool(hit_mask[0:65].any()) is True, "Exact window [0..64] must hit!"
        assert bool(hit_mask[1:66].any()) is True, "1-frame-shifted window [1..65] sharing 64 frames MUST hit!"
    print("  -> Passed!")


def test_codex_hfr_remediation_and_multigpu_ingest():
    print("[Test 9] Verifying all 12 Codex HFR remediation items, chunked shot signals & lock-free multi-rank resume...")
    from examples.wanvideo.vfi.data_curation.build_curated_manifest import summarize_corpus_quality
    from examples.wanvideo.vfi.data_curation.ingest_external_datasets import (
        build_benchmark_dhash_index,
        compute_sequence_benchmark_hit_mask,
    )
    from diffsynth.core.data.operators import ImageCropAndResize

    permissive_gates = CurationGateConfig(
        max_cut_peak_ratio=100.0,
        max_hist_cut_dist=1.0,
        max_dup_ratio=1.0,
        max_overlay_ratio=1.0,
        max_letterbox_ratio=1.0,
        min_sharpness=0.0,
        min_blur_ratio=0.0,
        max_blockiness=100.0,
        max_linear_psnr=100.0,
        min_aesthetic_score=0.0,
    )
    scorer = VFIMotionComplexityScorer(backend="diff_proxy", device="cpu", proxy_size=(120, 208))

    # 1) Chunked `compute_frame_transition_signals` exact equivalence on long (>256f) sequence
    rng_chunk = np.random.default_rng(1234)
    long_seq = rng_chunk.integers(0, 256, size=(320, 96, 128, 3), dtype=np.uint8)
    ref_sig = compute_frame_transition_signals(long_seq, device="cpu", assume_255=True, chunk_frames=1024)
    chk_sig = compute_frame_transition_signals(long_seq, device="cpu", assume_255=True, chunk_frames=64)
    assert np.max(np.abs(ref_sig["l1_diff"] - chk_sig["l1_diff"])) < 1e-6
    assert np.max(np.abs(ref_sig["hist_dist"] - chk_sig["hist_dist"])) < 1e-6

    with tempfile.TemporaryDirectory() as tmpdir:
        # 2) P1-1: 64-frame BVI-DVC zero-output Fail-Fast via CLI (and allowed with --allow_empty_output)
        bvi64_dir = os.path.join(tmpdir, "bvi64", "seq01")
        os.makedirs(bvi64_dir, exist_ok=True)
        clip_65 = _make_textured_moving_clip(65, h=128, w=208, mode="clean_fg_accel")
        for idx in range(64):
            Image.fromarray(clip_65[idx]).save(os.path.join(bvi64_dir, f"{idx:05d}.png"))

        bvi_out = os.path.join(tmpdir, "bvi_scores.jsonl")
        proc_fail = subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), "ingest_external_datasets.py"),
                "--data_root", os.path.join(tmpdir, "bvi64"),
                "--dataset_name", "bvi_dvc",
                "--output_jsonl", bvi_out,
                "--flow_backend", "diff_proxy",
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_fail.returncode != 0, "Expected non-zero exit when ingesting 64-frame BVI-DVC at num_frames=65!"
        subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), "ingest_external_datasets.py"),
                "--data_root", os.path.join(tmpdir, "bvi64"),
                "--dataset_name", "bvi_dvc",
                "--output_jsonl", bvi_out,
                "--flow_backend", "diff_proxy",
                "--device", "cpu",
                "--allow_empty_output",
            ],
            check=True,
        )
        assert os.path.isfile(os.path.join(tmpdir, "bvi_scores_ingest_summary.json"))

        # 3) P2-6 & P1-1: X-TRAIN dotted directory names (`occ008.320` vs `occ008.322`, 65f) yield distinct `clip_id`s
        xtrain_root = os.path.join(tmpdir, "xtrain")
        for sub in ("002/occ008.320", "002/occ008.322"):
            dpath = os.path.join(xtrain_root, sub)
            os.makedirs(dpath, exist_ok=True)
            for idx in range(65):
                Image.fromarray(clip_65[idx]).save(os.path.join(dpath, f"{idx:05d}.png"))
        # Also place a `TEST12_leak` dir to verify expanded `test06_..test15_` blacklist
        leak12_dir = os.path.join(xtrain_root, "TEST12_leak")
        os.makedirs(leak12_dir, exist_ok=True)
        for idx in range(65):
            Image.fromarray(clip_65[idx]).save(os.path.join(leak12_dir, f"{idx:05d}.png"))

        x_recs = ingest_and_score_external_dataset(
            data_root=xtrain_root,
            dataset_name="x4k1000fps_train",
            output_jsonl=os.path.join(tmpdir, "xtrain.jsonl"),
            motion_scorer=scorer,
            gates=permissive_gates,
        )
        assert len(x_recs) == 2, f"Expected 2 distinct X-TRAIN clips (TEST12 blocked), got {len(x_recs)}"
        assert len({r.clip_id for r in x_recs}) == 2, f"X-TRAIN dotted dir names collided: {[r.clip_id for r in x_recs]}"
        assert all(r.sample_stride == 1 for r in x_recs)

        # 4) P1-2 & P2-7: Inter4K official Train 1..800 + multi-variant master selection
        inter_root = os.path.join(tmpdir, "inter4k_multi")
        for rel_v in ("60fps/UHD/1.mp4", "60fps/UHD/801.mp4", "60fps/FHD/1.mp4", "50fps/FHD/1.mp4"):
            vp = os.path.join(inter_root, rel_v)
            os.makedirs(os.path.dirname(vp), exist_ok=True)
            imageio.mimwrite(vp, clip_65, fps=60)

        inter_recs = ingest_and_score_external_dataset(
            data_root=inter_root,
            dataset_name="inter4k",
            output_jsonl=os.path.join(tmpdir, "inter4k.jsonl"),
            motion_scorer=scorer,
            sample_strides=[1],
            gates=permissive_gates,
        )
        assert len(inter_recs) == 1, f"Expected only 60fps/UHD/1.mp4 (excluding 801 & FHD/50fps variants), got {[r.path for r in inter_recs]}"
        assert inter_recs[0].path.replace("\\", "/") == "60fps/UHD/1.mp4"
        assert inter_recs[0].source_video_id == "inter4k::1"

        inter_all_recs = ingest_and_score_external_dataset(
            data_root=inter_root,
            dataset_name="inter4k",
            output_jsonl=os.path.join(tmpdir, "inter4k_all.jsonl"),
            motion_scorer=scorer,
            sample_strides=[1],
            include_all_splits=True,
            gates=permissive_gates,
        )
        assert len(inter_all_recs) == 2, f"Expected 1.mp4 & 801.mp4 under include_all_splits=True, got {[r.path for r in inter_all_recs]}"

        # 5) P1-3: Exact Codex stride=2 parity bug (benchmark [19..83], candidate [0..128:2] sharing 32 even frames)
        rng_par = np.random.default_rng(2026)
        seq_135 = rng_par.integers(0, 256, size=(135, 128, 208, 3), dtype=np.uint8)
        cand_dir = os.path.join(tmpdir, "parity_cand", "seq0")
        bench_dir = os.path.join(tmpdir, "parity_bench_frames")
        os.makedirs(cand_dir, exist_ok=True)
        os.makedirs(bench_dir, exist_ok=True)
        for i in range(135):
            Image.fromarray(seq_135[i]).save(os.path.join(cand_dir, f"{i:05d}.png"))
        bench_paths = []
        for k, f_idx in enumerate(range(19, 84)):  # 65 frames [19..83]
            bp = os.path.join(bench_dir, f"{k:05d}.png")
            Image.fromarray(seq_135[f_idx]).save(bp)
            bench_paths.append(bp)

        par_man_dir = os.path.join(tmpdir, "parity_manifests")
        os.makedirs(par_man_dir, exist_ok=True)
        with open(os.path.join(par_man_dir, "bench_odd.json"), "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "name": "bench_odd",
                    "clips": [{"clip_id": "odd_19_83", "gt_frame_paths": bench_paths, "num_frames": 65, "fps": 60.0}],
                },
                mf,
            )
        par_recs = ingest_and_score_external_dataset(
            data_root=os.path.join(tmpdir, "parity_cand"),
            dataset_name="custom_hfr",
            output_jsonl=os.path.join(tmpdir, "parity_out.jsonl"),
            motion_scorer=scorer,
            sample_strides=[2],
            gates=permissive_gates,
            benchmark_manifest_dir=par_man_dir,
            allow_empty_output=True,
        )
        assert len(par_recs) == 0, f"Stride=2 even window [0..128:2] overlapping [19..83] MUST be blocked! Got {par_recs}"

        # 6) P1-4: Missing manifest dir fails fast; missing clip media skips+warns by default and fails under strict=True
        try:
            build_benchmark_dhash_index(os.path.join(tmpdir, "does_not_exist"))
            raise AssertionError("Expected FileNotFoundError for missing benchmark_manifest_dir")
        except FileNotFoundError:
            pass

        partial_man_dir = os.path.join(tmpdir, "partial_manifests")
        os.makedirs(partial_man_dir, exist_ok=True)
        with open(os.path.join(partial_man_dir, "partial.json"), "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "name": "partial",
                    "clips": [
                        {"clip_id": "ok_clip", "gt_frame_paths": bench_paths[:5], "num_frames": 5},
                        {"clip_id": "missing_clip", "gt_frame_paths": [os.path.join(tmpdir, "nope.png")], "num_frames": 1},
                    ],
                },
                mf,
            )
        resizer_d = ImageCropAndResize(height=240, width=416, height_division_factor=8, width_division_factor=8)
        arr_part, rep_part = build_benchmark_dhash_index(partial_man_dir, resizer=resizer_d, strict=False)
        assert arr_part.size >= 1 and rep_part["indexed_clips"] == 1 and rep_part["failed_clips_count"] == 1
        try:
            build_benchmark_dhash_index(partial_man_dir, resizer=resizer_d, strict=True)
            raise AssertionError("Expected RuntimeError when strict=True on partial benchmark manifest")
        except RuntimeError:
            pass

        # 6b) Optional disabled dHash + cross-manifest deduplication + persistent fingerprinted cache
        arr_off, rep_off = build_benchmark_dhash_index(None, resizer=resizer_d)
        assert arr_off.size == 0 and rep_off["enabled"] is False
        arr_blank, rep_blank = build_benchmark_dhash_index("   ", resizer=resizer_d)
        assert arr_blank.size == 0 and rep_blank["enabled"] is False

        dedup_man_dir = os.path.join(tmpdir, "dedup_manifests")
        os.makedirs(dedup_man_dir, exist_ok=True)
        for m_name in ("m1.json", "m2.json"):
            with open(os.path.join(dedup_man_dir, m_name), "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "name": m_name,
                        "clips": [{"clip_id": f"{m_name}_c0", "gt_frame_paths": bench_paths[:6], "num_frames": 6}],
                    },
                    mf,
                )
        cache_npz_path = os.path.join(tmpdir, "shared_bench_cache.npz")
        arr_c1, rep_c1 = build_benchmark_dhash_index(
            dedup_man_dir, resizer=resizer_d, cache_path=cache_npz_path, num_workers=2
        )
        assert rep_c1["cache_hit"] is False
        assert rep_c1["indexed_frames"] == 12 and rep_c1["unique_images_decoded"] == 6
        arr_c2, rep_c2 = build_benchmark_dhash_index(
            dedup_man_dir, resizer=resizer_d, cache_path=cache_npz_path, num_workers=2
        )
        assert rep_c2["cache_hit"] is True and np.array_equal(arr_c1, arr_c2)
        # Modifying a manifest JSON invalidates the cache automatically
        with open(os.path.join(dedup_man_dir, "m2.json"), "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "name": "m2.json",
                    "clips": [{"clip_id": "m2_c0", "gt_frame_paths": bench_paths[:8], "num_frames": 8}],
                },
                mf,
            )
        arr_c3, rep_c3 = build_benchmark_dhash_index(
            dedup_man_dir, resizer=resizer_d, cache_path=cache_npz_path, num_workers=2
        )
        assert rep_c3["cache_hit"] is False and rep_c3["unique_images_decoded"] == 8 and arr_c3.size >= arr_c1.size

        # 7) P1-5 & P2-9: Strict multi-source isolation + OpenVidHD sharded basename compat + pinned-window bounds
        iso_x_root = os.path.join(tmpdir, "iso_x")
        iso_i_root = os.path.join(tmpdir, "iso_i")
        iso_ov_root = os.path.join(tmpdir, "iso_ov")
        os.makedirs(iso_x_root, exist_ok=True)
        os.makedirs(iso_i_root, exist_ok=True)
        os.makedirs(os.path.join(iso_ov_root, "shard_01"), exist_ok=True)
        imageio.mimwrite(os.path.join(iso_i_root, "001.mp4"), clip_65, fps=60)
        imageio.mimwrite(os.path.join(iso_ov_root, "shard_01", "nested_ov.mp4"), clip_65, fps=60)

        # Missing mapping key fails immediately at init
        man_iso = os.path.join(tmpdir, "iso.jsonl")
        save_window_records_jsonl(
            [
                CuratedWindowRecord(
                    clip_id="x4k/001_s0_e64_st1",
                    source_dataset="x4k1000fps_train",
                    path="001.mp4",
                    start_frame=0,
                    end_frame=64,
                    sample_stride=1,
                    num_frames=65,
                    media_type="video",
                )
            ],
            man_iso,
        )
        try:
            OpenVidHDVFIDataset(base_path=f"inter4k={iso_i_root}", metadata_path=man_iso)
            raise AssertionError("Expected KeyError when source_base_map omits manifest source_dataset")
        except KeyError:
            pass

        # Even when both keys mapped, missing x4k/001.mp4 MUST NOT cross-read inter4k/001.mp4!
        ds_iso = OpenVidHDVFIDataset(
            base_path=f"x4k1000fps_train={iso_x_root},inter4k={iso_i_root}",
            metadata_path=man_iso,
            max_retries=1,
        )
        try:
            _ = ds_iso[0]
            raise AssertionError("Dataset illegally fell back across roots to inter4k/001.mp4!")
        except RuntimeError:
            pass

        # OpenVidHD bare filename in shard subdirectory STILL works!
        man_ov = os.path.join(tmpdir, "ov_shard.jsonl")
        save_window_records_jsonl(
            [
                CuratedWindowRecord(
                    clip_id="openvidhd/nested_ov_s0_e64_st1",
                    source_dataset="openvidhd",
                    path="nested_ov.mp4",
                    start_frame=0,
                    end_frame=64,
                    sample_stride=1,
                    num_frames=65,
                    media_type="video",
                )
            ],
            man_ov,
        )
        ds_ov = OpenVidHDVFIDataset(
            base_path=f"openvidhd={iso_ov_root},inter4k={iso_i_root}",
            metadata_path=man_ov,
            max_retries=1,
        )
        assert len(ds_ov[0]["video"]) == 65

        # P2-9: Pinned window [60, 124] on 100-frame video MUST raise error rather than shifting to [35, 99]
        clip_100 = _make_textured_moving_clip(100, h=128, w=208, mode="clean_fg_accel")
        imageio.mimwrite(os.path.join(iso_i_root, "short100.mp4"), clip_100, fps=60)
        man_oob = os.path.join(tmpdir, "oob.jsonl")
        save_window_records_jsonl(
            [
                CuratedWindowRecord(
                    clip_id="inter4k/short100_s60_e124_st1",
                    source_dataset="inter4k",
                    path="short100.mp4",
                    start_frame=60,
                    end_frame=124,
                    sample_stride=1,
                    num_frames=65,
                    media_type="video",
                )
            ],
            man_oob,
        )
        ds_oob = OpenVidHDVFIDataset(base_path=f"inter4k={iso_i_root}", metadata_path=man_oob, max_retries=1)
        try:
            _ = ds_oob[0]
            raise AssertionError("Expected RuntimeError when pinned window [60, 124] exceeds 100-frame video!")
        except RuntimeError:
            pass

        # 8) P2-8: `anneal_20k` filters preset eligibility BEFORE overlap dedup (Hard window preserved!)
        r_easy = CuratedWindowRecord(
            clip_id="inter4k/v1_easy",
            source_dataset="inter4k",
            path="v1.mp4",
            start_frame=0,
            end_frame=64,
            sharpness=60.0,
            blur_ratio=0.98,
            vfi_quality_score=0.95,
            motion_bucket="easy",
        )
        r_hard = CuratedWindowRecord(
            clip_id="inter4k/v1_hard",
            source_dataset="inter4k",
            path="v1.mp4",
            start_frame=16,
            end_frame=80,
            sharpness=58.0,
            blur_ratio=0.96,
            vfi_quality_score=0.72,
            motion_bucket="hard",
        )
        ann_res = select_stratified_subset([r_easy, r_hard], PRESET_SPECS["anneal_20k"], target_size_override=5)
        assert len(ann_res) == 1 and ann_res[0].clip_id == "inter4k/v1_hard", (
            f"anneal_20k lost qualified Hard window to overlapping Easy window: {ann_res}"
        )
        sum_ann = summarize_corpus_quality(ann_res, "anneal_test")
        assert sum_ann["source_dataset_counts"] == {"inter4k": 1}

        # P2-6: `build_curated_manifest.py` detects clip_id collision across merged JSONLs
        col_a = os.path.join(tmpdir, "col_a.jsonl")
        col_b = os.path.join(tmpdir, "col_b.jsonl")
        save_window_records_jsonl([r_hard], col_a)
        r_hard_conflict = CuratedWindowRecord(
            clip_id="inter4k/v1_hard",
            source_dataset="inter4k",
            path="DIFFERENT_v2.mp4",
            start_frame=16,
            end_frame=80,
            sharpness=58.0,
            blur_ratio=0.96,
            vfi_quality_score=0.72,
            motion_bucket="hard",
        )
        save_window_records_jsonl([r_hard_conflict], col_b)
        proc_col = subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), "build_curated_manifest.py"),
                "--score_jsonl", f"{col_a},{col_b}",
                "--output_dir", os.path.join(tmpdir, "col_out"),
                "--preset", "custom",
                "--target_size", "2",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_col.returncode != 0, "Expected clip_id collision across merged JSONLs to fail!"

        # 9) P2-10: Single leaf frame_dir passed directly as `--data_root` stores `path="."` and reads back cleanly
        single_leaf = os.path.join(tmpdir, "leaf_only_clip")
        os.makedirs(single_leaf, exist_ok=True)
        for idx in range(65):
            Image.fromarray(clip_65[idx]).save(os.path.join(single_leaf, f"{idx:05d}.png"))
        leaf_jsonl = os.path.join(tmpdir, "leaf.jsonl")
        leaf_recs = ingest_and_score_external_dataset(
            data_root=single_leaf,
            dataset_name="custom_hfr",
            output_jsonl=leaf_jsonl,
            motion_scorer=scorer,
            sample_strides=[1],
            gates=permissive_gates,
        )
        assert len(leaf_recs) == 1 and leaf_recs[0].path == "."
        ds_leaf = OpenVidHDVFIDataset(base_path=f"custom_hfr={single_leaf}", metadata_path=leaf_jsonl, max_retries=1)
        assert len(ds_leaf[0]["video"]) == 65

        # 10) P2-11: SportsSloMo 30fps slow-mo MP4 admission + capture_fps decoupling + 2-rank sharding & resume
        sports_root = os.path.join(tmpdir, "sports_30fps")
        os.makedirs(sports_root, exist_ok=True)
        for nm in ("clip_0001.mp4", "clip_0002.mp4"):
            imageio.mimwrite(os.path.join(sports_root, nm), clip_65, fps=30)

        sports_out = os.path.join(tmpdir, "sports_sharded.jsonl")
        sports_work = os.path.join(tmpdir, "sports_work")
        shared_rid = "test_2rank_run"
        # Worker rank 1 first, then rank 0 merges both ranks lock-free
        ingest_and_score_external_dataset(
            data_root=sports_root,
            dataset_name="sportsslomo",
            output_jsonl=sports_out,
            motion_scorer=scorer,
            sample_strides=[1],
            gates=permissive_gates,
            work_dir=sports_work,
            rank=1,
            world_size=2,
            run_id=shared_rid,
        )
        r0_recs = ingest_and_score_external_dataset(
            data_root=sports_root,
            dataset_name="sportsslomo",
            output_jsonl=sports_out,
            motion_scorer=scorer,
            sample_strides=[1],
            gates=permissive_gates,
            work_dir=sports_work,
            rank=0,
            world_size=2,
            run_id=shared_rid,
        )
        assert len(r0_recs) == 2, f"Expected 2 merged SportsSloMo 30fps MP4 clips across 2 ranks, got {len(r0_recs)}"
        for r in r0_recs:
            assert abs(r.fps - 240.0) < 1e-3, f"Expected capture fps=240.0, got {r.fps}"
            assert abs(float(r.extra["container_fps"]) - 30.0) < 1e-2

        # Resume mode skips all completed sources and preserves merged output
        resumed_recs = ingest_and_score_external_dataset(
            data_root=sports_root,
            dataset_name="sportsslomo",
            output_jsonl=sports_out,
            motion_scorer=scorer,
            sample_strides=[1],
            gates=permissive_gates,
            resume=True,
            work_dir=sports_work,
            rank=0,
            world_size=1,
            run_id="resume_run",
        )
        assert len(resumed_recs) == 2
    print("  -> Passed!")


def _rgb_clip_to_yuv420p_bytes(frames_rgb_u8: np.ndarray) -> bytes:
    """Convert `(T, H, W, 3)` RGB uint8 array (even H, W) to raw planar `yuv420p` bytes."""
    t_len, h, w, _ = frames_rgb_u8.shape
    assert h % 2 == 0 and w % 2 == 0
    chunks: list[bytes] = []
    for t in range(t_len):
        rgb = frames_rgb_u8[t].astype(np.float32)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        y = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0, 255).astype(np.uint8)
        u_full = np.clip(-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0, 0, 255)
        v_full = np.clip(0.5 * r - 0.418688 * g - 0.081312 * b + 128.0, 0, 255)
        u = u_full.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)).astype(np.uint8)
        v = v_full.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)).astype(np.uint8)
        chunks.append(y.tobytes())
        chunks.append(u.tobytes())
        chunks.append(v.tobytes())
    return b"".join(chunks)


def test_bvi_hfr_and_bvi_vfi_prep_dedup_and_ingest():
    print("[Test 10] Verifying BVI-HFR (.yuv zip stream) & BVI-VFI (GT .mp4 zip) prep, cross-corpus dedup & multi-source ingest...")
    # 1. Verify dataset default registries
    for ds_key in ("bvi_hfr", "bvi_vfi"):
        assert DATASET_DEFAULT_STRIDES[ds_key] == (1, 2, 4)
        assert DATASET_DEFAULT_FPS[ds_key] == 120.0
        assert DATASET_DEFAULT_MIN_VIDEO_FPS[ds_key] == 45.0

    # 2. Verify canonical scene matching across real BVI-HFR / BVI-VFI filenames (zero false collisions)
    assert canonicalize_bvi_scene_name("Source Sequences - 120 Hz/bobblehead-120fps-360-1920x1080.yuv") == "bobblehead"
    assert canonicalize_bvi_scene_name("bobblehead_1920x1080_120fps_GT.mp4") == "bobblehead"
    assert canonicalize_bvi_scene_name("Source Sequences - 120 Hz/catch_track-120fps-360-1920x1080.yuv") == "catchtrack"
    assert canonicalize_bvi_scene_name("catch_track_1920x1080_120fps_GT.mp4") == "catchtrack"
    assert canonicalize_bvi_scene_name("water_ripples-120fps-360-1920x1080.yuv") == canonicalize_bvi_scene_name("water_ripples_1920x1080_120fps_GT.mp4")
    distinct_scenes = [
        "catch_1920x1080_120fps_GT.mp4",
        "catch_track_1920x1080_120fps_GT.mp4",
        "ready_1920x1080_120fps_GT.mp4",
        "readysetgo_1920x1080_120fps_GT.mp4",
        "yacht_1920x1080_120fps_GT.mp4",
        "yacht_ride_1920x1080_120fps_GT.mp4",
        "1runner_1920x1080_120fps_GT.mp4",
        "3runners_1920x1080_120fps_GT.mp4",
    ]
    assert len({canonicalize_bvi_scene_name(s) for s in distinct_scenes}) == len(distinct_scenes)

    w_p, h_p, fps_p, pf_p = parse_yuv_spec_from_name("Source Sequences - 120 Hz/bobblehead-120fps-360-1920x1080.yuv")
    assert (w_p, h_p, fps_p, pf_p) == (1920, 1080, 120.0, "yuv420p")
    assert parse_yuv_spec_from_name("mini-60fps-160x96.yuv") == (160, 96, 60.0, "yuv420p")
    assert compute_yuv_frame_bytes(1920, 1080, "yuv420p") * 1200 == 3732480000

    with tempfile.TemporaryDirectory() as tmpdir:
        clip_small = _make_textured_moving_clip(65, h=240, w=416, mode="clean_fg_accel")
        yuv_bytes = _rgb_clip_to_yuv420p_bytes(clip_small)
        src_mp4 = os.path.join(tmpdir, "src_120fps.mp4")
        imageio.mimwrite(src_mp4, clip_small, fps=120)

        # Build mock BVI-HFR zip (with spaces in dir name + __MACOSX junk)
        hfr_zip = os.path.join(tmpdir, "Source_Sequences_120Hz.zip")
        with zipfile.ZipFile(hfr_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("Source Sequences - 120 Hz/bobblehead-120fps-360-416x240.yuv", yuv_bytes)
            zf.writestr("Source Sequences - 120 Hz/catch_track-120fps-360-416x240.yuv", yuv_bytes)
            zf.writestr("__MACOSX/Source Sequences - 120 Hz/._bobblehead-120fps-360-416x240.yuv", b"junk")

        # Build mock BVI-VFI zip (2 overlapping with BVI-HFR + 1 unique scene)
        vfi_zip = os.path.join(tmpdir, "bvi_vfi_1080p_120hz_gt.zip")
        with zipfile.ZipFile(vfi_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(src_mp4, arcname="bobblehead_416x240_120fps_GT.mp4")
            zf.write(src_mp4, arcname="catch_track_416x240_120fps_GT.mp4")
            zf.write(src_mp4, arcname="beauty_416x240_120fps_GT.mp4")

        hfr_out = os.path.join(tmpdir, "bvi_hfr")
        vfi_out = os.path.join(tmpdir, "bvi_vfi")
        sum_json = os.path.join(tmpdir, "prep_bvi_summary.json")

        summary = prepare_bvi_datasets(
            bvi_hfr_raw=hfr_zip,
            bvi_hfr_out_dir=hfr_out,
            bvi_vfi_raw=vfi_zip,
            bvi_vfi_out_dir=vfi_out,
            dedup_vfi_against_hfr=True,
            jobs=2,
            ffmpeg_threads=1,
            summary_json_path=sum_json,
        )
        assert os.path.isfile(sum_json)
        assert summary["bvi_hfr"]["ready_mp4_count"] == 2
        assert summary["bvi_hfr"]["converted"] == 2
        assert summary["bvi_vfi"]["ready_mp4_count"] == 1
        assert summary["bvi_vfi"]["ready_mp4_files"] == ["beauty_416x240_120fps_GT.mp4"]
        assert len(summary["bvi_vfi"]["skipped_overlap_with_hfr"]) == 2

        # Re-running prep must resume cleanly with 0 re-encodes
        summary_resume = prepare_bvi_datasets(
            bvi_hfr_raw=hfr_zip,
            bvi_hfr_out_dir=hfr_out,
            bvi_vfi_raw=vfi_zip,
            bvi_vfi_out_dir=vfi_out,
            dedup_vfi_against_hfr=True,
            jobs=2,
            ffmpeg_threads=1,
        )
        assert summary_resume["bvi_hfr"]["converted"] == 0 and summary_resume["bvi_hfr"]["skipped_existing"] == 2
        assert summary_resume["bvi_vfi"]["converted"] == 0 and summary_resume["bvi_vfi"]["skipped_existing"] == 1

        # All-overlapping BVI-VFI archive must NOT create an empty output directory
        vfi_only_dup_zip = os.path.join(tmpdir, "bvi_vfi_only_dup.zip")
        with zipfile.ZipFile(vfi_only_dup_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(src_mp4, arcname="bobblehead_416x240_120fps_GT.mp4")
        vfi_empty_out = os.path.join(tmpdir, "bvi_vfi_should_not_exist")
        sum_dup_only = prepare_bvi_datasets(
            bvi_hfr_raw=None,
            bvi_hfr_out_dir=hfr_out,
            bvi_vfi_raw=vfi_only_dup_zip,
            bvi_vfi_out_dir=vfi_empty_out,
            dedup_vfi_against_hfr=True,
            jobs=1,
            ffmpeg_threads=1,
        )
        assert sum_dup_only["bvi_vfi"]["ready_mp4_count"] == 0
        assert not os.path.exists(vfi_empty_out), "Should not create empty dir when 100% of BVI-VFI entries overlap BVI-HFR"

        # Truncated raw YUV must fail fast with size divisibility error
        bad_yuv_zip = os.path.join(tmpdir, "bad_yuv.zip")
        with zipfile.ZipFile(bad_yuv_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("broken-120fps-360-416x240.yuv", yuv_bytes[:-17])
        try:
            prepare_bvi_datasets(
                bvi_hfr_raw=bad_yuv_zip,
                bvi_hfr_out_dir=os.path.join(tmpdir, "bad_out"),
                jobs=1,
                ffmpeg_threads=1,
            )
            raise AssertionError("Expected ValueError for truncated raw YUV file!")
        except ValueError as e:
            assert "not divisible" in str(e)

        # End-to-end ingestion + OpenVidHDVFIDataset 5B loading for both `bvi_hfr` and `bvi_vfi`
        scorer = VFIMotionComplexityScorer(backend="diff_proxy", device="cpu", proxy_size=(120, 208))
        permissive_gates = CurationGateConfig(min_sharpness=0.0, min_blur_ratio=0.0, max_linear_psnr=100.0)
        hfr_jsonl = os.path.join(tmpdir, "bvi_hfr_scores.jsonl")
        vfi_jsonl = os.path.join(tmpdir, "bvi_vfi_scores.jsonl")
        hfr_recs = ingest_and_score_external_dataset(
            data_root=hfr_out,
            dataset_name="bvi_hfr",
            output_jsonl=hfr_jsonl,
            motion_scorer=scorer,
            sample_strides=[1, 2, 4],
            gates=permissive_gates,
            capture_fps=120.0,
        )
        vfi_recs = ingest_and_score_external_dataset(
            data_root=vfi_out,
            dataset_name="bvi_vfi",
            output_jsonl=vfi_jsonl,
            motion_scorer=scorer,
            sample_strides=[1, 2, 4],
            gates=permissive_gates,
            capture_fps=120.0,
        )
        assert len(hfr_recs) == 2 and all(r.source_group == "hfr" and abs(r.fps - 120.0) < 1e-3 for r in hfr_recs)
        assert len(vfi_recs) == 1 and all(r.source_group == "hfr" and abs(r.fps - 120.0) < 1e-3 for r in vfi_recs)

        merged_jsonl = os.path.join(tmpdir, "bvi_merged.jsonl")
        save_window_records_jsonl(hfr_recs + vfi_recs, merged_jsonl)
        ds = OpenVidHDVFIDataset(
            base_path=f"bvi_hfr={hfr_out},bvi_vfi={vfi_out}",
            metadata_path=merged_jsonl,
            num_frames=65,
            vfi_stride=4,
            height=480,
            width=832,
            spatial_divisor=32,
            random_temporal_crop=False,
            max_retries=1,
        )
        assert len(ds) == 3
        for idx in range(len(ds)):
            item = ds[idx]
            assert len(item["video"]) == 65
            assert len(item["vfi_video"]) == 17
            assert item["video"][0].size == (832, 480)
    print("  -> Passed!")


def test_compare_datasets_viz():
    print("[Test 11] Verifying compare_datasets_viz.py multi-dataset metric charts, Q_VFI decomposition & per-dataset samples...")
    from examples.wanvideo.vfi.data_curation.compare_datasets_viz import (
        QVFI_COMPONENTS,
        compute_qvfi_component_breakdown,
    )
    from examples.wanvideo.vfi.data_curation.quality_metrics import compute_composite_vfi_score

    with tempfile.TemporaryDirectory() as tmpdir:
        ref_dir = os.path.join(tmpdir, "manifests")
        ext_dir = os.path.join(tmpdir, "external_scores")
        out_dir = os.path.join(tmpdir, "compare_viz")
        ov_root = os.path.join(tmpdir, "openvid_videos")
        ov_sub = os.path.join(ov_root, "part_00")
        inter_root = os.path.join(tmpdir, "inter4k")
        bvi_root = os.path.join(tmpdir, "bvi_hfr")
        xtrain_root = os.path.join(tmpdir, "x4k1000fps_train")
        xtrain_seq1 = os.path.join(xtrain_root, "002", "occ008.320")
        xtrain_seq2 = os.path.join(xtrain_root, "003", "occ009.640")
        for d in (ref_dir, ext_dir, ov_sub, inter_root, bvi_root, xtrain_seq1, xtrain_seq2):
            os.makedirs(d, exist_ok=True)

        # Create lightweight synthetic media: 260-frame video for stride 1/2/4 & 65-frame PNG frame_dirs for x4k
        clip_265 = _make_textured_moving_clip(265, h=144, w=256, mode="clean_fg_accel")
        ov_mp4 = os.path.join(ov_sub, "ov_sample_01.mp4")
        inter_mp4_1 = os.path.join(inter_root, "1.mp4")
        inter_mp4_2 = os.path.join(inter_root, "2.mp4")
        bvi_mp4_1 = os.path.join(bvi_root, "bvi_01.mp4")
        bvi_mp4_2 = os.path.join(bvi_root, "bvi_02.mp4")
        for mp in (ov_mp4, inter_mp4_1, inter_mp4_2, bvi_mp4_1, bvi_mp4_2):
            imageio.mimwrite(mp, clip_265, fps=60)

        # 65 square PNG frames mimicking X-TRAIN (768x768 -> here 192x192 for fast test)
        clip_sq = _make_textured_moving_clip(65, h=192, w=192, mode="clean_fg_accel")
        for sdir in (xtrain_seq1, xtrain_seq2):
            for fi in range(65):
                Image.fromarray(clip_sq[fi]).save(os.path.join(sdir, f"{fi:05d}.png"))

        # OpenVidHD basename index for O(1) nested lookup
        ov_idx_path = os.path.join(tmpdir, "_video_basename_index.json")
        with open(ov_idx_path, "w", encoding="utf-8") as f:
            json.dump({"ov_sample_01.mp4": ov_mp4}, f)

        def _make_rec(
            cid: str,
            ds: str,
            rel_path: str,
            start: int,
            stride: int,
            media_type: str,
            sharp: float,
            blur: float,
            flow: float,
            fg_res: float,
            nonlin: float,
            occ: float,
            unc: float,
            lin_psnr: float,
            aes: float = 5.5,
            fps: float = 60.0,
        ) -> CuratedWindowRecord:
            gain = max(0.0, 36.0 - lin_psnr)
            m = {
                "sharpness": sharp,
                "blur_ratio": blur,
                "flow_residual_p95": fg_res,
                "flow_nonlinearity": nonlin,
                "occlusion_ratio": occ,
                "flow_uncertainty": unc,
                "vfi_info_gain": gain,
                "aesthetic_score": aes,
            }
            q = compute_composite_vfi_score(m)
            bkt = "easy" if flow < 8.0 else ("medium" if flow < 20.0 else ("hard" if flow < 45.0 else "extreme"))
            return CuratedWindowRecord(
                clip_id=cid,
                source_dataset=ds,
                path=rel_path,
                start_frame=start,
                end_frame=start + 64 * stride,
                sample_stride=stride,
                num_frames=65,
                media_type=media_type,
                fps=fps,
                sharpness=sharp,
                blur_ratio=blur,
                flow_p95_480p=flow,
                flow_residual_p95=fg_res,
                flow_nonlinearity=nonlin,
                occlusion_ratio=occ,
                flow_uncertainty=unc,
                linear_psnr=lin_psnr,
                vfi_info_gain=gain,
                aesthetic_score=aes,
                vfi_quality_score=q,
                motion_bucket=bkt,
            )

        ref_recs = [
            _make_rec("ov/e1", "openvidhd", "ov_sample_01.mp4", 0, 1, "video", 52.0, 0.94, 6.0, 4.5, 0.22, 0.02, 0.08, 30.0, fps=30.0),
            _make_rec("ov/m1", "openvidhd", "ov_sample_01.mp4", 30, 1, "video", 58.0, 0.95, 14.0, 10.5, 0.30, 0.03, 0.11, 26.5, fps=30.0),
            _make_rec("ov/h1", "openvidhd", "ov_sample_01.mp4", 60, 1, "video", 62.0, 0.96, 30.0, 22.0, 0.42, 0.04, 0.16, 23.0, fps=30.0),
            _make_rec("ov/x1", "openvidhd", "ov_sample_01.mp4", 90, 1, "video", 65.0, 0.96, 52.0, 34.0, 0.50, 0.05, 0.19, 20.5, fps=30.0),
        ]
        # Verify exact Q_VFI component decomposition matches compute_composite_vfi_score
        bd = compute_qvfi_component_breakdown(ref_recs)
        comp_sum = sum(bd[k] for k, _, _, _ in QVFI_COMPONENTS)
        assert abs(comp_sum - bd["recomputed_q_mean"]) < 1e-3
        assert abs(bd["q_calibration_gap"]) < 1e-3, f"Unexpected Q calibration gap: {bd}"

        inter_recs = [
            _make_rec("inter/1_e", "inter4k", "1.mp4", 0, 1, "video", 78.0, 0.99, 7.0, 6.0, 0.25, 0.02, 0.09, 29.0, fps=60.0),
            _make_rec("inter/1_m", "inter4k", "1.mp4", 0, 2, "video", 82.0, 0.99, 17.0, 14.5, 0.36, 0.04, 0.15, 25.0, fps=60.0),
            _make_rec("inter/2_h", "inter4k", "2.mp4", 0, 2, "video", 84.0, 0.99, 34.0, 28.0, 0.48, 0.05, 0.20, 21.5, fps=60.0),
            _make_rec("inter/2_x", "inter4k", "2.mp4", 0, 4, "video", 86.0, 0.99, 58.0, 42.0, 0.58, 0.06, 0.22, 19.0, fps=60.0),
            _make_rec("inter/1_e2", "inter4k", "1.mp4", 16, 1, "video", 79.0, 0.99, 6.5, 5.5, 0.23, 0.02, 0.08, 29.5, fps=60.0),
            _make_rec("inter/1_m2", "inter4k", "1.mp4", 16, 2, "video", 81.0, 0.99, 15.5, 13.0, 0.34, 0.03, 0.14, 25.5, fps=60.0),
            _make_rec("inter/2_h2", "inter4k", "2.mp4", 16, 2, "video", 83.0, 0.99, 31.0, 25.0, 0.45, 0.05, 0.19, 22.0, fps=60.0),
            _make_rec("inter/2_x2", "inter4k", "2.mp4", 32, 1, "video", 85.0, 0.99, 52.0, 39.0, 0.55, 0.06, 0.21, 19.5, fps=60.0),
        ]
        bvi_recs = [
            _make_rec("bvi/1_m", "bvi_hfr", "bvi_01.mp4", 0, 1, "video", 70.0, 0.99, 16.0, 13.0, 0.38, 0.04, 0.16, 25.0, fps=120.0),
            _make_rec("bvi/1_h", "bvi_hfr", "bvi_01.mp4", 0, 2, "video", 72.0, 0.99, 32.0, 27.0, 0.50, 0.05, 0.20, 21.0, fps=120.0),
            _make_rec("bvi/2_x", "bvi_hfr", "bvi_02.mp4", 0, 4, "video", 74.0, 0.99, 54.0, 40.0, 0.60, 0.06, 0.22, 18.5, fps=120.0),
        ]
        # Mimic x4k1000fps_train: softer crop, stride=1 only, low nonlin & fg_res -> markedly lower Q_VFI
        xtrain_recs = [
            _make_rec("x4k/s1", "x4k1000fps_train", "002/occ008.320", 0, 1, "frame_dir", 44.0, 0.98, 16.0, 4.0, 0.09, 0.006, 0.04, 31.5, fps=1000.0),
            _make_rec("x4k/s2", "x4k1000fps_train", "003/occ009.640", 0, 1, "frame_dir", 47.0, 0.98, 26.0, 6.0, 0.11, 0.008, 0.05, 30.5, fps=1000.0),
        ]
        # Dataset without mounted media root: must still compare metrics cleanly and skip sample strips gracefully
        unmounted_recs = [
            _make_rec("unm/1", "unmounted_hfr", "missing.mp4", 0, 1, "video", 68.0, 0.97, 25.0, 18.0, 0.35, 0.03, 0.12, 24.0, fps=120.0),
        ]

        ref_path = os.path.join(ref_dir, "curated_main_100k.jsonl")
        save_window_records_jsonl(ref_recs, ref_path)
        save_window_records_jsonl(inter_recs, os.path.join(ext_dir, "inter4k_scores.jsonl"))
        save_window_records_jsonl(bvi_recs, os.path.join(ext_dir, "bvi_hfr_scores.jsonl"))
        save_window_records_jsonl(xtrain_recs, os.path.join(ext_dir, "x4k1000fps_train_scores.jsonl"))
        save_window_records_jsonl(unmounted_recs, os.path.join(ext_dir, "unmounted_hfr_scores.jsonl"))

        multi_base = f"openvidhd={ov_root},inter4k={inter_root},bvi_hfr={bvi_root},x4k1000fps_train={xtrain_root}"
        cmd = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "compare_datasets_viz.py"),
            "--reference_jsonl", ref_path,
            "--reference_name", "main_100k",
            "--external_scores_dir", ext_dir,
            "--videos_dir", multi_base,
            "--openvid_basename_index", ov_idx_path,
            "--output_dir", out_dir,
            "--samples_per_dataset", "4",
            "--showcase_per_dataset", "2",
            "--export_preview_videos",
        ]
        subprocess.run(cmd, check=True)

        expected_files = (
            "01_overview_buckets_strides.svg",
            "02_metric_boxplots_vs_main100k.svg",
            "03_qvfi_decomposition_and_heatmap.svg",
            "04_motion_physics_and_strides.svg",
            "05_cross_dataset_showcase.png",
            "comparison_diagnostics.json",
            "comparison_summary.md",
            "dataset_comparison_report.html",
            os.path.join("samples", "main_100k_samples.png"),
            os.path.join("samples", "inter4k_samples.png"),
            os.path.join("samples", "bvi_hfr_samples.png"),
            os.path.join("samples", "x4k1000fps_train_samples.png"),
            os.path.join("samples", "inter4k_preview_2x2.mp4"),
            os.path.join("samples", "x4k1000fps_train_preview_2x2.mp4"),
        )
        for rel_f in expected_files:
            fp = os.path.join(out_dir, rel_f)
            assert os.path.isfile(fp) and os.path.getsize(fp) > 0, f"Missing or empty comparison output: {fp}"

        # Unmounted dataset must NOT cross-read another root
        assert not os.path.exists(os.path.join(out_dir, "samples", "unmounted_hfr_samples.png"))

        with open(os.path.join(out_dir, "comparison_diagnostics.json"), "r", encoding="utf-8") as df:
            diag = json.load(df)
        assert diag["reference_name"] == "main_100k"
        assert diag["pooled_name"] == "hfr_all"
        assert diag["cohorts"]["hfr_all"]["num_windows"] == len(inter_recs) + len(bvi_recs) + len(xtrain_recs) + len(unmounted_recs)
        alert_codes = {a["code"] for a in diag["alerts"]}
        assert "low_qvfi_x4k1000fps_train" in alert_codes, f"Expected low-Q alert for x4k1000fps_train, got {alert_codes}"
        assert "hfr_sharpness_advantage" in alert_codes, f"Expected sharpness advantage alert, got {alert_codes}"

        with open(os.path.join(out_dir, "dataset_comparison_report.html"), "r", encoding="utf-8") as hf:
            html_txt = hf.read()
        assert html_txt.count("<svg") >= 4
        assert "data:image/png;base64," in html_txt
        for token in ("main_100k", "inter4k", "bvi_hfr", "x4k1000fps_train", "hfr_all"):
            assert token in html_txt, f"Missing `{token}` in HTML report"

        with open(os.path.join(out_dir, "comparison_summary.md"), "r", encoding="utf-8") as mf:
            md_txt = mf.read()
        assert "Exact `Q_VFI` Weighted Component Decomposition" in md_txt
        assert "x4k1000fps_train" in md_txt

        # Verify `--samples_only` + `--sample_datasets` on an existing compare output_dir:
        # 1) Leaves existing metric SVGs & diagnostics untouched (zero metric recomputation);
        # 2) Cleans stale single MP4 for `inter4k` and writes 2 multi-grid MP4s at default 416x240 tile -> 832x560;
        # 3) Preserves untouched dataset artifacts (`bvi_hfr_preview_2x2.mp4`) and refreshes HTML in-place.
        diag_mtime_before = os.path.getmtime(os.path.join(out_dir, "comparison_diagnostics.json"))
        svg_before = open(os.path.join(out_dir, "01_overview_buckets_strides.svg"), "r", encoding="utf-8").read()
        cmd_samples_only = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "compare_datasets_viz.py"),
            "--reference_jsonl", ref_path,
            "--external_scores_dir", ext_dir,
            "--videos_dir", multi_base,
            "--output_dir", out_dir,
            "--samples_only",
            "--sample_datasets", "inter4k",
            "--samples_per_dataset", "4",
            "--preview_video_grids", "2",
            "--preview_tile_size", "416x240",
        ]
        subprocess.run(cmd_samples_only, check=True)
        assert os.path.getmtime(os.path.join(out_dir, "comparison_diagnostics.json")) == diag_mtime_before
        assert open(os.path.join(out_dir, "01_overview_buckets_strides.svg"), "r", encoding="utf-8").read() == svg_before
        # Stale single MP4 for `inter4k` cleaned up; new 01/02 MP4s created; untouched `bvi_hfr` preserved
        assert not os.path.exists(os.path.join(out_dir, "samples", "inter4k_preview_2x2.mp4"))
        mp4_01 = os.path.join(out_dir, "samples", "inter4k_preview_2x2_01.mp4")
        mp4_02 = os.path.join(out_dir, "samples", "inter4k_preview_2x2_02.mp4")
        assert os.path.isfile(mp4_01) and os.path.getsize(mp4_01) > 0
        assert os.path.isfile(mp4_02) and os.path.getsize(mp4_02) > 0
        assert os.path.isfile(os.path.join(out_dir, "samples", "bvi_hfr_preview_2x2.mp4"))

        # Verify 2-line HUD MP4 frame geometry: 2x2 tiles of 416x240 + 40px HUD each => 832x560
        rdr_check = imageio.get_reader(mp4_01)
        try:
            f0 = np.asarray(rdr_check.get_data(0))
        finally:
            rdr_check.close()
        assert f0.shape[0] == (240 + 40) * 2 and f0.shape[1] == 416 * 2, f"Unexpected 2x2 MP4 shape: {f0.shape}"

        with open(os.path.join(out_dir, "dataset_comparison_report.html"), "r", encoding="utf-8") as hf_refreshed:
            html_ref = hf_refreshed.read()
        assert html_ref.count("<svg") >= 4
        assert "inter4k_preview_2x2_01.mp4" in html_ref and "inter4k_preview_2x2_02.mp4" in html_ref
        assert "bvi_hfr_preview_2x2.mp4" in html_ref

        # Verify `--samples_only` works on a fresh output_dir WITHOUT `--reference_jsonl`
        out_dir_fresh = os.path.join(tmpdir, "samples_only_fresh")
        cmd_fresh = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "compare_datasets_viz.py"),
            "--external_scores_dir", ext_dir,
            "--videos_dir", multi_base,
            "--output_dir", out_dir_fresh,
            "--samples_only",
            "--sample_datasets", "bvi_hfr",
            "--samples_per_dataset", "3",
            "--preview_video_grids", "1",
        ]
        subprocess.run(cmd_fresh, check=True)
        assert os.path.isfile(os.path.join(out_dir_fresh, "samples", "bvi_hfr_samples.png"))
        assert os.path.isfile(os.path.join(out_dir_fresh, "samples", "bvi_hfr_preview_2x2.mp4"))
        assert not os.path.exists(os.path.join(out_dir_fresh, "01_overview_buckets_strides.svg"))
        assert not os.path.exists(os.path.join(out_dir_fresh, "comparison_diagnostics.json"))

        # Verify explicit `--preview_video_grids 0` overrides `--export_preview_videos` and exports 0 MP4s
        out_dir_zero = os.path.join(tmpdir, "compare_viz_zero")
        cmd_zero = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "compare_datasets_viz.py"),
            "--reference_jsonl", ref_path,
            "--external_scores_dir", ext_dir,
            "--videos_dir", multi_base,
            "--output_dir", out_dir_zero,
            "--samples_per_dataset", "2",
            "--showcase_per_dataset", "0",
            "--export_preview_videos",
            "--preview_video_grids", "0",
        ]
        subprocess.run(cmd_zero, check=True)
        zero_mp4s = [f for f in os.listdir(os.path.join(out_dir_zero, "samples")) if f.endswith(".mp4")]
        assert len(zero_mp4s) == 0, f"Expected 0 MP4s with `--preview_video_grids 0`, got {zero_mp4s}"
    print("  -> Passed!")


def test_hfr_same_stride_dedup_and_cross_stride_flag():
    print("[Test 12] Verifying HFR same-stride deduplication default, per-video cap, OpenVidHD invariance & CLI `--hfr_cross_stride_dedup`...")
    # Same HFR video with overlapping st=1, st=2, st=4 plus a lower-scoring overlapping st=2
    hfr_st4 = CuratedWindowRecord(
        clip_id="inter4k/clip1_s00000_e00256_st4",
        source_dataset="inter4k",
        path="1.mp4",
        start_frame=0,
        end_frame=256,
        sample_stride=4,
        sharpness=78.0,
        blur_ratio=0.98,
        vfi_quality_score=0.65,
        motion_bucket="extreme",
    )
    hfr_st2_hi = CuratedWindowRecord(
        clip_id="inter4k/clip1_s00000_e00128_st2",
        source_dataset="inter4k",
        path="1.mp4",
        start_frame=0,
        end_frame=128,
        sample_stride=2,
        sharpness=76.0,
        blur_ratio=0.98,
        vfi_quality_score=0.55,
        motion_bucket="hard",
    )
    hfr_st2_lo_overlap = CuratedWindowRecord(
        clip_id="inter4k/clip1_s00032_e00160_st2",
        source_dataset="inter4k",
        path="1.mp4",
        start_frame=32,
        end_frame=160,
        sample_stride=2,
        sharpness=75.0,
        blur_ratio=0.98,
        vfi_quality_score=0.50,
        motion_bucket="hard",
    )
    hfr_st1 = CuratedWindowRecord(
        clip_id="inter4k/clip1_s00000_e00064_st1",
        source_dataset="inter4k",
        path="1.mp4",
        start_frame=0,
        end_frame=64,
        sample_stride=1,
        sharpness=74.0,
        blur_ratio=0.98,
        vfi_quality_score=0.45,
        motion_bucket="medium",
    )
    # OpenVidHD video with overlapping st=1 and st=2 must STILL deduplicate across strides by default
    ov_st2 = CuratedWindowRecord(
        clip_id="openvidhd/vidA_s00000_e00128_st2",
        source_dataset="openvidhd",
        path="vidA.mp4",
        start_frame=0,
        end_frame=128,
        sample_stride=2,
        sharpness=70.0,
        blur_ratio=0.96,
        vfi_quality_score=0.60,
        motion_bucket="hard",
    )
    ov_st1 = CuratedWindowRecord(
        clip_id="openvidhd/vidA_s00000_e00064_st1",
        source_dataset="openvidhd",
        path="vidA.mp4",
        start_frame=0,
        end_frame=64,
        sample_stride=1,
        sharpness=68.0,
        blur_ratio=0.96,
        vfi_quality_score=0.40,
        motion_bucket="medium",
    )
    pool = [hfr_st4, hfr_st2_hi, hfr_st2_lo_overlap, hfr_st1, ov_st2, ov_st1]

    # 1) Default: HFR keeps all 3 distinct strides, still drops same-stride overlapping st=2; OpenVidHD keeps only 1
    sel_default = select_stratified_subset(
        pool,
        PRESET_SPECS["main_100k"],
        max_windows_per_video=2,
        max_windows_per_video_by_group={"openvidhd": 2, "hfr": 8},
        target_size_override=10,
    )
    sel_ids = {r.clip_id for r in sel_default}
    assert sel_ids == {
        hfr_st4.clip_id,
        hfr_st2_hi.clip_id,
        hfr_st1.clip_id,
        ov_st2.clip_id,
    }, f"Unexpected default same-stride HFR selection: {sorted(sel_ids)}"

    # 2) Per-video cap still bounds total HFR windows across all strides
    sel_capped = select_stratified_subset(
        pool,
        PRESET_SPECS["main_100k"],
        max_windows_per_video=2,
        max_windows_per_video_by_group={"openvidhd": 2, "hfr": 2},
        target_size_override=10,
    )
    hfr_capped_ids = {r.clip_id for r in sel_capped if r.source_group == "hfr"}
    assert hfr_capped_ids == {hfr_st4.clip_id, hfr_st2_hi.clip_id}, (
        f"Expected HFR cap=2 to keep top 2 strides, got {sorted(hfr_capped_ids)}"
    )

    # 3) Explicit legacy cross-stride dedup via `same_stride_dedup_groups=frozenset()`
    sel_legacy = select_stratified_subset(
        pool,
        PRESET_SPECS["main_100k"],
        max_windows_per_video=2,
        max_windows_per_video_by_group={"openvidhd": 2, "hfr": 8},
        same_stride_dedup_groups=frozenset(),
        target_size_override=10,
    )
    legacy_ids = {r.clip_id for r in sel_legacy}
    assert legacy_ids == {hfr_st4.clip_id, ov_st2.clip_id}, (
        f"Expected cross-stride dedup to keep 1 HFR + 1 OpenVidHD, got {sorted(legacy_ids)}"
    )

    # 4) End-to-end CLI verification (default vs `--hfr_cross_stride_dedup`)
    with tempfile.TemporaryDirectory() as tmpdir:
        scores_p = os.path.join(tmpdir, "merged_scores.jsonl")
        save_window_records_jsonl(pool, scores_p)

        out_same = os.path.join(tmpdir, "out_same")
        subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), "build_curated_manifest.py"),
                "--score_jsonl", scores_p,
                "--output_dir", out_same,
                "--preset", "main_100k",
                "--target_size", "10",
            ],
            check=True,
        )
        same_recs = load_window_records_jsonl(os.path.join(out_same, "curated_main_100k.jsonl"))
        assert {r.clip_id for r in same_recs} == {hfr_st4.clip_id, hfr_st2_hi.clip_id, hfr_st1.clip_id, ov_st2.clip_id}
        with open(os.path.join(out_same, "curation_audit_report.json"), "r", encoding="utf-8") as f:
            assert json.load(f)["hfr_same_stride_dedup"] is True

        out_cross = os.path.join(tmpdir, "out_cross")
        subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), "build_curated_manifest.py"),
                "--score_jsonl", scores_p,
                "--output_dir", out_cross,
                "--preset", "main_100k",
                "--target_size", "10",
                "--hfr_cross_stride_dedup",
            ],
            check=True,
        )
        cross_recs = load_window_records_jsonl(os.path.join(out_cross, "curated_main_100k.jsonl"))
        assert {r.clip_id for r in cross_recs} == {hfr_st4.clip_id, ov_st2.clip_id}
        with open(os.path.join(out_cross, "curation_audit_report.json"), "r", encoding="utf-8") as f:
            assert json.load(f)["hfr_same_stride_dedup"] is False
    print("  -> Passed!")


def test_hfr_bg_extractor_and_upgraded_parallax_mp4_synth():
    print("[Test 13] Verifying HFR background extractor, real-photo 2.5D parallax (4 occluders + RGBA), short-GOP MP4 CLI, resume & CompareViz...")
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Build mock Inter4K (train + holdout >800 + dark flat reject) & BVI-HFR source dirs
        i4k_dir = os.path.join(tmpdir, "inter4k_1080p_train")
        bvi_dir = os.path.join(tmpdir, "bvi_hfr")
        os.makedirs(i4k_dir, exist_ok=True)
        os.makedirs(bvi_dir, exist_ok=True)

        clip_good = _make_textured_moving_clip(30, h=240, w=416, mode="clean_fg_accel")
        clip_good2 = _make_textured_moving_clip(30, h=240, w=416, mode="clean_fg_accel")[:, :, ::-1, :].copy()
        clip_dark = np.zeros((30, 240, 416, 3), dtype=np.uint8)

        imageio.mimwrite(os.path.join(i4k_dir, "1.mp4"), clip_good, fps=60)
        imageio.mimwrite(os.path.join(i4k_dir, "850.mp4"), clip_good, fps=60)  # Holdout > 800 -> MUST be blocked
        imageio.mimwrite(os.path.join(i4k_dir, "2.mp4"), clip_dark, fps=60)   # Flat black -> MUST be rejected
        imageio.mimwrite(os.path.join(bvi_dir, "scene_a.mp4"), clip_good2, fps=60)

        bg_pool_dir = os.path.join(tmpdir, "bg_pool")
        bg_sum = extract_hfr_background_pool(
            video_dirs_spec=f"inter4k={i4k_dir},bvi_hfr={bvi_dir}",
            output_dir=bg_pool_dir,
            frames_per_video=3,
            max_images=20,
            min_sharpness=8.0,
            min_frame_diff=1.0,
            min_width=160,
            min_height=96,
            jobs=1,
        )
        assert bg_sum["total_images"] >= 2, f"Expected >=2 extracted backgrounds, got {bg_sum}"
        assert bg_sum["discovery"]["inter4k"]["skipped"].get("inter4k_holdout_split", 0) == 1
        assert bg_sum["per_source_images"].get("inter4k", 0) >= 1
        assert bg_sum["per_source_images"].get("bvi_hfr", 0) >= 1
        assert os.path.isfile(os.path.join(bg_pool_dir, "bg_pool_summary.json"))

        # Verify resume skips already-extracted videos cleanly
        bg_sum_res = extract_hfr_background_pool(
            video_dirs_spec=f"inter4k={i4k_dir},bvi_hfr={bvi_dir}",
            output_dir=bg_pool_dir,
            frames_per_video=3,
            max_images=20,
            min_sharpness=8.0,
            min_frame_diff=1.0,
            min_width=160,
            min_height=96,
            jobs=1,
            resume=True,
        )
        assert bg_sum_res["per_source_videos_resumed"].get("inter4k", 0) >= 1
        assert bg_sum_res["per_source_videos_resumed"].get("bvi_hfr", 0) >= 1

        # 2. Create a mock RGBA foreground cutout sprite & test all 4 occluder types with real photo pool
        rgba_dir = os.path.join(tmpdir, "fg_rgba")
        os.makedirs(rgba_dir, exist_ok=True)
        rgba_arr = np.zeros((120, 140, 4), dtype=np.uint8)
        rgba_arr[20:100, 25:115, :3] = clip_good[0, 40:120, 40:130, :]
        rgba_arr[20:100, 25:115, 3] = 255
        Image.fromarray(rgba_arr, mode="RGBA").save(os.path.join(rgba_dir, "sprite_01.png"))

        bg_files = []
        for r, _, fs in os.walk(bg_pool_dir):
            for fn in sorted(fs):
                if fn.lower().endswith(".jpg"):
                    bg_files.append(os.path.join(r, fn))
        assert len(bg_files) >= 2

        for idx_occ, occ_type in enumerate(OCCLUDER_TYPES):
            seq, meta = render_single_parallax_clip(
                img_pool=bg_files,
                fg_rgba_pool=[os.path.join(rgba_dir, "sprite_01.png")],
                height=160,
                width=272,
                num_frames=17,
                num_fg_layers=2,
                include_thin_occluder=True,
                occluder_type=occ_type,
                shutter_subframes=1,
                seed=100 + idx_occ,
                device="cpu",
                return_meta=True,
            )
            assert seq.shape == (17, 160, 272, 3) and seq.dtype == np.uint8
            assert meta["occluder_type"] == occ_type
            assert meta["bg_source"] != "procedural"
            assert float(seq.std()) > 5.0

        # 3. End-to-end CLI test: short-GOP MP4 + `--sea_raft_iters` + `--shutter_subframes 1` + `--resume`
        synth_out = os.path.join(tmpdir, "synth_mp4_out")
        cmd_synth = [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "synthesize_parallax_vfi.py"),
            "--output_dir", synth_out,
            "--num_clips", "3",
            "--images_dir", bg_pool_dir,
            "--fg_rgba_dir", rgba_dir,
            "--height", "160",
            "--width", "272",
            "--num_frames", "65",
            "--output_format", "mp4",
            "--crf", "15",
            "--gop", "16",
            "--shutter_subframes", "1",
            "--flow_backend", "diff_proxy",
            "--sea_raft_iters", "4",
            "--device", "cpu",
        ]
        subprocess.run(cmd_synth, check=True)

        synth_jsonl = os.path.join(synth_out, "synth_window_scores.jsonl")
        recs3 = load_window_records_jsonl(synth_jsonl)
        assert len(recs3) == 3
        for rec in recs3:
            assert rec.media_type == "video" and rec.path.endswith(".mp4")
            mp4_abs = os.path.join(synth_out, rec.path)
            assert os.path.isfile(mp4_abs) and os.path.getsize(mp4_abs) > 1024
            assert count_video_frames_passthrough(mp4_abs) == 65
        with open(os.path.join(synth_out, "synth_summary.json"), "r", encoding="utf-8") as sf:
            s_meta = json.load(sf)
        assert s_meta["shutter_subframes_counts"] == {"1": 3}, f"Expected zero-blur subframes=1, got {s_meta['shutter_subframes_counts']}"

        # Resume expanding 3 -> 4 clips (clip 0..2 untouched, clip 3 generated)
        mtime_clip0 = os.path.getmtime(os.path.join(synth_out, "clips", "synth_00000.mp4"))
        cmd_resume = list(cmd_synth)
        cmd_resume[cmd_resume.index("3")] = "4"
        cmd_resume.append("--resume")
        subprocess.run(cmd_resume, check=True)
        recs4 = load_window_records_jsonl(synth_jsonl)
        assert len(recs4) == 4
        assert os.path.getmtime(os.path.join(synth_out, "clips", "synth_00000.mp4")) == mtime_clip0

        # 4. Verify PNG frame_dir output mode remains supported
        synth_png_out = os.path.join(tmpdir, "synth_png_out")
        scorer = VFIMotionComplexityScorer(backend="diff_proxy", device="cpu", proxy_size=(120, 208))
        _, png_recs = synthesize_parallax_dataset(
            output_dir=synth_png_out,
            num_clips=1,
            images_dir=bg_pool_dir,
            height=160,
            width=272,
            num_frames=65,
            output_format="png",
            motion_scorer=scorer,
            device="cpu",
        )
        assert len(png_recs) == 1 and png_recs[0].media_type == "frame_dir"
        assert os.path.isfile(os.path.join(synth_png_out, png_recs[0].path, "00064.png"))

        # 5. Verify Wan2.2 5B OpenVidHDVFIDataset decode & CompareViz sample preview on MP4 synth clips
        ds = OpenVidHDVFIDataset(
            base_path=f"synth_parallax={synth_out}",
            metadata_path=synth_jsonl,
            num_frames=65,
            vfi_stride=4,
            height=480,
            width=832,
            spatial_divisor=32,
            random_temporal_crop=False,
        )
        assert len(ds) == 4
        sample0 = ds[0]
        assert len(sample0["video"]) == 65 and len(sample0["vfi_video"]) == 17
        assert sample0["video"][0].size == (832, 480)

        viz_dir = os.path.join(tmpdir, "synth_viz")
        subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), "compare_datasets_viz.py"),
                "--datasets", f"synth_parallax={synth_jsonl}",
                "--videos_dir", f"synth_parallax={synth_out}",
                "--output_dir", viz_dir,
                "--samples_only",
                "--samples_per_dataset", "4",
                "--preview_video_grids", "1",
                "--preview_tile_size", "208x120",
            ],
            check=True,
        )
        assert os.path.isfile(os.path.join(viz_dir, "samples", "synth_parallax_samples.png"))
        assert os.path.isfile(os.path.join(viz_dir, "samples", "synth_parallax_preview_2x2.mp4"))
    print("  -> Passed!")


def _write_mock_obj(path: str, include_uv: bool = True, n_rings: int = 8, n_segs: int = 10) -> None:
    """Write a valid closed UV-sphere-like OBJ mesh (>=60 verts) for GSO audit tests."""
    import math

    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = ["# mock gso mesh\n"]
    for i in range(n_rings + 1):
        phi = math.pi * float(i) / float(n_rings)
        for j in range(n_segs):
            th = 2.0 * math.pi * float(j) / float(n_segs)
            x = 0.25 * math.sin(phi) * math.cos(th)
            y = 0.20 * math.sin(phi) * math.sin(th)
            z = 0.30 * math.cos(phi)
            lines.append(f"v {x:.5f} {y:.5f} {z:.5f}\n")
            if include_uv:
                lines.append(f"vt {float(j) / n_segs:.4f} {float(i) / n_rings:.4f}\n")
    for i in range(n_rings):
        for j in range(n_segs):
            jn = (j + 1) % n_segs
            v00 = i * n_segs + j + 1
            v01 = i * n_segs + jn + 1
            v10 = (i + 1) * n_segs + j + 1
            v11 = (i + 1) * n_segs + jn + 1
            if include_uv:
                lines.append(f"f {v00}/{v00} {v01}/{v01} {v11}/{v11}\n")
                lines.append(f"f {v00}/{v00} {v11}/{v11} {v10}/{v10}\n")
            else:
                lines.append(f"f {v00} {v01} {v11}\n")
                lines.append(f"f {v00} {v11} {v10}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def test_phase0_1_splits_gso_audit_scorer_and_fingerprint_guards():
    print("[Test 14] Verifying bg/GSO train-val splits, collision-mesh filter, Track-1 Nyquist+articulation, unified MP4 scorer & fingerprint guards...")
    with tempfile.TemporaryDirectory() as tmpdir:
        rng = np.random.default_rng(123)

        # 1. Background pool video-ID disjoint train/val split
        bg_dir = os.path.join(tmpdir, "bg_pool")
        for src, vids in (("inter4k", ["v01", "v02", "v03", "v04", "v05"]), ("bvi_hfr", ["s01", "s02", "s03"])):
            os.makedirs(os.path.join(bg_dir, src), exist_ok=True)
            for v in vids:
                for fi in (10, 40):
                    img_arr = rng.integers(20, 235, size=(160, 272, 3), dtype=np.uint8)
                    Image.fromarray(img_arr).save(os.path.join(bg_dir, src, f"{v}_f{fi:05d}.jpg"), quality=92)

        split_info = write_background_train_val_split(bg_dir, val_video_ratio=0.25, seed=42)
        assert split_info["num_train_images"] > 0 and split_info["num_val_images"] > 0
        assert split_info["num_train_images"] + split_info["num_val_images"] == 16
        assert os.path.isfile(os.path.join(bg_dir, "bg_train_list.txt"))
        assert os.path.isfile(os.path.join(bg_dir, "bg_val_list.txt"))
        assert os.path.isfile(os.path.join(bg_dir, "bg_split_manifest.json"))
        with open(os.path.join(bg_dir, "bg_train_list.txt"), "r", encoding="utf-8") as f:
            tr_bgs = [ln.strip() for ln in f if ln.strip()]
        with open(os.path.join(bg_dir, "bg_val_list.txt"), "r", encoding="utf-8") as f:
            va_bgs = [ln.strip() for ln in f if ln.strip()]
        tr_vid_keys = {p.rsplit("_f", 1)[0] for p in tr_bgs}
        va_vid_keys = {p.rsplit("_f", 1)[0] for p in va_bgs}
        assert tr_vid_keys.isdisjoint(va_vid_keys), f"BG video-ID leak: {tr_vid_keys & va_vid_keys}"

        # 2. GSO `mujoco_scanned_objects` discovery (ignore collision meshes), Python audit & disjoint asset_id split + HDRI split
        gso_dir = os.path.join(tmpdir, "mujoco_scanned_objects")
        for idx_o in range(4):
            odir = os.path.join(gso_dir, f"Shoe_Obj_{idx_o:02d}")
            _write_mock_obj(os.path.join(odir, "model.obj"), include_uv=True)
            _write_mock_obj(os.path.join(odir, "model_collision_0.obj"), include_uv=False)
            _write_mock_obj(os.path.join(odir, "model_collision_1.obj"), include_uv=False)
            tex = rng.integers(10, 245, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(tex).save(os.path.join(odir, "texture.png"))

        # Two intentionally broken assets: missing UV & flat texture
        _write_mock_obj(os.path.join(gso_dir, "Broken_NoUV", "model.obj"), include_uv=False)
        Image.fromarray(rng.integers(10, 245, size=(64, 64, 3), dtype=np.uint8)).save(
            os.path.join(gso_dir, "Broken_NoUV", "texture.png")
        )
        _write_mock_obj(os.path.join(gso_dir, "Broken_FlatTex", "model.obj"), include_uv=True)
        Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(
            os.path.join(gso_dir, "Broken_FlatTex", "texture.png")
        )

        hdri_dir = os.path.join(tmpdir, "open_hdri_1k")
        os.makedirs(hdri_dir, exist_ok=True)
        for hi in range(4):
            with open(os.path.join(hdri_dir, f"env_{hi:02d}.exr"), "wb") as hf:
                hf.write(b"v/1\x01" + b"\x00" * 8192)
        with open(os.path.join(hdri_dir, "too_small.exr"), "wb") as hf:
            hf.write(b"tiny")

        discovered = discover_3d_assets(gso_dir)
        assert len(discovered) == 6, f"Expected 6 visual meshes (collision hulls ignored), got {len(discovered)}"
        assert all("collision" not in d["mesh_rel_path"].lower() for d in discovered)

        cat_path = os.path.join(gso_dir, "gso_asset_catalog.json")
        cat = build_asset_catalog(
            assets_dir=gso_dir,
            output_catalog=cat_path,
            hdri_dir=hdri_dir,
            val_asset_ratio=0.25,
            use_blender_audit=False,
            seed=42,
        )
        assert cat["passed_count"] == 4 and cat["failed_count"] == 2
        assert cat["reject_counts"].get("missing_uv", 0) == 1
        assert any("flat_texture" in k for k in cat["reject_counts"].keys())
        assert cat["num_train_assets"] == 3 and cat["num_val_assets"] == 1
        assert {a["asset_id"] for a in cat["train_assets"]}.isdisjoint({a["asset_id"] for a in cat["val_assets"]})
        assert cat["hdri"]["total"] == 4
        assert {h["hdri_id"] for h in cat["hdri"]["train"]}.isdisjoint({h["hdri_id"] for h in cat["hdri"]["val"]})

        # Regression guard: 1024x1024 UV atlas with solid white border (col x=0) & textured interior MUST NOT alias to std=0
        atlas_1024 = np.ones((1024, 1024, 4), dtype=np.float32)
        atlas_1024[128:896, 128:896, :3] = rng.uniform(0.05, 0.95, size=(768, 768, 3)).astype(np.float32)
        assert _compute_2d_rgb_grid_std_255(atlas_1024.ravel(), h=1024, w=1024, ch=4) > 20.0
        flat_1024 = np.full((1024, 1024, 4), 0.5, dtype=np.float32)
        assert _compute_2d_rgb_grid_std_255(flat_1024.ravel(), h=1024, w=1024, ch=4) < 0.1

        # 3. Track 1 2.5D upgrades: 8 shape families, Nyquist cap, articulation, unified post-encode MP4 scoring & fingerprint guard
        assert len(SPRITE_SHAPE_FAMILIES) == 8
        assert abs(compute_nyquist_safe_max_4f_rot_deg(1) - 48.0) < 1e-6
        assert abs(compute_nyquist_safe_max_4f_rot_deg(8) - 15.75) < 1e-6

        bg_abs_list = [os.path.join(bg_dir, p) for p in tr_bgs]
        seq_art, meta_art = render_single_parallax_clip(
            img_pool=bg_abs_list,
            height=160,
            width=272,
            num_frames=17,
            num_fg_layers=2,
            articulation_prob=1.0,
            shutter_subframes=1,
            seed=777,
            device="cpu",
            return_meta=True,
        )
        assert seq_art.shape == (17, 160, 272, 3)
        assert meta_art["articulated_layers"] >= 1
        assert meta_art["ambiguity_tier"] == "identifiable"
        assert meta_art["geom_diag"]["peak_occ_phase_mod4"] in (0, 1, 2, 3)
        assert len(meta_art["shape_families"]) >= 1

        p2d_dir = os.path.join(tmpdir, "synth_parallax_v2")
        scorer_cpu = VFIMotionComplexityScorer(backend="diff_proxy", device="cpu", proxy_size=(240, 416))
        _, p2d_recs = synthesize_parallax_dataset(
            output_dir=p2d_dir,
            num_clips=2,
            images_dir=bg_dir,
            bg_list_file=os.path.join(bg_dir, "bg_train_list.txt"),
            height=160,
            width=272,
            num_frames=65,
            output_format="mp4",
            crf=14,
            gop=16,
            shutter_subframes=1,
            articulation_prob=0.5,
            motion_scorer=scorer_cpu,
            device="cpu",
        )
        assert len(p2d_recs) == 2
        assert os.path.isfile(os.path.join(p2d_dir, "run_manifest.json"))
        assert os.path.isfile(os.path.join(p2d_dir, "meta", "synth_00000.json"))
        for rec in p2d_recs:
            assert abs(rec.aesthetic_score - SYNTH_DEFAULT_AESTHETIC_SCORE) < 1e-6
            assert (rec.extra or {}).get("scoring_mode") == "post_encode_mp4_cv2_area_240x416"
            assert (rec.extra or {}).get("render_config_fingerprint")

        # Fingerprint mismatch guard MUST block `--resume` when config changes (crf 14 -> 18)
        fp_blocked = False
        try:
            synthesize_parallax_dataset(
                output_dir=p2d_dir,
                num_clips=3,
                images_dir=bg_dir,
                bg_list_file=os.path.join(bg_dir, "bg_train_list.txt"),
                height=160,
                width=272,
                num_frames=65,
                output_format="mp4",
                crf=18,
                gop=16,
                shutter_subframes=1,
                articulation_prob=0.5,
                motion_scorer=scorer_cpu,
                device="cpu",
                resume=True,
                allow_mixed_resume=False,
            )
        except ValueError as e:
            assert "render_config_fingerprint" in str(e)
            fp_blocked = True
        assert fp_blocked, "Expected ValueError on mismatched `render_config_fingerprint` during resume!"

        # 4. Unified `score_synth_clips.py` on mock `synth_blender3d` dir with `meta/*.json` + `aux/*.npz`
        b3d_dir = os.path.join(tmpdir, "synth_blender3d_mock")
        os.makedirs(os.path.join(b3d_dir, "clips"), exist_ok=True)
        os.makedirs(os.path.join(b3d_dir, "meta"), exist_ok=True)
        os.makedirs(os.path.join(b3d_dir, "aux"), exist_ok=True)
        clip_m = _make_textured_moving_clip(65, h=160, w=272, mode="clean_fg_accel")
        imageio.mimwrite(os.path.join(b3d_dir, "clips", "b3d_00000.mp4"), clip_m, fps=60)
        imageio.mimwrite(os.path.join(b3d_dir, "clips", "b3d_00001.mp4"), clip_m[:, :, ::-1, :].copy(), fps=60)
        with open(os.path.join(b3d_dir, "run_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump({"render_config_fingerprint": "b3dfp0123456789a"}, mf)
        for ci, tpl in ((0, "occlusion_disocclusion"), (1, "rigid_physics")):
            with open(os.path.join(b3d_dir, "meta", f"b3d_{ci:05d}.json"), "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "clip_name": f"b3d_{ci:05d}",
                        "template": tpl,
                        "occluder_type": "3d_fence_rails" if ci == 0 else "none",
                        "ambiguity_tier": "identifiable",
                        "render_config_fingerprint": "b3dfp0123456789a",
                        "motion_params": {"peak_occ_phase_mod4": ci % 4},
                    },
                    mf,
                )

        # Synthetic geometric aux buffers for clip 0
        inst_m = np.zeros((65, 160, 272), dtype=np.uint8)
        inst_m[:, 40:120, 70:170] = 1
        flow_f = np.zeros((64, 160, 272, 2), dtype=np.float16)
        flow_f[:, 40:120, 70:170, 0] = 4.0
        occ_m = np.zeros((64, 160, 272), dtype=np.uint8)
        occ_m[:, 40:60, 70:90] = 1
        dis_m = np.zeros((64, 160, 272), dtype=np.uint8)
        dis_m[:, 100:120, 150:170] = 1
        np.savez_compressed(
            os.path.join(b3d_dir, "aux", "b3d_00000.npz"),
            instance_mask=inst_m,
            depth=np.full((65, 160, 272), 5.0, dtype=np.float16),
            flow_fwd=flow_f,
            occlusion_mask=occ_m,
            disocclusion_mask=dis_m,
        )

        out_b3d_jsonl, b3d_recs = score_synth_directory(
            synth_dir=b3d_dir,
            source_dataset="synth_blender3d",
            num_frames=65,
            vfi_stride=4,
            motion_scorer=scorer_cpu,
            device="cpu",
        )
        assert os.path.isfile(out_b3d_jsonl) and len(b3d_recs) == 2
        assert b3d_recs[0].source_dataset == "synth_blender3d" and b3d_recs[0].source_group == "synthetic"
        assert abs(b3d_recs[0].aesthetic_score - SYNTH_DEFAULT_AESTHETIC_SCORE) < 1e-6
        gd0 = (b3d_recs[0].extra or {}).get("geom_diag") or {}
        assert gd0.get("fg_flow_p95_480p", 0.0) > 10.0, f"Expected fg_flow_p95_480p > 10, got {gd0}"
        assert gd0.get("boundary_flow_p95_480p", 0.0) > 10.0
        assert gd0.get("true_occlusion_ratio", 0.0) > 0.0
        assert gd0.get("true_disocclusion_ratio", 0.0) > 0.0
        assert os.path.isfile(os.path.join(b3d_dir, "score_manifest.json"))
        assert os.path.isfile(os.path.splitext(out_b3d_jsonl)[0] + "_summary.json")

        # Resume with matching config passes; changing aesthetic_score triggers score_config_fingerprint guard
        _, b3d_recs_res = score_synth_directory(
            synth_dir=b3d_dir,
            source_dataset="synth_blender3d",
            num_frames=65,
            vfi_stride=4,
            motion_scorer=scorer_cpu,
            device="cpu",
            resume=True,
        )
        assert len(b3d_recs_res) == 2
        score_fp_blocked = False
        try:
            score_synth_directory(
                synth_dir=b3d_dir,
                source_dataset="synth_blender3d",
                num_frames=65,
                vfi_stride=4,
                aesthetic_score=5.0,
                motion_scorer=scorer_cpu,
                device="cpu",
                resume=True,
                allow_mixed_resume=False,
            )
        except ValueError as e:
            assert "score_config_fingerprint" in str(e)
            score_fp_blocked = True
        assert score_fp_blocked, "Expected ValueError on mismatched `score_config_fingerprint`!"
    print("  -> Passed!")


def test_blender_worker_helpers_subquotas_ablation4arm_and_preview_verifier():
    print("[Test 15] Verifying py_compile, Blender worker helpers, dataset sub-quotas, 4-arm ablation & Stage-1 preview verifier...")
    import py_compile

    dc_dir = os.path.dirname(__file__)
    for fn in (
        "blender_scene_worker.py",
        "prep_gso_assets.py",
        "score_synth_clips.py",
        "verify_synth_preview.py",
        "extract_hfr_backgrounds.py",
        "synthesize_parallax_vfi.py",
        "build_curated_manifest.py",
    ):
        py_compile.compile(os.path.join(dc_dir, fn), doraise=True)

    # 1. Blender worker pure-Python helpers
    tpl_counts: dict[str, int] = {}
    grp_counts: dict[str, int] = {}
    occ_phase_pairs: set[tuple[str, int]] = set()
    for i in range(64):
        tpl, ov = b3d_worker.preview64_template_schedule(i)
        tpl_counts[tpl] = tpl_counts.get(tpl, 0) + 1
        grp = ov["preview_group"]
        grp_counts[grp] = grp_counts.get(grp, 0) + 1
        if tpl == "occlusion_disocclusion":
            occ_phase_pairs.add((ov["occluder_override"], int(ov["forced_phase_mod4"])))
    assert grp_counts == {
        "rigid_tumbling": 16,
        "articulated_wheeled": 16,
        "occlusion_disocclusion": 16,
        "nonrigid_compound": 16,
    }, f"Unexpected preview64 groups: {grp_counts}"
    assert len(occ_phase_pairs) == 16, f"Expected all 4 occluders x 4 phases=16, got {len(occ_phase_pairs)}"

    variants = b3d_worker.paired_ablation_variants()
    v_tags = {v["tag"] for v in variants}
    assert len(variants) == 8
    assert {"base_32spp_oidn_clean", "spp64_no_oidn", "spp32_dof_on", "spp32_mblur_on", "spp32_standard_cm"}.issubset(v_tags)

    tw = b3d_worker.parse_template_weights("rigid_physics=1,occlusion_disocclusion=3")
    assert abs(tw["rigid_physics"] - 0.25) < 1e-6 and abs(tw["occlusion_disocclusion"] - 0.75) < 1e-6

    pend = b3d_worker._rk4_double_pendulum(65, theta1_0=1.2, theta2_0=-0.8, omega1_0=0.5, omega2_0=-0.6)
    assert len(pend) == 65 and all(np.isfinite(a) and np.isfinite(b) for a, b in pend)
    assert abs(pend[-1][0] - pend[0][0]) > 1e-2

    vec = np.zeros((8, 8, 4), dtype=np.float32)
    # Verified Cycles 4.2.23 LTS Vector Pass channels for (+20 right, +10 down CV motion):
    # R = x_prev - x_cur = -20, G = y_prev_bl - y_cur_bl = +10, B = x_cur - x_next = -20, A = y_cur_bl - y_next_bl = +10
    vec[..., 0] = -20.0
    vec[..., 1] = 10.0
    vec[..., 2] = -20.0
    vec[..., 3] = 10.0
    fl_f, fl_b = b3d_worker._blender_vector_pass_to_cv_flow(vec)
    assert np.allclose(fl_f[..., 0], 20.0) and np.allclose(fl_f[..., 1], 10.0)
    assert np.allclose(fl_b[..., 0], -20.0) and np.allclose(fl_b[..., 1], -10.0)

    # Verify zero-dependency pure-Python MultiLayer OpenEXR reader (`NONE` uncompressed) round-trip
    with tempfile.TemporaryDirectory() as exr_tmp:
        exr_h, exr_w = 6, 8
        mock_ch = {
            "ViewLayer.Depth.Z": np.linspace(1.0, 10.0, exr_h * exr_w, dtype=np.float32).reshape(exr_h, exr_w),
            "ViewLayer.IndexOB.X": np.full((exr_h, exr_w), 2.0, dtype=np.float32),
            "ViewLayer.Vector.W": np.full((exr_h, exr_w), 10.0, dtype=np.float32),
            "ViewLayer.Vector.X": np.full((exr_h, exr_w), -20.0, dtype=np.float32),
            "ViewLayer.Vector.Y": np.full((exr_h, exr_w), 10.0, dtype=np.float32),
            "ViewLayer.Vector.Z": np.full((exr_h, exr_w), -20.0, dtype=np.float32),
        }
        sorted_names = sorted(mock_ch.keys())
        chlist_buf = bytearray()
        for cn in sorted_names:
            chlist_buf += cn.encode("ascii") + b"\x00" + struct.pack("<iB3sii", 2, 0, b"\x00\x00\x00", 1, 1)
        chlist_buf += b"\x00"

        def _attr(nm: str, tp: str, val: bytes) -> bytes:
            return nm.encode("ascii") + b"\x00" + tp.encode("ascii") + b"\x00" + struct.pack("<i", len(val)) + val

        hdr = bytearray(b"\x76\x2f\x31\x01" + struct.pack("<I", 2))
        hdr += _attr("channels", "chlist", bytes(chlist_buf))
        hdr += _attr("compression", "compression", bytes([0]))
        hdr += _attr("dataWindow", "box2i", struct.pack("<iiii", 0, 0, exr_w - 1, exr_h - 1))
        hdr += _attr("lineOrder", "lineOrder", bytes([0]))
        hdr += b"\x00"

        row_bytes = len(sorted_names) * exr_w * 4
        chunk_bytes = 8 + row_bytes
        first_chunk_off = len(hdr) + 8 * exr_h
        offsets = [first_chunk_off + y * chunk_bytes for y in range(exr_h)]
        exr_raw = bytearray(hdr)
        for off in offsets:
            exr_raw += struct.pack("<Q", off)
        for y in range(exr_h):
            exr_raw += struct.pack("<ii", y, row_bytes)
            for cn in sorted_names:
                exr_raw += mock_ch[cn][y].astype("<f4").tobytes()

        exr_p = os.path.join(exr_tmp, "test_ml.exr")
        with open(exr_p, "wb") as ef:
            ef.write(exr_raw)
        parsed = b3d_worker._read_multilayer_exr_channels(exr_p)
        idx_a, dep_a, vec_a = b3d_worker._extract_aux_passes_from_exr_dict(parsed, want_flow=True)
        assert np.allclose(idx_a, 2.0) and np.allclose(dep_a, mock_ch["ViewLayer.Depth.Z"])
        assert vec_a is not None and vec_a.shape == (exr_h, exr_w, 4)
        pf_f, pf_b = b3d_worker._blender_vector_pass_to_cv_flow(vec_a)
        assert np.allclose(pf_f[..., 0], 20.0) and np.allclose(pf_f[..., 1], 10.0)
        assert np.allclose(pf_b[..., 0], -20.0) and np.allclose(pf_b[..., 1], -10.0)

        # Verify persistent-data CLI default, `_finalize_aux_payload_and_summary`, and fast PNG sequence reader
        pa_def = b3d_worker.parse_args(["--output_dir", exr_tmp])
        assert pa_def.no_persistent_data is False
        pa_off = b3d_worker.parse_args(["--output_dir", exr_tmp, "--no_persistent_data"])
        assert pa_off.no_persistent_data is True

        im_syn = np.zeros((17, 32, 48), dtype=np.uint8)
        im_syn[:, 4:24, 8:28] = 1
        im_syn[6, 4:24, 8:20] = 10  # occluder covers 60% of subject at frame 6 (phase mod 4 == 2)
        dp_syn = np.full((17, 32, 48), 5.0, dtype=np.float16)
        ff_syn = np.zeros((16, 32, 48, 2), dtype=np.float16)
        fb_syn = np.zeros((16, 32, 48, 2), dtype=np.float16)
        ff_syn[:, 4:24, 8:28, 0] = 2.0
        fb_syn[:, 4:24, 8:28, 0] = -2.0
        aux_p, aux_s = b3d_worker._finalize_aux_payload_and_summary(
            scene=None,
            inst_masks=im_syn,
            depths=dp_syn,
            flows_fwd=ff_syn,
            flows_bwd=fb_syn,
            num_frames=17,
            vfi_stride=4,
            want_flow=True,
            export_flow_mode="adjacent",
        )
        assert aux_s["effective_occlusion_verified"] is True
        assert aux_s["observed_peak_occ_frame"] == 6 and aux_s["observed_peak_occ_phase_mod4"] == 2
        assert "occlusion_mask" in aux_p and "disocclusion_mask" in aux_p

        if shutil.which("ffmpeg"):
            png_dir = os.path.join(exr_tmp, "pngs")
            os.makedirs(png_dir, exist_ok=True)
            expected_rgba = np.zeros((3, 16, 24, 4), dtype=np.uint8)
            for fi in range(3):
                expected_rgba[fi, :, :, 0] = 40 + fi * 50
                expected_rgba[fi, :, :, 1] = 120
                expected_rgba[fi, :, :, 2] = 200
                expected_rgba[fi, :, :, 3] = 255 if fi != 1 else 128
                Image.fromarray(expected_rgba[fi], mode="RGBA").save(
                    os.path.join(png_dir, f"beauty_{fi + 1:04d}.png")
                )
            got_rgba = b3d_worker._read_png_sequence_fast(
                os.path.join(png_dir, "beauty_%04d.png"), num_frames=3, h=16, w=24, ch=4, cleanup=True
            )
            assert np.array_equal(got_rgba, expected_rgba)
            assert not os.path.exists(os.path.join(png_dir, "beauty_0001.png"))

    fp_a = b3d_worker.compute_blender_render_fingerprint(
        "train", 480, 832, 65, 4, 32, True, False, False, 0.2, 0.4, False, 0.1, "AgX",
        b3d_worker.DEFAULT_TEMPLATE_WEIGHTS, "cat123", 100, 30, 14, 16, 42, "train"
    )
    fp_b = b3d_worker.compute_blender_render_fingerprint(
        "train", 480, 832, 65, 4, 64, True, False, False, 0.2, 0.4, False, 0.1, "AgX",
        b3d_worker.DEFAULT_TEMPLATE_WEIGHTS, "cat123", 100, 30, 14, 16, 42, "train"
    )
    assert fp_a != fp_b and len(fp_a) == 16

    # 2. Manifest `dataset_subratios` (anti-starvation), `aliased_stress` exclusion & 4-arm bucket-matched ablation
    buckets = ("easy", "medium", "hard", "extreme")
    pool: list[CuratedWindowRecord] = []
    # 120 openvidhd + 40 inter4k
    for i in range(120):
        b = buckets[i % 4]
        pool.append(
            CuratedWindowRecord(
                clip_id=f"openvidhd/v{i:04d}_s00000_e00064_st1",
                source_dataset="openvidhd",
                path=f"v{i:04d}.mp4",
                start_frame=0,
                end_frame=64,
                sharpness=60.0 + (i % 15),
                blur_ratio=0.96,
                vfi_quality_score=0.55 + 0.002 * i,
                motion_bucket=b,
            )
        )
    for i in range(40):
        b = buckets[i % 4]
        pool.append(
            CuratedWindowRecord(
                clip_id=f"inter4k/h{i:04d}_s00000_e00064_st2",
                source_dataset="inter4k",
                path=f"h{i:04d}.mp4",
                start_frame=0,
                end_frame=128,
                sample_stride=2,
                sharpness=70.0 + (i % 10),
                blur_ratio=0.98,
                vfi_quality_score=0.65 + 0.003 * i,
                motion_bucket=b,
            )
        )
    # 32 synth_parallax (higher sharpness & higher score) vs 32 synth_blender3d (lower sharpness & lower score)
    for i in range(32):
        b = buckets[i % 4]
        pool.append(
            CuratedWindowRecord(
                clip_id=f"synth_parallax/sp_{i:04d}_s00000_e00064_st1",
                source_dataset="synth_parallax",
                path=f"clips/sp_{i:04d}.mp4",
                start_frame=0,
                end_frame=64,
                sharpness=88.0 + (i % 8),
                blur_ratio=0.98,
                vfi_quality_score=0.88 + 0.002 * i,
                motion_bucket=b,
                extra={"ambiguity_tier": "identifiable"},
            )
        )
        pool.append(
            CuratedWindowRecord(
                clip_id=f"synth_blender3d/b3d_{i:04d}_s00000_e00064_st1",
                source_dataset="synth_blender3d",
                path=f"clips/b3d_{i:04d}.mp4",
                start_frame=0,
                end_frame=64,
                sharpness=45.0 + (i % 8),
                blur_ratio=0.96,
                vfi_quality_score=0.62 + 0.002 * i,
                motion_bucket=b,
                extra={"ambiguity_tier": "identifiable"},
            )
        )
    # 8 high-scoring aliased_stress records that MUST be excluded from main training by default
    for i in range(8):
        b = buckets[i % 4]
        pool.append(
            CuratedWindowRecord(
                clip_id=f"synth_blender3d/alias_{i:04d}_s00000_e00064_st1",
                source_dataset="synth_blender3d",
                path=f"clips/alias_{i:04d}.mp4",
                start_frame=0,
                end_frame=64,
                sharpness=95.0,
                blur_ratio=0.99,
                vfi_quality_score=0.99,
                motion_bucket=b,
                extra={"ambiguity_tier": "aliased_stress"},
            )
        )

    sel_sub = select_stratified_subset(
        pool,
        PRESET_SPECS["main_100k"],
        target_size_override=100,
        source_ratios_override={"openvidhd": 0.60, "hfr": 0.20, "synthetic": 0.20},
        dataset_subratios={"synth_parallax": 0.5, "synth_blender3d": 0.5},
        include_aliased_stress=False,
    )
    cnt_p2d = sum(1 for r in sel_sub if r.source_dataset == "synth_parallax")
    cnt_b3d = sum(1 for r in sel_sub if r.source_dataset == "synth_blender3d")
    cnt_alias = sum(1 for r in sel_sub if (r.extra or {}).get("ambiguity_tier") == "aliased_stress")
    assert cnt_p2d == 10 and cnt_b3d == 10, f"Expected protected 10/10 split, got p2d={cnt_p2d}, b3d={cnt_b3d}"
    assert cnt_alias == 0, f"Expected 0 aliased_stress records by default, got {cnt_alias}"

    sel_with_alias = select_stratified_subset(
        pool,
        PRESET_SPECS["main_100k"],
        target_size_override=100,
        source_ratios_override={"openvidhd": 0.60, "hfr": 0.20, "synthetic": 0.20},
        dataset_subratios={"synth_parallax": 0.5, "synth_blender3d": 0.5},
        include_aliased_stress=True,
    )
    assert any((r.extra or {}).get("ambiguity_tier") == "aliased_stress" for r in sel_with_alias)

    with tempfile.TemporaryDirectory() as tmpdir:
        scores_p = os.path.join(tmpdir, "all_scores.jsonl")
        save_window_records_jsonl(pool, scores_p)
        ab_out = os.path.join(tmpdir, "ablation_4arm")
        subprocess.run(
            [
                sys.executable,
                os.path.join(dc_dir, "build_curated_manifest.py"),
                "--score_jsonl", scores_p,
                "--output_dir", ab_out,
                "--preset", "synth_ablation_4arm",
                "--target_size", "100",
                "--synth_ablation_ratio", "0.10",
            ],
            check=True,
        )
        arm_a = load_window_records_jsonl(os.path.join(ab_out, "curated_A_real100.jsonl"))
        arm_b = load_window_records_jsonl(os.path.join(ab_out, "curated_B_real95_2d5.jsonl"))
        arm_c = load_window_records_jsonl(os.path.join(ab_out, "curated_C_real95_b3d5.jsonl"))
        arm_d = load_window_records_jsonl(os.path.join(ab_out, "curated_D_real95_mix5.jsonl"))
        assert len(arm_a) == len(arm_b) == len(arm_c) == len(arm_d) == 100
        assert sum(1 for r in arm_a if r.source_group == "synthetic") == 0
        assert sum(1 for r in arm_b if r.source_dataset == "synth_parallax") == 10
        assert sum(1 for r in arm_c if r.source_dataset == "synth_blender3d") == 10
        assert sum(1 for r in arm_d if r.source_dataset == "synth_parallax") == 5
        assert sum(1 for r in arm_d if r.source_dataset == "synth_blender3d") == 5
        # Verify identical 90% real core shared across all 4 arms
        real_b = {r.clip_id for r in arm_b if r.source_group != "synthetic"}
        real_c = {r.clip_id for r in arm_c if r.source_group != "synthetic"}
        real_d = {r.clip_id for r in arm_d if r.source_group != "synthetic"}
        real_a = {r.clip_id for r in arm_a if r.source_group != "synthetic"}
        assert real_b == real_c == real_d and len(real_b) == 90 and real_b.issubset(real_a)

        # 3. Stage-1 Preview Verifier (`verify_synth_preview.py`) with known-motion aux flow warp & paired ablation
        pv_synth = os.path.join(tmpdir, "pv_synth")
        os.makedirs(os.path.join(pv_synth, "clips"), exist_ok=True)
        os.makedirs(os.path.join(pv_synth, "aux"), exist_ok=True)

        # Build a clean 17-frame clip with a high-contrast textured patch shifting exactly +4 px/frame in +X
        t_pv, h_pv, w_pv = 17, 160, 272
        rng_pv = np.random.default_rng(9)
        bg_pv = np.full((h_pv, w_pv, 3), 30, dtype=np.uint8)
        patch = rng_pv.integers(40, 245, size=(64, 64, 3), dtype=np.uint8)
        seq_pv = np.repeat(bg_pv[None], t_pv, axis=0)
        inst_pv = np.zeros((t_pv, h_pv, w_pv), dtype=np.uint8)
        flow_pv = np.zeros((t_pv - 1, h_pv, w_pv, 2), dtype=np.float16)
        for fi in range(t_pv):
            x0 = 20 + fi * 4
            y0 = 48
            seq_pv[fi, y0 : y0 + 64, x0 : x0 + 64] = patch
            inst_pv[fi, y0 : y0 + 64, x0 : x0 + 64] = 1
            if fi < t_pv - 1:
                flow_pv[fi, y0 : y0 + 64, x0 : x0 + 64, 0] = 4.0

        mp4_pv = os.path.join(pv_synth, "clips", "b3d_00000.mp4")
        imageio.mimwrite(mp4_pv, seq_pv, fps=60)
        np.savez_compressed(
            os.path.join(pv_synth, "aux", "b3d_00000.npz"),
            instance_mask=inst_pv,
            depth=np.full((t_pv, h_pv, w_pv), 4.0, dtype=np.float16),
            flow_fwd=flow_pv,
            occlusion_mask=np.zeros((t_pv - 1, h_pv, w_pv), dtype=np.uint8),
            disocclusion_mask=np.zeros((t_pv - 1, h_pv, w_pv), dtype=np.uint8),
        )
        pv_jsonl = os.path.join(pv_synth, "pv_scores.jsonl")
        save_window_records_jsonl(
            [
                CuratedWindowRecord(
                    clip_id="synth_blender3d/b3d_00000_s00000_e00016_st1",
                    source_dataset="synth_blender3d",
                    path="clips/b3d_00000.mp4",
                    start_frame=0,
                    end_frame=16,
                    num_frames=17,
                    sharpness=65.0,
                    blur_ratio=0.98,
                    occlusion_ratio=0.05,
                    flow_residual_p95=16.0,
                    vfi_quality_score=0.75,
                    motion_bucket="hard",
                    extra={
                        "template": "rigid_physics",
                        "aux_npz_rel_path": "aux/b3d_00000.npz",
                        "geom_diag": {
                            "true_occlusion_ratio": 0.04,
                            "fg_flow_p95_480p": 48.0,
                            "boundary_flow_p95_480p": 46.0,
                            "observed_peak_occ_phase_mod4": 2,
                            "effective_occlusion_verified": True,
                        },
                    },
                )
            ],
            pv_jsonl,
        )

        # Mock paired ablation directory (simulate low-SPP OIDN temporal boiling via alternating +/-10 luma flicker)
        paired_dir = os.path.join(tmpdir, "paired_mock")
        os.makedirs(os.path.join(paired_dir, "clips"), exist_ok=True)
        imageio.mimwrite(os.path.join(paired_dir, "clips", "paired_s00_base_32spp_oidn_clean.mp4"), seq_pv, fps=60, quality=9)
        flicker_bias = np.array([10 if (fi % 2 == 0) else -10 for fi in range(t_pv)], dtype=np.int16)[:, None, None, None]
        noisy_pv = np.clip(seq_pv.astype(np.int16) + flicker_bias, 0, 255).astype(np.uint8)
        imageio.mimwrite(os.path.join(paired_dir, "clips", "paired_s00_spp16_oidn.mp4"), noisy_pv, fps=60, quality=9)

        pv_out = os.path.join(tmpdir, "pv_report")
        subprocess.run(
            [
                sys.executable,
                os.path.join(dc_dir, "verify_synth_preview.py"),
                "--synth_dir", pv_synth,
                "--score_jsonl", pv_jsonl,
                "--paired_dir", paired_dir,
                "--output_dir", pv_out,
                "--clips_per_template", "1",
            ],
            check=True,
        )
        diag_p = os.path.join(pv_out, "preview_diagnostics.json")
        assert os.path.isfile(diag_p) and os.path.isfile(os.path.join(pv_out, "preview_report.md"))
        with open(diag_p, "r", encoding="utf-8") as df:
            diag = json.load(df)
        assert len(diag["exported_inspect_mp4s"]) == 1 and os.path.isfile(diag["exported_inspect_mp4s"][0])
        assert len(diag["exported_aux_strips"]) == 1 and os.path.isfile(diag["exported_aux_strips"][0])
        assert len(diag["flow_warp_verification"]) == 1 and diag["flow_warp_verification"][0]["verified"] is True
        pa = diag["paired_rendering_ablation"]
        assert "base_32spp_oidn_clean" in pa and "spp16_oidn" in pa
        assert pa["spp16_oidn"]["static_flicker_mae_mean"] > pa["base_32spp_oidn_clean"]["static_flicker_mae_mean"]
    print("  -> Passed!")


if __name__ == "__main__":
    test_hard_defect_gates_and_shot_segmentation()
    test_camera_decoupling_and_nonlinearity()
    test_offline_sea_raft_and_pwcnet_backends()
    test_presets_nesting_and_end_to_end_cli()
    test_parallax_synth_hfr_ingest_and_multisource_dataset()
    test_fault_tolerant_decode_pool_and_gpu_stage1()
    test_visualize_curation_and_resume_funnel()
    test_window_level_dhash_dedup_in_long_video()
    test_codex_hfr_remediation_and_multigpu_ingest()
    test_bvi_hfr_and_bvi_vfi_prep_dedup_and_ingest()
    test_compare_datasets_viz()
    test_hfr_same_stride_dedup_and_cross_stride_flag()
    test_hfr_bg_extractor_and_upgraded_parallax_mp4_synth()
    test_phase0_1_splits_gso_audit_scorer_and_fingerprint_guards()
    test_blender_worker_helpers_subquotas_ablation4arm_and_preview_verifier()
    print("\nAll VFI Data Curation & Multi-Source Pipeline tests passed successfully!")
