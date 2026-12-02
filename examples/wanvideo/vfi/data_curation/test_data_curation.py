"""
Self-contained unit & integration test suite for the Wan2.1-VFI research data curation,
quality quantification, SEA-RAFT offline integration, multi-source HFR ingestion,
and 2.5D parallax occlusion synthesis pipeline.
"""

import csv
import json
import os
import subprocess
import sys
import tempfile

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
from examples.wanvideo.vfi.data_curation.build_curated_manifest import (
    compute_bucket_entropy_bits,
    export_random_unfiltered_baseline,
    select_stratified_subset,
    subsample_nested_half,
)
from examples.wanvideo.vfi.data_curation.ingest_external_datasets import (
    compute_image_dhash64,
    hamming_distance64,
    ingest_and_score_external_dataset,
)
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    DEFAULT_LOCAL_SEA_RAFT_REPO,
    VFIMotionComplexityScorer,
    compute_linear_interp_gain,
    compute_spatial_cleanliness_metrics,
    compute_temporal_integrity_metrics,
    evaluate_full_window_metrics,
    extract_sea_raft_uncertainty_heatmap,
    passes_hard_quality_gates,
    remove_affine_camera_flow,
    segment_single_shots,
)
from examples.wanvideo.vfi.data_curation.schema import (
    PRESET_SPECS,
    CuratedWindowRecord,
    CurationGateConfig,
    load_window_records_jsonl,
    save_window_records_jsonl,
)
from examples.wanvideo.vfi.data_curation.synthesize_parallax_vfi import (
    render_single_parallax_clip,
    synthesize_parallax_dataset,
)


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

    # Also verify built-in PurePyTorchPWCNet scorer path
    pwc_scorer = VFIMotionComplexityScorer(
        backend="pwcnet", device="cpu", proxy_size=(128, 192), allow_random_init_for_test=True
    )
    pwc_stats = pwc_scorer.score_window(_make_textured_moving_clip(17, h=128, w=192), vfi_stride=4)
    assert all(np.isfinite(v) for v in pwc_stats.values())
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


if __name__ == "__main__":
    test_hard_defect_gates_and_shot_segmentation()
    test_camera_decoupling_and_nonlinearity()
    test_offline_sea_raft_and_pwcnet_backends()
    test_presets_nesting_and_end_to_end_cli()
    test_parallax_synth_hfr_ingest_and_multisource_dataset()
    print("\nAll VFI Data Curation & Multi-Source Pipeline tests passed successfully!")
