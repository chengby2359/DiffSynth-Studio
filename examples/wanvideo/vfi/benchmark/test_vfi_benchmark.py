import json
import os
import subprocess
import sys
import tempfile
import unittest

import imageio
import numpy as np
import torch
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.models.lpips import LPIPSCompute, LPIPSModel
from examples.wanvideo.vfi.benchmark.adapters.base_adapter import (
    ExternalVFIAdapter,
    interpolate_sequence_via_arbitrary_pair,
    interpolate_sequence_via_pairwise_2x,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkManifest,
    apply_eval_spatial_protocol,
    enable_offline_environment,
    pad_frames_for_divisor,
    unpad_frames,
)
from examples.wanvideo.vfi.benchmark.metrics.distortion import (
    compute_psnr_per_frame,
    compute_ssim_per_frame,
    compute_temporal_boundary_jump,
    frames_to_uint8_array,
    partition_frame_scores,
)
from examples.wanvideo.vfi.benchmark.metrics.perceptual import (
    PurePyTorchPWCNet,
    compute_flolpips_from_models,
)
from examples.wanvideo.vfi.benchmark.prepare_manifests import (
    build_davis_seq_manifests,
    build_openvidhd_val_manifests,
    build_snu_film_entire_manifests,
    build_snu_film_splits_manifests,
    build_xtest_manifests,
)


def _make_moving_square_frames(num_frames: int, width: int = 160, height: int = 96) -> list[Image.Image]:
    frames: list[Image.Image] = []
    box_w, box_h = 24, 24
    for t in range(num_frames):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[:, :, 0] = 20
        canvas[:, :, 1] = 35
        canvas[:, :, 2] = 50
        alpha = float(t) / max(1, num_frames - 1)
        x0 = int(round(alpha * (width - box_w - 8))) + 4
        y0 = int(round(0.5 * (height - box_h)))
        canvas[y0 : y0 + box_h, x0 : x0 + box_w, 0] = 240
        canvas[y0 : y0 + box_h, x0 : x0 + box_w, 1] = 180
        canvas[y0 : y0 + box_h, x0 : x0 + box_w, 2] = 60
        frames.append(Image.fromarray(canvas))
    return frames


class TestVFIBenchmarkSuite(unittest.TestCase):
    def setUp(self):
        enable_offline_environment()

    def test_01_lpips_eval_mode_determinism_and_full_res_batch(self):
        model = LPIPSModel(net="alex", use_dropout=True)
        self.assertFalse(model.training, "LPIPSModel should initialize in `.eval()` mode.")
        engine = LPIPSCompute(model=model, device="cpu", batch_size=2)
        self.assertFalse(engine.training)

        torch.manual_seed(0)
        # Non-square 480p aspect ratio (e.g. 120x208) must NOT be center-cropped to square
        x0 = torch.rand((3, 3, 120, 208), dtype=torch.float32) * 2.0 - 1.0
        x1 = torch.rand((3, 3, 120, 208), dtype=torch.float32) * 2.0 - 1.0
        s1 = engine.compute_tensor_batch(x0, x1)
        s2 = engine.compute_tensor_batch(x0, x1)
        self.assertEqual(tuple(s1.shape), (3,))
        self.assertTrue(torch.equal(s1, s2), "LPIPS scores must be strictly deterministic across calls.")

        # Identical inputs must yield exact 0.0 LPIPS
        s_zero = engine.compute_tensor_batch(x0, x0)
        self.assertTrue(torch.allclose(s_zero, torch.zeros_like(s_zero), atol=1e-7))

    def test_02_dual_spatial_protocols_and_reversible_padding(self):
        # 854x480 is standard DAVIS-480p resolution (not divisible by 16 in width)
        rng = np.random.default_rng(123)
        raw = [Image.fromarray(rng.integers(0, 256, size=(480, 854, 3), dtype=np.uint8)) for _ in range(3)]

        native = apply_eval_spatial_protocol(raw, spatial_protocol="native_pad")
        self.assertEqual(native[0].size, (854, 480))

        padded, pads = pad_frames_for_divisor(native, divisor=16)
        self.assertEqual(padded[0].size, (864, 480))
        restored = unpad_frames(padded, pads)
        self.assertEqual(restored[0].size, (854, 480))
        self.assertTrue(np.array_equal(np.asarray(raw[0]), np.asarray(restored[0])))

        cropped_480p = apply_eval_spatial_protocol(
            raw, spatial_protocol="resize_crop_480p", target_height=480, target_width=832
        )
        self.assertEqual(cropped_480p[0].size, (832, 480))

        # Divisor-32 reversible padding (Wan2.2-TI2V-5B / WanVideoVAE38): 720x1280 -> 736x1280 -> 720x1280
        raw_720p = [Image.fromarray(rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)) for _ in range(2)]
        padded_32, pads_32 = pad_frames_for_divisor(raw_720p, divisor=32)
        self.assertEqual(padded_32[0].size, (1280, 736))
        restored_720p = unpad_frames(padded_32, pads_32)
        self.assertEqual(restored_720p[0].size, (1280, 720))
        self.assertTrue(np.array_equal(np.asarray(raw_720p[0]), np.asarray(restored_720p[0])))

        # Verify `wan2.2_vae_oracle` is registered as a first-class native method
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import NATIVE_METHODS

        self.assertIn("wan2.2_vae_oracle", NATIVE_METHODS)

    def test_03_tier1_dataset_manifest_builders(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Synthetic DAVIS-2017 layout
            davis_root = os.path.join(tmp, "DAVIS")
            os.makedirs(os.path.join(davis_root, "ImageSets", "2017"), exist_ok=True)
            with open(os.path.join(davis_root, "ImageSets", "2017", "val.txt"), "w", encoding="utf-8") as f:
                f.write("parkour\nshort_seq\n")
            for seq_name, n_f in (("parkour", 70), ("short_seq", 40)):
                sdir = os.path.join(davis_root, "JPEGImages", "Full-Resolution", seq_name)
                os.makedirs(sdir, exist_ok=True)
                for idx, im in enumerate(_make_moving_square_frames(n_f, 64, 48)):
                    im.save(os.path.join(sdir, f"{idx:05d}.jpg"))

            out_m = os.path.join(tmp, "manifests")
            davis_paths = build_davis_seq_manifests(
                data_root=davis_root,
                output_dir=out_m,
                interp_factors=[4, 8],
                clip_lengths=[65, 33],
                resolution_variant="full",
                split="val",
            )
            self.assertEqual(len(davis_paths), 4)
            m_65_4x = BenchmarkManifest.load(os.path.join(out_m, "davis_val_full_65f_4x.json"))
            self.assertEqual(len(m_65_4x.clips), 1)  # only `parkour` has >= 65 frames
            self.assertEqual(len(m_65_4x.clips[0].keyframe_positions), 17)
            self.assertEqual(len(m_65_4x.clips[0].interp_positions), 48)

            m_33_4x = BenchmarkManifest.load(os.path.join(out_m, "davis_val_full_33f_4x.json"))
            self.assertEqual(len(m_33_4x.clips), 2)  # both `parkour` and `short_seq` have >= 33 frames

            # 2) Synthetic SNU-FILM (Entire + Splits with `data/SNU-FILM/` prefix)
            snu_root = os.path.join(tmp, "SNU-FILM")
            gopro_seq = os.path.join(snu_root, "test", "GOPRO_test", "seq_01")
            os.makedirs(gopro_seq, exist_ok=True)
            for idx, im in enumerate(_make_moving_square_frames(35, 64, 48)):
                im.save(os.path.join(gopro_seq, f"{idx + 1:04d}.png"))
            with open(os.path.join(snu_root, "test-hard.txt"), "w", encoding="utf-8") as f:
                f.write(
                    "data/SNU-FILM/test/GOPRO_test/seq_01/0001.png "
                    "data/SNU-FILM/test/GOPRO_test/seq_01/0005.png "
                    "data/SNU-FILM/test/GOPRO_test/seq_01/0009.png\n"
                )
            snu_ent = build_snu_film_entire_manifests(snu_root, out_m, interp_factors=[4, 16], clip_lengths=[0])
            self.assertEqual(len(snu_ent), 2)
            m_snu_16 = BenchmarkManifest.load(os.path.join(out_m, "snu_film_entire_16x.json"))
            self.assertEqual(m_snu_16.clips[0].num_frames, 33)  # 35 truncated to 2*16 + 1 = 33

            snu_sp = build_snu_film_splits_manifests(snu_root, out_m, splits=["hard"])
            self.assertEqual(len(snu_sp), 1)
            m_hard = BenchmarkManifest.load(snu_sp[0])
            self.assertEqual(len(m_hard.clips), 1)
            self.assertEqual(m_hard.clips[0].keyframe_positions, [0, 2])
            self.assertEqual(m_hard.clips[0].interp_positions, [1])

            # 3) Synthetic X4K1000FPS (X-Test 33 frames)
            x4k_seq = os.path.join(tmp, "X4K1000FPS", "test", "Type1", "TEST01")
            os.makedirs(x4k_seq, exist_ok=True)
            for idx, im in enumerate(_make_moving_square_frames(33, 64, 48)):
                im.save(os.path.join(x4k_seq, f"{idx:04d}.png"))
            x_paths = build_xtest_manifests(os.path.join(tmp, "X4K1000FPS"), out_m, interp_factors=[4, 8, 16])
            self.assertEqual(len(x_paths), 3)

            # 4) Synthetic OpenVidHD-Val MP4 split + exclude list
            ovid_dir = os.path.join(tmp, "OpenVidHD_videos")
            os.makedirs(ovid_dir, exist_ok=True)
            vp = os.path.join(ovid_dir, "demo_clip.mp4")
            writer = imageio.get_writer(vp, fps=24)
            for im in _make_moving_square_frames(66, 64, 48):
                writer.append_data(np.asarray(im))
            writer.close()
            ovid_paths = build_openvidhd_val_manifests(
                videos_dir=ovid_dir, output_dir=out_m, interp_factors=[4], num_videos=5, clip_length=65
            )
            self.assertEqual(len(ovid_paths), 1)
            self.assertTrue(os.path.isfile(os.path.join(out_m, "openvidhd_val_exclude_filenames.txt")))

    def test_04_recursive_eden_and_arbitrary_pair_schedulers(self):
        # Verify recursive 2x -> 4x & 8x scheduler (used by EDEN and LDMVFI)
        # Create intensity ramp 0, 64, 128, 192, 256-clipped -> test exact midpoint averaging & NFE count
        kf = [
            Image.fromarray(np.full((16, 16, 3), val, dtype=np.uint8))
            for val in (0, 64, 128)
        ]

        def _mock_eden_2step(img0: Image.Image, img1: Image.Image):
            a0 = np.asarray(img0, dtype=np.float32)
            a1 = np.asarray(img1, dtype=np.float32)
            mid = Image.fromarray(np.round(0.5 * (a0 + a1)).astype(np.uint8))
            return mid, 2  # 2 NFE per 2x diffusion call (EDEN default)

        seq_4x, nfe_4x = interpolate_sequence_via_pairwise_2x(kf, interp_factor=4, pair_2x_fn=_mock_eden_2step)
        self.assertEqual(len(seq_4x), 9)  # 2 intervals * 4 + 1 = 9 frames
        # 2 intervals * (4 - 1) calls * 2 steps = 12 NFE
        self.assertEqual(nfe_4x, 12)
        means = [int(round(np.asarray(im).mean())) for im in seq_4x]
        self.assertEqual(means, [0, 16, 32, 48, 64, 80, 96, 112, 128])

        # Verify arbitrary-timestep pair scheduler (used by RIFE / GIMM-VFI / BiM-VFI)
        def _mock_arb(img0: Image.Image, img1: Image.Image, factor: int):
            a0 = np.asarray(img0, dtype=np.float32)
            a1 = np.asarray(img1, dtype=np.float32)
            mids = [
                Image.fromarray(np.round((1.0 - m / factor) * a0 + (m / factor) * a1).astype(np.uint8))
                for m in range(1, factor)
            ]
            return mids, factor - 1

        seq_arb, nfe_arb = interpolate_sequence_via_arbitrary_pair(kf, interp_factor=4, interval_fn=_mock_arb)
        self.assertEqual(len(seq_arb), 9)
        self.assertEqual(nfe_arb, 6)

    def test_05_pure_pytorch_pwcnet_and_flolpips_equivalence(self):
        lpips_model = LPIPSModel(net="alex", use_dropout=True).eval()
        pwc_model = PurePyTorchPWCNet().eval()

        torch.manual_seed(7)
        pred_curr = torch.rand((2, 3, 64, 96), dtype=torch.float32) * 2.0 - 1.0
        gt_curr = torch.rand((2, 3, 64, 96), dtype=torch.float32) * 2.0 - 1.0
        anchor = torch.rand((2, 3, 64, 96), dtype=torch.float32)

        # When pred_curr == gt_curr, FloLPIPS must be 0.0
        zero_flolpips = compute_flolpips_from_models(
            lpips_alex_model=lpips_model,
            pwc_model=pwc_model,
            pred_curr_m11=gt_curr,
            gt_curr_m11=gt_curr,
            pred_prev_01=anchor,
            gt_prev_01=anchor,
            pred_next_01=anchor,
            gt_next_01=anchor,
        )
        self.assertEqual(tuple(zero_flolpips.shape), (2,))
        self.assertTrue(torch.allclose(zero_flolpips, torch.zeros_like(zero_flolpips), atol=1e-6))

        # Non-identical frames must produce finite, deterministic scores without CuPy
        s1 = compute_flolpips_from_models(
            lpips_model, pwc_model, pred_curr, gt_curr, anchor, anchor, anchor, anchor
        )
        s2 = compute_flolpips_from_models(
            lpips_model, pwc_model, pred_curr, gt_curr, anchor, anchor, anchor, anchor
        )
        self.assertTrue(torch.isfinite(s1).all())
        self.assertTrue(torch.equal(s1, s2))

        # P1-4: Verify `_PWCDecoder` returns `moduleSix(ten_feat)` directly (NO `+ ten_upflow`)
        # and `_pwc_backwarp` applies the upstream `(tenMask > 0.999)` boundary validity mask.
        from examples.wanvideo.vfi.benchmark.metrics.perceptual import _PWCDecoder, _pwc_backwarp

        dec5 = _PWCDecoder(5).eval()
        with torch.no_grad():
            for p in dec5.moduleSix.parameters():
                p.zero_()
            ten1 = torch.zeros((1, 128, 4, 4), dtype=torch.float32)
            ten2 = torch.zeros((1, 128, 4, 4), dtype=torch.float32)
            prev = {
                "tenFlow": torch.ones((1, 2, 2, 2), dtype=torch.float32),
                "tenFeat": torch.zeros((1, 81 + 128 + 128 + 96 + 64 + 32, 2, 2), dtype=torch.float32),
            }
            out_dec5 = dec5(ten1, ten2, prev)
            self.assertTrue(
                torch.allclose(out_dec5["tenFlow"], torch.zeros_like(out_dec5["tenFlow"]), atol=1e-7),
                f"Expected zero flow when moduleSix=0 (no residual + ten_upflow), got {out_dec5['tenFlow'].abs().max().item()}",
            )

            # Backwarp boundary validity mask: flow=(0.5, 0) pushes the rightmost column partially OOB (mask=0.5 <= 0.999 -> 0)
            feat = torch.ones((1, 3, 4, 4), dtype=torch.float32) * 5.0
            flow_shift = torch.zeros((1, 2, 4, 4), dtype=torch.float32)
            flow_shift[:, 0, :, :] = 0.5
            warped = _pwc_backwarp(feat, flow_shift)
            self.assertTrue(torch.allclose(warped[:, :, :, :-1], torch.full((1, 3, 4, 3), 5.0), atol=1e-5))
            self.assertTrue(
                torch.allclose(warped[:, :, :, -1], torch.zeros((1, 3, 4)), atol=1e-7),
                f"Expected partially out-of-bounds rightmost column to be masked to 0, got {warped[:, :, :, -1]}",
            )

    def test_06_keyframe_separation_and_boundary_jump_detection(self):
        gt_frames = _make_moving_square_frames(17, width=128, height=80)  # 4 intervals of 4x
        key_pos = [0, 4, 8, 12, 16]
        interp_pos = [i for i in range(17) if i not in set(key_pos)]
        gt_np = frames_to_uint8_array(gt_frames)

        # Construct `nearest` (staircase) vs `linear`
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import interpolate_naive_sequence

        kf = [gt_frames[p] for p in key_pos]
        nearest_np = frames_to_uint8_array(interpolate_naive_sequence(kf, key_pos, 17, mode="nearest"))
        linear_np = frames_to_uint8_array(interpolate_naive_sequence(kf, key_pos, 17, mode="linear"))

        psnr_nearest = partition_frame_scores(compute_psnr_per_frame(nearest_np, gt_np), key_pos, interp_pos)
        self.assertEqual(psnr_nearest["keyframes"], 100.0)
        self.assertLess(psnr_nearest["interpolated"], 35.0)
        self.assertGreater(psnr_nearest["all"], psnr_nearest["interpolated"])

        ssim_vals = compute_ssim_per_frame(linear_np, gt_np, device="cpu")
        self.assertEqual(len(ssim_vals), 17)

        jump_gt = compute_temporal_boundary_jump(gt_np, gt_np, key_pos)
        jump_linear = compute_temporal_boundary_jump(linear_np, gt_np, key_pos)
        jump_nearest = compute_temporal_boundary_jump(nearest_np, gt_np, key_pos)
        self.assertAlmostEqual(jump_gt["norm_boundary_jump_ratio"], 1.0, places=4)
        self.assertLess(abs(jump_linear["norm_boundary_jump_ratio"] - 1.0), 0.25)
        self.assertGreater(jump_nearest["norm_boundary_jump_ratio"], 2.5 * jump_linear["norm_boundary_jump_ratio"])

    def test_07_end_to_end_offline_cli_infer_evaluate_and_leaderboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Build 2 synthetic 17-frame clips in non-16-divisible resolution (150x90)
            seq_root = os.path.join(tmp, "xtest_mock", "test")
            for name in ("TEST01", "TEST02"):
                sdir = os.path.join(seq_root, name)
                os.makedirs(sdir, exist_ok=True)
                for idx, im in enumerate(_make_moving_square_frames(33, width=150, height=90)):
                    im.save(os.path.join(sdir, f"{idx:04d}.png"))

            manifest_dir = os.path.join(tmp, "manifests")
            m_paths = build_xtest_manifests(os.path.join(tmp, "xtest_mock"), manifest_dir, interp_factors=[4])
            manifest_json = m_paths[0]

            eval_root = os.path.join(tmp, "eval_runs")
            infer_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "run_benchmark_infer.py")
            eval_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "evaluate_benchmark.py")
            lead_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "export_leaderboard.py")

            # Run both `resize_crop_480p` (using small 96x160 16-divisible size) and `native_pad` (150x90)
            for proto in ("resize_crop_480p", "native_pad"):
                for method in ("linear", "nearest"):
                    out_dir = os.path.join(eval_root, proto, method)
                    subprocess.run(
                        [
                            sys.executable,
                            infer_py,
                            "--offline",
                            "--manifest",
                            manifest_json,
                            "--output_dir",
                            out_dir,
                            "--method",
                            method,
                            "--method_tag",
                            method,
                            "--spatial_protocol",
                            proto,
                            "--height",
                            "96",
                            "--width",
                            "160",
                            "--save_preview_videos",
                            "1",
                            "--device",
                            "cpu",
                        ],
                        check=True,
                    )

                # Deliberately delete one frame from `nearest` in `native_pad` to verify missing-clip audit
                if proto == "native_pad":
                    victim = os.path.join(eval_root, proto, "nearest", "predictions", "TEST02_33f_4x", "0005.png")
                    os.remove(victim)

                subprocess.run(
                    [
                        sys.executable,
                        eval_py,
                        "--offline",
                        "--manifest",
                        manifest_json,
                        "--pred_dirs",
                        os.path.join(eval_root, proto, "linear"),
                        os.path.join(eval_root, proto, "nearest"),
                        "--spatial_protocol",
                        proto,
                        "--height",
                        "96",
                        "--width",
                        "160",
                        "--device",
                        "cpu",
                    ],
                    check=True,
                )

            # Verify missing clip was cleanly audited without crashing
            with open(os.path.join(eval_root, "native_pad", "nearest", "eval_summary.json"), "r", encoding="utf-8") as f:
                nearest_native_sum = json.load(f)
            self.assertEqual(nearest_native_sum["num_manifest_clips"], 2)
            self.assertEqual(nearest_native_sum["num_valid_clips"], 1)
            self.assertEqual(nearest_native_sum["num_missing_or_failed_clips"], 1)

            # Export combined dual-protocol leaderboard
            lb_dir = os.path.join(eval_root, "leaderboards")
            subprocess.run(
                [
                    sys.executable,
                    lead_py,
                    "--search_dirs",
                    eval_root,
                    "--output_dir",
                    lb_dir,
                    "--reference_method",
                    "nearest",
                ],
                check=True,
            )
            for fn in ("leaderboard.md", "leaderboard.csv", "leaderboard.tex"):
                p = os.path.join(lb_dir, fn)
                self.assertTrue(os.path.isfile(p) and os.path.getsize(p) > 0, f"Missing `{p}`")

    def test_08_skip_existing_preserves_and_merges_efficiency_summary(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            seq_root = os.path.join(tmp, "xtest_mock", "test")
            for name in ("TEST01", "TEST02"):
                sdir = os.path.join(seq_root, name)
                os.makedirs(sdir, exist_ok=True)
                for idx, im in enumerate(_make_moving_square_frames(17, width=96, height=64)):
                    im.save(os.path.join(sdir, f"{idx:04d}.png"))

            manifest_dir = os.path.join(tmp, "manifests")
            m_paths = build_xtest_manifests(
                os.path.join(tmp, "xtest_mock"), manifest_dir, interp_factors=[4], clip_length=17
            )
            manifest_json = m_paths[0]
            infer_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "run_benchmark_infer.py")

            # --- Part A: `run_benchmark_infer.py` preservation & incremental merge ---
            out_dir = os.path.join(tmp, "native_linear")
            base_cmd = [
                sys.executable,
                infer_py,
                "--offline",
                "--manifest",
                manifest_json,
                "--output_dir",
                out_dir,
                "--method",
                "linear",
                "--method_tag",
                "linear",
                "--spatial_protocol",
                "native_pad",
                "--save_preview_videos",
                "0",
                "--device",
                "cpu",
            ]
            subprocess.run(base_cmd, check=True)
            eff_path = os.path.join(out_dir, "efficiency_summary.json")
            with open(eff_path, "r", encoding="utf-8") as f:
                eff_initial = json.load(f)
            self.assertEqual(len(eff_initial["per_clip"]), 2)
            self.assertIn("primary_steady_state", eff_initial["summary"])
            self.assertEqual(eff_initial["summary"]["primary_steady_state"]["num_clips"], 2)

            # Inject sentinel task_tflops & distinct clip1 timing to verify untouched preservation + merge
            eff_initial["summary"]["task_tflops"] = 12.34
            clip1_id = eff_initial["per_clip"][0]["clip_id"]
            clip2_id = eff_initial["per_clip"][1]["clip_id"]
            eff_initial["per_clip"][0]["e2e_s"] = 9.876
            with open(eff_path, "w", encoding="utf-8") as f:
                json.dump(eff_initial, f, indent=2)

            # 1) Full no-op `--skip_existing`: must NOT overwrite existing efficiency_summary.json
            subprocess.run(base_cmd + ["--skip_existing"], check=True)
            with open(eff_path, "r", encoding="utf-8") as f:
                eff_after_noop = json.load(f)
            self.assertEqual(eff_after_noop, eff_initial)

            # 2) Partial resume `--skip_existing`: delete clip2 PNGs and re-run -> clip1 preserved, clip2 updated
            shutil.rmtree(os.path.join(out_dir, "predictions", clip2_id))
            subprocess.run(base_cmd + ["--skip_existing"], check=True)
            with open(eff_path, "r", encoding="utf-8") as f:
                eff_after_resume = json.load(f)
            by_id = {r["clip_id"]: r for r in eff_after_resume["per_clip"]}
            self.assertEqual(set(by_id.keys()), {clip1_id, clip2_id})
            self.assertAlmostEqual(by_id[clip1_id]["e2e_s"], 9.876, places=6)
            self.assertLess(by_id[clip2_id]["e2e_s"], 9.0)
            self.assertAlmostEqual(eff_after_resume["summary"]["task_tflops"], 12.34, places=6)
            self.assertEqual(eff_after_resume["summary"]["primary_steady_state"]["num_clips"], 2)

            # --- Part B: `ExternalVFIAdapter` (`base_adapter.py`) preservation & incremental merge ---
            class _MockAdapter(ExternalVFIAdapter):
                method_name = "mock_ext"

                def setup_model(self) -> None:
                    self.calls = 0

                def interpolate_clip(self, keyframes, task):
                    self.calls += 1
                    from examples.wanvideo.vfi.benchmark.run_benchmark_infer import interpolate_naive_sequence

                    preds = interpolate_naive_sequence(
                        keyframes, task.keyframe_positions, task.num_frames, mode="linear"
                    )
                    return preds, 4

            mock_repo = os.path.join(tmp, "mock_repo")
            os.makedirs(mock_repo, exist_ok=True)
            ext_out = os.path.join(tmp, "ext_out")
            parser = _MockAdapter.build_arg_parser()

            # Step 1: run only clip 1 (`--max_clips 1`)
            args_1 = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--output_dir",
                    ext_out,
                    "--repo_dir",
                    mock_repo,
                    "--spatial_protocol",
                    "native_pad",
                    "--max_clips",
                    "1",
                    "--warmup_runs",
                    "0",
                    "--device",
                    "cpu",
                ]
            )
            _MockAdapter(args_1).run()
            ext_eff_path = os.path.join(ext_out, "efficiency_summary.json")
            with open(ext_eff_path, "r", encoding="utf-8") as f:
                ext_eff_1 = json.load(f)
            self.assertEqual(len(ext_eff_1["per_clip"]), 1)
            ext_eff_1["per_clip"][0]["e2e_s"] = 3.21
            with open(ext_eff_path, "w", encoding="utf-8") as f:
                json.dump(ext_eff_1, f, indent=2)

            # Step 2: no-op `--skip_existing` on `--max_clips 1` preserves file identically
            args_1_skip = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--output_dir",
                    ext_out,
                    "--repo_dir",
                    mock_repo,
                    "--spatial_protocol",
                    "native_pad",
                    "--max_clips",
                    "1",
                    "--warmup_runs",
                    "0",
                    "--skip_existing",
                    "--device",
                    "cpu",
                ]
            )
            adapter_noop = _MockAdapter(args_1_skip)
            adapter_noop.run()
            self.assertEqual(adapter_noop.calls, 0)
            with open(ext_eff_path, "r", encoding="utf-8") as f:
                ext_eff_noop = json.load(f)
            self.assertEqual(ext_eff_noop, ext_eff_1)

            # Step 3: resume full 2 clips with `--skip_existing` -> merges clip 1 (preserved) + clip 2 (new)
            args_full_skip = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--output_dir",
                    ext_out,
                    "--repo_dir",
                    mock_repo,
                    "--spatial_protocol",
                    "native_pad",
                    "--warmup_runs",
                    "0",
                    "--skip_existing",
                    "--device",
                    "cpu",
                ]
            )
            adapter_resume = _MockAdapter(args_full_skip)
            adapter_resume.run()
            self.assertEqual(adapter_resume.calls, 1)
            with open(ext_eff_path, "r", encoding="utf-8") as f:
                ext_eff_merged = json.load(f)
            ext_by_id = {r["clip_id"]: r for r in ext_eff_merged["per_clip"]}
            self.assertEqual(set(ext_by_id.keys()), {clip1_id, clip2_id})
            self.assertAlmostEqual(ext_by_id[clip1_id]["e2e_s"], 3.21, places=6)
            self.assertEqual(ext_eff_merged["summary"]["all_clips"]["num_clips"], 2)

            # Step 4: fresh run WITHOUT `--skip_existing` on `--max_clips 1` overwrites cleanly
            _MockAdapter(args_1).run()
            with open(ext_eff_path, "r", encoding="utf-8") as f:
                ext_eff_fresh = json.load(f)
            self.assertEqual(len(ext_eff_fresh["per_clip"]), 1)
            self.assertNotAlmostEqual(ext_eff_fresh["per_clip"][0]["e2e_s"], 3.21, places=4)

    def test_09_wan_vfi_benchmark_cond_mode_and_32ch_auto_resolution(self):
        from safetensors.torch import save_file
        from diffsynth.models.wan_video_vfi import save_vfi_model_config
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import (
            apply_resolved_wan_vfi_config,
        )
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            save_vfi_model_config(
                tmp,
                vfi_cond_mode="pre_interp",
                vfi_pre_interp_mode="rife",
                vfi_use_mask=False,
                vfi_channel_order="latent_first",
                vfi_stride=4,
            )
            fake_dit = os.path.join(tmp, "step-2000.safetensors")
            save_file({"patch_embedding.weight": torch.zeros((96, 32, 1, 2, 2))}, fake_dit)

            args = SimpleNamespace(
                dit_checkpoint=fake_dit,
                lora_checkpoint=None,
                vfi_cond_mode="auto",
                vfi_pre_interp_mode="auto",
                vfi_use_mask=None,
                vfi_channel_order="auto",
            )
            resolved = apply_resolved_wan_vfi_config(args)
            self.assertEqual(args.vfi_in_dim, 32)
            self.assertFalse(args.vfi_use_mask)
            self.assertEqual(args.vfi_cond_mode, "pre_interp")
            self.assertEqual(args.vfi_pre_interp_mode, "rife")
            self.assertTrue(resolved["is_direct_vfi_ckpt"])

    def test_10_rife_adapter_v4_128_padding_external_ckpt_and_legacy_fallback(self):
        from examples.wanvideo.vfi.benchmark.adapters.rife_adapter import RIFEAdapter

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Create a synthetic 4x manifest at 480x832 (divisible by 32, NOT divisible by 64 or 128)
            seq_dir = os.path.join(tmp, "xtest_mock", "test", "TEST01")
            os.makedirs(seq_dir, exist_ok=True)
            for idx, im in enumerate(_make_moving_square_frames(9, width=832, height=480)):
                im.save(os.path.join(seq_dir, f"{idx:04d}.png"))
            manifest_json = build_xtest_manifests(
                os.path.join(tmp, "xtest_mock"),
                os.path.join(tmp, "manifests"),
                interp_factors=[4],
                clip_length=9,
            )[0]

            # 2) Build a mock Practical-RIFE repo (only model/warplayer.py, no train_log/ inside repo)
            repo_dir = os.path.join(tmp, "Practical-RIFE")
            os.makedirs(os.path.join(repo_dir, "model"), exist_ok=True)
            with open(os.path.join(repo_dir, "model", "warplayer.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "def warp(tenInput, tenFlow):\n"
                    "    assert tenInput.device == tenFlow.device\n"
                    "    return tenInput\n"
                )

            # 3) External custom-named ckpt dir (NOT inside repo_dir and NOT named `train_log`)
            #    Mimics Practical-RIFE v4.25: requires 128-divisibility, imports `train_log.IFNet_HDv3` & `model.warplayer`,
            #    and calls raw `torch.load` without `map_location`/`weights_only`.
            ckpt_v425 = os.path.join(tmp, "weights_rife_v425")
            os.makedirs(ckpt_v425, exist_ok=True)
            with open(os.path.join(ckpt_v425, "IFNet_HDv3.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "import torch.nn as nn\n"
                    "from model.warplayer import warp\n"
                    "class IFNet(nn.Module):\n"
                    "    def __init__(self):\n"
                    "        super().__init__()\n"
                    "        self.dummy = nn.Parameter(torch.zeros(1))\n"
                    "    def forward(self, img0, img1, timestep=0.5, scale=1.0):\n"
                    "        h, w = img0.shape[-2], img0.shape[-1]\n"
                    "        req = max(128, int(round(128.0 / scale)))\n"
                    "        assert h % req == 0 and w % req == 0, f'Expected multiple of {req}, got {(h, w)}'\n"
                    "        assert img0.device == self.dummy.device\n"
                    "        flow = torch.zeros((img0.shape[0], 2, h, w), device=img0.device, dtype=img0.dtype)\n"
                    "        w0 = warp(img0, flow)\n"
                    "        return (1.0 - float(timestep)) * w0 + float(timestep) * img1\n"
                )
            with open(os.path.join(ckpt_v425, "RIFE_HDv3.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "from train_log.IFNet_HDv3 import IFNet\n"
                    "class Model:\n"
                    "    def __init__(self):\n"
                    "        self.flownet = IFNet()\n"
                    "        self.version = 4.25\n"
                    "    def eval(self):\n"
                    "        self.flownet.eval()\n"
                    "    def device(self):\n"
                    "        self.flownet.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))\n"
                    "    def load_model(self, path, rank=0):\n"
                    "        sd = torch.load(f'{path}/flownet.pkl')\n"
                    "        self.flownet.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)\n"
                    "    def inference(self, img0, img1, timestep=0.5, scale=1.0):\n"
                    "        return self.flownet(img0, img1, timestep=timestep, scale=scale)\n"
                )
            torch.save({"module.dummy": torch.zeros(1)}, os.path.join(ckpt_v425, "flownet.pkl"))

            out_v425 = os.path.join(tmp, "out_v425")
            parser = RIFEAdapter.build_arg_parser()
            args = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--repo_dir",
                    repo_dir,
                    "--ckpt_path",
                    ckpt_v425,
                    "--output_dir",
                    out_v425,
                    "--spatial_protocol",
                    "resize_crop_480p",
                    "--height",
                    "480",
                    "--width",
                    "832",
                    "--warmup_runs",
                    "0",
                    "--device",
                    "cpu",
                ]
            )
            RIFEAdapter(args).run()
            with open(os.path.join(out_v425, "run_meta.json"), "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["num_failed_clips"], 0)
            with open(os.path.join(out_v425, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                eff = json.load(f)
            # 9 frames with 4x => 2 intervals * 3 mids = 6 NFE
            self.assertEqual(eff["per_clip"][0]["total_nfe"], 6)
            self.assertEqual(eff["per_clip"][0]["resolution"], "832x480")

            # 4) Legacy RIFE v3.8 (no `timestep` arg) + nested `train_log/train_log` directory -> auto recursive 2x
            ckpt_v38_parent = os.path.join(tmp, "weights_rife_v38")
            ckpt_v38 = os.path.join(ckpt_v38_parent, "train_log")
            os.makedirs(ckpt_v38, exist_ok=True)
            with open(os.path.join(ckpt_v38, "RIFE_HDv3.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "import torch.nn as nn\n"
                    "class Model:\n"
                    "    def __init__(self):\n"
                    "        self.flownet = nn.Identity()\n"
                    "        self.version = 3.8\n"
                    "    def eval(self):\n"
                    "        self.flownet.eval()\n"
                    "    def device(self):\n"
                    "        pass\n"
                    "    def load_model(self, path, rank=0):\n"
                    "        _ = torch.load(f'{path}/flownet.pkl')\n"
                    "    def inference(self, img0, img1, scale=1.0):\n"
                    "        return 0.5 * (img0 + img1)\n"
                )
            torch.save({}, os.path.join(ckpt_v38, "flownet.pkl"))

            out_v38 = os.path.join(tmp, "out_v38")
            args_v38 = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--repo_dir",
                    repo_dir,
                    "--ckpt_path",
                    ckpt_v38_parent,  # parent dir containing nested `train_log/`
                    "--output_dir",
                    out_v38,
                    "--spatial_protocol",
                    "resize_crop_480p",
                    "--height",
                    "480",
                    "--width",
                    "832",
                    "--warmup_runs",
                    "0",
                    "--device",
                    "cpu",
                ]
            )
            RIFEAdapter(args_v38).run()
            with open(os.path.join(out_v38, "run_meta.json"), "r", encoding="utf-8") as f:
                meta_v38 = json.load(f)
            self.assertEqual(meta_v38["num_failed_clips"], 0)

    def test_11_external_adapter_previews_and_render_previews_cli(self):
        from examples.wanvideo.vfi.benchmark.render_previews import (
            normalize_method_dir,
            parse_args as parse_preview_args,
            render_previews_from_args,
        )

        with tempfile.TemporaryDirectory() as tmp:
            seq_root = os.path.join(tmp, "xtest_mock", "test")
            for name in ("TEST01", "TEST02"):
                sdir = os.path.join(seq_root, name)
                os.makedirs(sdir, exist_ok=True)
                for idx, im in enumerate(_make_moving_square_frames(17, width=96, height=64)):
                    im.save(os.path.join(sdir, f"{idx:04d}.png"))

            manifest_json = build_xtest_manifests(
                os.path.join(tmp, "xtest_mock"), os.path.join(tmp, "manifests"), interp_factors=[4], clip_length=17
            )[0]

            class _PreviewMockAdapter(ExternalVFIAdapter):
                method_name = "mock_prev"

                def setup_model(self) -> None:
                    pass

                def interpolate_clip(self, keyframes, task):
                    from examples.wanvideo.vfi.benchmark.run_benchmark_infer import interpolate_naive_sequence

                    mode = "linear" if self.args.method_tag == "m_linear" else "nearest"
                    preds = interpolate_naive_sequence(
                        keyframes, task.keyframe_positions, task.num_frames, mode=mode
                    )
                    return preds, 4

            mock_repo = os.path.join(tmp, "mock_repo")
            os.makedirs(mock_repo, exist_ok=True)
            parser = _PreviewMockAdapter.build_arg_parser()

            # 1) ExternalVFIAdapter with `--save_preview_videos 1` -> saves preview for clip 1 only
            out_m1 = os.path.join(tmp, "runs", "m_linear")
            args_m1 = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--output_dir",
                    out_m1,
                    "--repo_dir",
                    mock_repo,
                    "--method_tag",
                    "m_linear",
                    "--spatial_protocol",
                    "native_pad",
                    "--save_preview_videos",
                    "1",
                    "--preview_fps",
                    "15",
                    "--warmup_runs",
                    "0",
                    "--device",
                    "cpu",
                ]
            )
            _PreviewMockAdapter(args_m1).run()
            p1 = os.path.join(out_m1, "previews", "TEST01_17f_4x_m_linear.mp4")
            p2 = os.path.join(out_m1, "previews", "TEST02_17f_4x_m_linear.mp4")
            self.assertTrue(os.path.isfile(p1) and os.path.getsize(p1) > 0)
            self.assertFalse(os.path.exists(p2))

            rdr = imageio.get_reader(p1)
            try:
                frames_p1 = [f for f in rdr]
                self.assertEqual(len(frames_p1), 17)
                # 3 panels horizontally (Low-FPS | m_linear | GT): 3 * 96 = 288, height = 64
                self.assertEqual(frames_p1[0].shape[:2], (64, 288))
            finally:
                rdr.close()

            # 2) ExternalVFIAdapter with `--save_preview_videos 0` -> no `previews/` dir
            out_m2 = os.path.join(tmp, "runs", "m_nearest")
            args_m2 = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--output_dir",
                    out_m2,
                    "--repo_dir",
                    mock_repo,
                    "--method_tag",
                    "m_nearest",
                    "--spatial_protocol",
                    "native_pad",
                    "--save_preview_videos",
                    "0",
                    "--warmup_runs",
                    "0",
                    "--device",
                    "cpu",
                ]
            )
            _PreviewMockAdapter(args_m2).run()
            self.assertFalse(os.path.exists(os.path.join(out_m2, "previews")))

            # 3) `normalize_method_dir` tolerates `.../<method>/predictions` and `.../predictions/<clip_id>`
            d_norm, c_norm = normalize_method_dir(os.path.join(out_m2, "predictions"))
            self.assertEqual(os.path.abspath(d_norm), os.path.abspath(out_m2))
            self.assertIsNone(c_norm)
            d_clip, c_clip = normalize_method_dir(os.path.join(out_m2, "predictions", "TEST02_17f_4x"))
            self.assertEqual(os.path.abspath(d_clip), os.path.abspath(out_m2))
            self.assertEqual(c_clip, "TEST02_17f_4x")

            # 4) `render_previews.py` single-method mode passing `.../predictions/TEST02_17f_4x` directly
            written_single = render_previews_from_args(
                parse_preview_args(
                    [
                        "--offline",
                        "--manifest",
                        manifest_json,
                        "--method_dirs",
                        os.path.join(out_m2, "predictions", "TEST02_17f_4x"),
                    ]
                )
            )
            self.assertEqual(len(written_single), 1)
            expected_single = os.path.join(out_m2, "previews", "TEST02_17f_4x_m_nearest.mp4")
            self.assertEqual(os.path.abspath(written_single[0]), os.path.abspath(expected_single))
            self.assertTrue(os.path.isfile(expected_single) and os.path.getsize(expected_single) > 0)

            # 5) `render_previews.py` multi-method comparison mode with labeled 2x2 grid
            cmp_dir = os.path.join(tmp, "cmp_out")
            written_multi = render_previews_from_args(
                parse_preview_args(
                    [
                        "--offline",
                        "--manifest",
                        manifest_json,
                        "--method_dirs",
                        os.path.join(out_m1, "predictions"),
                        out_m2,
                        "--method_tags",
                        "linear_tag",
                        "nearest_tag",
                        "--clip_ids",
                        "TEST01_17f_4x",
                        "--output_dir",
                        cmp_dir,
                        "--layout",
                        "grid",
                        "--grid_cols",
                        "2",
                        "--fps",
                        "12",
                    ]
                )
            )
            self.assertEqual(len(written_multi), 1)
            rdr_cmp = imageio.get_reader(written_multi[0])
            try:
                frames_cmp = [f for f in rdr_cmp]
                self.assertEqual(len(frames_cmp), 17)
                # 2 columns * 96px = 192px wide; 2 rows * (64px + 32px header) = 192px tall (macro_block-16 aligned)
                self.assertEqual(frames_cmp[0].shape[:2], (192, 192))
            finally:
                rdr_cmp.close()

    def test_12_skip_existing_fail_fast_on_config_mismatch(self):
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            validate_skip_existing_run_meta,
        )

        with tempfile.TemporaryDirectory() as tmp:
            seq_root = os.path.join(tmp, "xtest_mock", "test")
            sdir = os.path.join(seq_root, "TEST01")
            os.makedirs(sdir, exist_ok=True)
            for idx, im in enumerate(_make_moving_square_frames(17, width=96, height=64)):
                im.save(os.path.join(sdir, f"{idx:04d}.png"))

            manifest_json = build_xtest_manifests(
                os.path.join(tmp, "xtest_mock"),
                os.path.join(tmp, "manifests"),
                interp_factors=[4],
                clip_length=17,
            )[0]
            infer_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "run_benchmark_infer.py")
            out_dir = os.path.join(tmp, "bench_linear")

            base_cmd = [
                sys.executable,
                infer_py,
                "--offline",
                "--manifest",
                manifest_json,
                "--output_dir",
                out_dir,
                "--method",
                "linear",
                "--method_tag",
                "linear",
                "--spatial_protocol",
                "native_pad",
                "--save_preview_videos",
                "0",
                "--device",
                "cpu",
            ]
            subprocess.run(base_cmd, check=True)
            meta_path = os.path.join(out_dir, "run_meta.json")
            eff_path = os.path.join(out_dir, "efficiency_summary.json")
            with open(meta_path, "r", encoding="utf-8") as f:
                orig_meta = json.load(f)
            with open(eff_path, "r", encoding="utf-8") as f:
                orig_eff = json.load(f)

            # 1) Mismatched spatial_protocol with `--skip_existing` MUST fail-fast and keep old metadata intact
            rc_mismatch = subprocess.run(
                [
                    sys.executable,
                    infer_py,
                    "--offline",
                    "--manifest",
                    manifest_json,
                    "--output_dir",
                    out_dir,
                    "--method",
                    "linear",
                    "--method_tag",
                    "linear",
                    "--spatial_protocol",
                    "resize_crop_480p",
                    "--height",
                    "64",
                    "--width",
                    "96",
                    "--save_preview_videos",
                    "0",
                    "--skip_existing",
                    "--device",
                    "cpu",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertNotEqual(rc_mismatch.returncode, 0, "Expected fail-fast exit on config mismatch!")
            self.assertIn("spatial_protocol", rc_mismatch.stderr + rc_mismatch.stdout)
            with open(meta_path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), orig_meta)
            with open(eff_path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), orig_eff)

            # 2) Direct check for `wan_vfi` 50-step -> 8-step change on legacy & modern `run_meta.json`
            wan_dir = os.path.join(tmp, "wan_50_vs_8")
            os.makedirs(wan_dir, exist_ok=True)
            with open(os.path.join(wan_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "method": "wan_vfi",
                        "manifest_hash": "abc123",
                        "spatial_protocol": "resize_crop_480p",
                        "num_inference_steps": 50,
                        "cfg_scale": 1.0,
                    },
                    f,
                )
            # Identical config passes against legacy run_meta.json
            validate_skip_existing_run_meta(
                wan_dir,
                {
                    "method": "wan_vfi",
                    "manifest_hash": "abc123",
                    "spatial_protocol": "resize_crop_480p",
                    "num_inference_steps": 50,
                    "cfg_scale": 1.0,
                },
            )
            # Changing 50 -> 8 steps raises RuntimeError naming `num_inference_steps`
            with self.assertRaises(RuntimeError) as ctx_err:
                validate_skip_existing_run_meta(
                    wan_dir,
                    {
                        "method": "wan_vfi",
                        "manifest_hash": "abc123",
                        "spatial_protocol": "resize_crop_480p",
                        "num_inference_steps": 8,
                        "cfg_scale": 1.0,
                    },
                )
            self.assertIn("num_inference_steps", str(ctx_err.exception))

            # 3) Orphan prediction PNGs without `run_meta.json` also fail-fast under `--skip_existing`
            orphan_dir = os.path.join(tmp, "orphan_preds")
            os.makedirs(os.path.join(orphan_dir, "predictions", "clip0"), exist_ok=True)
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(
                os.path.join(orphan_dir, "predictions", "clip0", "0000.png")
            )
            with self.assertRaises(RuntimeError):
                validate_skip_existing_run_meta(orphan_dir, {"method": "wan_vfi"})

            # 4) ExternalVFIAdapter also fails fast when `--skip_existing` config changes (e.g. spatial_protocol)
            class _GuardAdapter(ExternalVFIAdapter):
                method_name = "mock_guard"

                def setup_model(self) -> None:
                    pass

                def interpolate_clip(self, keyframes, task):
                    from examples.wanvideo.vfi.benchmark.run_benchmark_infer import interpolate_naive_sequence

                    return interpolate_naive_sequence(keyframes, task.keyframe_positions, task.num_frames, mode="linear"), 4

            mock_repo = os.path.join(tmp, "mock_repo")
            os.makedirs(mock_repo, exist_ok=True)
            ext_out = os.path.join(tmp, "ext_guard")
            parser = _GuardAdapter.build_arg_parser()
            _GuardAdapter(
                parser.parse_args(
                    [
                        "--offline",
                        "--manifest",
                        manifest_json,
                        "--output_dir",
                        ext_out,
                        "--repo_dir",
                        mock_repo,
                        "--spatial_protocol",
                        "native_pad",
                        "--save_preview_videos",
                        "0",
                        "--warmup_runs",
                        "0",
                        "--device",
                        "cpu",
                    ]
                )
            ).run()
            with self.assertRaises(RuntimeError) as ext_err:
                _GuardAdapter(
                    parser.parse_args(
                        [
                            "--offline",
                            "--manifest",
                            manifest_json,
                            "--output_dir",
                            ext_out,
                            "--repo_dir",
                            mock_repo,
                            "--spatial_protocol",
                            "resize_crop_480p",
                            "--height",
                            "64",
                            "--width",
                            "96",
                            "--save_preview_videos",
                            "0",
                            "--warmup_runs",
                            "0",
                            "--skip_existing",
                            "--device",
                            "cpu",
                        ]
                    )
                ).run()
            self.assertIn("spatial_protocol", str(ext_err.exception))

    def test_13_codex_review_fixes_resume_fingerprints_manifest_eval_and_leaderboard(self):
        import warnings
        from types import SimpleNamespace
        from examples.wanvideo.vfi.benchmark.export_leaderboard import render_markdown_tables
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            CLIP_META_FILENAME,
            BenchmarkManifest,
            clip_prediction_dir,
            compute_manifest_hash,
            load_prediction_frames_png,
            validate_skip_existing_run_meta,
        )
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import (
            build_benchmark_infer_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            seq_root = os.path.join(tmp, "xtest_mock", "test")
            for name in ("TEST01", "TEST02"):
                sdir = os.path.join(seq_root, name)
                os.makedirs(sdir, exist_ok=True)
                for idx, im in enumerate(_make_moving_square_frames(17, width=96, height=64)):
                    im.save(os.path.join(sdir, f"{idx:04d}.png"))

            manifest_json = build_xtest_manifests(
                os.path.join(tmp, "xtest_mock"),
                os.path.join(tmp, "manifests"),
                interp_factors=[4],
                clip_length=17,
            )[0]
            manifest = BenchmarkManifest.load(manifest_json)
            infer_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "run_benchmark_infer.py")
            eval_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "evaluate_benchmark.py")

            # --- #2: Interrupted overwrite (`linear` -> `nearest`, crashes after clip 1) + `--skip_existing` resume ---
            ref_nearest = os.path.join(tmp, "ref_nearest")
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", ref_nearest,
                    "--method", "nearest", "--method_tag", "nearest",
                    "--spatial_protocol", "native_pad",
                    "--save_preview_videos", "0", "--device", "cpu",
                ],
                check=True,
            )

            mixed_dir = os.path.join(tmp, "overwrite_resume")
            # Initial full run with `linear` (2 clips)
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", mixed_dir,
                    "--method", "linear", "--method_tag", "mixed",
                    "--spatial_protocol", "native_pad",
                    "--save_preview_videos", "0", "--device", "cpu",
                ],
                check=True,
            )
            # Overwrite WITHOUT `--skip_existing`, stopping after clip 1 (`--max_clips 1` simulates crash after clip 1)
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", mixed_dir,
                    "--method", "nearest", "--method_tag", "mixed",
                    "--spatial_protocol", "native_pad",
                    "--max_clips", "1",
                    "--save_preview_videos", "0", "--device", "cpu",
                ],
                check=True,
            )
            # Simulate crash before completion by setting status="running" (clip2 still holds `linear` PNGs & old `.clip_meta.json`)
            meta_p = os.path.join(mixed_dir, "run_meta.json")
            with open(meta_p, "r", encoding="utf-8") as f:
                m_mid = json.load(f)
            m_mid["status"] = "running"
            with open(meta_p, "w", encoding="utf-8") as f:
                json.dump(m_mid, f, indent=2)

            # Now resume full 2 clips with `nearest --skip_existing`: clip 2 MUST be re-run as `nearest`, NOT skipped!
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", mixed_dir,
                    "--method", "nearest", "--method_tag", "mixed",
                    "--spatial_protocol", "native_pad",
                    "--save_preview_videos", "0", "--skip_existing", "--device", "cpu",
                ],
                check=True,
            )
            for clip in manifest.clips:
                got_frames = load_prediction_frames_png(mixed_dir, clip.clip_id, clip.num_frames)
                ref_frames = load_prediction_frames_png(ref_nearest, clip.clip_id, clip.num_frames)
                for f_got, f_ref in zip(got_frames, ref_frames):
                    self.assertTrue(
                        np.array_equal(np.asarray(f_got), np.asarray(f_ref)),
                        f"Clip `{clip.clip_id}` retained stale `linear` predictions after overwrite+resume!",
                    )
                self.assertTrue(os.path.isfile(os.path.join(clip_prediction_dir(mixed_dir, clip.clip_id), CLIP_META_FILENAME)))

            # --- #3: `build_benchmark_infer_config` captures `lora_alpha` & resolved RIFE `flownet.pkl` fingerprint ---
            rife_repo = os.path.join(tmp, "rife_repo")
            rife_v1 = os.path.join(rife_repo, "train_log")
            rife_v2 = os.path.join(tmp, "rife_v2")
            os.makedirs(rife_v1, exist_ok=True)
            os.makedirs(rife_v2, exist_ok=True)
            with open(os.path.join(rife_v1, "flownet.pkl"), "wb") as f:
                f.write(b"rife-v4.25-weights")
            with open(os.path.join(rife_v2, "flownet.pkl"), "wb") as f:
                f.write(b"rife-v4.26-weights-longer")
            fake_lora = os.path.join(tmp, "lora.safetensors")
            with open(fake_lora, "wb") as f:
                f.write(b"lora-stub")

            def _wan_args(**overrides):
                base = dict(
                    method="wan_vfi",
                    spatial_protocol="resize_crop_480p",
                    height=480,
                    width=832,
                    dit_checkpoint=None,
                    lora_checkpoint=fake_lora,
                    lora_alpha=1.0,
                    base_dit_path=None,
                    vae_path=None,
                    vfi_base_in_dim=48,
                    vfi_in_dim=100,
                    vfi_cond_mode="pre_interp",
                    vfi_pre_interp_mode="rife",
                    vfi_use_mask=True,
                    vfi_channel_order="latent_first",
                    vfi_rife_scale=1.0,
                    vfi_rife_repo_dir=rife_repo,
                    vfi_rife_ckpt_path=rife_v1,
                    chunk_low_frames=17,
                    prompt="p",
                    inp_prompt="",
                    negative_prompt="",
                    cfg_scale=1.0,
                    num_inference_steps=50,
                    sigma_shift=5.0,
                    seed=0,
                    tiled=False,
                    tile_size_h=30,
                    tile_size_w=52,
                    tile_stride_h=15,
                    tile_stride_w=26,
                    replace_keyframes=False,
                    low_vram=False,
                    fp8_offload=False,
                    vram_limit=None,
                )
                base.update(overrides)
                return SimpleNamespace(**base)

            cfg_base = build_benchmark_infer_config(_wan_args(), manifest)
            cfg_alpha0 = build_benchmark_infer_config(_wan_args(lora_alpha=0.0), manifest)
            cfg_rife2 = build_benchmark_infer_config(_wan_args(vfi_rife_ckpt_path=rife_v2), manifest)
            self.assertNotEqual(cfg_base, cfg_alpha0, "Changing lora_alpha MUST change infer_config!")
            self.assertNotEqual(cfg_base, cfg_rife2, "Changing RIFE checkpoint MUST change infer_config!")
            self.assertIsNotNone(cfg_base["vfi_rife_flownet_fp"])
            self.assertNotEqual(cfg_base["vfi_rife_flownet_fp"], cfg_rife2["vfi_rife_flownet_fp"])

            # --- #7: `BenchmarkManifest.load()` recomputes content hash even if JSON has stale `manifest_hash` ---
            edited_manifest_path = os.path.join(tmp, "edited_manifest.json")
            with open(manifest_json, "r", encoding="utf-8") as f:
                raw_m = json.load(f)
            stale_hash = raw_m["manifest_hash"]
            # Change a clip's gt_frame_paths basename without updating stored `manifest_hash`
            raw_m["clips"][0]["gt_frame_paths"][0] = os.path.join(
                os.path.dirname(raw_m["clips"][0]["gt_frame_paths"][0]), "0001.png"
            )
            with open(edited_manifest_path, "w", encoding="utf-8") as f:
                json.dump(raw_m, f, indent=2)
            with warnings.catch_warnings(record=True) as caught_w:
                warnings.simplefilter("always")
                reloaded = BenchmarkManifest.load(edited_manifest_path)
            self.assertNotEqual(reloaded.manifest_hash, stale_hash)
            self.assertEqual(reloaded.manifest_hash, compute_manifest_hash(reloaded.clips))
            self.assertTrue(any("Content hash mismatch" in str(w.message) for w in caught_w))

            # --- #8: `evaluate_benchmark.py` rejects mismatched manifest & preserves existing `eval_summary.json` ---
            subprocess.run(
                [
                    sys.executable, eval_py, "--offline",
                    "--manifest", manifest_json,
                    "--pred_dirs", ref_nearest,
                    "--spatial_protocol", "native_pad",
                    "--metrics", "psnr",
                    "--device", "cpu",
                ],
                check=True,
            )
            eval_sum_path = os.path.join(ref_nearest, "eval_summary.json")
            with open(eval_sum_path, "r", encoding="utf-8") as f:
                orig_eval_sum = json.load(f)

            rc_wrong_m = subprocess.run(
                [
                    sys.executable, eval_py, "--offline",
                    "--manifest", edited_manifest_path,
                    "--pred_dirs", ref_nearest,
                    "--spatial_protocol", "native_pad",
                    "--metrics", "psnr",
                    "--device", "cpu",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertNotEqual(rc_wrong_m.returncode, 0, "Expected fail-fast on mismatched manifest_hash!")
            self.assertIn("manifest_hash", rc_wrong_m.stderr + rc_wrong_m.stdout)
            with open(eval_sum_path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), orig_eval_sum)

            # --- #10: Legacy `linear` & `wan2.2_vae_oracle` `run_meta.json` (with unused diffusion defaults) resume cleanly ---
            for legacy_method, extra_legacy in (
                ("linear", {"tiled": False, "replace_keyframes": False}),
                ("wan2.2_vae_oracle", {"tiled": False, "replace_keyframes": False}),
            ):
                leg_dir = os.path.join(tmp, f"legacy_{legacy_method}")
                os.makedirs(leg_dir, exist_ok=True)
                with open(os.path.join(leg_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "method": legacy_method,
                            "manifest_hash": manifest.manifest_hash,
                            "spatial_protocol": "resize_crop_480p",
                            "target_480p_size": "832x480",
                            "cfg_scale": 1.0,
                            "num_inference_steps": 50,
                            "sigma_shift": 5.0,
                            "seed": 0,
                            **extra_legacy,
                        },
                        f,
                    )
                cur_cfg = build_benchmark_infer_config(
                    _wan_args(
                        method=legacy_method,
                        dit_checkpoint=None,
                        lora_checkpoint=None,
                        vfi_cond_mode=None,
                        vfi_pre_interp_mode=None,
                    ),
                    manifest,
                )
                # Identical config MUST pass against legacy metadata
                validate_skip_existing_run_meta(leg_dir, cur_cfg)
                # Switching method MUST still fail
                wrong_method_cfg = build_benchmark_infer_config(
                    _wan_args(method="nearest", dit_checkpoint=None, lora_checkpoint=None),
                    manifest,
                )
                with self.assertRaises(RuntimeError):
                    validate_skip_existing_run_meta(leg_dir, wrong_method_cfg)

            # --- #12: Leaderboard highlights `JumpRatio(≈1)` closest to 1.0 (NOT smallest `0.926`) ---
            def _lb_row(tag, jr):
                return {
                    "method_tag": tag,
                    "valid_str": "16/16",
                    "headline": {"norm_boundary_jump_ratio": jr},
                    "e2e_s": 1.0,
                    "ms_per_frame": 15.0,
                    "nfe": 0,
                    "tflops": None,
                    "peak_vram_gib": 1.0,
                    "per_clip": {},
                }

            md_out = render_markdown_tables(
                {("davis", "resize_crop_480p"): [_lb_row("linear", 0.926), _lb_row("wan_vfi", 1.000), _lb_row("rife", 0.995)]}
            )
            self.assertIn("JumpRatio(≈1)", md_out)
            self.assertIn("**1.000**", md_out)
            self.assertIn("<u>0.995</u>", md_out)
            self.assertNotIn("**0.926**", md_out)

    def test_14_round2_review_fixes_eval_clip_meta_efficiency_prompt_cache_and_rife(self):
        from types import SimpleNamespace
        from diffsynth.models.wan_video_vfi import (
            resolve_vfi_rife_ckpt_paths,
            save_cached_prompt_context,
        )
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            CLIP_META_FILENAME,
            BenchmarkManifest,
            clip_prediction_dir,
        )
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import (
            build_benchmark_infer_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            seq_root = os.path.join(tmp, "xtest_mock", "test")
            for name in ("TEST01", "TEST02"):
                sdir = os.path.join(seq_root, name)
                os.makedirs(sdir, exist_ok=True)
                for idx, im in enumerate(_make_moving_square_frames(17, width=96, height=64)):
                    im.save(os.path.join(sdir, f"{idx:04d}.png"))

            manifest_json = build_xtest_manifests(
                os.path.join(tmp, "xtest_mock"),
                os.path.join(tmp, "manifests"),
                interp_factors=[4],
                clip_length=17,
            )[0]
            manifest = BenchmarkManifest.load(manifest_json)
            infer_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "run_benchmark_infer.py")
            eval_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "evaluate_benchmark.py")

            # --- #1: Evaluator MUST reject stale-hash clips & `failed_clips` after partial overwrite failure ---
            partial_dir = os.path.join(tmp, "partial_overwrite_eval")
            # First run full `linear` (2 clips)
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", partial_dir,
                    "--method", "linear", "--method_tag", "partial_m",
                    "--spatial_protocol", "native_pad",
                    "--save_preview_videos", "0", "--device", "cpu",
                ],
                check=True,
            )
            # Overwrite with `nearest` on clip 1 only (`--max_clips 1`), leaving clip 2 with stale `linear` PNGs + `.clip_meta.json`
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", partial_dir,
                    "--method", "nearest", "--method_tag", "partial_m",
                    "--spatial_protocol", "native_pad",
                    "--max_clips", "1",
                    "--save_preview_videos", "0", "--device", "cpu",
                ],
                check=True,
            )
            # Mark clip 2 in `failed_clips` (also still has stale `.clip_meta.json` from `linear`)
            meta_path = os.path.join(partial_dir, "run_meta.json")
            with open(meta_path, "r", encoding="utf-8") as f:
                rm = json.load(f)
            rm["status"] = "completed_with_failures"
            rm["num_total_clips"] = 2
            rm["num_failed_clips"] = 1
            rm["failed_clips"] = [{"clip_id": manifest.clips[1].clip_id, "error": "simulated failure"}]
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(rm, f, indent=2)

            subprocess.run(
                [
                    sys.executable, eval_py, "--offline",
                    "--manifest", manifest_json,
                    "--pred_dirs", partial_dir,
                    "--spatial_protocol", "native_pad",
                    "--metrics", "psnr",
                    "--device", "cpu",
                ],
                check=True,
            )
            with open(os.path.join(partial_dir, "eval_summary.json"), "r", encoding="utf-8") as f:
                ev1 = json.load(f)
            self.assertEqual(ev1["num_manifest_clips"], 2)
            self.assertEqual(ev1["num_valid_clips"], 1, "Evaluator MUST NOT count failed/stale clip 2 as valid!")
            self.assertEqual(ev1["num_missing_or_failed_clips"], 1)

            # Even if `failed_clips` is empty, stale `.clip_meta.json` hash on clip 2 MUST still be rejected
            rm["failed_clips"] = []
            rm["num_failed_clips"] = 0
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(rm, f, indent=2)
            subprocess.run(
                [
                    sys.executable, eval_py, "--offline",
                    "--manifest", manifest_json,
                    "--pred_dirs", partial_dir,
                    "--spatial_protocol", "native_pad",
                    "--metrics", "psnr",
                    "--device", "cpu",
                ],
                check=True,
            )
            with open(os.path.join(partial_dir, "eval_summary.json"), "r", encoding="utf-8") as f:
                ev2 = json.load(f)
            self.assertEqual(ev2["num_valid_clips"], 1, "Evaluator MUST reject clip 2 with stale config_hash!")
            self.assertEqual(ev2["missing_or_failed_clips"][0]["reason"], "stale_or_uncommitted_prediction_config_hash")

            # --- #3: Interrupted run (crash before writing `efficiency_summary.json`) recovers clip 1 timings on resume ---
            crash_dir = os.path.join(tmp, "crash_eff_resume")
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", crash_dir,
                    "--method", "linear", "--method_tag", "crash_lin",
                    "--spatial_protocol", "native_pad",
                    "--max_clips", "1",
                    "--save_preview_videos", "0", "--device", "cpu",
                ],
                check=True,
            )
            # Simulate crash right after clip 1 committed `.clip_meta.json`: delete `efficiency_summary.json` & mark running
            os.remove(os.path.join(crash_dir, "efficiency_summary.json"))
            cmeta_p = os.path.join(crash_dir, "run_meta.json")
            with open(cmeta_p, "r", encoding="utf-8") as f:
                cm = json.load(f)
            cm["status"] = "running"
            with open(cmeta_p, "w", encoding="utf-8") as f:
                json.dump(cm, f, indent=2)
            # Verify clip 1's `.clip_meta.json` holds persisted `efficiency_record`
            with open(os.path.join(clip_prediction_dir(crash_dir, manifest.clips[0].clip_id), CLIP_META_FILENAME), "r", encoding="utf-8") as f:
                self.assertIn("efficiency_record", json.load(f))

            # Resume full 2 clips with `--skip_existing`
            subprocess.run(
                [
                    sys.executable, infer_py, "--offline",
                    "--manifest", manifest_json,
                    "--output_dir", crash_dir,
                    "--method", "linear", "--method_tag", "crash_lin",
                    "--spatial_protocol", "native_pad",
                    "--save_preview_videos", "0", "--skip_existing", "--device", "cpu",
                ],
                check=True,
            )
            with open(os.path.join(crash_dir, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                eff_resumed = json.load(f)
            self.assertEqual(len(eff_resumed["per_clip"]), 2, "Clip 1 efficiency record MUST be recovered on resume!")
            self.assertEqual(eff_resumed["summary"]["num_total_clips"], 2)
            self.assertEqual(eff_resumed["summary"]["num_efficiency_clips"], 2)
            self.assertAlmostEqual(eff_resumed["summary"]["efficiency_coverage_rate"], 1.0, places=6)

            # --- #4: `build_benchmark_infer_config` captures explicit & auto-discovered prompt cache fingerprint ---
            pc_a = os.path.join(tmp, "cache_a.pt")
            pc_b = os.path.join(tmp, "cache_b.pt")
            save_cached_prompt_context(pc_a, "p", torch.zeros((1, 4, 8)))
            save_cached_prompt_context(pc_b, "p", torch.ones((1, 4, 16)))

            def _wan_pc_args(**overrides):
                base = dict(
                    method="wan_vfi",
                    spatial_protocol="resize_crop_480p",
                    height=480,
                    width=832,
                    dit_checkpoint=None,
                    lora_checkpoint=None,
                    lora_alpha=1.0,
                    base_dit_path=None,
                    vae_path=None,
                    vfi_base_in_dim=48,
                    vfi_in_dim=100,
                    vfi_cond_mode="repeat",
                    vfi_pre_interp_mode="linear",
                    vfi_use_mask=True,
                    vfi_channel_order="latent_first",
                    vfi_rife_scale=1.0,
                    vfi_rife_repo_dir=None,
                    vfi_rife_ckpt_path=None,
                    cached_prompt_emb_path=pc_a,
                    chunk_low_frames=17,
                    prompt="p",
                    inp_prompt="",
                    negative_prompt="",
                    cfg_scale=1.0,
                    num_inference_steps=50,
                    sigma_shift=5.0,
                    seed=0,
                    tiled=False,
                    tile_size_h=30,
                    tile_size_w=52,
                    tile_stride_h=15,
                    tile_stride_w=26,
                    replace_keyframes=False,
                    low_vram=False,
                    fp8_offload=False,
                    vram_limit=None,
                )
                base.update(overrides)
                return SimpleNamespace(**base)

            cfg_ca = build_benchmark_infer_config(_wan_pc_args(cached_prompt_emb_path=pc_a), manifest)
            cfg_cb = build_benchmark_infer_config(_wan_pc_args(cached_prompt_emb_path=pc_b), manifest)
            cfg_none = build_benchmark_infer_config(_wan_pc_args(cached_prompt_emb_path=None), manifest)
            self.assertIsNotNone(cfg_ca["prompt_cache_fp"])
            self.assertIsNone(cfg_none["prompt_cache_fp"])
            self.assertNotEqual(cfg_ca, cfg_cb, "Swapping cached prompt `.pt` MUST change infer_config!")

            # Backward-compatibility: pre-Round-2 `run_meta.json` whose `infer_config` predates `prompt_cache_fp`
            # (key absent) MUST pass `--skip_existing`, while modern `run_meta.json` with `prompt_cache_fp`
            # present (including `None`) MUST strictly reject mismatches.
            from examples.wanvideo.vfi.benchmark.manifest_schema import validate_skip_existing_run_meta

            old_schema_dir = os.path.join(tmp, "old_schema_no_pc_key")
            os.makedirs(old_schema_dir, exist_ok=True)
            cfg_without_pc_key = {k: v for k, v in cfg_ca.items() if k != "prompt_cache_fp"}
            with open(os.path.join(old_schema_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "completed", "method": "wan_vfi", "infer_config": cfg_without_pc_key}, f)
            validate_skip_existing_run_meta(old_schema_dir, cfg_ca)

            new_schema_none_dir = os.path.join(tmp, "new_schema_pc_none")
            os.makedirs(new_schema_none_dir, exist_ok=True)
            with open(os.path.join(new_schema_none_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "completed", "method": "wan_vfi", "infer_config": cfg_none}, f)
            with self.assertRaises(RuntimeError) as pc_err:
                validate_skip_existing_run_meta(new_schema_none_dir, cfg_ca)
            self.assertIn("prompt_cache_fp", str(pc_err.exception))

            new_schema_a_dir = os.path.join(tmp, "new_schema_pc_a")
            os.makedirs(new_schema_a_dir, exist_ok=True)
            with open(os.path.join(new_schema_a_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "completed", "method": "wan_vfi", "infer_config": cfg_ca}, f)
            with self.assertRaises(RuntimeError) as pc_err2:
                validate_skip_existing_run_meta(new_schema_a_dir, cfg_cb)
            self.assertIn("prompt_cache_fp", str(pc_err2.exception))

            # --- #10: `resolve_vfi_rife_ckpt_paths` rejects unsupported non-`flownet.pkl` file path ---
            rife_dir = os.path.join(tmp, "rife_test_repo")
            tl = os.path.join(rife_dir, "train_log")
            os.makedirs(tl, exist_ok=True)
            flownet_p = os.path.join(tl, "flownet.pkl")
            custom_p = os.path.join(tl, "custom.pkl")
            with open(flownet_p, "wb") as f:
                f.write(b"real-flownet")
            with open(custom_p, "wb") as f:
                f.write(b"unused-custom")
            ok_dir = resolve_vfi_rife_ckpt_paths(repo_dir=rife_dir, ckpt_path=tl)
            ok_file = resolve_vfi_rife_ckpt_paths(repo_dir=rife_dir, ckpt_path=flownet_p)
            self.assertEqual(ok_dir["flownet_path"], os.path.abspath(flownet_p))
            self.assertEqual(ok_file["flownet_path"], os.path.abspath(flownet_p))
            with self.assertRaises(ValueError):
                resolve_vfi_rife_ckpt_paths(repo_dir=rife_dir, ckpt_path=custom_p)

    def test_15_wan_vfi_2x_via_4x_subsampling_and_skip_guard(self):
        """
        Regression test for the 2x triplet OOD/truncation bug on 4x-trained `wan_vfi` models:
          1) `resolve_wan_vfi_exec_stride` adapts `2x` -> `4x[::2]`, keeps `4x` untouched,
             rejects non-divisor `<4x` (`3x`) under `auto`, and leaves `>=4x` single-pass.
          2) `_run_wan_vfi_on_padded` on 2-frame triplets (`SNU-FILM` 2x) and chunked 2x sequences
             calls `pipe(..., vfi_stride=4)` and returns exact `[0, 50, 100]` (never `[0, 25, 50]`).
          3) `build_benchmark_infer_config` preserves identical hash on existing `4x` dirs while
             strictly rejecting stale pre-fix `2x` `run_meta.json` under `--skip_existing`.
        """
        import warnings
        from types import SimpleNamespace
        from diffsynth.models.wan_video_vfi import (
            resolve_vfi_cond_config,
            resolve_wan_vfi_exec_stride,
            save_vfi_model_config,
        )
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            BenchmarkClipTask,
            BenchmarkManifest,
            validate_skip_existing_run_meta,
        )
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import (
            _run_wan_vfi_on_padded,
            build_benchmark_infer_config,
        )

        # 1) Pure stride resolver contract
        spec_2x = resolve_wan_vfi_exec_stride(target_stride=2, trained_stride=4, policy="auto")
        self.assertEqual(spec_2x["exec_stride"], 4)
        self.assertEqual(spec_2x["subsample"], 2)
        self.assertTrue(spec_2x["adapted"])

        spec_4x = resolve_wan_vfi_exec_stride(target_stride=4, trained_stride=4, policy="auto")
        self.assertEqual(spec_4x["exec_stride"], 4)
        self.assertEqual(spec_4x["subsample"], 1)
        self.assertFalse(spec_4x["adapted"])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spec_8x = resolve_wan_vfi_exec_stride(target_stride=8, trained_stride=4, policy="auto", warn_on_exceed=True)
        self.assertEqual(spec_8x["exec_stride"], 8)
        self.assertEqual(spec_8x["subsample"], 1)
        self.assertFalse(spec_8x["adapted"])
        self.assertGreaterEqual(len(caught), 1)

        with self.assertRaises(ValueError):
            resolve_wan_vfi_exec_stride(target_stride=3, trained_stride=4, policy="auto")
        spec_3x_direct = resolve_wan_vfi_exec_stride(target_stride=3, trained_stride=4, policy="direct")
        self.assertEqual((spec_3x_direct["exec_stride"], spec_3x_direct["subsample"], spec_3x_direct["adapted"]), (3, 1, False))

        with tempfile.TemporaryDirectory() as tmp:
            # `resolve_vfi_cond_config` surfaces `vfi_stride` from sibling `vfi_model_config.json`
            save_vfi_model_config(tmp, vfi_cond_mode="framewise", vfi_use_mask=True, vfi_stride=8, base_in_dim=48)
            sibling_ckpt_path = os.path.join(tmp, "step-12500.safetensors")
            cfg_meta = resolve_vfi_cond_config(dit_checkpoint=sibling_ckpt_path)
            self.assertEqual(cfg_meta["vfi_stride"], 8)
            self.assertEqual(resolve_vfi_cond_config()["vfi_stride"], 4)

            # 2) `_run_wan_vfi_on_padded` with a 4x-native linear-intensity stub pipe
            class _Native4xStubPipe:
                vfi_rife_interpolator = None

                def __init__(self):
                    self.seen_strides = []

                def __call__(self, **kwargs):
                    s = int(kwargs["vfi_stride"])
                    self.seen_strides.append(s)
                    kf = kwargs["vfi_video"]
                    h, w = int(kwargs["height"]), int(kwargs["width"])
                    out = []
                    for i in range(len(kf) - 1):
                        v0 = float(np.asarray(kf[i])[0, 0, 0])
                        v1 = float(np.asarray(kf[i + 1])[0, 0, 0])
                        for step_k in range(s):
                            val = int(round(v0 + (v1 - v0) * (step_k / float(s))))
                            out.append(Image.fromarray(np.full((h, w, 3), val, dtype=np.uint8)))
                    out.append(kf[-1])
                    ts = kwargs.get("timing_stats")
                    if isinstance(ts, dict):
                        ts["encoder_s"] = 0.05
                        ts["dit_s"] = 0.20
                        ts["decoder_s"] = 0.04
                    return out

            base_args = SimpleNamespace(
                method="wan_vfi",
                spatial_protocol="resize_crop_480p",
                height=32,
                width=32,
                dit_checkpoint=None,
                lora_checkpoint=None,
                lora_alpha=1.0,
                base_dit_path=None,
                vae_path=None,
                vfi_base_in_dim=48,
                vfi_in_dim=100,
                vfi_cond_mode="framewise",
                vfi_pre_interp_mode="linear",
                vfi_use_mask=True,
                vfi_channel_order="latent_first",
                vfi_trained_stride=4,
                vfi_stride_policy="auto",
                vfi_rife_scale=1.0,
                vfi_rife_repo_dir=None,
                vfi_rife_ckpt_path=None,
                cached_prompt_emb_path=None,
                chunk_low_frames=17,
                prompt="p",
                inp_prompt="",
                negative_prompt="",
                cfg_scale=1.0,
                num_inference_steps=10,
                sigma_shift=5.0,
                seed=0,
                tiled=False,
                tile_size_h=30,
                tile_size_w=52,
                tile_stride_h=15,
                tile_stride_w=26,
                replace_keyframes=False,
                low_vram=False,
                fp8_offload=False,
                vram_limit=None,
            )

            # 2a) SNU-FILM 2x triplet `[0, 100]` -> must call pipe with `vfi_stride=4` and yield `[0, 50, 100]`
            pipe_2x = _Native4xStubPipe()
            kf_triplet = [
                Image.fromarray(np.full((32, 32, 3), 0, dtype=np.uint8)),
                Image.fromarray(np.full((32, 32, 3), 100, dtype=np.uint8)),
            ]
            out_2x, nfe_2x, _ = _run_wan_vfi_on_padded(pipe_2x, kf_triplet, interp_factor=2, args=base_args, show_progress=False)
            self.assertEqual(pipe_2x.seen_strides, [4], "2x triplet MUST run in-distribution at vfi_stride=4!")
            self.assertEqual(nfe_2x, 10)
            self.assertEqual([int(np.asarray(im)[0, 0, 0]) for im in out_2x], [0, 50, 100])

            # 2b) Multi-chunk 2x sequence (`5` keyframes with `chunk_low_frames=3`) -> exact `[0, 20, ..., 160]`
            pipe_chunk = _Native4xStubPipe()
            chunk_args = SimpleNamespace(**vars(base_args))
            chunk_args.chunk_low_frames = 3
            kf_5 = [Image.fromarray(np.full((32, 32, 3), v, dtype=np.uint8)) for v in (0, 40, 80, 120, 160)]
            out_chunk, nfe_chunk, _ = _run_wan_vfi_on_padded(pipe_chunk, kf_5, interp_factor=2, args=chunk_args, show_progress=False)
            self.assertEqual(pipe_chunk.seen_strides, [4, 4])
            self.assertEqual(nfe_chunk, 20)
            self.assertEqual([int(np.asarray(im)[0, 0, 0]) for im in out_chunk], [0, 20, 40, 60, 80, 100, 120, 140, 160])

            # 2c) Native 4x remains exact `[0, 25, 50, 75, 100]`
            pipe_4x = _Native4xStubPipe()
            out_4x, _, _ = _run_wan_vfi_on_padded(pipe_4x, kf_triplet, interp_factor=4, args=base_args, show_progress=False)
            self.assertEqual(pipe_4x.seen_strides, [4])
            self.assertEqual([int(np.asarray(im)[0, 0, 0]) for im in out_4x], [0, 25, 50, 75, 100])

            # 3) `infer_config` & `--skip_existing` backward-compat (4x) + stale-2x fail-fast guard
            dummy_clip_4x = BenchmarkClipTask(
                clip_id="c4", dataset="davis_seq", subset="val", interp_factor=4,
                num_frames=5, keyframe_positions=[0, 4], interp_positions=[1, 2, 3], gt_frame_paths=["a.png"] * 5,
            )
            dummy_clip_2x = BenchmarkClipTask(
                clip_id="c2", dataset="snu_film_splits", subset="hard", interp_factor=2,
                num_frames=3, keyframe_positions=[0, 2], interp_positions=[1], gt_frame_paths=["a.png"] * 3,
            )
            m4 = BenchmarkManifest(name="m4", dataset="davis_seq", subset="val", interp_factor=4, clips=[dummy_clip_4x])
            m2 = BenchmarkManifest(name="m2", dataset="snu_film_splits", subset="hard", interp_factor=2, clips=[dummy_clip_2x])

            cfg_4x = build_benchmark_infer_config(base_args, m4)
            self.assertNotIn("vfi_exec_stride", cfg_4x, "4x config must keep legacy keys unchanged for `--skip_existing`!")
            self.assertNotIn("vfi_output_subsample", cfg_4x)

            cfg_2x_fixed = build_benchmark_infer_config(base_args, m2)
            self.assertEqual(cfg_2x_fixed.get("vfi_exec_stride"), 4)
            self.assertEqual(cfg_2x_fixed.get("vfi_output_subsample"), 2)

            direct_args = SimpleNamespace(**vars(base_args))
            direct_args.vfi_stride_policy = "direct"
            cfg_2x_old_buggy = build_benchmark_infer_config(direct_args, m2)
            self.assertNotIn("vfi_exec_stride", cfg_2x_old_buggy)

            stale_2x_dir = os.path.join(tmp, "stale_2x_run")
            os.makedirs(stale_2x_dir, exist_ok=True)
            with open(os.path.join(stale_2x_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"status": "completed", "method": "wan_vfi", "infer_config": cfg_2x_old_buggy}, f)
            with self.assertRaises(RuntimeError) as guard_err:
                validate_skip_existing_run_meta(stale_2x_dir, cfg_2x_fixed)
            self.assertIn("vfi_exec_stride", str(guard_err.exception))

    def test_16_framewise_token_benchmark_config_and_legacy_hash_stability(self):
        from types import SimpleNamespace
        from safetensors.torch import save_file as st_save_file
        from diffsynth.models.wan_video_vfi import resolve_vfi_cond_config, save_vfi_model_config
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            BenchmarkClipTask,
            BenchmarkManifest,
            compute_infer_config_hash,
        )
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import (
            apply_resolved_wan_vfi_config,
            build_benchmark_infer_config,
        )

        dummy_clip_4x = BenchmarkClipTask(
            clip_id="c4", dataset="davis_seq", subset="val", interp_factor=4,
            num_frames=5, keyframe_positions=[0, 4], interp_positions=[1, 2, 3], gt_frame_paths=["a.png"] * 5,
        )
        dummy_clip_2x = BenchmarkClipTask(
            clip_id="c2", dataset="snu_film_splits", subset="hard", interp_factor=2,
            num_frames=3, keyframe_positions=[0, 2], interp_positions=[1], gt_frame_paths=["a.png"] * 3,
        )
        m4 = BenchmarkManifest(name="m4", dataset="davis_seq", subset="val", interp_factor=4, clips=[dummy_clip_4x])
        m2 = BenchmarkManifest(name="m2", dataset="snu_film_splits", subset="hard", interp_factor=2, clips=[dummy_clip_2x])

        with tempfile.TemporaryDirectory() as tmp:
            # 1) 48ch Full `framewise_token` with `vfi_model_config.json`
            d_full = os.path.join(tmp, "ft_full")
            os.makedirs(d_full, exist_ok=True)
            ckpt_48 = os.path.join(d_full, "step-40.safetensors")
            st_save_file({"patch_embedding.weight": torch.zeros(3072, 48, 1, 2, 2)}, ckpt_48)
            save_vfi_model_config(d_full, vfi_cond_mode="framewise_token", vfi_use_mask=False, vfi_stride=4, base_in_dim=48)

            args_ft = SimpleNamespace(
                method="wan_vfi",
                spatial_protocol="resize_crop_480p",
                height=480, width=832,
                dit_checkpoint=ckpt_48, lora_checkpoint=None, lora_alpha=1.0,
                base_dit_path=None, base_model_id="Wan-AI/Wan2.1-T2V-1.3B", vae_path=None,
                vfi_cond_mode="auto", vfi_pre_interp_mode="auto", vfi_use_mask=None, vfi_channel_order="auto",
                vfi_trained_stride=None, vfi_stride_policy="auto",
                vfi_rife_scale=1.0, vfi_rife_repo_dir=None, vfi_rife_ckpt_path=None,
                cached_prompt_emb_path=None, chunk_low_frames=17,
                prompt="p", inp_prompt="", negative_prompt="", cfg_scale=1.0,
                num_inference_steps=50, sigma_shift=5.0, seed=0,
                tiled=False, tile_size_h=30, tile_size_w=52, tile_stride_h=15, tile_stride_w=26,
                replace_keyframes=False, low_vram=False, fp8_offload=False, vram_limit=None,
            )
            resolved = apply_resolved_wan_vfi_config(args_ft)
            self.assertEqual(resolved["base_in_dim"], 48)
            self.assertEqual(resolved["in_dim"], 48)
            self.assertEqual(resolved["vfi_cond_mode"], "framewise_token")
            self.assertFalse(resolved["vfi_use_mask"])
            self.assertTrue(resolved["is_direct_vfi_ckpt"])
            self.assertEqual(args_ft.vfi_spatial_divisor, 32)

            cfg_ft_4x = build_benchmark_infer_config(args_ft, m4)
            self.assertEqual(cfg_ft_4x["vfi_in_dim"], 48)
            self.assertEqual(cfg_ft_4x["vfi_cond_mode"], "framewise_token")
            self.assertFalse(cfg_ft_4x["vfi_use_mask"])
            self.assertIsNone(cfg_ft_4x["vfi_channel_order"])
            self.assertNotIn("vfi_exec_stride", cfg_ft_4x)

            cfg_ft_2x = build_benchmark_infer_config(args_ft, m2)
            self.assertEqual(cfg_ft_2x["vfi_exec_stride"], 4)
            self.assertEqual(cfg_ft_2x["vfi_output_subsample"], 2)

            # 2) Pure LoRA `framewise_token` with `vfi_model_config.json` -> base_in_dim=48 (triggers Wan2.2 Oracle in shell)
            d_lora = os.path.join(tmp, "ft_lora")
            os.makedirs(d_lora, exist_ok=True)
            ckpt_lora = os.path.join(d_lora, "step-40.safetensors")
            st_save_file({"blocks.0.self_attn.q.lora_A.default.weight": torch.zeros(4, 3072)}, ckpt_lora)
            save_vfi_model_config(d_lora, vfi_cond_mode="framewise_token", vfi_use_mask=False, vfi_stride=4, base_in_dim=48)
            res_lora = resolve_vfi_cond_config(lora_checkpoint=ckpt_lora, vfi_cond_mode="auto", vfi_use_mask=None)
            self.assertEqual(res_lora["base_in_dim"], 48)
            self.assertEqual(res_lora["in_dim"], 48)
            self.assertEqual(res_lora["vfi_cond_mode"], "framewise_token")
            # Cross-family override on pure token LoRA MUST raise ValueError
            for bad_mode in ("framewise", "repeat", "pre_interp"):
                with self.assertRaises(ValueError):
                    resolve_vfi_cond_config(lora_checkpoint=ckpt_lora, vfi_cond_mode=bad_mode)

            # 2b) Pure 5B LoRA with ONLY legacy `training_args.json` (`model_id_with_origin_paths`) -> resolves 48ch
            d_lora_targs = os.path.join(tmp, "ft_lora_targs")
            os.makedirs(d_lora_targs, exist_ok=True)
            ckpt_lora_targs = os.path.join(d_lora_targs, "step-40.safetensors")
            st_save_file({"blocks.0.self_attn.q.lora_A.default.weight": torch.zeros(4, 3072)}, ckpt_lora_targs)
            with open(os.path.join(d_lora_targs, "training_args.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "vfi_cond_mode": "framewise_token",
                        "vfi_use_mask": False,
                        "model_id_with_origin_paths": "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors",
                    },
                    f,
                )
            res_lora_targs = resolve_vfi_cond_config(
                lora_checkpoint=ckpt_lora_targs,
                vfi_cond_mode="auto",
                base_model_id="Wan-AI/Wan2.1-T2V-1.3B",
            )
            self.assertEqual(res_lora_targs["base_in_dim"], 48)
            self.assertEqual(res_lora_targs["in_dim"], 48)
            self.assertEqual(res_lora_targs["vfi_cond_mode"], "framewise_token")

            # 3) Legacy channel-concat 100ch `framewise` config keeps `vfi_channel_order="latent_first"` (zero hash drift!)
            d_ch = os.path.join(tmp, "fw_100")
            os.makedirs(d_ch, exist_ok=True)
            ckpt_100 = os.path.join(d_ch, "step-12500.safetensors")
            st_save_file({"patch_embedding.weight": torch.zeros(3072, 100, 1, 2, 2)}, ckpt_100)
            save_vfi_model_config(d_ch, vfi_cond_mode="framewise", vfi_use_mask=True, vfi_channel_order="latent_first", base_in_dim=48)
            args_ch = SimpleNamespace(**vars(args_ft))
            args_ch.dit_checkpoint = ckpt_100
            args_ch.vfi_cond_mode = "auto"
            args_ch.vfi_use_mask = None
            args_ch.vfi_channel_order = "auto"
            apply_resolved_wan_vfi_config(args_ch)
            cfg_ch_4x = build_benchmark_infer_config(args_ch, m4)
            self.assertEqual(cfg_ch_4x["vfi_in_dim"], 100)
            self.assertEqual(cfg_ch_4x["vfi_cond_mode"], "framewise")
            self.assertTrue(cfg_ch_4x["vfi_use_mask"])
            self.assertEqual(cfg_ch_4x["vfi_channel_order"], "latent_first")
            self.assertNotEqual(compute_infer_config_hash(cfg_ft_4x), compute_infer_config_hash(cfg_ch_4x))

    def test_17_asymmetric_token_hash_legacy_guard_and_profiler(self):
        from types import SimpleNamespace
        from safetensors.torch import save_file as st_save_file
        from diffsynth.models.wan_video_vfi import save_vfi_model_config
        from examples.wanvideo.vfi.benchmark.efficiency_profiler import TaskEfficiencyProfiler
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            BenchmarkClipTask,
            BenchmarkManifest,
            compute_infer_config_hash,
            validate_skip_existing_run_meta,
            write_json_atomic,
        )
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import (
            apply_resolved_wan_vfi_config,
            build_benchmark_infer_config,
        )

        dummy_clip_4x = BenchmarkClipTask(
            clip_id="c4", dataset="davis_seq", subset="val", interp_factor=4, num_frames=17,
            keyframe_positions=[0, 4, 8, 12, 16],
            interp_positions=[1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15],
            source_video_path="/tmp/v.mp4", gt_frame_indices=list(range(17)),
        )
        m4 = BenchmarkManifest(name="m4", dataset="davis_seq", subset="val", interp_factor=4, clips=[dummy_clip_4x])

        with tempfile.TemporaryDirectory() as tmp:
            d_ft = os.path.join(tmp, "ft_bidir")
            os.makedirs(d_ft, exist_ok=True)
            ckpt_48 = os.path.join(d_ft, "step-12500.safetensors")
            st_save_file({"patch_embedding.weight": torch.zeros(3072, 48, 1, 2, 2)}, ckpt_48)
            save_vfi_model_config(d_ft, vfi_cond_mode="framewise_token", vfi_use_mask=False, base_in_dim=48)

            d_ch = os.path.join(tmp, "ch_100")
            os.makedirs(d_ch, exist_ok=True)
            ckpt_100 = os.path.join(d_ch, "step-12500.safetensors")
            st_save_file({"patch_embedding.weight": torch.zeros(3072, 100, 1, 2, 2)}, ckpt_100)
            save_vfi_model_config(d_ch, vfi_cond_mode="framewise", vfi_use_mask=True, base_in_dim=48)

            def _make_args(**overrides):
                base = dict(
                    method="wan_vfi", spatial_protocol="resize_crop_480p", height=480, width=832,
                    dit_checkpoint=ckpt_48, lora_checkpoint=None, lora_alpha=1.0,
                    base_dit_path=None, base_model_id="Wan-AI/Wan2.1-T2V-1.3B", vae_path=None,
                    vfi_cond_mode="auto", vfi_pre_interp_mode="auto", vfi_use_mask=None,
                    vfi_channel_order="auto", vfi_token_attn_mode="auto", disable_vfi_kv_cache=False,
                    vfi_trained_stride=None, vfi_stride_policy="auto",
                    vfi_rife_scale=1.0, vfi_rife_repo_dir=None, vfi_rife_ckpt_path=None,
                    cached_prompt_emb_path=None, chunk_low_frames=17,
                    prompt="p", inp_prompt="", negative_prompt="", cfg_scale=1.0,
                    num_inference_steps=50, sigma_shift=5.0, seed=0,
                    tiled=False, tile_size_h=30, tile_size_w=52, tile_stride_h=15, tile_stride_w=26,
                    replace_keyframes=False, low_vram=False, fp8_offload=False, vram_limit=None,
                )
                base.update(overrides)
                return SimpleNamespace(**base)

            # 1) Historical channel-concat modes (repeat / pre_interp / framewise) MUST NOT emit new keys
            for ch_mode in ("repeat", "pre_interp", "framewise"):
                a_ch = _make_args(dit_checkpoint=ckpt_100, vfi_cond_mode=ch_mode, vfi_token_attn_mode="auto")
                apply_resolved_wan_vfi_config(a_ch)
                self.assertIsNone(a_ch.vfi_token_attn_mode)
                cfg_ch = build_benchmark_infer_config(a_ch, m4)
                self.assertNotIn("vfi_token_attn_mode", cfg_ch)
                self.assertNotIn("vfi_use_kv_cache", cfg_ch)

            # 2) Historical `framewise_token` bidirectional MUST NOT emit new keys
            a_bidir = _make_args(vfi_cond_mode="auto", vfi_token_attn_mode="auto")
            apply_resolved_wan_vfi_config(a_bidir)
            self.assertEqual(a_bidir.vfi_token_attn_mode, "bidirectional")
            cfg_bidir = build_benchmark_infer_config(a_bidir, m4)
            self.assertNotIn("vfi_token_attn_mode", cfg_bidir)
            self.assertNotIn("vfi_use_kv_cache", cfg_bidir)

            # 3) `asymmetric` cached (Group C) vs uncached (Group B) vs bidirectional (Group A) hashes are all distinct
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                a_asym_kv = _make_args(vfi_cond_mode="auto", vfi_token_attn_mode="asymmetric", disable_vfi_kv_cache=False)
                apply_resolved_wan_vfi_config(a_asym_kv)
                a_asym_no_kv = _make_args(vfi_cond_mode="auto", vfi_token_attn_mode="asymmetric", disable_vfi_kv_cache=True)
                apply_resolved_wan_vfi_config(a_asym_no_kv)
            cfg_asym_kv = build_benchmark_infer_config(a_asym_kv, m4)
            cfg_asym_no_kv = build_benchmark_infer_config(a_asym_no_kv, m4)
            self.assertEqual(cfg_asym_kv["vfi_token_attn_mode"], "asymmetric")
            self.assertTrue(cfg_asym_kv["vfi_use_kv_cache"])
            self.assertEqual(cfg_asym_no_kv["vfi_token_attn_mode"], "asymmetric")
            self.assertFalse(cfg_asym_no_kv["vfi_use_kv_cache"])
            self.assertEqual(
                len({
                    compute_infer_config_hash(cfg_bidir),
                    compute_infer_config_hash(cfg_asym_kv),
                    compute_infer_config_hash(cfg_asym_no_kv),
                }),
                3,
            )

            # 4) Modern `run_meta.json`: `--skip_existing` blocks bidir <-> asym_kv <-> asym_no_kv mixing
            mod_dir = os.path.join(tmp, "mod_bidir")
            os.makedirs(mod_dir, exist_ok=True)
            write_json_atomic(os.path.join(mod_dir, "run_meta.json"), {
                "status": "completed", "method": "wan_vfi", "infer_config": cfg_bidir,
                "infer_config_hash": compute_infer_config_hash(cfg_bidir),
            })
            validate_skip_existing_run_meta(mod_dir, cfg_bidir)
            for bad_cfg in (cfg_asym_kv, cfg_asym_no_kv):
                with self.assertRaises(RuntimeError) as cm:
                    validate_skip_existing_run_meta(mod_dir, bad_cfg)
                self.assertIn("vfi_token_attn_mode", str(cm.exception))

            mod_kv_dir = os.path.join(tmp, "mod_asym_kv")
            os.makedirs(mod_kv_dir, exist_ok=True)
            write_json_atomic(os.path.join(mod_kv_dir, "run_meta.json"), {
                "status": "completed", "method": "wan_vfi", "infer_config": cfg_asym_kv,
                "infer_config_hash": compute_infer_config_hash(cfg_asym_kv),
            })
            with self.assertRaises(RuntimeError) as cm_kv:
                validate_skip_existing_run_meta(mod_kv_dir, cfg_asym_no_kv)
            self.assertIn("vfi_use_kv_cache", str(cm_kv.exception))

            # 5) Legacy `run_meta.json` (no `infer_config` dict): historical bidir passes, NEW asymmetric MUST fail-fast!
            leg_dir = os.path.join(tmp, "legacy_ft_dir")
            os.makedirs(leg_dir, exist_ok=True)
            write_json_atomic(os.path.join(leg_dir, "run_meta.json"), {
                "method": "wan_vfi",
                "manifest_hash": m4.manifest_hash,
                "spatial_protocol": "resize_crop_480p",
                "target_480p_size": "832x480",
                "dit_checkpoint": os.path.abspath(ckpt_48),
                "vfi_cond_mode": "framewise_token",
                "vfi_in_dim": 48,
                "vfi_use_mask": False,
                "cfg_scale": 1.0,
                "num_inference_steps": 50,
                "sigma_shift": 5.0,
                "seed": 0,
                "tiled": False,
                "replace_keyframes": False,
            })
            # Historical bidirectional still compatible with legacy run_meta.json
            validate_skip_existing_run_meta(leg_dir, cfg_bidir)
            # New asymmetric (both cached & uncached) MUST fail-fast instead of silently reusing legacy unmarked PNGs!
            for bad_cfg in (cfg_asym_kv, cfg_asym_no_kv):
                with self.assertRaises(RuntimeError) as cm_leg:
                    validate_skip_existing_run_meta(leg_dir, bad_cfg)
                self.assertIn("vfi_token_attn_mode", str(cm_leg.exception))

            # 6) TaskEfficiencyProfiler records & summarizes prefill/denoise/staged VRAM keys cleanly
            prof = TaskEfficiencyProfiler(device="cpu")
            prof.record_clip(
                clip_id="c4", e2e_s=34.1, num_input_frames=17, num_output_frames=65,
                num_interpolated_frames=48, resolution=(832, 480), total_nfe=50, is_steady_state=True,
                stage_stats={
                    "encoder_s": 0.33, "dit_s": 29.8, "dit_per_step_s": 0.596, "decoder_s": 3.97,
                    "vfi_cond_prefill_s": 0.48, "dit_denoise_s": 29.32, "dit_denoise_per_step_s": 0.5864,
                    "vram_alloc_post_prefill_gib": 14.5, "vram_alloc_post_cache_free_gib": 12.22,
                    "vram_peak_post_prefill_gib": 14.8, "vram_peak_post_denoise_gib": 16.9,
                    "vram_peak_post_decode_gib": 16.9,
                },
            )
            summ = TaskEfficiencyProfiler.summarize_records(prof.records)
            self.assertAlmostEqual(summ["primary_steady_state"]["mean_vfi_cond_prefill_s"], 0.48, places=6)
            self.assertAlmostEqual(summ["primary_steady_state"]["mean_dit_denoise_s"], 29.32, places=6)
            self.assertAlmostEqual(summ["primary_steady_state"]["mean_dit_denoise_per_step_s"], 0.5864, places=6)
            self.assertAlmostEqual(summ["primary_steady_state"]["max_vram_alloc_post_prefill_gib"], 14.5, places=6)
            self.assertAlmostEqual(summ["primary_steady_state"]["max_vram_alloc_post_cache_free_gib"], 12.22, places=6)
            self.assertAlmostEqual(summ["primary_steady_state"]["max_vram_peak_post_denoise_gib"], 16.9, places=6)

    def test_18_ldf_vfi_adapter_in_process_skip_concat_nfe_and_resume_guard(self):
        from examples.wanvideo.vfi.benchmark.adapters.ldf_vfi_adapter import (
            LDFVFIAdapter,
            build_ldf_vfi_timesteps,
            run_ldf_vfi_skip_concat,
            upsample_temporal,
        )
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            BenchmarkClipTask,
            BenchmarkManifest,
            build_uniform_positions,
            load_prediction_frames_png,
        )

        # 1) Pure-PyTorch `upsample_temporal` & timestep schedule sanity checks
        x_kf = torch.arange(2 * 3 * 4 * 4, dtype=torch.uint8).reshape(2, 3, 4, 4)
        msk_5 = torch.tensor([True, False, False, False, True], dtype=torch.bool)
        up_near = upsample_temporal(x_kf, msk_5, mode="nearest")
        self.assertEqual(tuple(up_near.shape), (5, 3, 4, 4))
        self.assertTrue(torch.equal(up_near[0], x_kf[0]))
        self.assertTrue(torch.equal(up_near[1], x_kf[0]))
        self.assertTrue(torch.equal(up_near[3], x_kf[1]))
        self.assertTrue(torch.equal(up_near[4], x_kf[1]))
        up_pad = upsample_temporal(x_kf, msk_5, mode="pad")
        self.assertTrue(torch.equal(up_pad[0], x_kf[0]))
        self.assertTrue(torch.equal(up_pad[4], x_kf[1]))
        self.assertEqual(int(up_pad[1:4].sum().item()), 0)

        ts_sched = build_ldf_vfi_timesteps(num_steps=4, t_shift=8.0)
        self.assertEqual(len(ts_sched), 5)
        self.assertAlmostEqual(ts_sched[0], 1.0, places=6)
        self.assertAlmostEqual(ts_sched[-1], 0.0, places=6)
        self.assertTrue(all(ts_sched[i] > ts_sched[i + 1] for i in range(4)))

        with tempfile.TemporaryDirectory() as tmp:
            # 2) Build a faithful mock LDF-VFI repository matching `training/models/{__init__,precond}.py`
            repo_dir = os.path.join(tmp, "LDF-VFI")
            os.makedirs(os.path.join(repo_dir, "training", "models"), exist_ok=True)
            with open(os.path.join(repo_dir, "training", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("")
            with open(os.path.join(repo_dir, "training", "models", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("from .precond import WanTransformer3DModel\n")
            with open(os.path.join(repo_dir, "training", "models", "precond.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import json\n"
                    "import math\n"
                    "import os\n"
                    "from types import SimpleNamespace\n"
                    "import torch\n"
                    "import torch.nn as nn\n"
                    "import torch.nn.functional as F\n"
                    "\n"
                    "class WanTransformer3DModel(nn.Module):\n"
                    "    def __init__(self, in_channels=36, out_channels=16):\n"
                    "        super().__init__()\n"
                    "        self.in_channels = in_channels\n"
                    "        self.out_channels = out_channels\n"
                    "        self.attention_type = 'slide_chunk_all_block'\n"
                    "        self.scale = nn.Parameter(torch.tensor(0.05))\n"
                    "        self.loaded_from = None\n"
                    "        self.loaded_subfolder = None\n"
                    "        self.loaded_local_only = None\n"
                    "    @classmethod\n"
                    "    def from_pretrained(cls, path, subfolder=None, local_files_only=False):\n"
                    "        target = os.path.join(path, subfolder) if subfolder else path\n"
                    "        cfg_path = os.path.join(target, 'config.json')\n"
                    "        if not os.path.isfile(cfg_path):\n"
                    "            raise OSError(f'Missing config.json in {target}')\n"
                    "        with open(cfg_path, 'r', encoding='utf-8') as fh:\n"
                    "            cfg = json.load(fh)\n"
                    "        inst = cls(in_channels=cfg.get('in_channels', 36), out_channels=cfg.get('out_channels', 16))\n"
                    "        inst.loaded_from = path\n"
                    "        inst.loaded_subfolder = subfolder\n"
                    "        inst.loaded_local_only = local_files_only\n"
                    "        return inst\n"
                    "    def set_attention_type(self, attn_type):\n"
                    "        self.attention_type = attn_type\n"
                    "    def forward(self, hidden_states, timestep):\n"
                    "        assert hidden_states.ndim == 8, f'Expected 8D (b,nt,nh,nw,c,t,h,w), got {hidden_states.shape}'\n"
                    "        assert hidden_states.shape[-4] == 36, f'Expected 36ch [xt,y,msk], got {hidden_states.shape[-4]}'\n"
                    "        assert timestep.shape == hidden_states.shape[:4]\n"
                    "        assert timestep.dtype == torch.long\n"
                    "        xt = hidden_states[..., :16, :, :, :]\n"
                    "        y = hidden_states[..., 16:32, :, :, :]\n"
                    "        # Simple deterministic flow velocity pulling xt toward y\n"
                    "        v = (xt - y) * (1.0 + self.scale.to(dtype=xt.dtype))\n"
                    "        return SimpleNamespace(sample=v)\n"
                    "\n"
                    "class Precond(nn.Module):\n"
                    "    def __init__(self, transformer, vae, lq_encoder, msk_encoder):\n"
                    "        super().__init__()\n"
                    "        self.transformer = transformer\n"
                    "        self.vae = vae\n"
                    "        self.lq_encoder = lq_encoder\n"
                    "        self.msk_encoder = msk_encoder\n"
                    "    def predict_v(self, xt, t, y, msk):\n"
                    "        t_long = t.mul(1000).to(dtype=torch.long)\n"
                    "        model_input = torch.cat([xt, y, msk], dim=-4)\n"
                    "        return self.transformer(model_input, t_long).sample\n"
                    "\n"
                    "class SpatialTiledEncoder3D:\n"
                    "    def __init__(self, tile_sample_min_height=128, tile_sample_min_width=128, tile_sample_min_time=20,\n"
                    "                 tile_sample_stride_height=96, tile_sample_stride_width=96,\n"
                    "                 spatial_compression_ratio=8, temporal_compression_ratio=4):\n"
                    "        self.tile_sample_min_height = tile_sample_min_height\n"
                    "        self.tile_sample_min_width = tile_sample_min_width\n"
                    "        self.tile_sample_min_time = tile_sample_min_time\n"
                    "        self.tile_sample_stride_height = tile_sample_stride_height\n"
                    "        self.tile_sample_stride_width = tile_sample_stride_width\n"
                    "        self.spatial_compression_ratio = spatial_compression_ratio\n"
                    "        self.temporal_compression_ratio = temporal_compression_ratio\n"
                    "    def _lat_grid(self, x):\n"
                    "        b, _, t_tot, h, w = x.shape\n"
                    "        assert t_tot % self.tile_sample_min_time == 0\n"
                    "        nt = t_tot // self.tile_sample_min_time\n"
                    "        nh = max(1, math.ceil(h / self.tile_sample_stride_height))\n"
                    "        nw = max(1, math.ceil(w / self.tile_sample_stride_width))\n"
                    "        t_lat = (self.tile_sample_min_time // 5) * 2\n"
                    "        h_lat = self.tile_sample_stride_height // self.spatial_compression_ratio\n"
                    "        w_lat = self.tile_sample_stride_width // self.spatial_compression_ratio\n"
                    "        return b, nt, nh, nw, t_lat, h_lat, w_lat\n"
                    "\n"
                    "class MaskSpatialTiledEncoder3D(SpatialTiledEncoder3D):\n"
                    "    def encode(self, x, for_train=False):\n"
                    "        b, nt, nh, nw, t_lat, h_lat, w_lat = self._lat_grid(x)\n"
                    "        return torch.zeros((b, nt, nh, nw, 4, t_lat, h_lat, w_lat), device=x.device, dtype=x.dtype)\n"
                    "\n"
                    "class SpatialTiledConditionEncoder3D(SpatialTiledEncoder3D):\n"
                    "    pass\n"
                    "\n"
                    "class Wan2_1SpatialTiledEncoder3D(SpatialTiledEncoder3D):\n"
                    "    def __init__(self, vae_path, batch_size, **kwargs):\n"
                    "        super().__init__(**kwargs)\n"
                    "        self.vae_path = vae_path\n"
                    "        self.batch_size = batch_size\n"
                    "        self.dtype = torch.bfloat16\n"
                    "    def init(self, device):\n"
                    "        self._ckpt = torch.load(self.vae_path, map_location=device)\n"
                    "    def encode(self, x, for_train=False):\n"
                    "        b, nt, nh, nw, t_lat, h_lat, w_lat = self._lat_grid(x)\n"
                    "        return torch.zeros((b, nt, nh, nw, 16, t_lat, h_lat, w_lat), device=x.device, dtype=self.dtype)\n"
                    "    def decode(self, z):\n"
                    "        b, nt, _, t_lat, h_lat, w_lat = z.shape\n"
                    "        t_out = nt * self.tile_sample_min_time\n"
                    "        h_out = h_lat * self.spatial_compression_ratio\n"
                    "        w_out = w_lat * self.spatial_compression_ratio\n"
                    "        return torch.zeros((b, 3, t_out, h_out, w_out), device=z.device, dtype=z.dtype)\n"
                    "\n"
                    "class Wan2_1SpatialTiledConditionEncoder3D(SpatialTiledConditionEncoder3D):\n"
                    "    def __init__(self, vae_path, batch_size, **kwargs):\n"
                    "        super().__init__(**kwargs)\n"
                    "        self.vae_path = vae_path\n"
                    "        self.batch_size = batch_size\n"
                    "        self.dtype = torch.bfloat16\n"
                    "        self.bias = 0.0\n"
                    "    def init(self, device):\n"
                    "        payload = torch.load(self.vae_path, map_location=device)\n"
                    "        self.bias = float(payload.get('bias', 0.0))\n"
                    "    def encode(self, x, for_train=False):\n"
                    "        b, nt, nh, nw, t_lat, h_lat, w_lat = self._lat_grid(x)\n"
                    "        # Match real Wan2_1SpatialTiledConditionEncoder3Dv2 stochastic reparameterize\n"
                    "        mean_val = x.mean().to(dtype=self.dtype)\n"
                    "        z = torch.full((b, nt, nh, nw, 16, t_lat, h_lat, w_lat), mean_val, device=x.device, dtype=self.dtype)\n"
                    "        return z + 0.01 * torch.randn_like(z)\n"
                    "    def decode(self, z, cond, msk):\n"
                    "        b, nt, _, t_lat, h_lat, w_lat = z.shape\n"
                    "        assert cond.shape == (b, nt, 3, self.tile_sample_min_time, h_lat * self.spatial_compression_ratio, w_lat * self.spatial_compression_ratio)\n"
                    "        assert msk.shape == (b, nt, 1, self.tile_sample_min_time, h_lat * self.spatial_compression_ratio, w_lat * self.spatial_compression_ratio)\n"
                    "        # Combine cond with latent delta so outputs reflect both LQ cond and sampled latents\n"
                    "        z_shift = z.mean(dim=(2, 3, 4, 5)).view(b, nt, 1, 1, 1, 1)\n"
                    "        out = (cond + 0.05 * z_shift + self.bias).clamp(-1.0, 1.0)\n"
                    "        return out.permute(0, 2, 1, 3, 4, 5).reshape(b, 3, nt * self.tile_sample_min_time, cond.shape[-2], cond.shape[-1])\n"
                    "\n"
                    "class Wan2_1SpatialTiledConditionEncoder3Dv2(Wan2_1SpatialTiledConditionEncoder3D):\n"
                    "    pass\n"
                )

            # 3) Create mock weights directory matching HuggingFace `onecat-ai/LDF-VFI` layout
            model_root = os.path.join(tmp, "weights_ldf_vfi")
            tf_dir = os.path.join(model_root, "transformer")
            os.makedirs(tf_dir, exist_ok=True)
            with open(os.path.join(tf_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"in_channels": 36, "out_channels": 16}, f)
            with open(os.path.join(tf_dir, "diffusion_pytorch_model.safetensors"), "wb") as f:
                f.write(b"mock-weights-v1")
            vae_pth = os.path.join(model_root, "Wan2.1_VAE_cond_v2.pth")
            # Save dict containing a non-tensor float so PyTorch 2.6+ `weights_only=False` path is exercised
            torch.save({"bias": 0.0, "meta": {"version": "cond_v2"}}, vae_pth)

            # 4) Build manifests covering 33f 16x (odd native 77x53), 65f 4x, 41f 4x, and 3f 2x
            def _make_manifest(name: str, num_frames: int, factor: int, width: int, height: int) -> str:
                fdir = os.path.join(tmp, f"frames_{name}")
                os.makedirs(fdir, exist_ok=True)
                paths = []
                for idx, im in enumerate(_make_moving_square_frames(num_frames, width=width, height=height)):
                    p = os.path.join(fdir, f"{idx:04d}.png")
                    im.save(p)
                    paths.append(p)
                kpos, ipos = build_uniform_positions(num_frames, factor)
                task = BenchmarkClipTask(
                    clip_id=f"clip_{name}",
                    dataset="mock",
                    subset=name,
                    interp_factor=factor,
                    num_frames=num_frames,
                    keyframe_positions=kpos,
                    interp_positions=ipos,
                    gt_frame_paths=paths,
                )
                m = BenchmarkManifest(name=name, dataset="mock", subset=name, interp_factor=factor, clips=[task])
                return m.save(os.path.join(tmp, f"{name}.json"))

            m_33_16x = _make_manifest("xtest_33f_16x", 33, 16, width=77, height=53)
            m_65_4x = _make_manifest("davis_65f_4x", 65, 4, width=96, height=64)
            m_41_4x = _make_manifest("seq_41f_4x", 41, 4, width=96, height=64)
            m_3_2x = _make_manifest("snu_3f_2x", 3, 2, width=96, height=64)

            parser = LDFVFIAdapter.build_arg_parser()

            # 5) Layout A: `--ckpt_path .../transformer` + explicit `--cond_vae_path` on 33f 16x odd native 77x53
            out_33_exact = os.path.join(tmp, "out_33_exact")
            adapter_a = LDFVFIAdapter(
                parser.parse_args(
                    [
                        "--offline",
                        "--manifest", m_33_16x,
                        "--output_dir", out_33_exact,
                        "--repo_dir", repo_dir,
                        "--ckpt_path", tf_dir,
                        "--cond_vae_path", vae_pth,
                        "--spatial_protocol", "native_pad",
                        "--sample_steps", "4",
                        "--tile_min_h", "64", "--tile_min_w", "64",
                        "--tile_stride_h", "48", "--tile_stride_w", "48",
                        "--weight_dtype", "float32",
                        "--warmup_runs", "0",
                        "--save_preview_videos", "0",
                        "--device", "cpu",
                    ]
                )
            )
            self.assertEqual(adapter_a.model.transformer.attention_type, "slide_chunk_all_block_2x1x1")
            self.assertIsNone(adapter_a.model.transformer.loaded_subfolder)
            self.assertTrue(adapter_a.model.transformer.loaded_local_only)
            self.assertIs(adapter_a.model.lq_encoder, adapter_a.model.vae)
            adapter_a.run()

            with open(os.path.join(out_33_exact, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                eff_33_exact = json.load(f)
            # 33f 16x default avoids wasted trailing chunk -> 1 chunk * 4 steps = 4 NFE!
            self.assertEqual(eff_33_exact["per_clip"][0]["total_nfe"], 4)
            preds_33_exact = load_prediction_frames_png(out_33_exact, "clip_xtest_33f_16x", 33)
            self.assertEqual(preds_33_exact[0].size, (77, 53))

            # 6) Layout B: `--ckpt_path <model_root>` (auto `subfolder="transformer"` + auto VAE discovery)
            #    + `--use_official_padded_length`: 2 chunks (8 NFE), bit-exact identical on all 33 frames!
            out_33_padded = os.path.join(tmp, "out_33_padded")
            adapter_b = LDFVFIAdapter(
                parser.parse_args(
                    [
                        "--offline",
                        "--manifest", m_33_16x,
                        "--output_dir", out_33_padded,
                        "--repo_dir", repo_dir,
                        "--ckpt_path", model_root,
                        "--spatial_protocol", "native_pad",
                        "--sample_steps", "4",
                        "--tile_min_h", "64", "--tile_min_w", "64",
                        "--tile_stride_h", "48", "--tile_stride_w", "48",
                        "--weight_dtype", "float32",
                        "--use_official_padded_length",
                        "--duplicate_lq_encoder",
                        "--warmup_runs", "0",
                        "--save_preview_videos", "0",
                        "--device", "cpu",
                    ]
                )
            )
            self.assertEqual(adapter_b.model.transformer.loaded_subfolder, "transformer")
            self.assertIsNot(adapter_b.model.lq_encoder, adapter_b.model.vae)
            adapter_b.run()

            with open(os.path.join(out_33_padded, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                eff_33_padded = json.load(f)
            self.assertEqual(eff_33_padded["per_clip"][0]["total_nfe"], 8)
            preds_33_padded = load_prediction_frames_png(out_33_padded, "clip_xtest_33f_16x", 33)
            for p_a, p_b in zip(preds_33_exact, preds_33_padded):
                self.assertTrue(np.array_equal(np.asarray(p_a), np.asarray(p_b)))

            # 7) Exact NFE across 65f 4x (3 chunks = 12), 41f 4x (2 chunks = 8), and 3f 2x (1 chunk = 4)
            for m_path, expected_nfe, expected_len in (
                (m_65_4x, 12, 65),
                (m_41_4x, 8, 41),
                (m_3_2x, 4, 3),
            ):
                out_case = os.path.join(tmp, f"out_{expected_len}")
                LDFVFIAdapter(
                    parser.parse_args(
                        [
                            "--offline",
                            "--manifest", m_path,
                            "--output_dir", out_case,
                            "--repo_dir", repo_dir,
                            "--ckpt_path", tf_dir,
                            "--spatial_protocol", "native_pad",
                            "--sample_steps", "4",
                            "--tile_min_h", "64", "--tile_min_w", "64",
                            "--tile_stride_h", "48", "--tile_stride_w", "48",
                            "--weight_dtype", "float32",
                            "--warmup_runs", "0",
                            "--save_preview_videos", "0",
                            "--device", "cpu",
                        ]
                    )
                ).run()
                with open(os.path.join(out_case, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                    eff_case = json.load(f)
                self.assertEqual(eff_case["per_clip"][0]["total_nfe"], expected_nfe)
                self.assertEqual(eff_case["per_clip"][0]["num_output_frames"], expected_len)

            # 7b) Verify `LDFVFIAdapter` output integrates end-to-end with `evaluate_benchmark.py` & `export_leaderboard.py`
            eval_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "evaluate_benchmark.py")
            lb_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "export_leaderboard.py")
            subprocess.run(
                [
                    sys.executable, eval_py, "--offline",
                    "--manifest", m_33_16x,
                    "--pred_dirs", out_33_exact,
                    "--spatial_protocol", "native_pad",
                    "--metrics", "psnr,ssim,boundary_jump",
                    "--device", "cpu",
                ],
                check=True,
            )
            with open(os.path.join(out_33_exact, "eval_summary.json"), "r", encoding="utf-8") as f:
                ev_ldf = json.load(f)
            self.assertEqual(ev_ldf["num_valid_clips"], 1)
            self.assertTrue(np.isfinite(ev_ldf["headline_metrics"]["psnr_interpolated"]))
            lb_dir = os.path.join(tmp, "lb_ldf")
            subprocess.run(
                [sys.executable, lb_py, "--search_dirs", out_33_exact, "--output_dir", lb_dir],
                check=True,
            )
            with open(os.path.join(lb_dir, "leaderboard.md"), "r", encoding="utf-8") as f:
                lb_md = f.read()
            self.assertIn("`ldf_vfi`", lb_md)

            # 8) `--skip_existing` succeeds with matching config, fails fast on attention_type or VAE file overwrite
            LDFVFIAdapter(
                parser.parse_args(
                    [
                        "--offline",
                        "--manifest", m_33_16x,
                        "--output_dir", out_33_exact,
                        "--repo_dir", repo_dir,
                        "--ckpt_path", tf_dir,
                        "--cond_vae_path", vae_pth,
                        "--spatial_protocol", "native_pad",
                        "--sample_steps", "4",
                        "--tile_min_h", "64", "--tile_min_w", "64",
                        "--tile_stride_h", "48", "--tile_stride_w", "48",
                        "--weight_dtype", "float32",
                        "--warmup_runs", "0",
                        "--save_preview_videos", "0",
                        "--skip_existing",
                        "--device", "cpu",
                    ]
                )
            ).run()

            with self.assertRaises(RuntimeError) as cm_attn:
                LDFVFIAdapter(
                    parser.parse_args(
                        [
                            "--offline",
                            "--manifest", m_33_16x,
                            "--output_dir", out_33_exact,
                            "--repo_dir", repo_dir,
                            "--ckpt_path", tf_dir,
                            "--cond_vae_path", vae_pth,
                            "--attention_type", "full",
                            "--spatial_protocol", "native_pad",
                            "--sample_steps", "4",
                            "--tile_min_h", "64", "--tile_min_w", "64",
                            "--tile_stride_h", "48", "--tile_stride_w", "48",
                            "--weight_dtype", "float32",
                            "--warmup_runs", "0",
                            "--save_preview_videos", "0",
                            "--skip_existing",
                            "--device", "cpu",
                        ]
                    )
                ).run()
            self.assertIn("attention_type", str(cm_attn.exception))

            # Overwrite VAE weight file with different size -> `cond_vae_path_fp` catches it!
            torch.save({"bias": 0.1, "extra_payload": list(range(64))}, vae_pth)
            with self.assertRaises(RuntimeError) as cm_vae:
                LDFVFIAdapter(
                    parser.parse_args(
                        [
                            "--offline",
                            "--manifest", m_33_16x,
                            "--output_dir", out_33_exact,
                            "--repo_dir", repo_dir,
                            "--ckpt_path", tf_dir,
                            "--cond_vae_path", vae_pth,
                            "--spatial_protocol", "native_pad",
                            "--sample_steps", "4",
                            "--tile_min_h", "64", "--tile_min_w", "64",
                            "--tile_stride_h", "48", "--tile_stride_w", "48",
                            "--weight_dtype", "float32",
                            "--warmup_runs", "0",
                            "--save_preview_videos", "0",
                            "--skip_existing",
                            "--device", "cpu",
                        ]
                    )
                ).run()
            self.assertIn("cond_vae_path_fp", str(cm_vae.exception))

    def test_19_eden_adapter_in_process_padder_nfe_and_resume_guard(self):
        import argparse
        import yaml
        from examples.wanvideo.vfi.benchmark.adapters.eden_adapter import (
            EDENAdapter,
            EDENInputPadder,
            build_eden_timesteps,
            run_eden_pair_2x,
        )
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            BenchmarkClipTask,
            BenchmarkManifest,
            build_uniform_positions,
            load_prediction_frames_png,
        )

        # 1) Timestep schedule builder (default 2-step official non-uniform `[0.0, 0.75, 1.0]`)
        self.assertEqual(build_eden_timesteps(), [0.0, 0.75, 1.0])
        self.assertEqual(build_eden_timesteps(denoise_steps=2), [0.0, 0.75, 1.0])
        self.assertEqual(build_eden_timesteps(denoise_steps=4), [0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(build_eden_timesteps(timesteps_str="0.0, 0.4, 0.8, 1.0"), [0.0, 0.4, 0.8, 1.0])
        for bad_ts in ("0.5", "0.0,0.8,0.6,1.0", "-0.1,0.5,1.0", "0.0,1.2"):
            with self.assertRaises(ValueError):
                build_eden_timesteps(timesteps_str=bad_ts)
        with self.assertRaises(ValueError):
            build_eden_timesteps(denoise_steps=0)

        # 2) Exact replicate InputPadder (odd 53x77 -> 64x96 -> 53x77, mod-32 -> identity)
        odd_x = torch.arange(1 * 3 * 53 * 77, dtype=torch.float32).reshape(1, 3, 53, 77)
        padder = EDENInputPadder((53, 77), divisor=32)
        padded = padder.pad(odd_x)
        self.assertEqual(tuple(padded.shape), (1, 3, 64, 96))
        # Verify replicate border (top padded rows must equal row 0 of `odd_x`, NOT row 1 as in reflect)
        pad_l, pad_r, pad_t, pad_b = padder._pad
        self.assertGreater(pad_t, 0)
        self.assertGreater(pad_l, 0)
        self.assertTrue(torch.equal(padded[:, :, 0, pad_l : 96 - pad_r], odd_x[:, :, 0, :]))
        self.assertTrue(torch.equal(padder.unpad(padded), odd_x))

        even_x = torch.zeros((1, 3, 64, 96), dtype=torch.float32)
        padder_even = EDENInputPadder((64, 96), divisor=32)
        self.assertEqual(padder_even._pad, [0, 0, 0, 0])
        self.assertTrue(torch.equal(padder_even.unpad(padder_even.pad(even_x)), even_x))

        with tempfile.TemporaryDirectory() as tmp:
            # 3) Build a faithful mock EDEN repo where `src/utils/__init__.py` deliberately fails if imported
            #    (simulating missing `cupy`/`lpips`/`cv2`) and `attention.py` has no `xformers` installed.
            repo_dir = os.path.join(tmp, "EDEN")
            os.makedirs(os.path.join(repo_dir, "src", "utils"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "src", "modules"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "src", "models"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "configs"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "checkpoints"), exist_ok=True)

            with open(os.path.join(repo_dir, "src", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("")
            with open(os.path.join(repo_dir, "src", "utils", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("import nonexistent_cupy_dependency_must_not_be_imported\n")
            with open(os.path.join(repo_dir, "src", "utils", "embedding.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "from torch import nn\n"
                    "\n"
                    "class TimestepEmbedder(nn.Module):\n"
                    "    def __init__(self, hidden_size):\n"
                    "        super().__init__()\n"
                    "        self.proj = nn.Linear(1, hidden_size)\n"
                    "    def forward(self, t):\n"
                    "        return self.proj(t[:, None].float())\n"
                    "\n"
                    "def get_pos_embedding(ph, pw, scale, dim):\n"
                    "    n = (ph // scale) * (pw // scale)\n"
                    "    pos = torch.linspace(0.0, 1.0, steps=n, dtype=torch.float32).unsqueeze(-1)\n"
                    "    return pos.expand(n, dim).unsqueeze(0).clone()\n"
                )
            with open(os.path.join(repo_dir, "src", "modules", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("from src.modules.attention import MockSelfAttention\n")
            with open(os.path.join(repo_dir, "src", "modules", "attention.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "from torch import nn\n"
                    "\n"
                    "class MockSelfAttention(nn.Module):\n"
                    "    def __init__(self, dim=32, num_heads=4, use_xformers=True):\n"
                    "        super().__init__()\n"
                    "        self.use_xformers = use_xformers\n"
                    "        self.num_heads = num_heads\n"
                    "        self.scale = (dim // num_heads) ** -0.5\n"
                    "        self.attn_drop_rate = 0.0\n"
                    "        self.qkv = nn.Linear(dim, dim * 3, bias=False)\n"
                    "        self.proj = nn.Linear(dim, dim, bias=False)\n"
                    "    def attention(self, q, k, v):\n"
                    "        q, k, v = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)\n"
                    "        attn = (q @ k.transpose(-2, -1)) * self.scale\n"
                    "        attn = attn.softmax(dim=-1)\n"
                    "        return (attn @ v).transpose(1, 2)\n"
                    "    def attention_with_xformers(self, q, k, v):\n"
                    "        raise NameError('memory_efficient_attention is not defined (xformers missing)')\n"
                    "    def forward(self, x):\n"
                    "        b, n, d = x.shape\n"
                    "        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, d // self.num_heads).permute(2, 0, 1, 3, 4)\n"
                    "        q, k, v = qkv[0], qkv[1], qkv[2]\n"
                    "        if self.use_xformers:\n"
                    "            out = self.attention_with_xformers(q, k, v).reshape(b, n, d)\n"
                    "        else:\n"
                    "            out = self.attention(q, k, v).reshape(b, n, d)\n"
                    "        return self.proj(out)\n"
                )
            with open(os.path.join(repo_dir, "src", "models", "EDEN.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "from torch import nn\n"
                    "import torch.nn.functional as F\n"
                    "from src.modules import MockSelfAttention\n"
                    "from src.utils import TimestepEmbedder, get_pos_embedding, preprocess_cond\n"
                    "\n"
                    "class EDEN(nn.Module):\n"
                    "    def __init__(self, in_dim=3, out_dim=3, patch_size=16, latent_dim=8, hidden_dim=32,\n"
                    "                 num_heads=4, mlp_ratio=4.0, dit_depth=1, decoder_depth=1, qkv_bias=False,\n"
                    "                 attn_drop_rate=0.0, proj_drop_rate=0.0, use_xformers=True,\n"
                    "                 add_attn_decoder=True, add_attn_type='temporal_attn'):\n"
                    "        super().__init__()\n"
                    "        self.dim = hidden_dim\n"
                    "        self.patch_size = patch_size\n"
                    "        self.out_dim = out_dim\n"
                    "        self.proj_in = nn.Linear(latent_dim, hidden_dim)\n"
                    "        self.attn = MockSelfAttention(dim=hidden_dim, num_heads=num_heads, use_xformers=use_xformers)\n"
                    "        self.proj_out = nn.Linear(hidden_dim, latent_dim)\n"
                    "        self.t_emb = TimestepEmbedder(hidden_dim)\n"
                    "        self.diff_emb = nn.Linear(1, hidden_dim)\n"
                    "        self.dec_proj = nn.Linear(latent_dim, out_dim)\n"
                    "        self.stats = None\n"
                    "        self.ph = None\n"
                    "        self.pw = None\n"
                    "        self.cond_norm_avg = None\n"
                    "        self.seen_timesteps = []\n"
                    "        self.last_difference = None\n"
                    "        self.last_cond_shape = None\n"
                    "    def denoise(self, query_latents, denoise_timestep, cond_frames, difference):\n"
                    "        assert cond_frames.shape[-2] % 32 == 0 and cond_frames.shape[-1] % 32 == 0\n"
                    "        self.ph = cond_frames.shape[-2] // 16\n"
                    "        self.pw = cond_frames.shape[-1] // 16\n"
                    "        x_norm, self.stats = preprocess_cond(cond_frames)\n"
                    "        f0_n, f1_n = x_norm.chunk(2, dim=0)\n"
                    "        self.cond_norm_avg = 0.5 * (f0_n + f1_n)\n"
                    "        self.seen_timesteps.append(float(denoise_timestep[0].item()))\n"
                    "        self.last_difference = difference.detach().clone()\n"
                    "        self.last_cond_shape = tuple(cond_frames.shape)\n"
                    "        pos = get_pos_embedding(self.ph, self.pw, 2, self.dim).to(query_latents.device)\n"
                    "        cond_vec = (self.t_emb(denoise_timestep) + self.diff_emb(difference)).unsqueeze(1)\n"
                    "        h = self.proj_in(query_latents) + pos + cond_vec\n"
                    "        h = h + self.attn(h)\n"
                    "        return 0.05 * self.proj_out(h)\n"
                    "    def decode(self, query_latents):\n"
                    "        b = query_latents.shape[0]\n"
                    "        qh, qw = self.ph // 2, self.pw // 2\n"
                    "        delta = self.dec_proj(query_latents).reshape(b, qh, qw, self.out_dim).permute(0, 3, 1, 2)\n"
                    "        delta_up = F.interpolate(delta, size=(self.ph * 16, self.pw * 16), mode='bilinear', align_corners=False)\n"
                    "        recon_norm = self.cond_norm_avg + 0.02 * delta_up\n"
                    "        return recon_norm * self.stats[1] + self.stats[0]\n"
                )

            yaml_cfg_path = os.path.join(repo_dir, "configs", "eval_eden.yaml")
            yaml_cfg = {
                "model_name": "EDEN",
                "mixed_precision": "no",
                "pretrained_eden_path": "checkpoints/eden.pt",
                "cos_sim_mean": 0.990539,
                "cos_sim_std": 0.0608093,
                "vae_scaler": 0.179437,
                "vae_shift": 0.770202,
                "model_args": {
                    "in_dim": 3,
                    "out_dim": 3,
                    "patch_size": 16,
                    "latent_dim": 8,
                    "hidden_dim": 32,
                    "num_heads": 4,
                    "mlp_ratio": 4.0,
                    "dit_depth": 1,
                    "decoder_depth": 1,
                    "qkv_bias": False,
                    "attn_drop_rate": 0.0,
                    "proj_drop_rate": 0.0,
                    "use_xformers": True,
                    "add_attn_decoder": True,
                    "add_attn_type": "temporal_attn",
                },
                "global_seed": 0,
            }
            with open(yaml_cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_cfg, f)

            # Instantiate the mock model once via `_import_eden_repo_modules` to save a real `eden.pt`
            from examples.wanvideo.vfi.benchmark.adapters.eden_adapter import _import_eden_repo_modules

            MockEDENCls = _import_eden_repo_modules(repo_dir)
            torch.manual_seed(123)
            init_model = MockEDENCls(**yaml_cfg["model_args"])
            ckpt_file = os.path.join(repo_dir, "checkpoints", "eden.pt")
            # Include `argparse.Namespace` so PyTorch 2.6+ `weights_only=False` compatibility is exercised
            torch.save({"eden": init_model.state_dict(), "args": argparse.Namespace(tag="v1")}, ckpt_file)
            bad_dit_ckpt = os.path.join(repo_dir, "checkpoints", "eden_dit_only.pt")
            torch.save({"eden_dit": init_model.state_dict()}, bad_dit_ckpt)

            # 4) Build manifests covering 3f 2x (odd native 77x53), 33f 4x, 33f 16x, and 65f 4x
            def _make_manifest(name: str, num_frames: int, factor: int, width: int, height: int) -> str:
                fdir = os.path.join(tmp, f"frames_{name}")
                os.makedirs(fdir, exist_ok=True)
                paths = []
                for idx, im in enumerate(_make_moving_square_frames(num_frames, width=width, height=height)):
                    p = os.path.join(fdir, f"{idx:04d}.png")
                    im.save(p)
                    paths.append(p)
                kpos, ipos = build_uniform_positions(num_frames, factor)
                task = BenchmarkClipTask(
                    clip_id=f"clip_{name}",
                    dataset="mock",
                    subset=name,
                    interp_factor=factor,
                    num_frames=num_frames,
                    keyframe_positions=kpos,
                    interp_positions=ipos,
                    gt_frame_paths=paths,
                )
                m = BenchmarkManifest(name=name, dataset="mock", subset=name, interp_factor=factor, clips=[task])
                return m.save(os.path.join(tmp, f"{name}.json"))

            m_3_2x = _make_manifest("snu_3f_2x", 3, 2, width=77, height=53)
            m_33_4x = _make_manifest("xtest_33f_4x", 33, 4, width=96, height=64)
            m_33_16x = _make_manifest("xtest_33f_16x", 33, 16, width=96, height=64)
            m_65_4x = _make_manifest("davis_65f_4x", 65, 4, width=96, height=64)

            parser = EDENAdapter.build_arg_parser()

            # 5) Fail-fast on training-stage `eden_dit` checkpoint
            with self.assertRaises(ValueError) as bad_ckpt_err:
                EDENAdapter(
                    parser.parse_args(
                        [
                            "--offline",
                            "--manifest", m_3_2x,
                            "--output_dir", os.path.join(tmp, "out_bad"),
                            "--repo_dir", repo_dir,
                            "--ckpt_path", bad_dit_ckpt,
                            "--device", "cpu",
                        ]
                    )
                )
            self.assertIn("eden_dit", str(bad_ckpt_err.exception))

            # 6) Run `3f 2x` on odd `77x53` with `sdpa` (auto on CPU) and verify unpadded difference + [0.0, 0.75] schedule
            out_2x_sdpa = os.path.join(tmp, "out_2x_sdpa")
            adapter_sdpa = EDENAdapter(
                parser.parse_args(
                    [
                        "--offline",
                        "--manifest", m_3_2x,
                        "--output_dir", out_2x_sdpa,
                        "--repo_dir", repo_dir,
                        "--ckpt_path", ckpt_file,
                        "--spatial_protocol", "native_pad",
                        "--warmup_runs", "0",
                        "--save_preview_videos", "0",
                        "--device", "cpu",
                    ]
                )
            )
            self.assertEqual(adapter_sdpa.resolved_attn_backend, "sdpa")
            self.assertEqual(adapter_sdpa.timesteps, [0.0, 0.75, 1.0])
            adapter_sdpa.run()

            # Check exact unpadded `difference`, padded cond shape `(2, 3, 64, 96)`, and `[0.0, 0.75]` timesteps
            self.assertEqual(adapter_sdpa.model.seen_timesteps, [0.0, 0.75])
            self.assertEqual(adapter_sdpa.model.last_cond_shape, (2, 3, 64, 96))
            m_2x_obj = BenchmarkManifest.load(m_3_2x)
            f0_raw = torch.from_numpy(np.asarray(Image.open(m_2x_obj.clips[0].gt_frame_paths[0]).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            f1_raw = torch.from_numpy(np.asarray(Image.open(m_2x_obj.clips[0].gt_frame_paths[2]).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            expected_diff = ((torch.mean(torch.cosine_similarity(f0_raw, f1_raw), dim=[1, 2]) - 0.990539) / 0.0608093).unsqueeze(1)
            self.assertTrue(torch.allclose(adapter_sdpa.model.last_difference, expected_diff, atol=1e-6))

            preds_2x_sdpa = load_prediction_frames_png(out_2x_sdpa, "clip_snu_3f_2x", 3)
            self.assertEqual(preds_2x_sdpa[1].size, (77, 53))
            with open(os.path.join(out_2x_sdpa, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                eff_2x = json.load(f)
            self.assertEqual(eff_2x["per_clip"][0]["total_nfe"], 2)

            # 7) Verify `sdpa` vs `math` attention numerical equivalence + per-clip deterministic seeding
            out_2x_math = os.path.join(tmp, "out_2x_math")
            adapter_math = EDENAdapter(
                parser.parse_args(
                    [
                        "--offline",
                        "--manifest", m_3_2x,
                        "--output_dir", out_2x_math,
                        "--repo_dir", repo_dir,
                        "--ckpt_path", ckpt_file,
                        "--attn_backend", "math",
                        "--spatial_protocol", "native_pad",
                        "--warmup_runs", "0",
                        "--save_preview_videos", "0",
                        "--device", "cpu",
                    ]
                )
            )
            self.assertEqual(adapter_math.resolved_attn_backend, "math")
            torch.manual_seed(0)
            t_sdpa, nfe_s = run_eden_pair_2x(f0_raw, f1_raw, adapter_sdpa.model, [0.0, 0.75, 1.0], latent_dim=8)
            torch.manual_seed(0)
            t_math, nfe_m = run_eden_pair_2x(f0_raw, f1_raw, adapter_math.model, [0.0, 0.75, 1.0], latent_dim=8)
            self.assertEqual((nfe_s, nfe_m), (2, 2))
            self.assertTrue(torch.allclose(t_sdpa, t_math, atol=1e-5))

            adapter_math.run()
            preds_2x_math = load_prediction_frames_png(out_2x_math, "clip_snu_3f_2x", 3)
            for pa, pb in zip(preds_2x_sdpa, preds_2x_math):
                self.assertLessEqual(int(np.abs(np.asarray(pa, dtype=np.int16) - np.asarray(pb, dtype=np.int16)).max()), 1)

            # 8) Verify directory `--ckpt_path`, auto-discovered `--ckpt_path`, and exact NFE on 4x / 16x / 65f
            for m_path, ckpt_arg, extra_flags, expected_nfe, expected_len in (
                (m_33_4x, os.path.join(repo_dir, "checkpoints"), [], 48, 33),
                (m_33_16x, None, [], 60, 33),
                (m_65_4x, ckpt_file, ["--timesteps", "0.0,0.5,1.0"], 96, 65),
            ):
                out_case = os.path.join(tmp, f"out_case_{expected_nfe}")
                cli = [
                    "--offline",
                    "--manifest", m_path,
                    "--output_dir", out_case,
                    "--repo_dir", repo_dir,
                    "--spatial_protocol", "native_pad",
                    "--warmup_runs", "0",
                    "--save_preview_videos", "0",
                    "--device", "cpu",
                ]
                if ckpt_arg is not None:
                    cli.extend(["--ckpt_path", ckpt_arg])
                cli.extend(extra_flags)
                EDENAdapter(parser.parse_args(cli)).run()
                with open(os.path.join(out_case, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                    eff_case = json.load(f)
                self.assertEqual(eff_case["per_clip"][0]["total_nfe"], expected_nfe)
                self.assertEqual(eff_case["per_clip"][0]["num_output_frames"], expected_len)

            # 9) End-to-end integration with `evaluate_benchmark.py` and `export_leaderboard.py`
            eval_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "evaluate_benchmark.py")
            lb_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "export_leaderboard.py")
            subprocess.run(
                [
                    sys.executable, eval_py, "--offline",
                    "--manifest", m_3_2x,
                    "--pred_dirs", out_2x_sdpa,
                    "--spatial_protocol", "native_pad",
                    "--metrics", "psnr,ssim,boundary_jump",
                    "--device", "cpu",
                ],
                check=True,
            )
            with open(os.path.join(out_2x_sdpa, "eval_summary.json"), "r", encoding="utf-8") as f:
                ev_eden = json.load(f)
            self.assertEqual(ev_eden["num_valid_clips"], 1)
            self.assertTrue(np.isfinite(ev_eden["headline_metrics"]["psnr_interpolated"]))
            lb_dir = os.path.join(tmp, "lb_eden")
            subprocess.run(
                [sys.executable, lb_py, "--search_dirs", out_2x_sdpa, "--output_dir", lb_dir],
                check=True,
            )
            with open(os.path.join(lb_dir, "leaderboard.md"), "r", encoding="utf-8") as f:
                lb_md = f.read()
            self.assertIn("`eden`", lb_md)

            # 10) `--skip_existing` passes with matching config, fails fast on timesteps / attn_backend / YAML / ckpt swap
            base_resume_cli = [
                "--offline",
                "--manifest", m_3_2x,
                "--output_dir", out_2x_sdpa,
                "--repo_dir", repo_dir,
                "--ckpt_path", ckpt_file,
                "--spatial_protocol", "native_pad",
                "--warmup_runs", "0",
                "--save_preview_videos", "0",
                "--skip_existing",
                "--device", "cpu",
            ]
            EDENAdapter(parser.parse_args(base_resume_cli)).run()

            with self.assertRaises(RuntimeError) as cm_ts:
                EDENAdapter(parser.parse_args(base_resume_cli + ["--timesteps", "0.0,0.5,1.0"])).run()
            self.assertIn("resolved_timesteps", str(cm_ts.exception))

            with self.assertRaises(RuntimeError) as cm_ab:
                EDENAdapter(parser.parse_args(base_resume_cli + ["--attn_backend", "math"])).run()
            self.assertIn("resolved_eden_params", str(cm_ab.exception))

            # Modify YAML `vae_scaler` -> caught by `resolved_config_fp` / `resolved_eden_params`
            yaml_cfg["vae_scaler"] = 0.200000
            with open(yaml_cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_cfg, f)
            with self.assertRaises(RuntimeError) as cm_yaml:
                EDENAdapter(parser.parse_args(base_resume_cli)).run()
            self.assertTrue(
                ("resolved_config_fp" in str(cm_yaml.exception)) or ("resolved_eden_params" in str(cm_yaml.exception))
            )

            # Restore YAML, overwrite `eden.pt` with different size -> caught by `resolved_ckpt_fp`
            yaml_cfg["vae_scaler"] = 0.179437
            with open(yaml_cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_cfg, f)
            torch.save({"eden": init_model.state_dict(), "extra_pad": list(range(128))}, ckpt_file)
            with self.assertRaises(RuntimeError) as cm_ckpt:
                EDENAdapter(parser.parse_args(base_resume_cli)).run()
            self.assertIn("resolved_ckpt_fp", str(cm_ckpt.exception))

    def test_20_compare_benchmarks_discovery_interactive_and_cli(self):
        import shutil
        from PIL import ImageDraw
        from examples.wanvideo.vfi.benchmark.compare_benchmarks import (
            audit_selected_methods,
            discover_comparable_methods,
            parse_args as parse_compare_args,
            parse_selection_expr,
            resolve_manifest_for_group,
            run_from_args as run_compare_from_args,
            sort_candidates,
        )
        from examples.wanvideo.vfi.benchmark.render_previews import (
            _annotate_panel,
            _load_label_font,
            _measure_text_width,
            _truncate_label_to_width,
        )

        # 0) Unit checks for selection parser and long-label middle truncation
        self.assertEqual(parse_selection_expr("3,1,4-5,1", 6), [2, 0, 3, 4])
        self.assertEqual(parse_selection_expr("all", 3), [0, 1, 2])
        with self.assertRaises(ValueError):
            parse_selection_expr("0", 3)
        with self.assertRaises(ValueError):
            parse_selection_expr("2-9", 5)

        long_tag = "wan2.2_5b_main100k_lr1e5_framewise_token_step12500_zs_asym_nocache_extra"
        tiny_panel = Image.new("RGB", (160, 96), color=(40, 50, 60))
        annotated = _annotate_panel(tiny_panel, title=long_tag, badge="F0000 [INTERP]", header_height=32)
        self.assertEqual(annotated.size, (160, 128))
        probe_draw = ImageDraw.Draw(tiny_panel)
        probe_font = _load_label_font(18)
        trunc = _truncate_label_to_width(probe_draw, long_tag, probe_font, max_width=80)
        self.assertIn("...", trunc)
        self.assertLessEqual(_measure_text_width(probe_draw, trunc, probe_font), 80)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Create synthetic 2-clip dataset & renamed manifest JSON (forces hash-based auto-matching)
            seq_root = os.path.join(tmp, "xtest_mock", "test")
            for name in ("TEST01", "TEST02"):
                sdir = os.path.join(seq_root, name)
                os.makedirs(sdir, exist_ok=True)
                for idx, im in enumerate(_make_moving_square_frames(17, width=150, height=90)):
                    im.save(os.path.join(sdir, f"{idx:04d}.png"))

            manifest_dir = os.path.join(tmp, "vfi_manifests")
            raw_m_path = build_xtest_manifests(
                os.path.join(tmp, "xtest_mock"), manifest_dir, interp_factors=[4], clip_length=17
            )[0]
            renamed_m_path = os.path.join(manifest_dir, "custom_renamed_manifest.json")
            os.replace(raw_m_path, renamed_m_path)

            bench_root = os.path.join(tmp, "vfi_benchmarks")
            m_bench_root = os.path.join(bench_root, "xtest_17f_4x")
            proto_480_dir = os.path.join(m_bench_root, "resize_crop_480p")
            proto_nat_dir = os.path.join(m_bench_root, "native_pad")

            infer_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "run_benchmark_infer.py")
            eval_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "evaluate_benchmark.py")
            compare_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "compare_benchmarks.py")

            # Generate realistic runs: linear & nearest (160x96), conflict_size (96x64), and native_pad linear
            run_specs = [
                (os.path.join(proto_480_dir, "linear"), "linear", "linear", "resize_crop_480p", 96, 160, True),
                (os.path.join(proto_480_dir, "nearest"), "nearest", "nearest", "resize_crop_480p", 96, 160, True),
                (os.path.join(proto_480_dir, "conflict_size"), "linear", "conflict_size", "resize_crop_480p", 64, 96, False),
                (os.path.join(proto_nat_dir, "linear"), "linear", "linear", "native_pad", 96, 160, True),
            ]
            for out_dir, method, tag, proto, h, w, do_eval in run_specs:
                subprocess.run(
                    [
                        sys.executable, infer_py, "--offline",
                        "--manifest", renamed_m_path,
                        "--output_dir", out_dir,
                        "--method", method,
                        "--method_tag", tag,
                        "--spatial_protocol", proto,
                        "--height", str(h), "--width", str(w),
                        "--save_preview_videos", "0",
                        "--device", "cpu",
                    ],
                    check=True,
                )
                if do_eval:
                    subprocess.run(
                        [
                            sys.executable, eval_py, "--offline",
                            "--manifest", renamed_m_path,
                            "--pred_dirs", out_dir,
                            "--spatial_protocol", proto,
                            "--height", str(h), "--width", str(w),
                            "--metrics", "psnr,ssim,boundary_jump",
                            "--device", "cpu",
                        ],
                        check=True,
                    )

            # Create an eval-only method (no predictions/) with elevated PSNR for metric sort check
            eval_only_dir = os.path.join(proto_480_dir, "eval_only_top_psnr")
            os.makedirs(eval_only_dir, exist_ok=True)
            with open(os.path.join(proto_480_dir, "linear", "eval_summary.json"), "r", encoding="utf-8") as f:
                ev_copy = json.load(f)
            ev_copy["method_tag"] = "eval_only_top_psnr"
            ev_copy["headline_metrics"]["psnr_interpolated"] = 42.50
            with open(os.path.join(eval_only_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
                json.dump(ev_copy, f, indent=2)

            # Create a pred-only method (no eval_summary.json) missing TEST02 predictions
            pred_only_dir = os.path.join(proto_480_dir, "pred_only_partial")
            shutil.copytree(os.path.join(proto_480_dir, "linear", "predictions"), os.path.join(pred_only_dir, "predictions"))
            shutil.copy2(os.path.join(proto_480_dir, "linear", "run_meta.json"), os.path.join(pred_only_dir, "run_meta.json"))
            with open(os.path.join(pred_only_dir, "run_meta.json"), "r", encoding="utf-8") as f:
                rm_p = json.load(f)
            rm_p["method_tag"] = "pred_only_partial"
            with open(os.path.join(pred_only_dir, "run_meta.json"), "w", encoding="utf-8") as f:
                json.dump(rm_p, f, indent=2)
            shutil.rmtree(os.path.join(pred_only_dir, "predictions", "TEST02_17f_4x"))

            # Sentinel main leaderboard + pre-existing comparisons dir (must remain untouched & ignored)
            main_lb_dir = os.path.join(m_bench_root, "leaderboards")
            os.makedirs(main_lb_dir, exist_ok=True)
            main_lb_sentinel = os.path.join(main_lb_dir, "leaderboard.md")
            with open(main_lb_sentinel, "w", encoding="utf-8") as f:
                f.write("SENTINEL_MAIN_LEADERBOARD\n")
            old_cmp_dir = os.path.join(m_bench_root, "comparisons", "old_cmp")
            os.makedirs(old_cmp_dir, exist_ok=True)
            with open(os.path.join(old_cmp_dir, "compare_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"action": "leaderboard"}, f)

            # 2) Verify discovery & hash-based manifest resolution
            groups = discover_comparable_methods([bench_root])
            self.assertEqual(len(groups), 2)
            by_proto = {g.spatial_protocol: g for g in groups}
            self.assertIn("native_pad", by_proto)
            self.assertIn("resize_crop_480p", by_proto)
            g_nat = by_proto["native_pad"]
            g_480 = by_proto["resize_crop_480p"]
            self.assertEqual(len(g_nat.candidates), 1)
            self.assertEqual(len(g_480.candidates), 5)
            self.assertEqual(g_480.eval_count, 3)  # linear, nearest, eval_only_top_psnr
            self.assertEqual(g_480.pred_count, 4)  # linear, nearest, conflict_size, pred_only_partial

            m_path, m_obj, m_note, m_warns = resolve_manifest_for_group(
                g_480, manifest_dirs=[manifest_dir], search_dirs=[bench_root]
            )
            self.assertEqual(os.path.abspath(m_path), os.path.abspath(renamed_m_path))
            self.assertEqual(m_note, "exact (name+hash)")
            self.assertEqual(m_warns, [])
            self.assertEqual(len(m_obj.clips), 2)

            # 3) Verify audit: partial common clips, size conflict, and clean auto-resolved 160x96 size
            c_by_tag = {c.method_tag: c for c in g_480.candidates}
            audit_partial = audit_selected_methods([c_by_tag["linear"], c_by_tag["pred_only_partial"]], manifest=m_obj)
            self.assertEqual([t.clip_id for t in audit_partial.common_clips], ["TEST01_17f_4x"])
            self.assertIn("pred_only_partial", audit_partial.missing_by_method)
            self.assertEqual(audit_partial.missing_by_method["pred_only_partial"], ["TEST02_17f_4x"])

            audit_conflict = audit_selected_methods([c_by_tag["linear"], c_by_tag["conflict_size"]], manifest=m_obj)
            self.assertTrue(audit_conflict.size_conflict)

            audit_clean = audit_selected_methods([c_by_tag["linear"], c_by_tag["nearest"]], manifest=m_obj)
            self.assertFalse(audit_clean.size_conflict)
            self.assertEqual(audit_clean.resolved_size, (160, 96))
            self.assertEqual(len(audit_clean.common_clips), 2)

            # Non-interactive CLI must reject size conflict unless `--allow_mismatch` is passed
            with self.assertRaises(ValueError) as cm_conf:
                run_compare_from_args(
                    parse_compare_args(
                        [
                            "--search_dirs", bench_root,
                            "--manifest_dirs", manifest_dir,
                            "--group", "xtest_17f_4x:resize_crop_480p",
                            "--methods", "linear", "conflict_size",
                            "--action", "preview",
                        ]
                    )
                )
            self.assertIn("Consistency check failed", str(cm_conf.exception))

            # 4) Subprocess CLI `--list` check
            list_proc = subprocess.run(
                [sys.executable, compare_py, "--search_dirs", bench_root, "--manifest_dirs", manifest_dir, "--list"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertIn("xtest_17f_4x", list_proc.stdout)
            self.assertIn("eval_only_top_psnr", list_proc.stdout)
            self.assertIn("exact (name+hash)", list_proc.stdout)

            # 5) Non-interactive CLI: `--action leaderboard` preserves selection order & isolates output
            res_lb = run_compare_from_args(
                parse_compare_args(
                    [
                        "--search_dirs", bench_root,
                        "--manifest_dirs", manifest_dir,
                        "--group", "xtest_17f_4x:resize_crop_480p",
                        "--methods", "nearest", "linear",
                        "--action", "leaderboard",
                        "--compare_name", "sel_order_test",
                        "--sort_by", "selection",
                    ]
                )
            )
            expected_lb_dir = os.path.join(m_bench_root, "comparisons", "sel_order_test")
            self.assertEqual(os.path.abspath(res_lb["output_dir"]), os.path.abspath(expected_lb_dir))
            with open(os.path.join(expected_lb_dir, "leaderboard.md"), "r", encoding="utf-8") as f:
                md_sel = f.read()
            self.assertIn("WinRate vs `linear`", md_sel)
            self.assertLess(md_sel.index("| `nearest`"), md_sel.index("| `linear`"))
            with open(main_lb_sentinel, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), "SENTINEL_MAIN_LEADERBOARD\n")

            # Verify `--sort_by psnr --reference_method none` places `eval_only_top_psnr` first without WinRate col
            res_psnr = run_compare_from_args(
                parse_compare_args(
                    [
                        "--search_dirs", bench_root,
                        "--manifest_dirs", manifest_dir,
                        "--group", "xtest_17f_4x:resize_crop_480p",
                        "--methods", "nearest", "linear", "eval_only_top_psnr",
                        "--action", "leaderboard",
                        "--compare_name", "psnr_sort_test",
                        "--sort_by", "psnr",
                        "--reference_method", "none",
                    ]
                )
            )
            with open(os.path.join(res_psnr["output_dir"], "leaderboard.md"), "r", encoding="utf-8") as f:
                md_psnr = f.read()
            self.assertNotIn("WinRate vs", md_psnr)
            self.assertLess(md_psnr.index("| `eval_only_top_psnr`"), md_psnr.index("| `linear`"))

            # 6) Non-interactive CLI: `--action both` renders grid MP4 with auto-resolved 160x96 resolution
            res_both = run_compare_from_args(
                parse_compare_args(
                    [
                        "--search_dirs", bench_root,
                        "--manifest_dirs", manifest_dir,
                        "--group", "xtest_17f_4x:resize_crop_480p",
                        "--methods", "linear", "nearest",
                        "--action", "both",
                        "--compare_name", "cli_both_test",
                        "--clip_ids", "1",
                        "--layout", "grid",
                        "--grid_cols", "2",
                        "--fps", "12",
                    ]
                )
            )
            self.assertEqual(len(res_both["preview_files"]), 1)
            mp4_cli = res_both["preview_files"][0]
            self.assertTrue(os.path.isfile(mp4_cli) and os.path.basename(mp4_cli) == "TEST01_17f_4x_compare.mp4")
            rdr_cli = imageio.get_reader(mp4_cli)
            try:
                f_cli = [fr for fr in rdr_cli]
                self.assertEqual(len(f_cli), 17)
                # 2x2 grid of 160x96 panels with 32px headers -> width=320, height=2*(96+32)=256
                self.assertEqual(f_cli[0].shape[:2], (256, 320))
            finally:
                rdr_cli.close()
            self.assertTrue(os.path.isfile(res_both["compare_meta_path"]))

            # 7) Interactive wizard end-to-end simulation (group select -> filter/sort -> method select ->
            #    action `both` -> view clips `l` -> edit default params -> Enter confirm)
            # After sorting `g_480.candidates` by `psnr`, find 1-based positions of `linear` and `nearest`:
            psnr_sorted = sort_candidates(g_480.candidates, sort_by="psnr")
            idx_linear = next(i + 1 for i, c in enumerate(psnr_sorted) if c.method_tag == "linear")
            idx_nearest = next(i + 1 for i, c in enumerate(psnr_sorted) if c.method_tag == "nearest")
            interactive_out = os.path.join(tmp, "interactive_out")

            # Editable item numbers for `both` (resize_crop_480p):
            #  1: output_dir, 2: method_tags, 3: reference_method, 4: sort_by,
            #  5: preview_output_dir, 6: clip_ids, 7: max_clips, 8: layout, 9: grid_cols,
            #  10: fps, 11: quality, 12: size, 13: include_low_fps, 14: include_gt, 15: add_labels, 16: skip_existing
            scripted_answers = iter(
                [
                    "2",                               # Select group 2 (`xtest_17f_4x:resize_crop_480p`)
                    "/near",                           # Filter view
                    "/all",                            # Reset filter
                    "s:psnr",                          # Sort by PSNR
                    f"{idx_linear},{idx_nearest}",     # Select linear then nearest
                    "3",                               # Action: both
                    "l",                               # List common clips in parameter confirmation screen
                    "1,2,3,6,8,10",                    # Modify output_dir, method_tags, reference_method, clip_ids, layout, fps
                    interactive_out,                   # new output_dir
                    "LinShort,NearShort",              # new method_tags
                    "2",                               # reference_method -> [2] NearShort
                    "2",                               # clip_ids -> clip #2 (`TEST02_17f_4x`)
                    "row",                             # layout -> row
                    "15",                              # fps -> 15
                    "",                                # Press Enter to confirm and execute!
                ]
            )
            res_int = run_compare_from_args(
                parse_compare_args(["--search_dirs", bench_root, "--manifest_dirs", manifest_dir]),
                input_fn=lambda _prompt: next(scripted_answers),
            )
            self.assertEqual(os.path.abspath(res_int["output_dir"]), os.path.abspath(interactive_out))
            with open(os.path.join(interactive_out, "leaderboard.md"), "r", encoding="utf-8") as f:
                md_int = f.read()
            self.assertIn("`LinShort`", md_int)
            self.assertIn("`NearShort`", md_int)
            self.assertIn("WinRate vs `NearShort`", md_int)

            self.assertEqual(len(res_int["preview_files"]), 1)
            mp4_int = res_int["preview_files"][0]
            self.assertEqual(os.path.basename(mp4_int), "TEST02_17f_4x_compare.mp4")
            rdr_int = imageio.get_reader(mp4_int)
            try:
                f_int = [fr for fr in rdr_int]
                self.assertEqual(len(f_int), 17)
                # Row layout with 4 panels (Low-FPS | LinShort | NearShort | GT) of 160x96 + 32px header -> (128, 640)
                self.assertEqual(f_int[0].shape[:2], (128, 640))
            finally:
                rdr_int.close()

            # 8) Re-running discovery after writing comparisons MUST still return exact 2 groups (5+1 methods)
            groups_after = discover_comparable_methods([bench_root])
            self.assertEqual(len(groups_after), 2)
            by_proto_after = {g.spatial_protocol: g for g in groups_after}
            self.assertEqual(len(by_proto_after["resize_crop_480p"].candidates), 5)
            self.assertEqual(len(by_proto_after["native_pad"].candidates), 1)

    def test_21_bim_vfi_adapter_in_process_costvol_pyr_level_and_resume_guard(self):
        import argparse
        import yaml
        from examples.wanvideo.vfi.benchmark.adapters.bim_vfi_adapter import (
            BiMVFIAdapter,
            _import_bim_repo_modules,
            costvol_pure_torch,
            max_safe_bim_pyr_level,
            parse_bim_pyr_level_arg,
            resolve_bim_pyr_level,
        )
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            BenchmarkClipTask,
            BenchmarkManifest,
            build_uniform_positions,
            load_prediction_frames_png,
        )

        # 1) Exactness of pure-PyTorch `costvol_pure_torch` vs explicit 4-loop reference matching `costvol.py:258-271`
        torch.manual_seed(7)
        t1 = torch.randn((2, 7, 5, 6), dtype=torch.float32)
        t2 = torch.randn((2, 7, 5, 6), dtype=torch.float32)
        # Also exercise non-contiguous strided inputs
        t1_nc = t1.transpose(-1, -2)
        t2_nc = t2.transpose(-1, -2)
        for a, b, k in ((t1, t2, 9), (t1_nc, t2_nc, 5)):
            got = costvol_pure_torch(a, b, kernel_size=k)
            bsz, ch, hh, ww = a.shape
            rad = (k - 1) // 2
            ref = torch.zeros((bsz, k * k, hh, ww), dtype=torch.float32)
            for n in range(bsz):
                for y in range(hh):
                    for x in range(ww):
                        ch_idx = 0
                        for oy in range(y - rad, y + rad + 1):
                            for ox in range(x - rad, x + rad + 1):
                                if 0 <= oy < hh and 0 <= ox < ww:
                                    ref[n, ch_idx, y, x] = (a[n, :, y, x] * b[n, :, oy, ox]).sum()
                                ch_idx += 1
            self.assertEqual(tuple(got.shape), (bsz, k * k, hh, ww))
            self.assertLess(float((got - ref).abs().max().item()), 1e-5)
        # Confirm channel-SUM (not channel-MEAN) on all-ones tensors at center offset (dy=0, dx=0 -> index 40 for k=9)
        ones_a = torch.ones((1, 7, 5, 5), dtype=torch.float32)
        ones_cv = costvol_pure_torch(ones_a, ones_a, kernel_size=9)
        self.assertAlmostEqual(float(ones_cv[0, 40, 2, 2].item()), 7.0, places=5)
        with self.assertRaises(ValueError):
            costvol_pure_torch(t1, t2, kernel_size=4)
        with self.assertRaises(ValueError):
            costvol_pure_torch(t1, t1_nc, kernel_size=9)

        # 2) `resolve_bim_pyr_level` & `max_safe_bim_pyr_level` official mapping + backwarp div-by-zero guard
        self.assertEqual(resolve_bim_pyr_level("auto", 256, 448), 3)
        self.assertEqual(resolve_bim_pyr_level("auto", 480, 832), 5)
        self.assertEqual(resolve_bim_pyr_level("auto", 448, 832), 5)
        self.assertEqual(resolve_bim_pyr_level("auto", 720, 1280), 5)
        self.assertEqual(resolve_bim_pyr_level("auto", 1080, 1920), 6)
        self.assertEqual(resolve_bim_pyr_level("auto", 1920, 1080), 6)
        self.assertEqual(resolve_bim_pyr_level("auto", 2160, 4096), 7)
        self.assertEqual(max_safe_bim_pyr_level(16, 24), 2)
        self.assertEqual(resolve_bim_pyr_level("auto", 16, 24), 2)
        self.assertEqual(max_safe_bim_pyr_level(53, 77), 4)
        self.assertEqual(resolve_bim_pyr_level("auto", 53, 77), 3)
        with self.assertRaises(ValueError) as cm_deep:
            resolve_bim_pyr_level(5, 53, 77)
        self.assertIn("backwarp", str(cm_deep.exception))
        for bad_pyr in ("0", "-1", "abc"):
            with self.assertRaises(ValueError):
                parse_bim_pyr_level_arg(bad_pyr)

        with tempfile.TemporaryDirectory() as tmp:
            # 3) Build faithful mock BiM-VFI repo where `modules/__init__.py`, `base_model.py`, and `costvol.py`
            #    deliberately fail if imported (simulating missing `wandb`/`pyiqa`/`basicsr`/`cupy`).
            repo_dir = os.path.join(tmp, "BiM-VFI")
            os.makedirs(os.path.join(repo_dir, "modules", "components", "bim_vfi"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "modules", "models"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "utils"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "cfgs"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "pretrained"), exist_ok=True)

            with open(os.path.join(repo_dir, "modules", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("import nonexistent_wandb_pyiqa_must_not_be_imported\n")
            with open(os.path.join(repo_dir, "modules", "models", "base_model.py"), "w", encoding="utf-8") as f:
                f.write("import nonexistent_basicsr_must_not_be_imported\n")
            with open(os.path.join(repo_dir, "modules", "components", "components.py"), "w", encoding="utf-8") as f:
                f.write(
                    "components = {}\n"
                    "def register(name):\n"
                    "    def decorator(cls):\n"
                    "        components[name] = cls\n"
                    "        return cls\n"
                    "    return decorator\n"
                    "def make_components(spec, args=None):\n"
                    "    return components[spec['name']](**spec.get('args', {}))\n"
                )
            with open(os.path.join(repo_dir, "utils", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("import nonexistent_utils_init_must_not_be_imported\n")
            with open(os.path.join(repo_dir, "utils", "padder.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch.nn.functional as F\n"
                    "class InputPadder:\n"
                    "    def __init__(self, dims, divisor=16):\n"
                    "        self.ht, self.wd = dims[-2:]\n"
                    "        pad_ht = (((self.ht // divisor) + 1) * divisor - self.ht) % divisor\n"
                    "        pad_wd = (((self.wd // divisor) + 1) * divisor - self.wd) % divisor\n"
                    "        self._pad = [0, pad_wd, 0, pad_ht]\n"
                    "    def pad(self, *inputs):\n"
                    "        if len(inputs) == 1:\n"
                    "            return F.pad(inputs[0], self._pad, mode='constant')\n"
                    "        return [F.pad(x, self._pad, mode='constant') for x in inputs]\n"
                    "    def unpad(self, *inputs):\n"
                    "        if len(inputs) == 1:\n"
                    "            return self._unpad(inputs[0])\n"
                    "        return [self._unpad(x) for x in inputs]\n"
                    "    def _unpad(self, x):\n"
                    "        ht, wd = x.shape[-2:]\n"
                    "        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]\n"
                    "        return x[..., c[0]:c[1], c[2]:c[3]]\n"
                )
            with open(os.path.join(repo_dir, "modules", "components", "bim_vfi", "costvol.py"), "w", encoding="utf-8") as f:
                f.write("import nonexistent_cupy_must_not_be_imported\n")
            with open(os.path.join(repo_dir, "modules", "components", "bim_vfi", "backwarp.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "objBackwarpcache = {}\n"
                    "def backwarp(tenIn, tenFlow, mode='bilinear'):\n"
                    "    key = f'grid_{tenFlow.shape[2]}_{tenFlow.shape[3]}'\n"
                    "    objBackwarpcache[key] = tenFlow.new_zeros((1, 2, tenFlow.shape[2], tenFlow.shape[3]))\n"
                    "    return tenIn\n"
                )
            with open(os.path.join(repo_dir, "modules", "components", "bim_vfi", "bim_vfi.py"), "w", encoding="utf-8") as f:
                f.write(
                    "import torch\n"
                    "import torch.nn as nn\n"
                    "import torch.nn.functional as F\n"
                    "from .backwarp import backwarp\n"
                    "from .costvol import costvol_func\n"
                    "from ..components import register\n"
                    "from utils.padder import InputPadder\n"
                    "\n"
                    "@register('bim_vfi')\n"
                    "class BiMVFI(nn.Module):\n"
                    "    def __init__(self, pyr_level=3, feat_channels=32, **kwargs):\n"
                    "        super().__init__()\n"
                    "        self.pyr_level = pyr_level\n"
                    "        self.feat_channels = feat_channels\n"
                    "        self.enc = nn.Conv2d(3, feat_channels, 3, padding=1)\n"
                    "        self.head = nn.Conv2d(81, 3, 1)\n"
                    "        self.seen_input_shapes = []\n"
                    "        self.seen_pyr_levels = []\n"
                    "        self.seen_time_steps = []\n"
                    "        self.seen_run_with_gt = []\n"
                    "        self.last_padded_shape = None\n"
                    "        self.last_costvol_shape = None\n"
                    "    def forward(self, img0, img1, time_step, pyr_level=None, imgt=None, run_with_gt=False, **kwargs):\n"
                    "        if pyr_level is None:\n"
                    "            pyr_level = self.pyr_level\n"
                    "        self.seen_input_shapes.append(tuple(img0.shape))\n"
                    "        self.seen_pyr_levels.append(int(pyr_level))\n"
                    "        self.seen_time_steps.append(round(float(time_step.reshape(-1)[0].item()), 6))\n"
                    "        self.seen_run_with_gt.append(bool(run_with_gt))\n"
                    "        assert not run_with_gt and imgt is None\n"
                    "        padder = InputPadder(img0.shape, divisor=int(2 ** (pyr_level + 1)))\n"
                    "        i0_p, i1_p = padder.pad(img0, img1)\n"
                    "        self.last_padded_shape = tuple(i0_p.shape)\n"
                    "        # Coarsest C2 grid check: H_c2 = H_pad / 2^(pyr_level+1) >= 2\n"
                    "        h_c2 = i0_p.shape[-2] // (2 ** (pyr_level + 1))\n"
                    "        w_c2 = i0_p.shape[-1] // (2 ** (pyr_level + 1))\n"
                    "        assert h_c2 >= 2 and w_c2 >= 2\n"
                    "        f0 = F.adaptive_avg_pool2d(self.enc(i0_p), (h_c2, w_c2))\n"
                    "        f1 = F.adaptive_avg_pool2d(self.enc(i1_p), (h_c2, w_c2))\n"
                    "        _ = backwarp(f0, f0.new_zeros((f0.shape[0], 2, h_c2, w_c2)))\n"
                    "        vol = costvol_func.apply(f0, f1, 9)\n"
                    "        self.last_costvol_shape = tuple(vol.shape)\n"
                    "        res = F.interpolate(self.head(vol), size=i0_p.shape[-2:], mode='bilinear', align_corners=False)\n"
                    "        t = time_step.to(device=i0_p.device, dtype=i0_p.dtype)\n"
                    "        pred_pad = (1.0 - t) * i0_p + t * i1_p + 0.001 * torch.tanh(res)\n"
                    "        return {'imgt_pred': padder.unpad(pred_pad.contiguous())}\n"
                )

            yaml_cfg_path = os.path.join(repo_dir, "cfgs", "bim_vfi_benchmark.yaml")
            yaml_cfg = {
                "exp_name": "original",
                "mode": "benchmark",
                "resume": "pretrained/bim_vfi.pth",
                "model": {
                    "name": "bim_vfi",
                    "args": {"pyr_level": 3, "feat_channels": 16},
                },
                "seed": 1234,
            }
            with open(yaml_cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_cfg, f)

            MockBiMCls, _ = _import_bim_repo_modules(repo_dir, costvol_backend="torch")
            torch.manual_seed(99)
            init_model = MockBiMCls(pyr_level=3, feat_channels=16)
            ckpt_file = os.path.join(repo_dir, "pretrained", "bim_vfi.pth")
            # Wrap with DDP `module.` prefix + non-tensor Namespace to test prefix stripping & PyTorch 2.6+ compat
            ddp_sd = {f"module.{k}": v for k, v in init_model.state_dict().items()}
            torch.save(
                {"epoch": 400, "iteration": 12345, "model": ddp_sd, "meta": argparse.Namespace(tag="v1")},
                ckpt_file,
            )

            # 4) Build manifests covering 3f 2x (odd native 77x53), 33f 4x, 33f 16x, and 65f 4x
            def _make_manifest(name: str, num_frames: int, factor: int, width: int, height: int) -> str:
                fdir = os.path.join(tmp, f"frames_{name}")
                os.makedirs(fdir, exist_ok=True)
                paths = []
                for idx, im in enumerate(_make_moving_square_frames(num_frames, width=width, height=height)):
                    p = os.path.join(fdir, f"{idx:04d}.png")
                    im.save(p)
                    paths.append(p)
                kpos, ipos = build_uniform_positions(num_frames, factor)
                task = BenchmarkClipTask(
                    clip_id=f"clip_{name}",
                    dataset="mock",
                    subset=name,
                    interp_factor=factor,
                    num_frames=num_frames,
                    keyframe_positions=kpos,
                    interp_positions=ipos,
                    gt_frame_paths=paths,
                )
                m = BenchmarkManifest(name=name, dataset="mock", subset=name, interp_factor=factor, clips=[task])
                return m.save(os.path.join(tmp, f"{name}.json"))

            m_3_2x = _make_manifest("snu_3f_2x", 3, 2, width=77, height=53)
            m_33_4x = _make_manifest("xtest_33f_4x", 33, 4, width=96, height=64)
            m_33_16x = _make_manifest("xtest_33f_16x", 33, 16, width=96, height=64)
            m_65_4x = _make_manifest("davis_65f_4x", 65, 4, width=96, height=64)

            parser = BiMVFIAdapter.build_arg_parser()

            # 5) Run `3f 2x` on odd `77x53` (native_pad) -> verify unpadded input (no double padding!), pyr_level=3, NFE=1
            out_2x = os.path.join(tmp, "out_bim_2x")
            adapter_2x = BiMVFIAdapter(
                parser.parse_args(
                    [
                        "--offline",
                        "--manifest", m_3_2x,
                        "--output_dir", out_2x,
                        "--repo_dir", repo_dir,
                        "--ckpt_path", ckpt_file,
                        "--spatial_protocol", "native_pad",
                        "--warmup_runs", "0",
                        "--save_preview_videos", "0",
                        "--device", "cpu",
                    ]
                )
            )
            self.assertEqual(adapter_2x.resolved_costvol_backend, "torch")
            self.assertEqual(adapter_2x.feat_channels, 16)
            self.assertEqual(adapter_2x.pyr_level_spec, "auto")
            adapter_2x.run()

            self.assertEqual(adapter_2x.model.seen_input_shapes, [(1, 3, 53, 77)])
            self.assertEqual(adapter_2x.model.seen_pyr_levels, [3])
            self.assertEqual(adapter_2x.model.seen_time_steps, [0.5])
            self.assertEqual(adapter_2x.model.seen_run_with_gt, [False])
            self.assertEqual(adapter_2x.model.last_padded_shape, (1, 3, 64, 80))
            self.assertEqual(adapter_2x.model.last_costvol_shape, (1, 81, 4, 5))

            preds_2x = load_prediction_frames_png(out_2x, "clip_snu_3f_2x", 3)
            self.assertEqual(preds_2x[1].size, (77, 53))
            with open(os.path.join(out_2x, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                eff_2x = json.load(f)
            self.assertEqual(eff_2x["per_clip"][0]["total_nfe"], 1)

            # 6) Verify directory `--ckpt_path`, auto-discovered `--ckpt_path`, explicit `--pyr_level 4`, and exact NFE
            for m_path, ckpt_arg, extra_flags, expected_nfe, expected_len, expected_pyr in (
                (m_33_4x, os.path.join(repo_dir, "pretrained"), [], 24, 33, 3),
                (m_33_16x, None, [], 30, 33, 3),
                (m_65_4x, ckpt_file, ["--pyr_level", "4"], 48, 65, 4),
            ):
                out_case = os.path.join(tmp, f"out_bim_case_{expected_nfe}")
                cli = [
                    "--offline",
                    "--manifest", m_path,
                    "--output_dir", out_case,
                    "--repo_dir", repo_dir,
                    "--spatial_protocol", "native_pad",
                    "--warmup_runs", "0",
                    "--save_preview_videos", "0",
                    "--device", "cpu",
                ]
                if ckpt_arg is not None:
                    cli.extend(["--ckpt_path", ckpt_arg])
                cli.extend(extra_flags)
                adp = BiMVFIAdapter(parser.parse_args(cli))
                adp.run()
                self.assertTrue(all(p == expected_pyr for p in adp.model.seen_pyr_levels))
                with open(os.path.join(out_case, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                    eff_case = json.load(f)
                self.assertEqual(eff_case["per_clip"][0]["total_nfe"], expected_nfe)
                self.assertEqual(eff_case["per_clip"][0]["num_output_frames"], expected_len)

            # 7) End-to-end integration with `evaluate_benchmark.py` and `export_leaderboard.py`
            eval_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "evaluate_benchmark.py")
            lb_py = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "benchmark", "export_leaderboard.py")
            subprocess.run(
                [
                    sys.executable, eval_py, "--offline",
                    "--manifest", m_3_2x,
                    "--pred_dirs", out_2x,
                    "--spatial_protocol", "native_pad",
                    "--metrics", "psnr,ssim,boundary_jump",
                    "--device", "cpu",
                ],
                check=True,
            )
            with open(os.path.join(out_2x, "eval_summary.json"), "r", encoding="utf-8") as f:
                ev_bim = json.load(f)
            self.assertEqual(ev_bim["num_valid_clips"], 1)
            self.assertTrue(np.isfinite(ev_bim["headline_metrics"]["psnr_interpolated"]))
            lb_dir = os.path.join(tmp, "lb_bim")
            subprocess.run(
                [sys.executable, lb_py, "--search_dirs", out_2x, "--output_dir", lb_dir],
                check=True,
            )
            with open(os.path.join(lb_dir, "leaderboard.md"), "r", encoding="utf-8") as f:
                lb_md = f.read()
            self.assertIn("`bim_vfi`", lb_md)

            # 8) `--skip_existing` passes with matching config, fails fast on pyr_level / YAML / ckpt swap
            base_resume_cli = [
                "--offline",
                "--manifest", m_3_2x,
                "--output_dir", out_2x,
                "--repo_dir", repo_dir,
                "--ckpt_path", ckpt_file,
                "--spatial_protocol", "native_pad",
                "--warmup_runs", "0",
                "--save_preview_videos", "0",
                "--skip_existing",
                "--device", "cpu",
            ]
            BiMVFIAdapter(parser.parse_args(base_resume_cli)).run()

            with self.assertRaises(RuntimeError) as cm_pyr:
                BiMVFIAdapter(parser.parse_args(base_resume_cli + ["--pyr_level", "4"])).run()
            self.assertIn("pyr_level", str(cm_pyr.exception))

            # Modify YAML -> caught by `resolved_config_fp`
            yaml_cfg["seed"] = 9999
            with open(yaml_cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_cfg, f)
            with self.assertRaises(RuntimeError) as cm_yaml:
                BiMVFIAdapter(parser.parse_args(base_resume_cli)).run()
            self.assertIn("resolved_config_fp", str(cm_yaml.exception))

            # Restore YAML, overwrite `bim_vfi.pth` with different size -> caught by `resolved_ckpt_fp`
            yaml_cfg["seed"] = 1234
            with open(yaml_cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(yaml_cfg, f)
            torch.save({"model": ddp_sd, "extra_pad": list(range(128))}, ckpt_file)
            with self.assertRaises(RuntimeError) as cm_ckpt:
                BiMVFIAdapter(parser.parse_args(base_resume_cli)).run()
            self.assertIn("resolved_ckpt_fp", str(cm_ckpt.exception))

    def test_22_ldmvfi_adapter_mock_protocol(self):
        import contextlib
        import tempfile
        from unittest import mock

        from examples.wanvideo.vfi.benchmark.adapters.ldmvfi_adapter import LDMVFIAdapter
        from examples.wanvideo.vfi.benchmark.manifest_schema import BenchmarkClipTask

        events = []

        class _FakeFirstStage:
            def __init__(self):
                self.h_padded = True
                self.w_padded = True
                self.pad_h = 32
                self.pad_w = 192

        class _FakeLDMVFIModel:
            channels = 3

            def __init__(self):
                self.first_stage_model = _FakeFirstStage()
                self.ema_active = False

            @contextlib.contextmanager
            def ema_scope(self):
                self.ema_active = True
                events.append("ema_enter")
                try:
                    yield None
                finally:
                    self.ema_active = False
                    events.append("ema_exit")

            def get_learned_conditioning(self, xc):
                self.last_xc = xc
                assert self.ema_active, "must call inside ema_scope"
                assert self.first_stage_model.h_padded is False
                assert self.first_stage_model.w_padded is False
                assert self.first_stage_model.pad_h == 0
                assert self.first_stage_model.pad_w == 0
                assert isinstance(xc, dict) and set(xc.keys()) == {"prev_frame", "next_frame"}
                h, w = xc["prev_frame"].shape[-2:]
                events.append(("cond", h, w))
                c = torch.zeros((1, 6, h // 32, w // 32), dtype=xc["prev_frame"].dtype)
                return c, ["phi_p"], ["phi_n"]

            def decode_first_stage(self, samples, xc, phi_prev_list, phi_next_list):
                assert self.ema_active, "must call inside ema_scope"
                assert isinstance(xc, dict) and set(xc.keys()) == {"prev_frame", "next_frame"}
                assert phi_prev_list == ["phi_p"] and phi_next_list == ["phi_n"]
                assert samples.shape[1] == self.channels
                events.append(("decode", tuple(samples.shape)))
                # Return mid-gray outside [-1, 1] to confirm clamp(-1, 1)
                return torch.full_like(xc["prev_frame"], 2.0)

        class _FakeSampler:
            def sample(self, S, conditioning, batch_size, shape, verbose, eta):
                events.append(("sample", S, tuple(conditioning.shape), batch_size, tuple(shape), verbose, eta))
                return torch.zeros((batch_size,) + tuple(shape), dtype=conditioning.dtype), {}

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "configs", "ldm"), exist_ok=True)
            cfg_path = os.path.join(tmp, "configs", "ldm", "ldmvfi-vqflow-f32-c256-concat_max.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("model:\n  target: dummy\n")
            ckpt_path = os.path.join(tmp, "dummy.ckpt")
            with open(ckpt_path, "wb") as f:
                f.write(b"dummy")

            parser = LDMVFIAdapter.build_arg_parser()
            args = parser.parse_args(
                [
                    "--offline",
                    "--manifest",
                    os.path.join(tmp, "m.json"),
                    "--output_dir",
                    os.path.join(tmp, "out"),
                    "--repo_dir",
                    tmp,
                    "--ckpt_path",
                    ckpt_path,
                    "--ddim_steps",
                    "12",
                    "--device",
                    "cpu",
                ]
            )
            self.assertEqual(args.ddim_eta, 1.0)
            self.assertEqual(args.seed, 0)

            with mock.patch.object(LDMVFIAdapter, "setup_model", lambda self: None):
                adapter = LDMVFIAdapter(args)
            adapter.model = _FakeLDMVFIModel()
            adapter.sampler = _FakeSampler()

            # 4x interpolation over 3 keyframes -> 2 intervals * 3 bisections * 12 steps = 72 NFE
            # Use non-multiple-of-64 height/width (96x128 or 100x130) to confirm no external divisor=64 pad
            kfs = [Image.new("RGB", (130, 100), color=(i * 40, 10, 20)) for i in range(3)]
            task = BenchmarkClipTask(
                clip_id="mock_ldmvfi_4x",
                dataset="mock",
                subset="val",
                interp_factor=4,
                num_frames=9,
                keyframe_positions=[0, 4, 8],
                interp_positions=[1, 2, 3, 5, 6, 7],
                gt_frame_paths=[f"f_{i}.png" for i in range(9)],
            )
            preds, total_nfe = adapter.interpolate_clip(kfs, task)
            self.assertEqual(len(preds), 9)
            self.assertEqual(preds[1].size, (130, 100))
            self.assertEqual(total_nfe, 2 * 3 * 12)
            # First generated frame should be clamped to 255 (from 2.0 -> 1.0)
            self.assertEqual(np.asarray(preds[1]).min(), 255)
            self.assertIn("ema_enter", events)
            self.assertIn("ema_exit", events)
            self.assertIn(("cond", 100, 130), events)
            self.assertIn(("sample", 12, (1, 6, 3, 4), 1, (3, 3, 4), False, 1.0), events)
            self.assertIn(("decode", (1, 3, 3, 4)), events)

    def test_23_custom_low_fps_videos_480p_1080p_audio_drop_and_latency_report(self):
        import argparse
        import csv
        import imageio_ffmpeg
        from unittest import mock

        from examples.wanvideo.vfi.benchmark.adapters.base_adapter import (
            ExternalVFIAdapter,
            interpolate_sequence_via_arbitrary_pair,
        )
        from examples.wanvideo.vfi.benchmark.efficiency_profiler import (
            TaskEfficiencyProfiler,
            save_efficiency_summary,
        )
        from examples.wanvideo.vfi.benchmark.evaluate_benchmark import evaluate_single_method_dir
        from examples.wanvideo.vfi.benchmark.export_latency_report import (
            discover_latency_entries,
            export_latency_report_from_entries,
        )
        from examples.wanvideo.vfi.benchmark.manifest_schema import (
            BenchmarkClipTask,
            BenchmarkManifest,
            clip_input_low_video_path,
            clip_prediction_dir,
            clip_video_path,
            write_json_atomic,
        )
        from examples.wanvideo.vfi.benchmark.prepare_manifests import (
            build_low_fps_video_folder_manifests,
        )
        from examples.wanvideo.vfi.benchmark.render_previews import (
            parse_args as parse_render_args,
            render_previews_from_args,
        )
        from examples.wanvideo.vfi.benchmark.run_benchmark_infer import (
            main as run_bench_main,
            parse_args as parse_bench_args,
        )
        from examples.wanvideo.vfi.video_io import read_video_frames_passthrough

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        def _has_audio_stream(video_path: str) -> bool:
            proc = subprocess.run(
                [ffmpeg_exe, "-hide_banner", "-i", video_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            return "Audio:" in (proc.stdout or "")

        def _make_mp4_with_audio(out_mp4: str, num_frames: int, w: int, h: int, fps: int = 15) -> None:
            raw_mp4 = out_mp4 + ".raw.mp4"
            frames = _make_moving_square_frames(num_frames, width=w, height=h)
            writer = imageio.get_writer(raw_mp4, fps=fps, macro_block_size=1)
            for im in frames:
                writer.append_data(np.asarray(im))
            writer.close()
            dur_s = float(num_frames) / float(fps) + 1.0
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    raw_mp4,
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency=440:duration={dur_s:.2f}",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-shortest",
                    out_mp4,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to mux synthetic audio MP4: {proc.stdout}")
            os.remove(raw_mp4)

        # 1) Verify `scale_480p` & `scale_1080p` aspect-preserving even-aligned scaling + zero-resize fast path
        im_1080_land = Image.fromarray(np.full((1080, 1920, 3), 120, dtype=np.uint8))
        im_1080_port = Image.fromarray(np.full((1920, 1080, 3), 80, dtype=np.uint8))
        im_4k_land = Image.fromarray(np.full((2160, 3840, 3), 60, dtype=np.uint8))

        s480_land = apply_eval_spatial_protocol([im_1080_land], "scale_480p")
        self.assertEqual(s480_land[0].size, (854, 480))
        s1080_land = apply_eval_spatial_protocol([im_1080_land], "scale_1080p")
        self.assertEqual(s1080_land[0].size, (1920, 1080))
        self.assertTrue(np.array_equal(np.asarray(im_1080_land), np.asarray(s1080_land[0])))

        s480_port = apply_eval_spatial_protocol([im_1080_port], "scale_480p")
        self.assertEqual(s480_port[0].size, (480, 854))
        s1080_port = apply_eval_spatial_protocol([im_1080_port], "scale_1080p")
        self.assertEqual(s1080_port[0].size, (1080, 1920))

        self.assertEqual(apply_eval_spatial_protocol([im_4k_land], "scale_480p")[0].size, (854, 480))
        self.assertEqual(apply_eval_spatial_protocol([im_4k_land], "scale_1080p")[0].size, (1920, 1080))

        # Divisor-32 reversible pad on 1920x1080 -> 1920x1088 -> 1920x1080
        pad_1080, pads_1080 = pad_frames_for_divisor(s1080_land, divisor=32)
        self.assertEqual(pad_1080[0].size, (1920, 1088))
        self.assertEqual(unpad_frames(pad_1080, pads_1080)[0].size, (1920, 1080))

        with tempfile.TemporaryDirectory() as tmp:
            # 2) Build custom low-FPS folder with audio tracks (20f landscape + 10f short portrait in nested folder)
            vdir = os.path.join(tmp, "my_videos")
            os.makedirs(os.path.join(vdir, "nested"), exist_ok=True)
            long_mp4 = os.path.join(vdir, "clip_long.mp4")
            short_mp4 = os.path.join(vdir, "nested", "clip_short.mp4")
            _make_mp4_with_audio(long_mp4, num_frames=20, w=320, h=180, fps=15)
            _make_mp4_with_audio(short_mp4, num_frames=10, w=180, h=320, fps=15)
            self.assertTrue(_has_audio_stream(long_mp4), "Synthetic input MP4 should have an audio stream.")

            mdir = os.path.join(tmp, "manifests")
            # 2a) Strict first-window (17f): skips 10f short clip, keeps 20f clip as 17 -> 65 frames
            m_first_paths = build_low_fps_video_folder_manifests(
                videos_dir=vdir,
                output_dir=mdir,
                dataset_name="my_custom",
                interp_factor=4,
                first_window_only=True,
                window_low_frames=17,
                allow_short_clips=False,
            )
            self.assertEqual(len(m_first_paths), 1)
            m_first = BenchmarkManifest.load(m_first_paths[0])
            self.assertFalse(m_first.has_gt)
            self.assertEqual(m_first.task_mode, "low_fps_input")
            self.assertEqual(len(m_first.clips), 1)
            self.assertEqual(m_first.clips[0].clip_id, "clip_long")
            self.assertEqual(m_first.clips[0].input_frame_indices, list(range(17)))
            self.assertEqual(m_first.clips[0].num_frames, 65)
            self.assertAlmostEqual(m_first.clips[0].fps, 60.0, places=1)

            # 2b) First-window with `--allow_short_clips`: keeps both (17->65 & 10->37)
            m_short_paths = build_low_fps_video_folder_manifests(
                videos_dir=vdir,
                output_dir=os.path.join(tmp, "manifests_short"),
                dataset_name="my_custom_short",
                interp_factor=4,
                first_window_only=True,
                window_low_frames=17,
                allow_short_clips=True,
            )
            m_short = BenchmarkManifest.load(m_short_paths[0])
            self.assertEqual(len(m_short.clips), 2)
            by_id_short = {c.clip_id: c for c in m_short.clips}
            self.assertEqual(by_id_short["clip_long"].num_frames, 65)
            self.assertEqual(by_id_short["nested/clip_short"].num_frames, 37)

            # 2c) Full-video mode: keeps both at full length (20->77 & 10->37)
            m_full_paths = build_low_fps_video_folder_manifests(
                videos_dir=vdir,
                output_dir=mdir,
                dataset_name="my_custom",
                interp_factor=4,
                first_window_only=False,
            )
            m_full = BenchmarkManifest.load(m_full_paths[0])
            self.assertEqual(len(m_full.clips), 2)
            by_id_full = {c.clip_id: c for c in m_full.clips}
            self.assertEqual(by_id_full["clip_long"].num_frames, 77)
            self.assertEqual(by_id_full["nested/clip_short"].num_frames, 37)

            # 3) Fail-fast guards: GT evaluator & VAE oracle must reject `low_fps_input` manifests
            with self.assertRaises(ValueError) as cm_eval:
                evaluate_single_method_dir(
                    manifest=m_first,
                    pred_dir=tmp,
                    requested_metrics={"psnr"},
                    args=argparse.Namespace(
                        spatial_protocol="scale_480p",
                        height=480,
                        width=832,
                        offline=True,
                        allow_meta_mismatch=False,
                        max_clips=None,
                        metric_weights_dir=None,
                        device="cpu",
                        batch_size=4,
                    ),
                    is_dist=False,
                    rank=0,
                    world_size=1,
                )
            self.assertIn("low_fps_input", str(cm_eval.exception))

            with mock.patch(
                "sys.argv",
                [
                    "run_benchmark_infer.py",
                    "--offline",
                    "--manifest",
                    m_first_paths[0],
                    "--output_dir",
                    os.path.join(tmp, "oracle_err"),
                    "--method",
                    "wan2.2_vae_oracle",
                    "--device",
                    "cpu",
                ],
            ):
                with self.assertRaises(ValueError) as cm_ora:
                    run_bench_main()
            self.assertIn("low_fps_input", str(cm_ora.exception))

            # 4) Native runner (`linear`) on `first17_4x` @ `scale_480p` -> audio-free MP4 (854x480) + PNGs + input_low
            eval_root = os.path.join(tmp, "custom_eval", m_first.name)
            proto_480_dir = os.path.join(eval_root, "scale_480p")
            shared_in_low = os.path.join(proto_480_dir, "input_low")
            lin_480_dir = os.path.join(proto_480_dir, "linear")
            with mock.patch(
                "sys.argv",
                [
                    "run_benchmark_infer.py",
                    "--offline",
                    "--manifest",
                    m_first_paths[0],
                    "--output_dir",
                    lin_480_dir,
                    "--method",
                    "linear",
                    "--method_tag",
                    "linear",
                    "--spatial_protocol",
                    "scale_480p",
                    "--save_input_low_dir",
                    shared_in_low,
                    "--save_preview_videos",
                    "1",
                    "--device",
                    "cpu",
                ],
            ):
                run_bench_main()

            out_lin_mp4 = clip_video_path(lin_480_dir, "clip_long")
            self.assertTrue(os.path.isfile(out_lin_mp4))
            self.assertFalse(_has_audio_stream(out_lin_mp4), "Interpolated MP4 must have NO audio stream.")
            dec_lin, out_lin_fps = read_video_frames_passthrough(out_lin_mp4)
            self.assertEqual(len(dec_lin), 65)
            self.assertEqual(dec_lin[0].size, (854, 480))  # Exact even size (not macro_block resized to 864x480!)
            self.assertAlmostEqual(out_lin_fps, 15.0, places=1)  # Keeps input FPS (NOT 4x 60fps)!

            in_low_mp4 = clip_input_low_video_path(shared_in_low, "clip_long")
            self.assertTrue(os.path.isfile(in_low_mp4))
            self.assertFalse(_has_audio_stream(in_low_mp4), "Input-low reference MP4 must have NO audio stream.")
            dec_in_low, in_low_fps = read_video_frames_passthrough(in_low_mp4)
            self.assertEqual(len(dec_in_low), 17)
            self.assertEqual(dec_in_low[0].size, (854, 480))
            self.assertAlmostEqual(in_low_fps, 15.0, places=1)

            # Per-method preview MP4 in `low_fps_input` mode keeps input FPS (15fps, NOT 4x 60fps)
            lin_prev_mp4 = os.path.join(lin_480_dir, "previews", "clip_long_linear.mp4")
            self.assertTrue(os.path.isfile(lin_prev_mp4))
            self.assertFalse(_has_audio_stream(lin_prev_mp4))
            dec_lin_prev, lin_prev_fps = read_video_frames_passthrough(lin_prev_mp4)
            self.assertEqual(len(dec_lin_prev), 65)
            self.assertAlmostEqual(lin_prev_fps, 15.0, places=1)

            # First-window default saves lossless PNGs (0000.png..0064.png)
            self.assertTrue(os.path.isfile(os.path.join(clip_prediction_dir(lin_480_dir, "clip_long"), "0064.png")))

            # 5) ExternalVFIAdapter subclass on `first17_4x` @ `scale_480p` + `--skip_existing` persistence
            class _DummyLowFpsAdapter(ExternalVFIAdapter):
                method_name = "dummy_ext"

                def setup_model(self) -> None:
                    pass

                def interpolate_clip(self, keyframes, task):
                    def _iv(img0, img1, factor):
                        a0 = np.asarray(img0, dtype=np.float32)
                        a1 = np.asarray(img1, dtype=np.float32)
                        mids = [
                            Image.fromarray(np.round((1.0 - m / factor) * a0 + (m / factor) * a1).astype(np.uint8))
                            for m in range(1, factor)
                        ]
                        return mids, factor - 1

                    return interpolate_sequence_via_arbitrary_pair(keyframes, task.interp_factor, _iv)

            ext_480_dir = os.path.join(proto_480_dir, "dummy_ext")
            ext_cli = [
                "--offline",
                "--manifest",
                m_first_paths[0],
                "--repo_dir",
                tmp,
                "--output_dir",
                ext_480_dir,
                "--method_tag",
                "dummy_ext",
                "--spatial_protocol",
                "scale_480p",
                "--save_input_low_dir",
                shared_in_low,
                "--save_preview_videos",
                "1",
                "--warmup_runs",
                "1",
                "--device",
                "cpu",
            ]
            ext_parser = _DummyLowFpsAdapter.build_arg_parser()
            _DummyLowFpsAdapter(ext_parser.parse_args(ext_cli)).run()

            ext_mp4 = clip_video_path(ext_480_dir, "clip_long")
            self.assertTrue(os.path.isfile(ext_mp4))
            self.assertFalse(_has_audio_stream(ext_mp4))
            dec_ext, ext_out_fps = read_video_frames_passthrough(ext_mp4)
            self.assertEqual(len(dec_ext), 65)
            self.assertEqual(dec_ext[0].size, (854, 480))
            self.assertAlmostEqual(ext_out_fps, 15.0, places=1)  # Keeps input FPS (NOT 4x 60fps)!
            self.assertTrue(os.path.isfile(os.path.join(clip_prediction_dir(ext_480_dir, "clip_long"), "0064.png")))

            ext_prev_mp4 = os.path.join(ext_480_dir, "previews", "clip_long_dummy_ext.mp4")
            self.assertTrue(os.path.isfile(ext_prev_mp4))
            self.assertFalse(_has_audio_stream(ext_prev_mp4))
            _, ext_prev_fps = read_video_frames_passthrough(ext_prev_mp4)
            self.assertAlmostEqual(ext_prev_fps, 15.0, places=1)

            # Re-run with `--skip_existing` and confirm efficiency summary is preserved
            _DummyLowFpsAdapter(ext_parser.parse_args(ext_cli + ["--skip_existing"])).run()
            with open(os.path.join(ext_480_dir, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                ext_eff = json.load(f)
            self.assertEqual(ext_eff["summary"]["primary_steady_state"]["num_clips"], 1)

            # 6) Verify exact 1920x1080 MP4 export under `scale_1080p` (tiny 3-frame low-fps clip for speed)
            tiny_dir = os.path.join(tmp, "tiny_1080_dir")
            os.makedirs(tiny_dir, exist_ok=True)
            tiny_mp4 = os.path.join(tiny_dir, "tiny_1080.mp4")
            _make_mp4_with_audio(tiny_mp4, num_frames=3, w=320, h=180, fps=15)
            m_1080_paths = build_low_fps_video_folder_manifests(
                videos_dir=tiny_dir,
                output_dir=os.path.join(tmp, "m1080"),
                dataset_name="tiny1080",
                interp_factor=4,
                first_window_only=False,
            )
            m_1080_json = m_1080_paths[0]
            out_1080_dir = os.path.join(tmp, "out_1080_lin")
            with mock.patch(
                "sys.argv",
                [
                    "run_benchmark_infer.py",
                    "--offline",
                    "--manifest",
                    m_1080_json,
                    "--output_dir",
                    out_1080_dir,
                    "--method",
                    "linear",
                    "--spatial_protocol",
                    "scale_1080p",
                    "--save_preview_videos",
                    "0",
                    "--device",
                    "cpu",
                ],
            ):
                run_bench_main()
            mp4_1080 = clip_video_path(out_1080_dir, "tiny_1080")
            self.assertTrue(os.path.isfile(mp4_1080))
            self.assertFalse(_has_audio_stream(mp4_1080))
            dec_1080, fps_1080 = read_video_frames_passthrough(mp4_1080)
            self.assertEqual(len(dec_1080), 9)
            self.assertEqual(dec_1080[0].size, (1920, 1080))  # Exact 1920x1080, NOT 1920x1088!
            self.assertAlmostEqual(fps_1080, 15.0, places=1)  # Keeps input FPS (NOT 4x 60fps)!
            # Explicit `--video_fps_mode output` still supports 4x FPS (60fps)
            out_1080_4x_dir = os.path.join(tmp, "out_1080_lin_4xfps")
            with mock.patch(
                "sys.argv",
                [
                    "run_benchmark_infer.py",
                    "--offline",
                    "--manifest",
                    m_1080_json,
                    "--output_dir",
                    out_1080_4x_dir,
                    "--method",
                    "linear",
                    "--spatial_protocol",
                    "scale_1080p",
                    "--video_fps_mode",
                    "output",
                    "--save_preview_videos",
                    "0",
                    "--device",
                    "cpu",
                ],
            ):
                run_bench_main()
            _, fps_1080_4x = read_video_frames_passthrough(clip_video_path(out_1080_4x_dir, "tiny_1080"))
            self.assertAlmostEqual(fps_1080_4x, 60.0, places=1)
            # Full-video mode defaults `--save_pngs auto` -> False (no PNGs written)
            self.assertFalse(os.path.isfile(os.path.join(clip_prediction_dir(out_1080_dir, "tiny_1080"), "0000.png")))

            # 7) Full-video MP4-only mode + `--skip_existing` recovery from `.clip_meta.json` + no-GT compare preview
            full_root = os.path.join(tmp, "custom_eval_full", m_full.name, "scale_480p")
            full_lin_dir = os.path.join(full_root, "linear")
            full_ext_dir = os.path.join(full_root, "dummy_ext")
            with mock.patch(
                "sys.argv",
                [
                    "run_benchmark_infer.py",
                    "--offline",
                    "--manifest",
                    m_full_paths[0],
                    "--output_dir",
                    full_lin_dir,
                    "--method",
                    "linear",
                    "--spatial_protocol",
                    "scale_480p",
                    "--save_preview_videos",
                    "0",
                    "--device",
                    "cpu",
                ],
            ):
                run_bench_main()
            self.assertFalse(os.path.isfile(os.path.join(clip_prediction_dir(full_lin_dir, "clip_long"), "0000.png")))
            self.assertTrue(os.path.isfile(clip_video_path(full_lin_dir, "clip_long")))
            self.assertTrue(os.path.isfile(clip_video_path(full_lin_dir, "nested/clip_short")))

            # Remove top-level efficiency_summary.json and resume with `--skip_existing` -> recovers from `.clip_meta.json`
            os.remove(os.path.join(full_lin_dir, "efficiency_summary.json"))
            with mock.patch(
                "sys.argv",
                [
                    "run_benchmark_infer.py",
                    "--offline",
                    "--manifest",
                    m_full_paths[0],
                    "--output_dir",
                    full_lin_dir,
                    "--method",
                    "linear",
                    "--spatial_protocol",
                    "scale_480p",
                    "--save_preview_videos",
                    "0",
                    "--skip_existing",
                    "--device",
                    "cpu",
                ],
            ):
                run_bench_main()
            with open(os.path.join(full_lin_dir, "efficiency_summary.json"), "r", encoding="utf-8") as f:
                rec_eff = json.load(f)
            self.assertEqual(rec_eff["summary"]["primary_steady_state"]["num_clips"], 2)

            _DummyLowFpsAdapter(
                ext_parser.parse_args(
                    [
                        "--offline",
                        "--manifest",
                        m_full_paths[0],
                        "--repo_dir",
                        tmp,
                        "--output_dir",
                        full_ext_dir,
                        "--method_tag",
                        "dummy_ext",
                        "--spatial_protocol",
                        "scale_480p",
                        "--save_preview_videos",
                        "0",
                        "--warmup_runs",
                        "0",
                        "--device",
                        "cpu",
                    ]
                )
            ).run()

            # 8) Render no-GT multi-method comparison MP4s from BOTH PNG-backed (`first17`) and MP4-only (`full`) dirs
            cmp_png_out = os.path.join(proto_480_dir, "compare_previews")
            written_png = render_previews_from_args(
                parse_render_args(
                    [
                        "--offline",
                        "--manifest",
                        m_first_paths[0],
                        "--method_dirs",
                        lin_480_dir,
                        ext_480_dir,
                        "--spatial_protocol",
                        "scale_480p",
                        "--layout",
                        "grid",
                        "--labels",
                        "--output_dir",
                        cmp_png_out,
                    ]
                )
            )
            self.assertEqual(len(written_png), 1)
            self.assertFalse(_has_audio_stream(written_png[0]))
            dec_cmp_png, cmp_png_fps = read_video_frames_passthrough(written_png[0])
            self.assertEqual(len(dec_cmp_png), 65)
            self.assertAlmostEqual(cmp_png_fps, 15.0, places=1)  # Matches input FPS (NOT 4x 60fps)!

            # Verify `--fps_mode output` (60fps) and explicit `--fps 10` override `--fps_mode input`
            cmp_outfps_dir = os.path.join(proto_480_dir, "compare_previews_outfps")
            written_outfps = render_previews_from_args(
                parse_render_args(
                    [
                        "--offline",
                        "--manifest",
                        m_first_paths[0],
                        "--method_dirs",
                        lin_480_dir,
                        ext_480_dir,
                        "--spatial_protocol",
                        "scale_480p",
                        "--fps_mode",
                        "output",
                        "--output_dir",
                        cmp_outfps_dir,
                    ]
                )
            )
            _, cmp_out_fps = read_video_frames_passthrough(written_outfps[0])
            self.assertAlmostEqual(cmp_out_fps, 60.0, places=1)

            cmp_explicit_dir = os.path.join(proto_480_dir, "compare_previews_10fps")
            written_10fps = render_previews_from_args(
                parse_render_args(
                    [
                        "--offline",
                        "--manifest",
                        m_first_paths[0],
                        "--method_dirs",
                        lin_480_dir,
                        ext_480_dir,
                        "--spatial_protocol",
                        "scale_480p",
                        "--fps_mode",
                        "input",
                        "--fps",
                        "10",
                        "--output_dir",
                        cmp_explicit_dir,
                    ]
                )
            )
            _, cmp_10_fps = read_video_frames_passthrough(written_10fps[0])
            self.assertAlmostEqual(cmp_10_fps, 10.0, places=1)

            cmp_mp4_out = os.path.join(full_root, "compare_previews")
            written_mp4 = render_previews_from_args(
                parse_render_args(
                    [
                        "--offline",
                        "--manifest",
                        m_full_paths[0],
                        "--method_dirs",
                        full_lin_dir,
                        full_ext_dir,
                        "--spatial_protocol",
                        "scale_480p",
                        "--layout",
                        "row",
                        "--labels",
                        "--output_dir",
                        cmp_mp4_out,
                    ]
                )
            )
            self.assertEqual(len(written_mp4), 2)
            self.assertFalse(_has_audio_stream(written_mp4[0]))
            _, cmp_full_fps = read_video_frames_passthrough(written_mp4[0])
            self.assertAlmostEqual(cmp_full_fps, 15.0, places=1)

            # 9) Mock a `wan_vfi` directory with per-stage timing and test `export_latency_report.py`
            wan_mock_dir = os.path.join(proto_480_dir, "wan_vfi_token_50s")
            os.makedirs(wan_mock_dir, exist_ok=True)
            prof = TaskEfficiencyProfiler(device="cpu")
            prof.record_clip(
                clip_id="clip_long",
                e2e_s=34.0,
                num_input_frames=17,
                num_output_frames=65,
                num_interpolated_frames=48,
                resolution=(854, 480),
                total_nfe=50,
                is_steady_state=True,
                stage_stats={
                    "encoder_s": 0.35,
                    "dit_s": 29.25,
                    "dit_per_step_s": 0.585,
                    "vfi_cond_prefill_s": 0.45,
                    "dit_denoise_s": 28.80,
                    "dit_denoise_per_step_s": 0.576,
                    "decoder_s": 4.00,
                },
                mem_stats={"peak_allocated_gib": 15.21, "peak_reserved_gib": 16.0},
            )
            self.assertAlmostEqual(prof.records[0]["pad_overhead_s"], 0.40, places=5)
            save_efficiency_summary(
                path=os.path.join(wan_mock_dir, "efficiency_summary.json"),
                method_tag="wan_vfi_token_50s",
                new_records=prof.records,
                num_total_clips=1,
            )
            write_json_atomic(
                os.path.join(wan_mock_dir, "run_meta.json"),
                {
                    "method": "wan_vfi",
                    "method_tag": "wan_vfi_token_50s",
                    "manifest_name": m_first.name,
                    "spatial_protocol": "scale_480p",
                    "interp_factor": 4,
                    "tiled": False,
                },
            )

            lat_entries = discover_latency_entries([eval_root])
            self.assertEqual(len(lat_entries), 3)
            lat_out_dir = os.path.join(eval_root, "latency_reports")
            rep = export_latency_report_from_entries(
                entries=lat_entries,
                output_dir=lat_out_dir,
                sort_by="e2e_s",
                include_per_clip=True,
                print_stdout=False,
            )
            self.assertTrue(os.path.isfile(rep["md"]))
            self.assertTrue(os.path.isfile(rep["csv"]))
            self.assertTrue(os.path.isfile(rep["json"]))
            md_txt = rep["markdown"]
            self.assertIn("Stage-Level Latency Breakdown", md_txt)
            self.assertIn("`wan_vfi_token_50s`", md_txt)
            self.assertIn("0.350s", md_txt)
            self.assertIn("29.250s", md_txt)
            self.assertIn("4.000s", md_txt)
            self.assertIn("0.400s", md_txt)
            self.assertIn("Cond Prefill (s)", md_txt)

            with open(rep["csv"], "r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 3)
            wan_row = next(r for r in csv_rows if r["method_tag"] == "wan_vfi_token_50s")
            self.assertAlmostEqual(float(wan_row["encoder_mean_s"]), 0.35, places=4)
            self.assertAlmostEqual(float(wan_row["dit_mean_s"]), 29.25, places=4)
            self.assertAlmostEqual(float(wan_row["decoder_mean_s"]), 4.00, places=4)
            self.assertAlmostEqual(float(wan_row["pad_overhead_mean_s"]), 0.40, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
