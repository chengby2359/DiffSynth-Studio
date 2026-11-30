"""
Self-contained unit & integration test suite for Wan2.1-T2V-1.3B 36-channel VFI (480p & Fixed Prompt Cache).

Verifies:
  1. Temporal latent alignment: (1, 16, 5, h, w) -> (1, 16, 17, h, w) exact slice mapping (480p latent 60x104).
  2. 4-channel keyframe phase mask: (1, 4, 17, h, w) -> t=0 is [1,1,1,1], t>=1 is [0,0,0,1].
  3. Registered 36-channel Wan2.1-VFI-1.3B `model_hash` matches `WanModel` state_dict keys & shapes.
  4. Zero-initialization baseline equivalence: at step 0 before optimizer update, 36-ch DiT output
     with arbitrary `y` equals base 16-ch DiT output (`max_abs_diff == 0`), output has 16 channels.
  5. Gradient & optimizer update verification for BOTH Full DiT mode and LoRA + `patch_embedding` mode.
  6. Fixed prompt context save/load cache, 480p resize_crop & pad/unpad, PSNR/SSIM evaluation, and OpenVidHD dataset loader.
"""

import copy
import os
import sys
import tempfile

import imageio
import numpy as np
import torch
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Unit tests run the mini WanModel on CPU in float32; force PyTorch SDPA so
# environments with FlashAttention installed do not dispatch CPU tensors to CUDA-only kernels.
os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch"

from diffsynth.configs import MODEL_CONFIGS
from diffsynth.core.loader.file import hash_state_dict_keys
from diffsynth.diffusion import FlowMatchSFTLoss
from diffsynth.models.wan_video_dit import WanModel
from diffsynth.models.wan_video_vfi import (
    DEFAULT_VFI_FIXED_PROMPT,
    align_low_fps_latents,
    build_vfi_condition_y,
    build_vfi_phase_mask,
    expand_wan_dit_for_vfi,
    load_cached_prompt_context,
    load_vfi_lora_and_patch_embedding,
    save_cached_prompt_context,
)
from diffsynth.pipelines.wan_video import WanVideoPipeline, model_fn_wan_video

sys.path.insert(0, os.path.dirname(__file__))
from dataset import OpenVidHDVFIDataset
from infer_vfi import (
    WanVideoUnit_CachedPromptEmbedder,
    build_output_paths,
    build_side_by_side_frames,
    discover_video_tasks,
    evaluate_vfi_predictions,
    extract_ckpt_step_tag,
    format_latency_brief,
    pad_frames_to_multiple_of_16,
    resolve_max_input_frames,
    summarize_dataset_metrics,
    summarize_latency_records,
    unpad_frames,
)


def test_latent_alignment_and_phase_mask_480p():
    print("[Test 1] Testing 480p (480x832 -> latent 60x104) low-FPS alignment (T=5 -> T=17) and 4-ch phase mask...")
    torch.manual_seed(42)
    h, w = 480 // 8, 832 // 8  # (60, 104)
    z_low = torch.randn(1, 16, 5, h, w)
    z_cond = align_low_fps_latents(z_low, vfi_stride=4)
    assert z_cond.shape == (1, 16, 17, 60, 104), f"Unexpected shape: {z_cond.shape}"

    assert torch.equal(z_cond[:, :, 0], z_low[:, :, 0])
    for k in range(1, 5):
        t_start = 1 + (k - 1) * 4
        for offset in range(4):
            assert torch.equal(z_cond[:, :, t_start + offset], z_low[:, :, k]), (
                f"Mismatch at target t={t_start + offset} vs z_low k={k}"
            )

    mask = build_vfi_phase_mask(batch_size=1, latent_t=17, lat_h=h, lat_w=w, dtype=torch.float32, vfi_stride=4)
    assert mask.shape == (1, 4, 17, 60, 104)
    expected_t0 = torch.tensor([1.0, 1.0, 1.0, 1.0]).view(1, 4, 1, 1)
    expected_t_rest = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 4, 1, 1, 1)
    assert torch.equal(mask[:, :, 0], expected_t0.expand(1, 4, h, w))
    assert torch.equal(mask[:, :, 1:], expected_t_rest.expand(1, 4, 16, h, w))

    y = build_vfi_condition_y(z_low, vfi_stride=4)
    assert y.shape == (1, 20, 17, 60, 104)
    assert torch.equal(y[:, :16], z_cond)
    assert torch.equal(y[:, 16:], mask.to(z_low.dtype))

    y_mf = build_vfi_condition_y(z_low, vfi_stride=4, channel_order="mask_first")
    assert y_mf.shape == (1, 20, 17, 60, 104)
    assert torch.equal(y_mf[:, :4], mask.to(z_low.dtype))
    assert torch.equal(y_mf[:, 4:], z_cond)
    print("  -> Passed!")


def test_registered_model_hash():
    print("[Test 2] Verifying 36-channel Wan2.1-VFI-1.3B model_hash in MODEL_CONFIGS...")
    with torch.device("meta"):
        dit_36 = WanModel(
            has_image_input=False,
            patch_size=[1, 2, 2],
            in_dim=36,
            dim=1536,
            ffn_dim=8960,
            freq_dim=256,
            text_dim=4096,
            out_dim=16,
            num_heads=12,
            num_layers=30,
            eps=1e-6,
            require_clip_embedding=False,
            require_vae_embedding=True,
        )
    computed_hash = hash_state_dict_keys(dit_36.state_dict(), with_shape=True)
    matched = [cfg for cfg in MODEL_CONFIGS if cfg["model_hash"] == computed_hash]
    assert len(matched) == 1, f"Expected 1 config matching hash {computed_hash}, found {len(matched)}"
    assert matched[0]["extra_kwargs"]["in_dim"] == 36
    assert matched[0]["extra_kwargs"]["out_dim"] == 16
    print(f"  -> Passed! Verified model_hash = {computed_hash}")


def _make_mini_wan_dit(in_dim=16):
    # WanModel 3D RoPE (`precompute_freqs_cis_3d`) splits `head_dim` into
    # (head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3),
    # so `head_dim // 3` must be even (e.g., head_dim=24 -> 8+8+8, matching
    # real Wan2.1-1.3B where head_dim=128 -> 44+42+42).
    return WanModel(
        has_image_input=False,
        patch_size=(1, 2, 2),
        in_dim=in_dim,
        dim=96,
        ffn_dim=192,
        freq_dim=32,
        text_dim=64,
        out_dim=16,
        num_heads=4,
        num_layers=2,
        eps=1e-6,
    )


def test_zero_init_equivalence_and_training_modes():
    print("[Test 3] Verifying step-0 zero-init equivalence, Full training, and LoRA + patch_embedding training...")
    torch.manual_seed(0)
    dit_16 = _make_mini_wan_dit(in_dim=16).eval()
    dit_36 = copy.deepcopy(dit_16)
    expand_wan_dit_for_vfi(dit_36, in_dim=36)
    dit_36.eval()

    latents = torch.randn(1, 16, 17, 8, 8)
    z_low = torch.randn(1, 16, 5, 8, 8)
    y = build_vfi_condition_y(z_low, vfi_stride=4)
    context = torch.randn(1, 8, 64)
    timestep = torch.tensor([500.0])

    with torch.no_grad():
        out_16 = model_fn_wan_video(dit=dit_16, latents=latents, timestep=timestep, context=context, y=None)
        out_36 = model_fn_wan_video(dit=dit_36, latents=latents, timestep=timestep, context=context, y=y)

    assert out_36.shape == (1, 16, 17, 8, 8)
    max_diff = (out_16 - out_36).abs().max().item()
    assert max_diff < 1e-6, f"Zero-init 36-ch output diverged from 16-ch base T2V: max_diff={max_diff}"

    # Verify Full DiT training step
    pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe.scheduler.set_timesteps(1000, training=True)
    pipe.dit = copy.deepcopy(dit_36).train()
    pipe.dit.requires_grad_(True)

    inputs = {
        "input_latents": torch.randn(1, 16, 17, 8, 8),
        "y": y,
        "context": context,
        "use_gradient_checkpointing": True,
        "use_gradient_checkpointing_offload": False,
    }
    opt = torch.optim.AdamW(pipe.dit.parameters(), lr=1e-3)
    loss = FlowMatchSFTLoss(pipe, **inputs)
    assert torch.isfinite(loss).item(), f"Non-finite loss: {loss}"
    loss.backward()

    grad_zcond = pipe.dit.patch_embedding.weight.grad[:, 16:32].abs().sum().item()
    grad_mask = pipe.dit.patch_embedding.weight.grad[:, 32:36].abs().sum().item()
    assert grad_zcond > 0.0, "16-ch low-FPS latent channels received zero gradient in Full mode!"
    assert grad_mask > 0.0, "4-ch phase mask channels received zero gradient in Full mode!"
    opt.step()
    opt.zero_grad()

    with torch.no_grad():
        y_alt = build_vfi_condition_y(torch.randn_like(z_low), vfi_stride=4)
        pred_a = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=timestep, context=context, y=y)
        pred_b = model_fn_wan_video(dit=pipe.dit, latents=latents, timestep=timestep, context=context, y=y_alt)
        assert (pred_a - pred_b).abs().max().item() > 0.0

    # Verify LoRA + patch_embedding mode & reload
    from diffsynth.diffusion import DiffusionTrainingModule

    tm = DiffusionTrainingModule()
    pipe_lora = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_lora.dit = copy.deepcopy(dit_36)
    tm.pipe = pipe_lora
    tm.switch_pipe_to_training_mode(
        pipe_lora,
        trainable_models=None,
        lora_base_model="dit",
        lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        lora_rank=4,
    )
    pipe_lora.dit.patch_embedding.requires_grad_(True)

    opt_lora = torch.optim.AdamW(tm.trainable_modules(), lr=1e-3)
    loss_lora = FlowMatchSFTLoss(pipe_lora, **inputs)
    loss_lora.backward()
    assert pipe_lora.dit.patch_embedding.weight.grad[:, 16:36].abs().sum().item() > 0.0
    opt_lora.step()

    exported_sd = tm.export_trainable_state_dict(tm.state_dict(), remove_prefix="pipe.dit.")
    assert "patch_embedding.weight" in exported_sd
    assert any("lora_A" in k for k in exported_sd)

    pipe_reload = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_reload.dit = copy.deepcopy(dit_16)
    load_vfi_lora_and_patch_embedding(pipe_reload, checkpoint=exported_sd, alpha=1.0, in_dim=36, verbose=0)
    pipe_lora.dit.eval()
    pipe_reload.dit.eval()
    with torch.no_grad():
        out_trained = model_fn_wan_video(dit=pipe_lora.dit, latents=latents, timestep=timestep, context=context, y=y)
        out_reloaded = model_fn_wan_video(dit=pipe_reload.dit, latents=latents, timestep=timestep, context=context, y=y)
    assert (out_trained - out_reloaded).abs().max().item() < 1e-5
    print("  -> Passed!")


def test_fixed_prompt_cache_and_480p_dataset():
    print("[Test 4] Verifying fixed prompt embedding disk cache, 480p (480x832) dataset resizing, and metrics...")
    rng = np.random.default_rng(123)

    # Test prompt cache save & load + CachedPromptEmbedder unit
    with tempfile.TemporaryDirectory() as tmpdir:
        cache_pt = os.path.join(tmpdir, "fixed_prompt_context.pt")
        dummy_ctx = torch.randn(1, 512, 4096, dtype=torch.bfloat16)
        save_cached_prompt_context(cache_pt, DEFAULT_VFI_FIXED_PROMPT, dummy_ctx)
        loaded_prompt, loaded_ctx = load_cached_prompt_context(cache_pt, dtype=torch.bfloat16)
        assert loaded_prompt == DEFAULT_VFI_FIXED_PROMPT
        assert torch.equal(loaded_ctx, dummy_ctx)

        pipe_stub = WanVideoPipeline(device="cpu", torch_dtype=torch.bfloat16)
        unit = WanVideoUnit_CachedPromptEmbedder(loaded_ctx)
        out = unit.process(pipe_stub, prompt=DEFAULT_VFI_FIXED_PROMPT, positive=True)
        assert torch.equal(out["context"], dummy_ctx)

        # Synthetic 70-frame video -> 480p (height=480, width=832) OpenVidHDVFIDataset check
        vid_path = os.path.join(tmpdir, "sample_clip.mp4")
        csv_path = os.path.join(tmpdir, "OpenVidHD_mini.csv")
        writer = imageio.get_writer(vid_path, fps=24)
        for i in range(70):
            frame = np.full((540, 960, 3), fill_value=(i * 3) % 255, dtype=np.uint8)
            writer.append_data(frame)
        writer.close()

        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("video,caption,frame,fps\n")
            f.write("sample_clip.mp4,\"Original dataset caption.\",70,24\n")
            f.write("too_short.mp4,\"Short clip.\",32,24\n")

        # 1) Default fixed-prompt 480p mode
        ds_fixed = OpenVidHDVFIDataset(
            base_path=tmpdir,
            metadata_path=csv_path,
            num_frames=65,
            vfi_stride=4,
            random_temporal_crop=False,
            use_fixed_prompt=True,
        )
        assert len(ds_fixed) == 1
        sample_fixed = ds_fixed[0]
        assert len(sample_fixed["video"]) == 65
        assert len(sample_fixed["vfi_video"]) == 17
        assert sample_fixed["video"][0].size == (832, 480), f"Expected 832x480, got {sample_fixed['video'][0].size}"
        assert sample_fixed["prompt"] == DEFAULT_VFI_FIXED_PROMPT

        # 2) Dataset caption mode
        ds_cap = OpenVidHDVFIDataset(
            base_path=tmpdir,
            metadata_path=csv_path,
            num_frames=65,
            vfi_stride=4,
            random_temporal_crop=False,
            use_fixed_prompt=False,
            prompt_drop_prob=0.0,
        )
        assert ds_cap[0]["prompt"] == "Original dataset caption."

    # Pad/unpad & metrics sanity check
    raw_arr = rng.integers(0, 256, size=(484, 854, 3), dtype=np.uint8)
    padded, pads = pad_frames_to_multiple_of_16([Image.fromarray(raw_arr)])
    assert padded[0].size == (864, 496)
    restored = unpad_frames(padded, pads)
    assert np.array_equal(np.asarray(restored[0]), raw_arr)

    small_frames = [Image.fromarray(rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)) for _ in range(9)]
    metrics = evaluate_vfi_predictions(small_frames, small_frames, vfi_stride=4)
    assert metrics["psnr_all"] == 100.0 and abs(metrics["ssim_all"] - 1.0) < 1e-5
    print("  -> Passed!")


def test_folder_discovery_sharding_and_comparison_export():
    print("[Test 5] Verifying folder video discovery, 8-GPU sharding, side-by-side comparison, and metric aggregation...")
    with tempfile.TemporaryDirectory() as tmpdir:
        in_dir = os.path.join(tmpdir, "inputs")
        sub_dir = os.path.join(in_dir, "scene_a")
        nested_out = os.path.join(in_dir, "outputs")
        os.makedirs(sub_dir, exist_ok=True)
        os.makedirs(nested_out, exist_ok=True)

        # Create 10 valid videos across root and subfolder, plus generated outputs that must be ignored
        for i in range(6):
            open(os.path.join(in_dir, f"clip_{i:02d}.mp4"), "wb").close()
        for i in range(4):
            open(os.path.join(sub_dir, f"sub_{i:02d}.mov"), "wb").close()
        open(os.path.join(nested_out, "clip_00_vfi.mp4"), "wb").close()
        open(os.path.join(nested_out, "clip_00_input_low.mp4"), "wb").close()

        # Single-file discovery
        single_tasks = discover_video_tasks(os.path.join(in_dir, "clip_00.mp4"), nested_out)
        assert len(single_tasks) == 1 and single_tasks[0][1] == "clip_00"

        # Directory discovery (must find exact 10 source videos and skip nested `outputs/`)
        folder_tasks = discover_video_tasks(in_dir, nested_out)
        assert len(folder_tasks) == 10, f"Expected 10 tasks, got {len(folder_tasks)}"

        # 8-GPU sharding check: disjoint and complete coverage
        world_size = 8
        shards = [folder_tasks[r::world_size] for r in range(world_size)]
        reconstructed = [item for s in shards for item in s]
        assert len(reconstructed) == 10
        assert set(reconstructed) == set(folder_tasks)

        # Side-by-side frame builder check (3-panel: low_fps | pred | gt)
        low = [Image.fromarray(np.zeros((48, 64, 3), dtype=np.uint8)) for _ in range(3)]
        pred = [Image.fromarray(np.ones((48, 64, 3), dtype=np.uint8) * 127) for _ in range(9)]
        gt = [Image.fromarray(np.ones((48, 64, 3), dtype=np.uint8) * 255) for _ in range(9)]
        cmp_frames = build_side_by_side_frames(low, pred, vfi_stride=4, gt_frames=gt)
        assert len(cmp_frames) == 9 and cmp_frames[0].size == (64 * 3, 48)

        # Summary aggregation check
        m1 = {"video": "a", "psnr_all": 30.0, "ssim_all": 0.90, "psnr_interpolated": 29.0, "ssim_interpolated": 0.88, "psnr_keyframes": 34.0, "ssim_keyframes": 0.96}
        m2 = {"video": "b", "psnr_all": 32.0, "ssim_all": 0.94, "psnr_interpolated": 31.0, "ssim_interpolated": 0.92, "psnr_keyframes": 36.0, "ssim_keyframes": 0.98}
        summary = summarize_dataset_metrics([m2, m1], failed_items=[])
        assert summary["num_succeeded_videos"] == 2
        assert abs(summary["mean_psnr_all"] - 31.0) < 1e-6
        assert [x["video"] for x in summary["per_video"]] == ["a", "b"]

        # Verify `--first_clip_only` frame limits (17 for low-fps, 65 for gt, None when disabled)
        from types import SimpleNamespace
        args_full = SimpleNamespace(first_clip_only=False, num_low_frames=None, num_gt_frames=None, vfi_stride=4)
        assert resolve_max_input_frames(args_full, is_gt_mode=False) is None
        assert resolve_max_input_frames(args_full, is_gt_mode=True) is None

        args_first = SimpleNamespace(first_clip_only=True, num_low_frames=None, num_gt_frames=None, vfi_stride=4)
        assert resolve_max_input_frames(args_first, is_gt_mode=False) == 17
        assert resolve_max_input_frames(args_first, is_gt_mode=True) == 65

        # Verify checkpoint step tag extraction & generated output filtering
        assert extract_ckpt_step_tag("./models/train/run1/step-2000.safetensors", None) == "step-2000"
        assert extract_ckpt_step_tag(None, "./models/train/run1/epoch-1.safetensors") == "epoch-1"
        assert extract_ckpt_step_tag("./models/train/checkpoint-5000/model.safetensors", None) == "step-5000"
        assert extract_ckpt_step_tag(None, None) == "base"
        out_paths = build_output_paths(in_dir, "scene_a/clip_00", "step-2000")
        assert out_paths["vfi"].endswith(os.path.join("vfi", "scene_a", "clip_00_vfi_step-2000.mp4"))
        assert out_paths["input_low"].endswith(os.path.join("input_low", "scene_a", "clip_00_input_low.mp4"))
        assert out_paths["gt"].endswith(os.path.join("gt", "scene_a", "clip_00_gt.mp4"))

        os.makedirs(os.path.join(in_dir, "vfi"), exist_ok=True)
        open(os.path.join(in_dir, "vfi", "clip_00_vfi_step-2000.mp4"), "wb").close()
        same_dir_tasks = discover_video_tasks(in_dir, in_dir)
        assert len(same_dir_tasks) == 10 and all("vfi_step-2000" not in t[1] for t in same_dir_tasks)

        # Verify first_clip_only latency aggregation (all_clips & steady_state)
        lat_recs = [
            {
                "video": "clip_00",
                "e2e_s": 5.0,
                "encoder_s": 0.2,
                "dit_s": 4.4,
                "dit_per_step_s": 4.4 / 50,
                "decoder_s": 0.35,
                "num_input_frames": 17,
                "num_output_frames": 65,
                "num_inference_steps": 50,
                "resolution": "832x480",
                "is_steady_state": False,
            },
            {
                "video": "clip_01",
                "e2e_s": 4.0,
                "encoder_s": 0.15,
                "dit_s": 3.5,
                "dit_per_step_s": 3.5 / 50,
                "decoder_s": 0.30,
                "num_input_frames": 17,
                "num_output_frames": 65,
                "num_inference_steps": 50,
                "resolution": "832x480",
                "is_steady_state": True,
            },
        ]
        lat_sum = summarize_latency_records(lat_recs)
        assert lat_sum["all_clips"]["num_clips"] == 2
        assert abs(lat_sum["all_clips"]["mean_e2e_s"] - 4.5) < 1e-6
        assert lat_sum["steady_state"]["num_clips"] == 1
        assert abs(lat_sum["steady_state"]["mean_e2e_s"] - 4.0) < 1e-6
        assert "encoder=" in format_latency_brief(lat_recs[0])
    print("  -> Passed!")


if __name__ == "__main__":
    test_latent_alignment_and_phase_mask_480p()
    test_registered_model_hash()
    test_zero_init_equivalence_and_training_modes()
    test_fixed_prompt_cache_and_480p_dataset()
    test_folder_discovery_sharding_and_comparison_export()
    print("\nAll VFI 480p, multi-GPU sharding & fixed-prompt cache unit tests passed successfully!")
