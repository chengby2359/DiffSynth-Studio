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
    VFI_RIFEPreInterpolator,
    align_framewise_latents_to_target,
    align_low_fps_latents,
    assemble_vfi_condition_y,
    build_vfi_condition_y,
    build_vfi_phase_mask,
    compute_vfi_cond_frame_indices,
    compute_vfi_in_dim,
    detect_vfi_checkpoint_in_dim,
    encode_vfi_keyframes_framewise,
    expand_wan_dit_for_vfi,
    infer_vfi_channel_spec,
    is_vfi_token_cond_mode,
    load_cached_prompt_context,
    load_vfi_lora_and_patch_embedding,
    pre_interpolate_vfi_pixel,
    resolve_vfi_cond_config,
    save_cached_prompt_context,
    save_vfi_model_config,
    validate_vfi_vae_compatibility,
)
from diffsynth.models.wan_video_vae import VideoVAE_, WanVideoVAE
from diffsynth.pipelines.wan_video import (
    WanVideoPipeline,
    WanVideoUnit_CfgMerger,
    WanVideoUnit_ImageEmbedderFused,
    WanVideoUnit_VFIEmbedder,
    WanVideoUnit_VFIShapeInitializer,
    model_fn_wan_video,
)

sys.path.insert(0, os.path.dirname(__file__))
from dataset import OpenVidHDVFIDataset
from infer_vfi import (
    WanVideoUnit_CachedPromptEmbedder,
    build_output_paths,
    build_side_by_side_frames,
    compute_num_vfi_chunks,
    discover_video_tasks,
    evaluate_vfi_predictions,
    extract_ckpt_step_tag,
    format_latency_brief,
    is_video_task_complete,
    pad_frames_to_divisor,
    pad_frames_to_multiple_of_16,
    resolve_max_input_frames,
    save_video_silent,
    summarize_dataset_metrics,
    summarize_latency_records,
    unpad_frames,
)
from train_vfi import (
    FINAL_CHECKPOINT_META_FILENAME,
    launch_vfi_training_task,
    read_final_checkpoint_metadata,
    resolve_final_checkpoint_path,
    resolve_wan_vfi_model_configs,
    resolve_wan_vfi_tokenizer_config,
    summarize_vfi_step_budget,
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
    print("[Test 2] Verifying Wan2.1-VFI-1.3B (36/32ch) & Wan2.2-TI2V-5B (100/96ch) model_hash in MODEL_CONFIGS...")
    for target_in_dim in (36, 32):
        with torch.device("meta"):
            dit_vfi = WanModel(
                has_image_input=False,
                patch_size=[1, 2, 2],
                in_dim=target_in_dim,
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
        computed_hash = hash_state_dict_keys(dit_vfi.state_dict(), with_shape=True)
        matched = [cfg for cfg in MODEL_CONFIGS if cfg["model_hash"] == computed_hash]
        assert len(matched) == 1, f"Expected 1 config matching Wan2.1 {target_in_dim}ch hash {computed_hash}, found {len(matched)}"
        assert matched[0]["extra_kwargs"]["in_dim"] == target_in_dim
        assert matched[0]["extra_kwargs"]["out_dim"] == 16
        print(f"  -> Verified Wan2.1 {target_in_dim}-ch model_hash = {computed_hash}")

    for target_in_dim in (100, 96):
        with torch.device("meta"):
            dit_vfi_5b = WanModel(
                has_image_input=False,
                patch_size=[1, 2, 2],
                in_dim=target_in_dim,
                dim=3072,
                ffn_dim=14336,
                freq_dim=256,
                text_dim=4096,
                out_dim=48,
                num_heads=24,
                num_layers=30,
                eps=1e-6,
                seperated_timestep=True,
                require_clip_embedding=False,
                require_vae_embedding=True,
                fuse_vae_embedding_in_latents=False,
            )
        computed_hash = hash_state_dict_keys(dit_vfi_5b.state_dict(), with_shape=True)
        matched = [cfg for cfg in MODEL_CONFIGS if cfg["model_hash"] == computed_hash]
        assert len(matched) == 1, f"Expected 1 config matching Wan2.2-5B {target_in_dim}ch hash {computed_hash}, found {len(matched)}"
        assert matched[0]["extra_kwargs"]["in_dim"] == target_in_dim
        assert matched[0]["extra_kwargs"]["out_dim"] == 48
        assert matched[0]["extra_kwargs"]["require_vae_embedding"] is True
        assert matched[0]["extra_kwargs"]["fuse_vae_embedding_in_latents"] is False
        print(f"  -> Verified Wan2.2-TI2V-5B {target_in_dim}-ch model_hash = {computed_hash}")


def _make_mini_wan_dit(in_dim=16, out_dim=16, seperated_timestep=False, fuse_vae_embedding_in_latents=False, require_vae_embedding=True):
    # WanModel 3D RoPE (`precompute_freqs_cis_3d`) splits `head_dim` into
    # (head_dim - 2 * (head_dim // 3), head_dim // 3, head_dim // 3),
    # so `head_dim // 3` must be even (e.g., head_dim=24 -> 8+8+8, matching
    # real Wan2.1-1.3B & Wan2.2-5B where head_dim=128 -> 44+42+42).
    return WanModel(
        has_image_input=False,
        patch_size=(1, 2, 2),
        in_dim=in_dim,
        dim=96,
        ffn_dim=192,
        freq_dim=32,
        text_dim=64,
        out_dim=out_dim,
        num_heads=4,
        num_layers=2,
        eps=1e-6,
        seperated_timestep=seperated_timestep,
        require_clip_embedding=False,
        require_vae_embedding=require_vae_embedding,
        fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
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
        assert extract_ckpt_step_tag("./models/train/run1/step-2000.safetensors", None) == "run1_step-2000"
        assert extract_ckpt_step_tag("./models/train/repeat/step-4000.safetensors", None) == "repeat_step-4000"
        assert extract_ckpt_step_tag("./models/train/framewise/step-4000.safetensors", None) == "framewise_step-4000"
        assert extract_ckpt_step_tag(None, "./models/train/run1/epoch-1.safetensors") == "run1_epoch-1"
        assert extract_ckpt_step_tag("./models/train/checkpoint-5000/model.safetensors", None) == "step-5000"
        assert extract_ckpt_step_tag("./models/train/exp_a/checkpoint-5000/model.safetensors", None) == "exp_a_step-5000"
        assert extract_ckpt_step_tag(None, None) == "base"
        out_paths = build_output_paths(in_dir, "scene_a/clip_00", "repeat_step-2000")
        assert out_paths["vfi"].endswith(os.path.join("vfi", "scene_a", "clip_00_vfi_repeat_step-2000.mp4"))
        assert out_paths["input_low"].endswith(os.path.join("input_low", "scene_a", "clip_00_input_low.mp4"))
        assert out_paths["gt"].endswith(os.path.join("gt", "scene_a", "clip_00_gt.mp4"))

        os.makedirs(os.path.join(in_dir, "vfi"), exist_ok=True)
        open(os.path.join(in_dir, "vfi", "clip_00_vfi_repeat_step-2000.mp4"), "wb").close()
        same_dir_tasks = discover_video_tasks(in_dir, in_dir)
        assert len(same_dir_tasks) == 10 and all("vfi_repeat_step-2000" not in t[1] for t in same_dir_tasks)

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


def _make_mini_wan_vae() -> WanVideoVAE:
    vae = WanVideoVAE.__new__(WanVideoVAE)
    torch.nn.Module.__init__(vae)
    z_dim = 16
    vae.mean = torch.zeros(z_dim)
    vae.std = torch.ones(z_dim)
    vae.scale = [vae.mean, 1.0 / vae.std]
    vae.model = VideoVAE_(
        dim=16,
        z_dim=z_dim,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
    ).eval().requires_grad_(False)
    vae.upsampling_factor = 8
    vae.z_dim = z_dim
    return vae


def test_pre_interp_framewise_32ch_and_config_autoresolve():
    print("[Test 6] Verifying pre_interp (linear/nearest/zero/rife), batched/tiled framewise VAE, 32-ch mode, and config auto-resolve...")
    torch.manual_seed(11)

    # 1) Pre-interpolation modes on non-32-divisible spatial shape (36x50) to exercise RIFE pad/unpad
    vfi_px = torch.randn(2, 3, 17, 36, 50, dtype=torch.float32).clamp_(-1.0, 1.0)

    out_lin = pre_interpolate_vfi_pixel(vfi_px, vfi_stride=4, mode="linear")
    assert out_lin.shape == (2, 3, 65, 36, 50)
    assert torch.equal(out_lin[:, :, ::4], vfi_px), "Linear pre-interp must keep keyframes bit-exact!"
    expected_mid2 = 0.5 * vfi_px[:, :, 0] + 0.5 * vfi_px[:, :, 1]
    assert torch.allclose(out_lin[:, :, 2], expected_mid2, atol=1e-6)

    out_near = pre_interpolate_vfi_pixel(vfi_px, vfi_stride=4, mode="nearest")
    assert out_near.shape == (2, 3, 65, 36, 50)
    assert torch.equal(out_near[:, :, ::4], vfi_px)
    assert torch.equal(out_near[:, :, 1], vfi_px[:, :, 0])
    assert torch.equal(out_near[:, :, 2], vfi_px[:, :, 1])
    assert torch.equal(out_near[:, :, 3], vfi_px[:, :, 1])

    out_zero = pre_interpolate_vfi_pixel(vfi_px, vfi_stride=4, mode="zero")
    assert out_zero.shape == (2, 3, 65, 36, 50)
    assert torch.equal(out_zero[:, :, ::4], vfi_px)
    assert float(out_zero[:, :, 1].abs().max().item()) == 0.0
    assert float(out_zero[:, :, 2].abs().max().item()) == 0.0
    assert float(out_zero[:, :, 3].abs().max().item()) == 0.0

    rife_calls = []
    rife_seen_shapes = []

    def _mock_rife_pair_fn(b0: torch.Tensor, b1: torch.Tensor, t_val: float) -> torch.Tensor:
        # Must always receive 128-divisible H, W in [0, 1] (required by Practical-RIFE v4.25/v4.26 5-scale pyramid)
        assert b0.shape[-2] % 128 == 0 and b0.shape[-1] % 128 == 0, f"Expected 128-divisible shape, got {b0.shape[-2:]}"
        assert float(b0.min().item()) >= 0.0 and float(b0.max().item()) <= 1.0
        rife_seen_shapes.append(tuple(b0.shape[-2:]))
        rife_calls.append(t_val)
        return (1.0 - t_val) * b0 + t_val * b1

    rife_interp = VFI_RIFEPreInterpolator(pair_batch_size=10, pair_interp_fn=_mock_rife_pair_fn)
    out_rife = pre_interpolate_vfi_pixel(vfi_px, vfi_stride=4, mode="rife", rife_interpolator=rife_interp)
    assert (128, 128) in rife_seen_shapes, f"Expected 36x50 to pad to 128x128, got {rife_seen_shapes}"
    assert out_rife.shape == (2, 3, 65, 36, 50)
    assert torch.equal(out_rife[:, :, ::4], vfi_px), "RIFE pre-interp must keep keyframes bit-exact!"
    assert torch.allclose(out_rife, out_lin, atol=1e-5)
    assert len(rife_calls) > 0

    # 2) Framewise VAE encoding equivalence (batched + tiled) & `_enc_feat_map` cache cleanup
    mini_vae = _make_mini_wan_vae()
    px_small = torch.randn(1, 3, 17, 32, 32, dtype=torch.float32).clamp_(-1.0, 1.0)
    with torch.no_grad():
        z_ref = mini_vae.encode_framewise(px_small, device="cpu")
        # Note: upstream `encode_framewise` leaves `_enc_feat_map` populated!
        assert any(feat is not None for feat in mini_vae.model._enc_feat_map)

        z_batched = encode_vfi_keyframes_framewise(
            mini_vae, px_small, device="cpu", tiled=False, batch_chunk_size=5
        )
        assert z_batched.shape == (1, 16, 17, 4, 4)
        assert (z_ref - z_batched).abs().max().item() < 1e-5, "Batched framewise diverged from reference!"
        assert all(feat is None for feat in mini_vae.model._enc_feat_map), "`_enc_feat_map` must be cleared!"

        z_tiled = encode_vfi_keyframes_framewise(
            mini_vae, px_small, device="cpu", tiled=True, tile_size=(4, 4), tile_stride=(2, 2)
        )
        assert z_tiled.shape == (1, 16, 17, 4, 4)
        assert (z_ref - z_tiled).abs().max().item() < 1e-5, "Single-tile framewise diverged from reference!"
        assert all(feat is None for feat in mini_vae.model._enc_feat_map)

    # 3) Pipeline unit end-to-end check across `repeat`, `pre_interp`, `framewise` & 36ch/32ch
    pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe.vae = mini_vae
    pipe.vfi_rife_interpolator = rife_interp
    shape_unit = WanVideoUnit_VFIShapeInitializer()
    emb_unit = WanVideoUnit_VFIEmbedder()
    dummy_kf = [Image.fromarray(np.full((32, 32, 3), i * 10, dtype=np.uint8)) for i in range(17)]

    for cond_mode, pre_mode, use_mask, expected_y_ch in (
        ("repeat", "linear", True, 20),
        ("pre_interp", "linear", True, 20),
        ("pre_interp", "nearest", False, 16),
        ("pre_interp", "zero", True, 20),
        ("pre_interp", "rife", False, 16),
        ("framewise", "linear", True, 20),
        ("framewise", "linear", False, 16),
    ):
        s_out = shape_unit.process(pipe, dummy_kf, 4, cond_mode, None, 32, 32, 65)
        assert s_out["num_frames"] == 65 and s_out["vfi_target_num_frames"] == 65
        e_out = emb_unit.process(
            pipe,
            s_out["vfi_video"],
            4,
            "latent_first",
            cond_mode,
            pre_mode,
            use_mask,
            None,
            s_out["num_frames"],
            32,
            32,
            False,
            (4, 4),
            (2, 2),
        )
        assert e_out["y"].shape == (1, expected_y_ch, 17, 4, 4), (
            f"Unexpected `y` shape for {cond_mode}/{pre_mode}/mask={use_mask}: {e_out['y'].shape}"
        )

    # Sparse >=4x (`8x`, `16x`, `5x`, arbitrary keyframes) zero-filled slot alignment & <4x collision guard
    z_9 = torch.randn(1, 16, 9, 4, 4)
    assert align_framewise_latents_to_target(z_9, 9) is z_9  # 4x fast-path identity
    z_8x = align_framewise_latents_to_target(z_9, 17, vfi_stride=8)
    assert z_8x.shape == (1, 16, 17, 4, 4)
    assert torch.equal(z_8x[:, :, 0::2], z_9), "8x keyframes must land untouched on even latent slots 0,2,...,16!"
    assert float(z_8x[:, :, 1::2].abs().max().item()) == 0.0, "8x empty odd slots must be strictly zero-filled!"
    # Backward-compatible 2-arg call infers 8x uniform stride and matches explicit vfi_stride=8
    assert torch.equal(align_framewise_latents_to_target(z_9, 17), z_8x)
    y_8x = assemble_vfi_condition_y(z_8x, vfi_stride=8, use_mask=True)
    assert y_8x.shape == (1, 20, 17, 4, 4)
    assert float(y_8x[:, 16:, 1::2].abs().max().item()) == 0.0, "8x empty slots must have mask=[0,0,0,0]!"
    assert torch.equal(y_8x[:, 16:, 2, 0, 0], torch.tensor([[0.0, 0.0, 0.0, 1.0]]))

    # 16x (5 keyframes -> 65f -> T=17): slots 0,4,8,12,16 filled, all other 12 slots strictly zero
    z_5 = torch.randn(1, 16, 5, 4, 4)
    z_16x = align_framewise_latents_to_target(z_5, 17, vfi_stride=16)
    assert torch.equal(z_16x[:, :, 0::4], z_5)
    for empty_t in [t for t in range(17) if t % 4 != 0]:
        assert float(z_16x[:, :, empty_t].abs().max().item()) == 0.0

    # Non-multiple-of-4 (`5x`: 5 keyframes at 0,5,10,15,20 -> 21f -> T=6): slots [0,2,3,4,5], slot 1 empty
    z_5x = align_framewise_latents_to_target(z_5, 6, vfi_stride=5)
    assert torch.equal(z_5x[:, :, [0, 2, 3, 4, 5]], z_5)
    assert float(z_5x[:, :, 1].abs().max().item()) == 0.0
    m_5x = build_vfi_phase_mask(1, 6, 4, 4, dtype=torch.float32, vfi_stride=5)
    assert float(m_5x[:, :, 1].abs().max().item()) == 0.0
    assert torch.equal(m_5x[0, :, 2, 0, 0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.equal(m_5x[0, :, 3, 0, 0], torch.tensor([0.0, 1.0, 0.0, 0.0]))
    assert torch.equal(m_5x[0, :, 4, 0, 0], torch.tensor([0.0, 0.0, 1.0, 0.0]))
    assert torch.equal(m_5x[0, :, 5, 0, 0], torch.tensor([0.0, 0.0, 0.0, 1.0]))

    # Arbitrary non-uniform sparse keyframes (e.g. [0, 16, 64] -> slots [0, 4, 16])
    z_3 = torch.randn(1, 16, 3, 4, 4)
    z_sparse = align_framewise_latents_to_target(z_3, 17, keyframe_positions=[0, 16, 64])
    assert torch.equal(z_sparse[:, :, [0, 4, 16]], z_3)
    for empty_t in [t for t in range(17) if t not in (0, 4, 16)]:
        assert float(z_sparse[:, :, empty_t].abs().max().item()) == 0.0
    y_sparse = assemble_vfi_condition_y(z_sparse, use_mask=True, keyframe_positions=[0, 16, 64])
    assert torch.equal(y_sparse[0, 16:, 4, 0, 0], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    assert float(y_sparse[:, 16:, 8].abs().max().item()) == 0.0

    # `< 4x` (`2x` / `3x`) slot collision MUST raise ValueError rather than silently overwriting/interpolating
    for bad_stride, n_bad, t_bad in ((2, 3, 2), (3, 5, 4)):
        z_bad = torch.randn(1, 16, n_bad, 4, 4)
        raised_col = False
        try:
            align_framewise_latents_to_target(z_bad, t_bad, vfi_stride=bad_stride)
        except ValueError:
            raised_col = True
        assert raised_col, f"Expected slot collision ValueError for framewise vfi_stride={bad_stride}!"

    # End-to-end Pipeline units check for `framewise` @ `8x` (9 keyframes -> 65f -> T=17, odd slots strictly 0)
    kf_9 = dummy_kf[::2]
    s_8x = shape_unit.process(pipe, kf_9, 8, "framewise", None, 32, 32, 65)
    assert s_8x["num_frames"] == 65 and s_8x["vfi_target_num_frames"] == 65
    e_8x = emb_unit.process(
        pipe, s_8x["vfi_video"], 8, "latent_first", "framewise", "linear", True, None,
        s_8x["num_frames"], 32, 32, False, (4, 4), (2, 2),
    )
    assert e_8x["y"].shape == (1, 20, 17, 4, 4)
    assert float(e_8x["y"][:, :, 1::2].abs().max().item()) == 0.0, "Pipeline framewise 8x odd slots must be strictly 0!"
    assert float(e_8x["y"][:, :16, 0::2].abs().max().item()) > 0.0

    assert assemble_vfi_condition_y(torch.randn(1, 16, 17, 4, 4), use_mask=False).shape == (1, 16, 17, 4, 4)

    # 4) 32-channel maskless DiT zero-init equivalence, Full step, and LoRA + 32ch `patch_embedding` reload
    dit_16 = _make_mini_wan_dit(in_dim=16).eval()
    dit_32 = copy.deepcopy(dit_16)
    expand_wan_dit_for_vfi(dit_32, in_dim=32)
    dit_32.eval()
    latents = torch.randn(1, 16, 17, 8, 8)
    y_16 = torch.randn(1, 16, 17, 8, 8)
    context = torch.randn(1, 8, 64)
    timestep = torch.tensor([500.0])
    with torch.no_grad():
        out_base = model_fn_wan_video(dit=dit_16, latents=latents, timestep=timestep, context=context, y=None)
        out_32 = model_fn_wan_video(dit=dit_32, latents=latents, timestep=timestep, context=context, y=y_16)
    assert (out_base - out_32).abs().max().item() < 1e-6

    from diffsynth.diffusion import DiffusionTrainingModule
    from safetensors.torch import save_file

    tm32 = DiffusionTrainingModule()
    pipe32 = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe32.scheduler.set_timesteps(1000, training=True)
    pipe32.dit = copy.deepcopy(dit_32)
    tm32.pipe = pipe32
    tm32.switch_pipe_to_training_mode(
        pipe32, trainable_models=None, lora_base_model="dit", lora_target_modules="q,k,v,o", lora_rank=4
    )
    pipe32.dit.patch_embedding.requires_grad_(True)
    opt32 = torch.optim.AdamW(tm32.trainable_modules(), lr=1e-3)
    loss32 = FlowMatchSFTLoss(
        pipe32,
        input_latents=torch.randn(1, 16, 17, 8, 8),
        y=y_16,
        context=context,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
    )
    loss32.backward()
    assert pipe32.dit.patch_embedding.weight.grad[:, 16:32].abs().sum().item() > 0.0
    opt32.step()
    sd32 = tm32.export_trainable_state_dict(tm32.state_dict(), remove_prefix="pipe.dit.")

    pipe32_reload = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe32_reload.dit = copy.deepcopy(dit_16)
    load_vfi_lora_and_patch_embedding(pipe32_reload, checkpoint=sd32, alpha=1.0, in_dim=None, verbose=0)
    assert pipe32_reload.dit.in_dim == 32
    pipe32.dit.eval()
    pipe32_reload.dit.eval()
    with torch.no_grad():
        p_orig = model_fn_wan_video(dit=pipe32.dit, latents=latents, timestep=timestep, context=context, y=y_16)
        p_rel = model_fn_wan_video(dit=pipe32_reload.dit, latents=latents, timestep=timestep, context=context, y=y_16)
    assert (p_orig - p_rel).abs().max().item() < 1e-5

    # 5) Checkpoint metadata persistence & auto-resolution + conflict guard
    with tempfile.TemporaryDirectory() as tmpdir:
        save_vfi_model_config(
            tmpdir,
            vfi_cond_mode="framewise",
            vfi_pre_interp_mode="linear",
            vfi_use_mask=False,
            vfi_channel_order="latent_first",
            vfi_stride=4,
        )
        ckpt_32_path = os.path.join(tmpdir, "step-1000.safetensors")
        save_file({k: v.contiguous() for k, v in sd32.items()}, ckpt_32_path)

        auto_cfg = resolve_vfi_cond_config(lora_checkpoint=ckpt_32_path)
        assert auto_cfg["in_dim"] == 32
        assert auto_cfg["vfi_use_mask"] is False
        assert auto_cfg["vfi_cond_mode"] == "framewise"

        # Explicit conflict (`vfi_use_mask=True` vs 32ch checkpoint) must raise ValueError
        raised = False
        try:
            resolve_vfi_cond_config(lora_checkpoint=ckpt_32_path, vfi_use_mask=True)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on 32ch checkpoint with explicit `vfi_use_mask=True`!"
    print("  -> Passed!")


def test_wan22_ti2v_5b_100ch_and_96ch_vfi():
    print("[Test 7] Verifying Wan2.2-TI2V-5B 100ch/96ch VFI (48ch latents, repeat+latent_first, auto-resolve, VAE guard, divisor=32)...")
    torch.manual_seed(7)

    # 1) Channel spec helpers
    assert infer_vfi_channel_spec(100) == (48, True)
    assert infer_vfi_channel_spec(96) == (48, False)
    assert compute_vfi_in_dim(48, use_mask=True) == 100
    assert compute_vfi_in_dim(48, use_mask=False) == 96

    # 2) 480p Wan2.2 VAE38 latent shape: 480 // 16 = 30, 832 // 16 = 52
    h_5b, w_5b = 480 // 16, 832 // 16
    z_low_48 = torch.randn(1, 48, 5, h_5b, w_5b)
    y_52 = build_vfi_condition_y(z_low_48, vfi_stride=4, channel_order="latent_first", use_mask=True)
    assert y_52.shape == (1, 52, 17, 30, 52), f"Unexpected 5B condition shape: {y_52.shape}"
    assert torch.equal(y_52[:, :48, 0], z_low_48[:, :, 0])
    assert torch.equal(y_52[:, 48:, 0], torch.ones(1, 4, 30, 52))
    expected_rest_mask = torch.tensor([0.0, 0.0, 0.0, 1.0]).view(1, 4, 1, 1, 1).expand(1, 4, 16, 30, 52)
    assert torch.equal(y_52[:, 48:, 1:], expected_rest_mask)

    y_48 = build_vfi_condition_y(z_low_48, vfi_stride=4, channel_order="latent_first", use_mask=False)
    assert y_48.shape == (1, 48, 17, 30, 52)

    # 3) DiT 48 -> 100 & 48 -> 96 zero-init step-0 equivalence + Full & LoRA gradient flow
    dit_48 = _make_mini_wan_dit(
        in_dim=48,
        out_dim=48,
        seperated_timestep=True,
        require_vae_embedding=False,
        fuse_vae_embedding_in_latents=True,
    ).eval()
    dit_100 = copy.deepcopy(dit_48)
    expand_wan_dit_for_vfi(dit_100, in_dim=100)
    dit_100.eval()
    assert dit_100.in_dim == 100
    assert dit_100.require_vae_embedding is True
    assert dit_100.require_clip_embedding is False
    assert dit_100.fuse_vae_embedding_in_latents is False

    dit_96 = copy.deepcopy(dit_48)
    expand_wan_dit_for_vfi(dit_96, in_dim=96)
    dit_96.eval()
    assert dit_96.in_dim == 96

    latents_48 = torch.randn(1, 48, 17, 8, 8)
    z_low_small = torch.randn(1, 48, 5, 8, 8)
    y_52_small = build_vfi_condition_y(z_low_small, vfi_stride=4, channel_order="latent_first", use_mask=True)
    y_48_small = build_vfi_condition_y(z_low_small, vfi_stride=4, channel_order="latent_first", use_mask=False)
    context = torch.randn(1, 8, 64)
    timestep = torch.tensor([500.0])

    with torch.no_grad():
        out_48 = model_fn_wan_video(dit=dit_48, latents=latents_48, timestep=timestep, context=context, y=None)
        out_100 = model_fn_wan_video(dit=dit_100, latents=latents_48, timestep=timestep, context=context, y=y_52_small)
        out_96 = model_fn_wan_video(dit=dit_96, latents=latents_48, timestep=timestep, context=context, y=y_48_small)
    assert out_100.shape == (1, 48, 17, 8, 8)
    assert out_96.shape == (1, 48, 17, 8, 8)
    assert (out_48 - out_100).abs().max().item() < 1e-6
    assert (out_48 - out_96).abs().max().item() < 1e-6

    # Full training gradient check for 100-channel DiT
    pipe_5b = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_5b.scheduler.set_timesteps(1000, training=True)
    pipe_5b.dit = copy.deepcopy(dit_100).train()
    pipe_5b.dit.requires_grad_(True)
    loss_5b = FlowMatchSFTLoss(
        pipe_5b,
        input_latents=torch.randn(1, 48, 17, 8, 8),
        y=y_52_small,
        context=context,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
    )
    assert torch.isfinite(loss_5b).item()
    loss_5b.backward()
    assert pipe_5b.dit.patch_embedding.weight.grad[:, 48:96].abs().sum().item() > 0.0
    assert pipe_5b.dit.patch_embedding.weight.grad[:, 96:100].abs().sum().item() > 0.0

    # LoRA + 100ch patch_embedding save & reload check
    from diffsynth.diffusion import DiffusionTrainingModule
    from safetensors.torch import save_file

    tm100 = DiffusionTrainingModule()
    pipe_lora = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_lora.scheduler.set_timesteps(1000, training=True)
    pipe_lora.dit = copy.deepcopy(dit_100)
    tm100.pipe = pipe_lora
    tm100.switch_pipe_to_training_mode(
        pipe_lora, trainable_models=None, lora_base_model="dit", lora_target_modules="q,k,v,o", lora_rank=4
    )
    pipe_lora.dit.patch_embedding.requires_grad_(True)
    opt100 = torch.optim.AdamW(tm100.trainable_modules(), lr=1e-3)
    loss_lora = FlowMatchSFTLoss(
        pipe_lora,
        input_latents=torch.randn(1, 48, 17, 8, 8),
        y=y_52_small,
        context=context,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
    )
    loss_lora.backward()
    opt100.step()
    sd100_lora = tm100.export_trainable_state_dict(tm100.state_dict(), remove_prefix="pipe.dit.")

    pipe_reload = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_reload.dit = copy.deepcopy(dit_48)
    load_vfi_lora_and_patch_embedding(pipe_reload, checkpoint=sd100_lora, alpha=1.0, in_dim=None, verbose=0)
    assert pipe_reload.dit.in_dim == 100
    pipe_lora.dit.eval()
    pipe_reload.dit.eval()
    with torch.no_grad():
        p_orig = model_fn_wan_video(dit=pipe_lora.dit, latents=latents_48, timestep=timestep, context=context, y=y_52_small)
        p_rel = model_fn_wan_video(dit=pipe_reload.dit, latents=latents_48, timestep=timestep, context=context, y=y_52_small)
    assert (p_orig - p_rel).abs().max().item() < 1e-5

    # 4) Auto-resolution of 100ch / 96ch full DiT checkpoints without needing `vfi_model_config.json`
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_100 = os.path.join(tmpdir, "step-5000.safetensors")
        save_file({k: v.contiguous() for k, v in dit_100.state_dict().items()}, ckpt_100)
        cfg_100 = resolve_vfi_cond_config(dit_checkpoint=ckpt_100)
        assert cfg_100["base_in_dim"] == 48
        assert cfg_100["in_dim"] == 100
        assert cfg_100["vfi_use_mask"] is True
        assert cfg_100["vfi_cond_mode"] == "repeat"
        assert cfg_100["vfi_channel_order"] == "latent_first"
        assert cfg_100["is_direct_vfi_ckpt"] is True
        assert cfg_100["spatial_divisor"] == 32
        assert cfg_100["default_base_model_id"] == "Wan-AI/Wan2.2-TI2V-5B"
        assert cfg_100["default_vae_filename"] == "Wan2.2_VAE.pth"

        # Explicit conflict (`vfi_use_mask=False` vs 100ch checkpoint) must raise ValueError
        raised_conflict = False
        try:
            resolve_vfi_cond_config(dit_checkpoint=ckpt_100, vfi_use_mask=False)
        except ValueError:
            raised_conflict = True
        assert raised_conflict, "Expected ValueError when `--no_vfi_mask` conflicts with 100ch checkpoint!"

        ckpt_96 = os.path.join(tmpdir, "step-5000-maskless.safetensors")
        save_file({k: v.contiguous() for k, v in dit_96.state_dict().items()}, ckpt_96)
        cfg_96 = resolve_vfi_cond_config(dit_checkpoint=ckpt_96)
        assert cfg_96["base_in_dim"] == 48
        assert cfg_96["in_dim"] == 96
        assert cfg_96["vfi_use_mask"] is False
        assert cfg_96["spatial_divisor"] == 32

    # 5) VAE z_dim compatibility guardrail
    class _StubVAE:
        def __init__(self, z_dim):
            self.z_dim = z_dim

    validate_vfi_vae_compatibility(_StubVAE(48), expected_base_in_dim=48, vfi_in_dim=100)
    validate_vfi_vae_compatibility(_StubVAE(16), expected_base_in_dim=16, vfi_in_dim=36)
    raised_vae = False
    try:
        validate_vfi_vae_compatibility(_StubVAE(16), expected_base_in_dim=48, vfi_in_dim=100)
    except ValueError:
        raised_vae = True
    assert raised_vae, "Expected ValueError when Wan2.1 VAE (z_dim=16) is paired with 100ch Wan2.2-5B DiT!"

    # 6) Divisor-32 reversible padding (e.g. 720x1280 -> 736x1280 -> 720x1280)
    rng = np.random.default_rng(77)
    hd_frame = Image.fromarray(rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8))
    padded_32, pads_32 = pad_frames_to_divisor([hd_frame], divisor=32)
    assert padded_32[0].size == (1280, 736)
    unpadded_32 = unpad_frames(padded_32, pads_32)
    assert unpadded_32[0].size == (1280, 720)
    assert np.array_equal(np.asarray(hd_frame), np.asarray(unpadded_32[0]))
    print("  -> Passed!")


def test_atomic_save_skip_existing_and_chunk_count():
    print("[Test 8] Verifying atomic save_video_silent, complete skip_existing checks, and chunk calculation...")
    from types import SimpleNamespace

    assert os.environ.get("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT") == "1"
    assert compute_num_vfi_chunks(17, 17) == 1
    assert compute_num_vfi_chunks(18, 17) == 2
    assert compute_num_vfi_chunks(33, 17) == 2
    assert compute_num_vfi_chunks(34, 17) == 3
    assert compute_num_vfi_chunks(100, 0) == 1

    with tempfile.TemporaryDirectory() as tmpdir:
        frames = [Image.fromarray(np.full((64, 64, 3), fill_value=i * 20, dtype=np.uint8)) for i in range(5)]
        paths = build_output_paths(tmpdir, "clip_07", "step-15000")
        save_video_silent(frames, paths["vfi"], fps=24.0, quality=7)
        assert os.path.isfile(paths["vfi"]) and os.path.getsize(paths["vfi"]) > 0
        # Ensure no leftover `.tmp.` files remain in output directory
        assert not any(".tmp." in f for f in os.listdir(os.path.dirname(paths["vfi"])))

        # With save_inputs=True & save_side_by_side=True, having only `vfi` must NOT be treated as complete
        args_low = SimpleNamespace(gt_video=None, save_inputs=True, save_side_by_side=True)
        assert not is_video_task_complete(tmpdir, "clip_07", "step-15000", args_low)

        save_video_silent(frames, paths["input_low"], fps=6.0, quality=7)
        assert not is_video_task_complete(tmpdir, "clip_07", "step-15000", args_low)

        # Empty (0-byte) compare file must also not be considered complete
        os.makedirs(os.path.dirname(paths["compare"]), exist_ok=True)
        open(paths["compare"], "wb").close()
        assert not is_video_task_complete(tmpdir, "clip_07", "step-15000", args_low)

        save_video_silent(frames, paths["compare"], fps=24.0, quality=7)
        assert is_video_task_complete(tmpdir, "clip_07", "step-15000", args_low)

        # Without save_side_by_side, missing compare is fine
        args_no_cmp = SimpleNamespace(gt_video=None, save_inputs=True, save_side_by_side=False)
        os.remove(paths["compare"])
        assert is_video_task_complete(tmpdir, "clip_07", "step-15000", args_no_cmp)
    print("  -> Passed!")


def test_offline_wan_asset_resolution_and_step_budget_check():
    print("[Test 9] Verifying offline Wan2.2-5B asset resolution and step/epoch budget guardrails...")
    from diffsynth.pipelines.wan_video import ModelConfig

    old_skip = os.environ.get("DIFFSYNTH_SKIP_DOWNLOAD")
    old_base = os.environ.get("DIFFSYNTH_MODEL_BASE_PATH")
    try:
        # 1) Offline server has ONLY original Wan-AI/Wan2.2-TI2V-5B/*.pth & shards (no Converted-Safetensors repo)
        with tempfile.TemporaryDirectory() as tmpdir:
            wan5b_dir = os.path.join(tmpdir, "Wan-AI", "Wan2.2-TI2V-5B")
            tok_dir = os.path.join(wan5b_dir, "google", "umt5-xxl")
            os.makedirs(tok_dir, exist_ok=True)
            dit_1 = os.path.join(wan5b_dir, "diffusion_pytorch_model-00001-of-00002.safetensors")
            dit_2 = os.path.join(wan5b_dir, "diffusion_pytorch_model-00002-of-00002.safetensors")
            vae_pth = os.path.join(wan5b_dir, "Wan2.2_VAE.pth")
            t5_pth = os.path.join(wan5b_dir, "models_t5_umt5-xxl-enc-bf16.pth")
            for fpath in (dit_1, dit_2, vae_pth, t5_pth):
                with open(fpath, "wb") as f:
                    f.write(b"stub")

            os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
            os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = tmpdir
            cfgs = [
                ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
                ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
                ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
            ]
            resolve_wan_vfi_model_configs(cfgs, model_base_path=tmpdir)
            assert cfgs[0].path == [dit_1, dit_2], f"Expected sharded 5B DiT paths, got {cfgs[0].path}"
            assert cfgs[1].path == t5_pth, f"Expected direct local T5 .pth, got {cfgs[1].path}"
            assert cfgs[2].path == vae_pth, f"Expected direct local Wan2.2_VAE.pth, got {cfgs[2].path}"

            tok_cfg = resolve_wan_vfi_tokenizer_config(model_base_path=tmpdir)
            assert tok_cfg.path == tok_dir, f"Expected local 5B tokenizer dir, got {tok_cfg.path}"

        # 2) Converted safetensors repo present locally -> hits redirected safetensors cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            conv_dir = os.path.join(tmpdir, "DiffSynth-Studio", "Wan-Series-Converted-Safetensors")
            os.makedirs(conv_dir, exist_ok=True)
            vae_safe = os.path.join(conv_dir, "Wan2.2_VAE.safetensors")
            with open(vae_safe, "wb") as f:
                f.write(b"stub")
            os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
            os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = tmpdir
            cfgs_conv = [ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth")]
            resolve_wan_vfi_model_configs(cfgs_conv, model_base_path=tmpdir)
            assert cfgs_conv[0].path == vae_safe

        # 3) Online & neither local file exists -> preserves standard redirection for smaller download
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "false"
            os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = tmpdir
            cfgs_online = [ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth")]
            resolve_wan_vfi_model_configs(cfgs_online, model_base_path=tmpdir)
            assert cfgs_online[0].path is None
            assert cfgs_online[0].model_id == "DiffSynth-Studio/Wan-Series-Converted-Safetensors"
            assert cfgs_online[0].origin_file_pattern == "Wan2.2_VAE.safetensors"
    finally:
        if old_skip is None:
            os.environ.pop("DIFFSYNTH_SKIP_DOWNLOAD", None)
        else:
            os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = old_skip
        if old_base is None:
            os.environ.pop("DIFFSYNTH_MODEL_BASE_PATH", None)
        else:
            os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = old_base

    # 4) Step / epoch budget truncation detection on curated_ablation_50k (8 GPUs, grad_accum=4, EBS=32)
    b_trunc = summarize_vfi_step_budget(
        dataset_len=50000, num_epochs=1, max_train_steps=2000, grad_accum=4, world_size=8
    )
    assert b_trunc["truncated"] is True
    assert b_trunc["max_possible_updates"] == 1563
    assert b_trunc["expected_logger_step"] == 6250

    b_ok = summarize_vfi_step_budget(
        dataset_len=50000, num_epochs=5, max_train_steps=2000, grad_accum=4, world_size=8
    )
    assert b_ok["truncated"] is False
    assert b_ok["actual_updates"] == 2000
    assert b_ok["expected_logger_step"] == 7998
    assert b_ok["total_clip_exposures"] == 63984
    assert abs(b_ok["effective_epochs"] - (63984.0 / 50000.0)) < 1e-6
    print("  -> Passed!")


def test_passthrough_video_io_no_cfr_duplicates():
    print("[Test 10] Verifying passthrough video reading eliminates FFmpeg CFR duplicate frames across train/infer/eval...")
    import json
    import subprocess
    import imageio_ffmpeg

    from examples.wanvideo.vfi.benchmark.manifest_schema import BenchmarkClipTask, load_task_raw_gt_frames
    from examples.wanvideo.vfi.benchmark.prepare_manifests import _probe_video_min_frames_and_fps
    from examples.wanvideo.vfi.infer_vfi import read_video_frames
    from examples.wanvideo.vfi.video_io import (
        count_consecutive_near_duplicate_frames,
        count_video_frames_passthrough,
        get_ffmpeg_passthrough_output_params,
        resolve_video_fps,
    )

    params = get_ffmpeg_passthrough_output_params()
    assert params in (("-fps_mode", "passthrough"), ("-vsync", "0")), f"Unexpected passthrough params: {params}"

    # Verify safe FPS fallback when container metadata omits/zeros fps
    assert abs(resolve_video_fps({"fps": 0, "duration": 2.0}, default_fps=16.0, num_frames=20, reached_eof=True) - 10.0) < 1e-6
    assert abs(resolve_video_fps({"fps": 0, "duration": 2.0}, default_fps=16.0, num_frames=5, reached_eof=False) - 16.0) < 1e-6
    assert abs(resolve_video_fps({"fps": float("nan"), "duration": 0.0}, default_fps=24.0) - 24.0) < 1e-6

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmpdir:
        # 24 visually distinct frames (R channel = 10 + i * 10, unique per frame)
        n_unique = 24
        frames_np = [np.full((64, 64, 3), [10 + i * 10, 20, 30], dtype=np.uint8) for i in range(n_unique)]
        cfr_mp4 = os.path.join(tmpdir, "cfr.mp4")
        imageio.mimwrite(cfr_mp4, frames_np, fps=10, quality=10)

        # Fixture A: Video delayed by 0.5s with audio starting at 0.0s (triggers 5x Frame-0 duplication in default imageio)
        av_delay_mp4 = os.path.join(tmpdir, "av_delay.mp4")
        rc_av = subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-itsoffset", "0.5", "-i", cfr_mp4,
                "-f", "lavfi", "-t", "2.9", "-i", "anullsrc=r=44100:cl=mono",
                "-c:v", "copy", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
                av_delay_mp4,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert rc_av.returncode == 0, f"Failed to create av_delay fixture: {rc_av.stderr.decode(errors='ignore')}"

        # Fixture B: VFR MP4 with irregular frame durations (triggers heavy CFR upsampling duplicates in default imageio)
        img_dir = os.path.join(tmpdir, "vfr_imgs")
        os.makedirs(img_dir, exist_ok=True)
        concat_txt = os.path.join(tmpdir, "vfr_concat.txt")
        with open(concat_txt, "w", encoding="utf-8") as f:
            for i, arr in enumerate(frames_np):
                png_p = os.path.join(img_dir, f"{i:03d}.png")
                imageio.imwrite(png_p, arr)
                f.write(f"file '{png_p.replace(chr(92), '/')}'\n")
                if i < n_unique - 1:
                    f.write(f"duration {0.04 if i % 2 == 0 else 0.16}\n")
        vfr_mp4 = os.path.join(tmpdir, "vfr.mp4")
        vfr_mode_args = ["-fps_mode", "vfr"] if params[0] == "-fps_mode" else ["-vsync", "vfr"]
        rc_vfr = subprocess.run(
            [
                ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
                *vfr_mode_args, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "1",
                vfr_mp4,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert rc_vfr.returncode == 0, f"Failed to create vfr fixture: {rc_vfr.stderr.decode(errors='ignore')}"

        def _decode_r_ids(pil_frames):
            return [int(round((float(np.asarray(im)[..., 0].mean()) - 10.0) / 10.0)) for im in pil_frames]

        # 1) Confirm default imageio.get_reader (no passthrough) DOES inject duplicate frames on both fixtures
        for bad_path in (av_delay_mp4, vfr_mp4):
            raw_rdr = imageio.get_reader(bad_path)
            try:
                raw_default = [Image.fromarray(fr).convert("RGB") for fr in raw_rdr]
            finally:
                raw_rdr.close()
            assert len(raw_default) > n_unique, f"Expected default imageio CFR duplication on {bad_path}, got {len(raw_default)}"
            assert count_consecutive_near_duplicate_frames(raw_default) > 0

        # 2) Verify infer_vfi.read_video_frames eliminates ALL CFR duplicate frames
        for path in (av_delay_mp4, vfr_mp4):
            frames_read, fps_read = read_video_frames(path)
            assert len(frames_read) == n_unique, f"Expected {n_unique} passthrough frames for {path}, got {len(frames_read)}"
            assert _decode_r_ids(frames_read) == list(range(n_unique)), f"Frame order mismatch on {path}: {_decode_r_ids(frames_read)}"
            assert count_consecutive_near_duplicate_frames(frames_read) == 0
            assert fps_read > 0.0
            assert count_video_frames_passthrough(path) == n_unique

            # Also check max_frames truncation
            frames_17, _ = read_video_frames(path, max_frames=17)
            assert len(frames_17) == 17 and _decode_r_ids(frames_17) == list(range(17))

        # 3) Verify benchmark manifest_schema.load_task_raw_gt_frames & prepare_manifests probe
        task = BenchmarkClipTask(
            clip_id="vfr_test",
            dataset="openvidhd_val",
            subset="17f_4x",
            interp_factor=4,
            num_frames=17,
            keyframe_positions=[0, 4, 8, 12, 16],
            interp_positions=[i for i in range(17) if i % 4 != 0],
            source_video_path=vfr_mp4,
            gt_frame_indices=list(range(17)),
            fps=10.0,
        )
        gt_bench, _ = load_task_raw_gt_frames(task)
        assert len(gt_bench) == 17 and _decode_r_ids(gt_bench) == list(range(17))

        ok_24, _ = _probe_video_min_frames_and_fps(vfr_mp4, required_frames=24)
        ok_25, _ = _probe_video_min_frames_and_fps(vfr_mp4, required_frames=25)
        assert ok_24 is True and ok_25 is False, (
            f"Passthrough probe should accept 24f and reject 25f on 24-frame VFR video, got ({ok_24}, {ok_25})"
        )

        # 4) Verify OpenVidHDVFIDataset imageio fallback decodes exact non-zero window indices without duplicates
        manifest_jsonl = os.path.join(tmpdir, "curated.jsonl")
        with open(manifest_jsonl, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "path": "av_delay.mp4",
                        "start_frame": 5,
                        "end_frame": 23,
                        "sample_stride": 1,
                        "media_type": "video",
                    }
                )
                + "\n"
            )
        ds = OpenVidHDVFIDataset(
            base_path=tmpdir,
            metadata_path=manifest_jsonl,
            num_frames=17,
            vfi_stride=4,
            height=64,
            width=64,
            max_pixels=64 * 64,
            random_temporal_crop=False,
        )
        ds._has_decord = False  # Force imageio passthrough fallback
        sample = ds[0]
        assert len(sample["video"]) == 17
        assert len(sample["vfi_video"]) == 5
        assert _decode_r_ids(sample["video"]) == list(range(5, 22))
        assert _decode_r_ids(sample["vfi_video"]) == [5, 9, 13, 17, 21]
        assert count_consecutive_near_duplicate_frames(sample["vfi_video"]) == 0
    print("  -> Passed!")


def test_review_fixes_final_ckpt_infer_refresh_dit_forward_and_corrupt_probe():
    print("[Test 11] Verifying P1-1 final_checkpoint.json (no duplicate save), P2-5 infer refresh, P2-8 WanModel.forward & P2-9 corrupt probe...")
    import json
    from types import SimpleNamespace
    import accelerate
    import imageio
    from diffsynth.diffusion.logger import ModelLogger
    from diffsynth.models.wan_video_dit import WanModel
    from diffsynth.pipelines.wan_video import model_fn_wan_video
    from examples.wanvideo.vfi.benchmark.prepare_manifests import build_openvidhd_val_manifests
    from examples.wanvideo.vfi.video_io import probe_video_min_frames_passthrough
    from infer_vfi import process_single_gt_video, process_single_low_fps_video

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1) P1-1 / P1-2: Accelerate epoch-remainder flush stops at micro-step 18 (not 20),
        #    saves `step-18.safetensors` ONCE (no duplicate save), and records `final_checkpoint.json`.
        class _TinyDataset(torch.utils.data.Dataset):
            load_from_cache = False

            def __len__(self):
                return 10  # 10 % 4 == 2 -> 3 updates in epoch 0, +2 updates (8 micro) in epoch 1 -> micro 18

            def __getitem__(self, idx):
                return torch.ones(4, dtype=torch.float32) * float(idx + 1)

        class _TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 2)

            def trainable_modules(self):
                return self.parameters()

            def export_trainable_state_dict(self, state_dict, remove_prefix=None):
                return state_dict

            def forward(self, x):
                return (self.lin(x) ** 2).mean()

        class _SpyModelLogger(ModelLogger):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.saved_names: list[str] = []

            def save_model(self, accelerator, model, file_name):
                self.saved_names.append(file_name)
                return super().save_model(accelerator, model, file_name)

        train_out = os.path.join(tmpdir, "train_early_stop")
        acc = accelerate.Accelerator(gradient_accumulation_steps=4, cpu=True)
        spy_logger = _SpyModelLogger(train_out)
        train_args = SimpleNamespace(
            output_path=train_out,
            num_epochs=3,
            max_train_steps=5,
            gradient_accumulation_steps=4,
            save_steps=4,
            learning_rate=1e-3,
            weight_decay=0.0,
            warm_up_steps=1,
            customized_optimizer=None,
            dataset_num_workers=0,
            enable_model_cpu_offload=False,
            enable_optimizer_cpu_offload=False,
            cpu_offload_split_threshold=None,
            use_manifest_weights=False,
        )
        launch_vfi_training_task(acc, _TinyDataset(), _TinyModel(), spy_logger, args=train_args)

        assert spy_logger.num_steps == 18, f"Expected early stop at micro-step 18, got {spy_logger.num_steps}"
        assert spy_logger.saved_names.count("step-18.safetensors") == 1, (
            f"Expected `step-18.safetensors` to be saved exactly once, got {spy_logger.saved_names}"
        )
        meta = read_final_checkpoint_metadata(train_out)
        assert meta is not None, f"Missing {FINAL_CHECKPOINT_META_FILENAME}"
        assert meta["final_checkpoint_name"] == "step-18.safetensors"
        assert meta["completed_updates"] == 5
        assert meta["logger_micro_steps"] == 18
        assert meta["stopped_early"] is True
        resolved_ok = resolve_final_checkpoint_path(train_out, expected_max_train_steps=5)
        assert resolved_ok is not None and resolved_ok.endswith("step-18.safetensors")
        assert resolve_final_checkpoint_path(train_out, expected_max_train_steps=6) is None

        # 2) P2-5: `infer_vfi` refreshes `input_low` & `gt` when `skip_existing=False`, preserves when `True`
        src_frames = [np.full((64, 64, 3), [30 + i * 10, 40, 50], dtype=np.uint8) for i in range(9)]
        src_mp4 = os.path.join(tmpdir, "src_gt.mp4")
        imageio.mimwrite(src_mp4, src_frames, fps=16, quality=10)

        class _StubPipe:
            def __call__(self, **kwargs):
                vfi_vid = kwargs["vfi_video"]
                stride = int(kwargs.get("vfi_stride", 4))
                nf = (len(vfi_vid) - 1) * stride + 1
                h, w = int(kwargs["height"]), int(kwargs["width"])
                return [Image.fromarray(np.full((h, w, 3), 120, dtype=np.uint8)) for _ in range(nf)]

        infer_out = os.path.join(tmpdir, "infer_refresh")
        paths_s1 = build_output_paths(infer_out, "src_gt", "step-1000")
        stale_short = [Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)) for _ in range(2)]
        save_video_silent(stale_short, paths_s1["input_low"], fps=4.0, quality=7)
        save_video_silent(stale_short, paths_s1["gt"], fps=16.0, quality=7)

        common_infer_args = SimpleNamespace(
            gt_video=src_mp4,
            vfi_stride=4,
            vfi_spatial_divisor=16,
            spatial_mode="pad",
            height=64,
            width=64,
            first_clip_only=False,
            num_gt_frames=None,
            num_low_frames=None,
            chunk_low_frames=17,
            replace_keyframes=False,
            output_fps=None,
            video_quality=7,
            save_inputs=True,
            save_side_by_side=False,
            skip_existing=False,
            prompt="test",
            negative_prompt="",
            cfg_scale=1.0,
            num_inference_steps=1,
            sigma_shift=5.0,
            seed=0,
            vfi_channel_order="latent_first",
            vfi_cond_mode="repeat",
            vfi_pre_interp_mode="linear",
            vfi_use_mask=True,
            tiled=False,
            tile_size_h=30,
            tile_size_w=52,
            tile_stride_h=15,
            tile_stride_w=26,
            device="cpu",
            warmup_runs=0,
        )
        # Active re-run (`skip_existing=False`) MUST overwrite stale 2-frame `input_low` (3f) & `gt` (9f)
        process_single_gt_video(_StubPipe(), src_mp4, infer_out, "src_gt", "step-1000", common_infer_args, "[T]", False)
        low_after_gt = [f for f in imageio.get_reader(paths_s1["input_low"])]
        gt_after_gt = [f for f in imageio.get_reader(paths_s1["gt"])]
        assert len(low_after_gt) == 3, f"Expected refreshed 3-frame input_low, got {len(low_after_gt)}"
        assert len(gt_after_gt) == 9, f"Expected refreshed 9-frame gt, got {len(gt_after_gt)}"

        # Low-FPS mode active re-run (`skip_existing=False`) also overwrites stale 2-frame `input_low` (9f)
        low_out = os.path.join(tmpdir, "infer_refresh_low")
        paths_low = build_output_paths(low_out, "src_gt", "step-1000")
        save_video_silent(stale_short, paths_low["input_low"], fps=16.0, quality=7)
        low_args = SimpleNamespace(**vars(common_infer_args))
        low_args.gt_video = None
        process_single_low_fps_video(_StubPipe(), src_mp4, low_out, "src_gt", "step-1000", low_args, "[T]", False)
        low_after_low = [f for f in imageio.get_reader(paths_low["input_low"])]
        assert len(low_after_low) == 9, f"Expected refreshed 9-frame low-fps input_low, got {len(low_after_low)}"

        # With `skip_existing=True` on a new checkpoint tag, existing `input_low` is preserved
        save_video_silent(stale_short, paths_low["input_low"], fps=16.0, quality=7)
        low_args.skip_existing = True
        process_single_low_fps_video(_StubPipe(), src_mp4, low_out, "src_gt", "step-2000", low_args, "[T]", False)
        low_preserved = [f for f in imageio.get_reader(paths_low["input_low"])]
        assert len(low_preserved) == 2, f"Expected preserved 2-frame input_low when skip_existing=True, got {len(low_preserved)}"

        # 3) P2-8: Direct `WanModel.forward(x, timestep, context, y=y)` works for VFI and matches `model_fn_wan_video`
        torch.manual_seed(0)
        mini_dit = WanModel(
            dim=48,
            in_dim=36,
            ffn_dim=96,
            out_dim=16,
            text_dim=32,
            freq_dim=16,
            eps=1e-6,
            patch_size=(1, 2, 2),
            num_heads=2,
            num_layers=1,
            has_image_input=False,
            require_vae_embedding=True,
            require_clip_embedding=False,
        ).eval()
        x_lat = torch.randn(1, 16, 5, 4, 4)
        y_cond = torch.randn(1, 20, 5, 4, 4)
        ts = torch.tensor([500.0])
        ctx = torch.randn(1, 6, 32)
        with torch.no_grad():
            out_direct = mini_dit(x_lat, ts, ctx, y=y_cond)
            out_pipe = model_fn_wan_video(dit=mini_dit, latents=x_lat, timestep=ts, context=ctx, y=y_cond)
        assert out_direct.shape == (1, 16, 5, 4, 4), f"Unexpected WanModel.forward output shape: {out_direct.shape}"
        assert torch.allclose(out_direct, out_pipe, atol=1e-5), "WanModel.forward diverged from model_fn_wan_video!"

        # 4) P2-9: Corrupt/unopenable MP4 returns `(False, 0.0)` and does NOT abort OpenVidHD-Val manifest building
        vdir = os.path.join(tmpdir, "mixed_videos")
        os.makedirs(vdir, exist_ok=True)
        bad_empty = os.path.join(vdir, "00_empty.mp4")
        open(bad_empty, "wb").close()
        bad_garbage = os.path.join(vdir, "01_corrupt.mp4")
        with open(bad_garbage, "wb") as f:
            f.write(b"not a valid mp4 container at all" * 10)
        good_mp4 = os.path.join(vdir, "02_valid.mp4")
        imageio.mimwrite(
            good_mp4,
            [np.full((64, 64, 3), i * 10, dtype=np.uint8) for i in range(18)],
            fps=24,
            quality=10,
        )
        assert probe_video_min_frames_passthrough(bad_empty, required_frames=17) == (False, 0.0)
        assert probe_video_min_frames_passthrough(bad_garbage, required_frames=17) == (False, 0.0)
        ok_good, fps_good = probe_video_min_frames_passthrough(good_mp4, required_frames=17)
        assert ok_good is True and fps_good > 0.0

        man_out = os.path.join(tmpdir, "val_manifests")
        val_paths = build_openvidhd_val_manifests(
            videos_dir=vdir,
            output_dir=man_out,
            interp_factors=[4],
            num_videos=5,
            clip_length=17,
            seed=0,
        )
        assert len(val_paths) == 1
        with open(val_paths[0], "r", encoding="utf-8") as f:
            val_data = json.load(f)
        assert len(val_data["clips"]) == 1 and val_data["clips"][0]["source_video_path"].endswith("02_valid.mp4")
    print("  -> Passed!")


def test_codex_review_fixes_budget_grad_accum_infer_guard_and_chunk_timing():
    print("[Test 12] Verifying #1 budget check, #5 infer tag/skip guard, #6 grad-accum sync & #11 chunked first-clip timing...")
    import json
    from types import SimpleNamespace
    import yaml
    from accelerate.commands.launch import launch_command_parser, _validate_launch_command
    from train_vfi import (
        resolve_effective_gradient_accumulation_steps,
        resolve_final_checkpoint_path,
        write_final_checkpoint_metadata,
    )
    from infer_vfi import (
        build_infer_run_config,
        extract_ckpt_step_tag,
        run_first_clip_timed_inference,
        validate_infer_skip_existing_meta,
        write_infer_run_meta,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1) #1: Under-budget checkpoint (`completed_updates=1563`, `max_train_steps=2000`) MUST be rejected
        exp_dir = os.path.join(tmpdir, "exp_truncated")
        os.makedirs(exp_dir, exist_ok=True)
        ckpt_trunc = os.path.join(exp_dir, "step-6250.safetensors")
        with open(ckpt_trunc, "wb") as f:
            f.write(b"stub-weights")
        write_final_checkpoint_metadata(
            output_path=exp_dir,
            final_checkpoint_name="step-6250.safetensors",
            completed_updates=1563,
            logger_micro_steps=6250,
            max_train_steps=2000,
            gradient_accumulation_steps=4,
            save_steps=2000,
            num_epochs=1,
            stopped_early=False,
        )
        assert resolve_final_checkpoint_path(exp_dir, expected_max_train_steps=2000) is None, (
            "Under-budget checkpoint (1563 < 2000 updates) MUST NOT be accepted as final!"
        )
        assert resolve_final_checkpoint_path(exp_dir, expected_max_train_steps=1563) == os.path.abspath(ckpt_trunc)

        # Full-budget checkpoint (2000 updates) passes
        exp_full = os.path.join(tmpdir, "exp_full")
        os.makedirs(exp_full, exist_ok=True)
        ckpt_full = os.path.join(exp_full, "step-7998.safetensors")
        with open(ckpt_full, "wb") as f:
            f.write(b"stub-weights-full")
        write_final_checkpoint_metadata(
            output_path=exp_full,
            final_checkpoint_name="step-7998.safetensors",
            completed_updates=2000,
            logger_micro_steps=7998,
            max_train_steps=2000,
            gradient_accumulation_steps=4,
            save_steps=2000,
            num_epochs=5,
            stopped_early=True,
        )
        assert resolve_final_checkpoint_path(exp_full, expected_max_train_steps=2000) == os.path.abspath(ckpt_full)
        # #2: Over-budget checkpoint (4000 != 3125) and missing `completed_updates` MUST also be rejected
        exp_over = os.path.join(tmpdir, "exp_over_budget")
        os.makedirs(exp_over, exist_ok=True)
        ckpt_over = os.path.join(exp_over, "step-16000.safetensors")
        with open(ckpt_over, "wb") as f:
            f.write(b"stub-weights-over")
        write_final_checkpoint_metadata(
            output_path=exp_over,
            final_checkpoint_name="step-16000.safetensors",
            completed_updates=4000,
            logger_micro_steps=16000,
            max_train_steps=4000,
            gradient_accumulation_steps=4,
            save_steps=2000,
            num_epochs=5,
            stopped_early=True,
        )
        assert resolve_final_checkpoint_path(exp_over, expected_max_train_steps=3125) is None, (
            "Over-budget checkpoint (4000 != 3125) MUST NOT be reused for fixed-budget 3125 comparison!"
        )
        assert resolve_final_checkpoint_path(exp_over, expected_max_train_steps=3125, exact_updates=False) == os.path.abspath(ckpt_over)
        exp_missing_u = os.path.join(tmpdir, "exp_missing_u")
        os.makedirs(exp_missing_u, exist_ok=True)
        ckpt_mu = os.path.join(exp_missing_u, "step-12500.safetensors")
        with open(ckpt_mu, "wb") as f:
            f.write(b"stub-weights-missing-u")
        write_final_checkpoint_metadata(
            output_path=exp_missing_u,
            final_checkpoint_name="step-12500.safetensors",
            completed_updates=None,
            logger_micro_steps=12500,
            max_train_steps=3125,
            gradient_accumulation_steps=4,
            save_steps=2000,
            num_epochs=5,
            stopped_early=False,
        )
        assert resolve_final_checkpoint_path(exp_missing_u, expected_max_train_steps=3125) is None, (
            "Metadata missing `completed_updates` MUST NOT auto-skip fixed-budget training!"
        )

        # 2) #5: Distinct experiments sharing `step-4000.safetensors` produce distinct tags & config guard blocks mismatch
        c_rep = os.path.join(tmpdir, "repeat", "step-4000.safetensors")
        c_fw = os.path.join(tmpdir, "framewise", "step-4000.safetensors")
        os.makedirs(os.path.dirname(c_rep), exist_ok=True)
        os.makedirs(os.path.dirname(c_fw), exist_ok=True)
        with open(c_rep, "wb") as f:
            f.write(b"rep")
        with open(c_fw, "wb") as f:
            f.write(b"fw")
        assert extract_ckpt_step_tag(c_rep, None) == "repeat_step-4000"
        assert extract_ckpt_step_tag(c_fw, None) == "framewise_step-4000"

        infer_out = os.path.join(tmpdir, "infer_guard_out")
        base_args = SimpleNamespace(
            gt_video="dummy.mp4",
            dit_checkpoint=c_rep,
            lora_checkpoint=None,
            lora_alpha=1.0,
            vfi_in_dim=100,
            vfi_cond_mode="repeat",
            vfi_pre_interp_mode="linear",
            vfi_use_mask=True,
            vfi_channel_order="latent_first",
            vfi_stride=4,
            spatial_mode="resize_crop",
            height=480,
            width=832,
            first_clip_only=True,
            num_low_frames=None,
            num_gt_frames=None,
            chunk_low_frames=17,
            cfg_scale=1.0,
            num_inference_steps=50,
            sigma_shift=5.0,
            seed=0,
            replace_keyframes=False,
            tiled=False,
        )
        cfg1 = build_infer_run_config(base_args)
        write_infer_run_meta(infer_out, "shared_tag", cfg1)
        # Same config passes
        validate_infer_skip_existing_meta(infer_out, "shared_tag", cfg1, [("dummy.mp4", "vid0")])
        # Different checkpoint under same explicit `--ckpt_tag` MUST fail fast
        args_diff_ckpt = SimpleNamespace(**{**vars(base_args), "dit_checkpoint": c_fw, "vfi_cond_mode": "framewise"})
        cfg2 = build_infer_run_config(args_diff_ckpt)
        try:
            validate_infer_skip_existing_meta(infer_out, "shared_tag", cfg2, [("dummy.mp4", "vid0")])
            raise AssertionError("Expected RuntimeError when checkpoint/config changed under --skip_existing!")
        except RuntimeError as err:
            assert "dit_checkpoint" in str(err) and "vfi_cond_mode" in str(err)

        # #6 & #7: `infer_vfi` tracks prompt / prompt_cache_fp AND binds per-video completion to config_hash + source_video_fp
        from infer_vfi import (
            build_output_paths as _infer_out_paths,
            commit_video_task_meta,
            compute_infer_run_config_hash,
            is_video_task_complete as _infer_task_complete,
        )
        pc_a = os.path.join(tmpdir, "prompt_a.pt")
        pc_b = os.path.join(tmpdir, "prompt_b.pt")
        save_cached_prompt_context(pc_a, "prompt A", torch.zeros((1, 4, 8)))
        save_cached_prompt_context(pc_b, "prompt B", torch.ones((1, 4, 8)))
        cfg_p1 = build_infer_run_config(SimpleNamespace(**{**vars(base_args), "prompt": "prompt A", "cached_prompt_emb_path": pc_a}))
        cfg_p2 = build_infer_run_config(SimpleNamespace(**{**vars(base_args), "prompt": "prompt A", "cached_prompt_emb_path": pc_b}))
        cfg_p3 = build_infer_run_config(SimpleNamespace(**{**vars(base_args), "prompt": "prompt B", "cached_prompt_emb_path": None}))
        assert cfg_p1 != cfg_p2, "Swapping prompt cache file MUST change infer_vfi config!"
        assert cfg_p1 != cfg_p3, "Changing prompt MUST change infer_vfi config!"

        dir_a = os.path.join(tmpdir, "src_a")
        dir_b = os.path.join(tmpdir, "src_b")
        os.makedirs(dir_a, exist_ok=True)
        os.makedirs(dir_b, exist_ok=True)
        vid_a = os.path.join(dir_a, "movie.mp4")
        vid_b = os.path.join(dir_b, "movie.mp4")
        with open(vid_a, "wb") as f:
            f.write(b"video-bytes-A")
        with open(vid_b, "wb") as f:
            f.write(b"video-bytes-B-longer")
        pv_out = os.path.join(tmpdir, "per_video_out")
        pv_args = SimpleNamespace(**{**vars(base_args), "gt_video": None, "save_inputs": False, "save_side_by_side": False})
        pv_paths = _infer_out_paths(pv_out, "movie", "t1")
        os.makedirs(os.path.dirname(pv_paths["vfi"]), exist_ok=True)
        with open(pv_paths["vfi"], "wb") as f:
            f.write(b"mp4-stub")
        h_old = compute_infer_run_config_hash(cfg_p1)
        h_new = compute_infer_run_config_hash(cfg_p2)
        commit_video_task_meta(pv_out, "movie", "t1", vid_a, h_old)
        assert _infer_task_complete(pv_out, "movie", "t1", pv_args, video_path=vid_a, expected_config_hash=h_old) is True
        # Interrupted overwrite with new config hash MUST NOT skip video committed under old hash
        assert _infer_task_complete(pv_out, "movie", "t1", pv_args, video_path=vid_a, expected_config_hash=h_new) is False
        # Same-named video from another directory (`src_b/movie.mp4`) MUST NOT be skipped
        assert _infer_task_complete(pv_out, "movie", "t1", pv_args, video_path=vid_b, expected_config_hash=h_old) is False

        # 3) #6 & #8: Effective gradient accumulation resolution & ZeRO-2 YAML (both direct launch and CLI override)
        from accelerate.utils.launch import prepare_deepspeed_cmd_env

        fake_acc = SimpleNamespace(gradient_accumulation_steps=4)
        assert resolve_effective_gradient_accumulation_steps(fake_acc, configured_grad_accum=2) == 4
        fake_ds_model = SimpleNamespace(gradient_accumulation_steps=lambda: 8)
        assert resolve_effective_gradient_accumulation_steps(fake_acc, configured_grad_accum=2, model=fake_ds_model) == 8

        zero2_yaml = os.path.join(REPO_ROOT, "examples", "wanvideo", "vfi", "scripts", "accelerate_config_zero2.yaml")
        with open(zero2_yaml, "r", encoding="utf-8") as yf:
            z2_cfg = yaml.safe_load(yf)
        assert "gradient_accumulation_steps" not in z2_cfg["deepspeed_config"], (
            "ZeRO-2 YAML must omit `gradient_accumulation_steps` so direct launch does not set env `auto`!"
        )
        launch_parser = launch_command_parser()
        # Direct launch without CLI `--gradient_accumulation_steps` must leave env unset (no `int('auto')` ValueError)
        parsed_direct = _validate_launch_command(
            launch_parser.parse_args(["--config_file", zero2_yaml, "examples/wanvideo/vfi/train_vfi.py"])
        )[0]
        parsed_direct.deepspeed_fields_from_accelerate_config = ""
        _, env_direct = prepare_deepspeed_cmd_env(parsed_direct)
        assert env_direct.get("ACCELERATE_GRADIENT_ACCUMULATION_STEPS") is None
        # Script launch with explicit `--gradient_accumulation_steps 2` sets env to '2'
        parsed_2 = _validate_launch_command(
            launch_parser.parse_args(
                ["--config_file", zero2_yaml, "--gradient_accumulation_steps", "2", "examples/wanvideo/vfi/train_vfi.py"]
            )
        )[0]
        parsed_2.deepspeed_fields_from_accelerate_config = ""
        _, env_cli2 = prepare_deepspeed_cmd_env(parsed_2)
        assert env_cli2.get("ACCELERATE_GRADIENT_ACCUMULATION_STEPS") == "2"

        # 4) #11: Chunked `--first_clip_only` (`17` low frames with `chunk_low_frames=9` -> 2 chunks)
        #    MUST accumulate non-zero encoder/dit/decoder timings & total steps.
        class _TimedStubPipe:
            device = "cpu"

            def __init__(self):
                self.calls = 0

            def __call__(self, **kwargs):
                self.calls += 1
                vfi_vid = kwargs["vfi_video"]
                stride = int(kwargs.get("vfi_stride", 4))
                nf = (len(vfi_vid) - 1) * stride + 1
                h, w = int(kwargs["height"]), int(kwargs["width"])
                ts = kwargs.get("timing_stats")
                if isinstance(ts, dict):
                    ts["encoder_s"] = 0.12
                    ts["dit_s"] = 0.80
                    ts["decoder_s"] = 0.25
                    ts["num_inference_steps"] = int(kwargs.get("num_inference_steps", 10))
                return [Image.fromarray(np.full((h, w, 3), 64, dtype=np.uint8)) for _ in range(nf)]

        stub_pipe = _TimedStubPipe()
        raw_17 = [Image.fromarray(np.full((64, 64, 3), i * 10, dtype=np.uint8)) for i in range(17)]
        chunk_args = SimpleNamespace(
            vfi_stride=4,
            vfi_spatial_divisor=16,
            spatial_mode="pad",
            height=64,
            width=64,
            chunk_low_frames=9,
            replace_keyframes=False,
            warmup_runs=0,
            prompt="test",
            negative_prompt="",
            cfg_scale=1.0,
            num_inference_steps=10,
            sigma_shift=5.0,
            seed=0,
            vfi_channel_order="latent_first",
            vfi_cond_mode="repeat",
            vfi_pre_interp_mode="linear",
            vfi_use_mask=True,
            tiled=False,
            tile_size_h=30,
            tile_size_w=52,
            tile_stride_h=15,
            tile_stride_w=26,
        )
        preds_65, eff_17, lat = run_first_clip_timed_inference(
            stub_pipe, raw_17, chunk_args, show_progress=False, need_warmup=False
        )
        assert stub_pipe.calls == 2, f"Expected 2 chunks for 17 frames with chunk_low_frames=9, got {stub_pipe.calls}"
        assert len(preds_65) == 65 and len(eff_17) == 17
        assert abs(lat["encoder_s"] - 0.24) < 1e-6, f"Unexpected chunked encoder_s: {lat}"
        assert abs(lat["dit_s"] - 1.60) < 1e-6, f"Unexpected chunked dit_s: {lat}"
        assert abs(lat["decoder_s"] - 0.50) < 1e-6, f"Unexpected chunked decoder_s: {lat}"
        assert lat["num_inference_steps"] == 20
        assert abs(lat["dit_per_step_s"] - 0.08) < 1e-6

        # 4) `infer_vfi.py` 2x-via-4x[::2] subsampling (single-window & chunked) + config hash isolation
        from examples.wanvideo.vfi.infer_vfi import run_vfi_inference_preprocessed

        class _Linear4xPipe:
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
                    for k in range(s):
                        val = int(round(v0 + (v1 - v0) * (k / float(s))))
                        out.append(Image.fromarray(np.full((h, w, 3), val, dtype=np.uint8)))
                out.append(kf[-1])
                return out

        args_2x = SimpleNamespace(**vars(chunk_args))
        args_2x.vfi_stride = 2
        args_2x.vfi_trained_stride = 4
        args_2x.vfi_stride_policy = "auto"
        args_2x.chunk_low_frames = 3

        p2x_single = _Linear4xPipe()
        kf_2 = [Image.fromarray(np.full((32, 32, 3), v, dtype=np.uint8)) for v in (0, 100)]
        res_2x_single = run_vfi_inference_preprocessed(p2x_single, kf_2, (0, 0, 0, 0), args_2x, show_progress=False)
        assert p2x_single.seen_strides == [4]
        assert [int(np.asarray(im)[0, 0, 0]) for im in res_2x_single] == [0, 50, 100]

        p2x_chunk = _Linear4xPipe()
        kf_5 = [Image.fromarray(np.full((32, 32, 3), v, dtype=np.uint8)) for v in (0, 40, 80, 120, 160)]
        res_2x_chunk = run_vfi_inference_preprocessed(p2x_chunk, kf_5, (0, 0, 0, 0), args_2x, show_progress=False)
        assert p2x_chunk.seen_strides == [4, 4]
        assert [int(np.asarray(im)[0, 0, 0]) for im in res_2x_chunk] == [0, 20, 40, 60, 80, 100, 120, 140, 160]

        cfg_2x = build_infer_run_config(args_2x)
        assert cfg_2x.get("vfi_exec_stride") == 4 and cfg_2x.get("vfi_output_subsample") == 2
        cfg_4x = build_infer_run_config(chunk_args)
        assert "vfi_exec_stride" not in cfg_4x and "vfi_output_subsample" not in cfg_4x
    print("  -> Passed!")


def test_framewise_token_concat_mode():
    print("[Test 13] Verifying `framewise_token` (token-concat VFI: aligned 3D RoPE, t_cond=0 hook, B=2->4 CFG, pure LoRA & strict resolver)...")
    import json
    from types import SimpleNamespace
    from safetensors.torch import save_file as st_save_file
    from diffsynth.diffusion import DiffusionTrainingModule
    from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d

    # 1) Slot-aligned `compute_vfi_cond_frame_indices` + collision & non-aligned rejection
    idx_4x = compute_vfi_cond_frame_indices(num_cond_frames=17, target_latent_t=17, vfi_stride=4)
    assert idx_4x.tolist() == list(range(17)), f"Unexpected 4x indices: {idx_4x.tolist()}"
    idx_8x = compute_vfi_cond_frame_indices(num_cond_frames=9, target_latent_t=17, vfi_stride=8)
    assert idx_8x.tolist() == [0, 2, 4, 6, 8, 10, 12, 14, 16], f"Unexpected 8x indices: {idx_8x.tolist()}"
    idx_2x_via_4x = compute_vfi_cond_frame_indices(num_cond_frames=2, target_latent_t=2, vfi_stride=4)
    assert idx_2x_via_4x.tolist() == [0, 1]
    idx_explicit = compute_vfi_cond_frame_indices(
        num_cond_frames=3, target_latent_t=17, keyframe_positions=[0, 8, 24]
    )
    assert idx_explicit.tolist() == [0, 2, 6]

    for bad_kwargs in (
        {"num_cond_frames": 3, "target_latent_t": 2, "vfi_stride": 2},
        {"num_cond_frames": 3, "target_latent_t": 3, "vfi_stride": 3},
        {"num_cond_frames": 3, "target_latent_t": 4, "vfi_stride": 6},
        {"num_cond_frames": 3, "target_latent_t": 5, "keyframe_positions": [0, 2, 4]},
        {"num_cond_frames": 3, "target_latent_t": 5, "keyframe_positions": [0, 4, 4]},
        {"num_cond_frames": 3, "target_latent_t": 5, "keyframe_positions": [0, 8, 4]},
        {"num_cond_frames": 2, "target_latent_t": 2, "keyframe_positions": [0, 8]},
    ):
        try:
            compute_vfi_cond_frame_indices(**bad_kwargs)
            raise AssertionError(f"Expected ValueError for {bad_kwargs}")
        except ValueError:
            pass

    # 2) `VFIShapeInitializer` & `VFIEmbedder`: no duplicate tail frames, sparse N_low tokens, no `first_frame_latents`
    shape_unit = WanVideoUnit_VFIShapeInitializer()
    kf_5 = [Image.fromarray(np.full((32, 32, 3), i * 30, dtype=np.uint8)) for i in range(5)]
    out_init_8x = shape_unit.process(
        pipe=None, vfi_video=kf_5, vfi_stride=8, vfi_cond_mode="framewise_token",
        input_video=None, height=32, width=32, num_frames=None,
    )
    assert len(out_init_8x["vfi_video"]) == 5, "Must NOT append duplicate tail frames!"
    assert out_init_8x["num_frames"] == 33 and out_init_8x["vfi_target_num_frames"] == 33

    for bad_stride in (2, 3, 6):
        try:
            shape_unit.process(
                pipe=None, vfi_video=kf_5[:2], vfi_stride=bad_stride, vfi_cond_mode="framewise_token",
                input_video=None, height=32, width=32, num_frames=None,
            )
            raise AssertionError(f"VFIShapeInitializer must reject non-slot-aligned stride={bad_stride}")
        except ValueError:
            pass

    class _DummyFramewiseVAE48:
        z_dim = 48
        upsampling_factor = 16

        class _Model:
            z_dim = 48

            def clear_cache(self):
                pass

        model = _Model()

        def single_encode(self, frames_bt, device):
            b_n, _, t, h, w = frames_bt.shape
            assert t == 1
            return frames_bt.mean(dim=(1, 3, 4), keepdim=True).expand(b_n, 48, 1, h // 16, w // 16).clone()

    stub_pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    stub_pipe.vae = _DummyFramewiseVAE48()
    stub_pipe.dit = _make_mini_wan_dit(
        in_dim=48, out_dim=48, seperated_timestep=True, fuse_vae_embedding_in_latents=True, require_vae_embedding=False
    )
    expand_wan_dit_for_vfi(stub_pipe.dit, in_dim=48, base_in_dim=48, vfi_cond_mode="framewise_token")
    assert stub_pipe.dit.in_dim == 48
    assert stub_pipe.dit.require_vae_embedding is False
    assert stub_pipe.dit.fuse_vae_embedding_in_latents is False

    embed_unit = WanVideoUnit_VFIEmbedder()
    embed_out = embed_unit.process(
        pipe=stub_pipe, vfi_video=kf_5, vfi_stride=8, vfi_channel_order="latent_first",
        vfi_cond_mode="framewise_token", vfi_pre_interp_mode="linear", vfi_use_mask=False,
        vfi_rife_interpolator=None, num_frames=33, height=32, width=32,
        tiled=False, tile_size=(30, 52), tile_stride=(15, 26),
    )
    assert embed_out["y"] is None
    assert embed_out["vfi_cond_latents"].shape == (1, 48, 5, 2, 2)
    assert embed_out["vfi_cond_frame_indices"].tolist() == [0, 2, 4, 6, 8]
    assert "first_frame_latents" not in embed_out

    fused_unit = WanVideoUnit_ImageEmbedderFused()
    fused_out = fused_unit.process(
        pipe=stub_pipe, input_image=kf_5[0], latents=torch.zeros(1, 48, 9, 2, 2),
        height=32, width=32, tiled=False, tile_size=(30, 52), tile_stride=(15, 26),
    )
    assert fused_out == {}, "fuse_vae_embedding_in_latents=False must prevent `first_frame_latents` injection!"

    # 3) Direct `DiTBlock[0]` forward_pre_hook verification (t_mod_seq & aligned 3D RoPE) + model_fn == WanModel.forward
    torch.manual_seed(77)
    for base_ch, sep_ts in ((16, False), (48, True)):
        dit_tok = _make_mini_wan_dit(
            in_dim=base_ch, out_dim=base_ch, seperated_timestep=sep_ts,
            fuse_vae_embedding_in_latents=False, require_vae_embedding=False,
        ).eval()
        expand_wan_dit_for_vfi(dit_tok, in_dim=base_ch, base_in_dim=base_ch, vfi_cond_mode="framewise_token")

        latents = torch.randn(1, base_ch, 5, 4, 4)
        cond_lat = torch.randn(1, base_ch, 3, 4, 4)
        cond_idx = torch.tensor([0, 2, 4], dtype=torch.long)
        context = torch.randn(1, 6, 64)
        ts = torch.tensor([450.0])

        captured = {}

        def _hook(module, args, kwargs):
            captured["x"] = args[0].detach().clone()
            captured["t_mod_pos"] = args[2]
            captured["freqs"] = args[3].detach().clone()
            captured["t_mod_seq"] = kwargs.get("t_mod_seq").detach().clone() if kwargs.get("t_mod_seq") is not None else None

        handle = dit_tok.blocks[0].register_forward_pre_hook(_hook, with_kwargs=True)
        try:
            with torch.no_grad():
                out_fn = model_fn_wan_video(
                    dit=dit_tok, latents=latents, timestep=ts, context=context,
                    vfi_cond_mode="framewise_token", vfi_cond_latents=cond_lat, vfi_cond_frame_indices=cond_idx,
                )
        finally:
            handle.remove()

        L_tgt = 5 * 2 * 2
        L_cond = 3 * 2 * 2
        assert out_fn.shape == latents.shape
        assert captured["x"].shape == (1, L_tgt + L_cond, dit_tok.dim)
        assert captured["t_mod_pos"] is None, "DiTBlock must receive 4D `t_mod_seq`, not 3D `t_mod`!"
        assert captured["t_mod_seq"] is not None and captured["t_mod_seq"].shape == (1, L_tgt + L_cond, 6, dit_tok.dim)

        with torch.no_grad():
            t_exp_tgt = dit_tok.time_projection(
                dit_tok.time_embedding(sinusoidal_embedding_1d(dit_tok.freq_dim, ts).to(latents.dtype))
            ).unflatten(1, (6, dit_tok.dim))
            t_exp_zero = dit_tok.time_projection(
                dit_tok.time_embedding(sinusoidal_embedding_1d(dit_tok.freq_dim, torch.zeros_like(ts)).to(latents.dtype))
            ).unflatten(1, (6, dit_tok.dim))
        assert torch.allclose(captured["t_mod_seq"][:, :L_tgt], t_exp_tgt.unsqueeze(1).expand(-1, L_tgt, -1, -1), atol=1e-6)
        assert torch.allclose(captured["t_mod_seq"][:, L_tgt:], t_exp_zero.unsqueeze(1).expand(-1, L_cond, -1, -1), atol=1e-6)
        assert (t_exp_tgt - t_exp_zero).abs().max().item() > 1e-4, "Target & cond AdaLN modulations must differ for t > 0!"

        # Check aligned 3D RoPE exact equality with target slots [0, 2, 4]
        freqs_tgt = captured["freqs"][:L_tgt].view(5, 2, 2, -1)
        freqs_cond = captured["freqs"][L_tgt:].view(3, 2, 2, -1)
        assert torch.equal(freqs_cond[0], freqs_tgt[0])
        assert torch.equal(freqs_cond[1], freqs_tgt[2])
        assert torch.equal(freqs_cond[2], freqs_tgt[4])

        # Verify `WanModel.forward` == `model_fn_wan_video`
        with torch.no_grad():
            out_direct = dit_tok(
                latents, ts, context,
                vfi_cond_latents=cond_lat, vfi_cond_frame_indices=cond_idx,
            )
            assert (out_fn - out_direct).abs().max().item() < 1e-6

            # Legacy 7-positional-arg call: `(x, timestep, context, clip_feature, y, use_gc, use_gc_offload)`
            out_pos_legacy = dit_tok(latents, ts, context, None, None, True, False)
            out_kw_legacy = dit_tok(
                latents, ts, context, clip_feature=None, y=None,
                use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False,
            )
            assert out_pos_legacy.shape == latents.shape
            assert (out_pos_legacy - out_kw_legacy).abs().max().item() < 1e-6

            # Conditioning content & RoPE slot sensitivity
            out_alt_lat = model_fn_wan_video(
                dit=dit_tok, latents=latents, timestep=ts, context=context,
                vfi_cond_mode="framewise_token", vfi_cond_latents=torch.randn_like(cond_lat),
                vfi_cond_frame_indices=cond_idx,
            )
            out_alt_idx = model_fn_wan_video(
                dit=dit_tok, latents=latents, timestep=ts, context=context,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_lat,
                vfi_cond_frame_indices=torch.tensor([0, 1, 3], dtype=torch.long),
            )
            assert (out_fn - out_alt_lat).abs().max().item() > 1e-5
            assert (out_fn - out_alt_idx).abs().max().item() > 1e-5

    # 4) Fail-fast guards (missing cond/indices, non-None y, first_frame_latents, USP/TeaCache/sliding_window)
    #    + native Wan2.2 TI2V `fuse_vae_embedding_in_latents=True` untouched path
    dit_48 = _make_mini_wan_dit(
        in_dim=48, out_dim=48, seperated_timestep=True, fuse_vae_embedding_in_latents=False, require_vae_embedding=False
    ).eval()
    lat_1 = torch.randn(1, 48, 5, 4, 4)
    cond_1 = torch.randn(1, 48, 5, 4, 4)
    idx_1 = torch.arange(5, dtype=torch.long)
    ctx_1 = torch.randn(1, 6, 64)
    ts_1 = torch.tensor([300.0])

    for bad_call, exc_type in (
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=None, vfi_cond_frame_indices=None), ValueError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=None), ValueError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=None, vfi_cond_frame_indices=idx_1), ValueError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1, y=torch.zeros_like(lat_1)), ValueError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1, first_frame_latents=lat_1[:, :, :1]), ValueError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1, use_unified_sequence_parallel=True), NotImplementedError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1, tea_cache=object()), NotImplementedError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1, sliding_window_size=3, sliding_window_stride=1), NotImplementedError),
        (dict(vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1, fuse_vae_embedding_in_latents=True), NotImplementedError),
    ):
        try:
            with torch.no_grad():
                model_fn_wan_video(dit=dit_48, latents=lat_1, timestep=ts_1, context=ctx_1, **bad_call)
            raise AssertionError(f"Expected {exc_type.__name__} for {bad_call}")
        except exc_type:
            pass

    # Verify native Wan2.2 TI2V per-token timestep path (`fuse_vae_embedding_in_latents=True`, no VFI token cond) still works!
    dit_native_ti2v = _make_mini_wan_dit(
        in_dim=48, out_dim=48, seperated_timestep=True, fuse_vae_embedding_in_latents=True, require_vae_embedding=False
    ).eval()
    with torch.no_grad():
        out_native = model_fn_wan_video(
            dit=dit_native_ti2v, latents=lat_1, timestep=ts_1, context=ctx_1, fuse_vae_embedding_in_latents=True
        )
    assert out_native.shape == lat_1.shape

    # 5) CFG merge `B=2 -> B=4` numerical equivalence + `cfg_scale=1.0` CFG Merge boundary check
    torch.manual_seed(123)
    lat_b2 = torch.randn(2, 48, 5, 4, 4)
    cond_b2 = torch.randn(2, 48, 3, 4, 4)
    idx_b2 = torch.tensor([0, 2, 4], dtype=torch.long)
    ts_b2 = torch.tensor([200.0, 750.0])
    ctx_posi_b2 = torch.randn(2, 6, 64)
    ctx_nega_b2 = torch.randn(2, 6, 64)
    ctx_merged_b4 = torch.cat([ctx_posi_b2, ctx_nega_b2], dim=0)

    with torch.no_grad():
        out_posi = model_fn_wan_video(
            dit=dit_48, latents=lat_b2, timestep=ts_b2, context=ctx_posi_b2,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_b2, vfi_cond_frame_indices=idx_b2,
        )
        out_nega = model_fn_wan_video(
            dit=dit_48, latents=lat_b2, timestep=ts_b2, context=ctx_nega_b2,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_b2, vfi_cond_frame_indices=idx_b2,
        )
        out_merged = model_fn_wan_video(
            dit=dit_48, latents=lat_b2, timestep=ts_b2, context=ctx_merged_b4,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_b2, vfi_cond_frame_indices=idx_b2,
        )
    assert out_merged.shape == (4, 48, 5, 4, 4)
    assert (out_merged - torch.cat([out_posi, out_nega], dim=0)).abs().max().item() < 1e-5

    # `WanVideoUnit_CfgMerger` boundary: `cfg_scale=5.0` merges `vfi_cond_latents`, `cfg_scale=1.0` keeps batch unchanged
    merger = WanVideoUnit_CfgMerger()
    sh_cfg5, pos_cfg5, neg_cfg5 = merger.process(
        None,
        inputs_shared={"cfg_merge": True, "cfg_scale": 5.0, "vfi_cond_latents": cond_b2},
        inputs_posi={"context": ctx_posi_b2},
        inputs_nega={"context": ctx_nega_b2},
    )
    assert sh_cfg5["context"].shape == (4, 6, 64)
    assert sh_cfg5["vfi_cond_latents"].shape == (4, 48, 3, 4, 4)
    assert pos_cfg5 == {} and neg_cfg5 == {}

    sh_cfg1, pos_cfg1, neg_cfg1 = merger.process(
        None,
        inputs_shared={"cfg_merge": True, "cfg_scale": 1.0, "vfi_cond_latents": cond_b2},
        inputs_posi={"context": ctx_posi_b2},
        inputs_nega={"context": ctx_posi_b2},
    )
    assert "context" not in sh_cfg1 and pos_cfg1["context"].shape == (2, 6, 64)
    assert sh_cfg1["vfi_cond_latents"].shape == (2, 48, 3, 4, 4), "cfg_scale=1.0 must NOT double vfi_cond_latents!"
    with torch.no_grad():
        out_cfg1_merged_flag = model_fn_wan_video(
            dit=dit_48, latents=lat_b2, timestep=ts_b2,
            vfi_cond_mode="framewise_token", vfi_cond_frame_indices=idx_b2,
            **sh_cfg1, **pos_cfg1,
        )
    assert out_cfg1_merged_flag.shape == (2, 48, 5, 4, 4)
    assert (out_cfg1_merged_flag - out_posi).abs().max().item() < 1e-6

    # 6) Full & pure LoRA `FlowMatchSFTLoss` + frame-0 noise/loss supervision check + decoupled LoRA resume/reload
    pipe_full = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_full.scheduler.set_timesteps(1000, training=True)
    pipe_full.dit = copy.deepcopy(dit_48).train()
    pipe_full.dit.requires_grad_(True)

    inp_lat = torch.randn(1, 48, 5, 4, 4)
    train_inputs = {
        "input_latents": inp_lat,
        "vfi_cond_mode": "framewise_token",
        "vfi_cond_latents": cond_1,
        "vfi_cond_frame_indices": idx_1,
        "context": ctx_1,
        "use_gradient_checkpointing": True,
        "use_gradient_checkpointing_offload": False,
    }
    assert "first_frame_latents" not in train_inputs
    # Prove frame 0 participates in FlowMatchSFTLoss (perturbing frame 0 with identical seed MUST change loss)
    torch.manual_seed(999)
    loss_a = FlowMatchSFTLoss(pipe_full, **copy.deepcopy(train_inputs))
    inp_lat_f0 = inp_lat.clone()
    inp_lat_f0[:, :, 0:1] += 2.0
    train_inputs_f0 = dict(train_inputs, input_latents=inp_lat_f0)
    torch.manual_seed(999)
    loss_b = FlowMatchSFTLoss(pipe_full, **copy.deepcopy(train_inputs_f0))
    assert abs(loss_a.item() - loss_b.item()) > 1e-4, "Target frame 0 MUST participate in FlowMatchSFTLoss!"

    opt_full = torch.optim.AdamW(pipe_full.dit.parameters(), lr=1e-3)
    loss_full = FlowMatchSFTLoss(pipe_full, **copy.deepcopy(train_inputs))
    assert torch.isfinite(loss_full).item()
    loss_full.backward()
    assert pipe_full.dit.patch_embedding.weight.grad.abs().sum().item() > 0.0
    assert pipe_full.dit.time_embedding[0].weight.grad.abs().sum().item() > 0.0
    assert pipe_full.dit.time_projection[1].weight.grad.abs().sum().item() > 0.0
    assert pipe_full.dit.head.head.weight.grad.abs().sum().item() > 0.0
    opt_full.step()

    # Pure LoRA on 48ch `framewise_token` (patch_embedding stays frozen; decoupled LoRA export + reload)
    tm = DiffusionTrainingModule()
    pipe_lora = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_lora.scheduler.set_timesteps(1000, training=True)
    pipe_lora.dit = copy.deepcopy(dit_48)
    tm.pipe = pipe_lora
    tm.switch_pipe_to_training_mode(
        pipe_lora,
        trainable_models=None,
        lora_base_model="dit",
        lora_target_modules="q,k,v,o,ffn.0,ffn.2",
        lora_rank=4,
    )
    assert not pipe_lora.dit.patch_embedding.weight.requires_grad, "Pure LoRA `framewise_token` keeps patch_embedding frozen!"
    opt_lora = torch.optim.AdamW(tm.trainable_modules(), lr=1e-3)
    loss_lora = FlowMatchSFTLoss(pipe_lora, **copy.deepcopy(train_inputs))
    loss_lora.backward()
    assert pipe_lora.dit.patch_embedding.weight.grad is None
    opt_lora.step()

    exported_lora_sd = tm.export_trainable_state_dict(tm.state_dict(), remove_prefix="pipe.dit.")
    assert "patch_embedding.weight" not in exported_lora_sd, "Pure LoRA export should not contain frozen patch_embedding!"
    assert any("lora_A" in k for k in exported_lora_sd)

    # Reload pure LoRA for inference via `load_vfi_lora_and_patch_embedding`
    pipe_reload = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_reload.dit = copy.deepcopy(dit_48)
    load_vfi_lora_and_patch_embedding(
        pipe_reload, checkpoint=exported_lora_sd, alpha=1.0,
        vfi_cond_mode="framewise_token", verbose=0,
    )
    assert pipe_reload.dit.in_dim == 48 and pipe_reload.dit.require_vae_embedding is False
    pipe_lora.dit.eval()
    pipe_reload.dit.eval()
    with torch.no_grad():
        out_lora_trained = model_fn_wan_video(
            dit=pipe_lora.dit, latents=lat_1, timestep=ts_1, context=ctx_1,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1,
        )
        out_lora_reloaded = model_fn_wan_video(
            dit=pipe_reload.dit, latents=lat_1, timestep=ts_1, context=ctx_1,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1,
        )
    assert (out_lora_trained - out_lora_reloaded).abs().max().item() < 1e-5

    # Verify decoupled LoRA resume (`WanVFITrainingModule._load_lora_and_patch_checkpoint`) works with pure LoRA
    from train_vfi import WanVFITrainingModule
    pipe_resume = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_resume.dit = copy.deepcopy(dit_48)
    resume_tm = WanVFITrainingModule.__new__(WanVFITrainingModule)
    torch.nn.Module.__init__(resume_tm)
    resume_tm.pipe = pipe_resume
    resume_tm.switch_pipe_to_training_mode(
        pipe_resume, trainable_models=None, lora_base_model="dit",
        lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=4,
    )
    resume_tm._load_lora_and_patch_checkpoint(exported_lora_sd)
    pipe_resume.dit.eval()
    with torch.no_grad():
        out_lora_resumed = model_fn_wan_video(
            dit=pipe_resume.dit, latents=lat_1, timestep=ts_1, context=ctx_1,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_1, vfi_cond_frame_indices=idx_1,
        )
    assert (out_lora_trained - out_lora_resumed).abs().max().item() < 1e-5

    # 6b) `WanVFITrainingModule.forward` stale `.pth` cache & cross-mode fail-fast guards
    def _make_stub_vfi_tm(cond_mode, stride=4, use_mask=False):
        m = WanVFITrainingModule.__new__(WanVFITrainingModule)
        torch.nn.Module.__init__(m)
        stub_p = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
        stub_p.units = []
        m.pipe = stub_p
        m.vfi_cond_mode = cond_mode
        m.vfi_stride = stride
        m.vfi_use_mask = use_mask
        m.task = "sft:train"
        m.task_to_loss = {"sft:train": lambda pipe, sh, pos, neg: torch.tensor(1.0)}
        return m

    tm_tok_guard = _make_stub_vfi_tm("framewise_token", stride=4, use_mask=False)
    stale_cache_cases = [
        # Stale `framewise` channel-concat cache passed to `framewise_token` training
        ({"vfi_cond_mode": "framewise", "vfi_stride": 4, "vfi_use_mask": True, "y": torch.zeros(1, 52, 5, 4, 4)}, {}, {}),
        # Legacy cache missing `vfi_cond_mode` key with only `y` (no token cond tensors)
        ({"vfi_stride": 4, "y": torch.zeros(1, 52, 5, 4, 4)}, {}, {}),
        # Stride mismatch in cached inputs
        ({"vfi_cond_mode": "framewise_token", "vfi_stride": 8, "vfi_use_mask": False, "y": None, "vfi_cond_latents": cond_1, "vfi_cond_frame_indices": idx_1}, {}, {}),
        # Missing `vfi_cond_frame_indices`
        ({"vfi_cond_mode": "framewise_token", "vfi_stride": 4, "vfi_use_mask": False, "y": None, "vfi_cond_latents": cond_1}, {}, {}),
        # Forbidden `first_frame_latents` in token mode
        ({"vfi_cond_mode": "framewise_token", "vfi_stride": 4, "vfi_use_mask": False, "y": None, "vfi_cond_latents": cond_1, "vfi_cond_frame_indices": idx_1, "first_frame_latents": lat_1[:, :, :1]}, {}, {}),
    ]
    for bad_inputs in stale_cache_cases:
        try:
            tm_tok_guard.forward({}, inputs=bad_inputs)
            raise AssertionError(f"Expected ValueError for stale/invalid token cache keys={list(bad_inputs[0].keys())}")
        except ValueError:
            pass
    # Valid token cache succeeds
    ok_tok_loss = tm_tok_guard.forward(
        {},
        inputs=(
            {"vfi_cond_mode": "framewise_token", "vfi_stride": 4, "vfi_use_mask": False, "y": None, "vfi_cond_latents": cond_1, "vfi_cond_frame_indices": idx_1},
            {},
            {},
        ),
    )
    assert float(ok_tok_loss.item()) == 1.0

    # Reverse direction: channel-concat trainer rejects token cache or missing `y`
    tm_ch_guard = _make_stub_vfi_tm("framewise", stride=4, use_mask=True)
    for bad_ch_inputs in (
        ({"vfi_cond_mode": "framewise_token", "y": None, "vfi_cond_latents": cond_1, "vfi_cond_frame_indices": idx_1}, {}, {}),
        ({"vfi_cond_mode": "framewise", "y": None}, {}, {}),
    ):
        try:
            tm_ch_guard.forward({}, inputs=bad_ch_inputs)
            raise AssertionError("Expected ValueError for invalid channel-concat cache!")
        except ValueError:
            pass

    # 7) Strict config resolver: 48ch/16ch no-auto-infer without metadata, pure LoRA with/without metadata, corrupted metadata
    with tempfile.TemporaryDirectory() as tmp:
        # 7a) 48ch Full ckpt WITHOUT vfi_model_config.json -> auto MUST raise ValueError; explicit succeeds
        dir_no_meta = os.path.join(tmp, "no_meta_48")
        os.makedirs(dir_no_meta, exist_ok=True)
        ckpt_48 = os.path.join(dir_no_meta, "step-40.safetensors")
        st_save_file({"patch_embedding.weight": torch.zeros(3072, 48, 1, 2, 2)}, ckpt_48)
        ch, is_direct = detect_vfi_checkpoint_in_dim(dit_checkpoint=ckpt_48)
        assert ch == 48 and is_direct is True

        try:
            resolve_vfi_cond_config(dit_checkpoint=ckpt_48, vfi_cond_mode="auto")
            raise AssertionError("48ch ckpt without metadata MUST NOT auto-infer framewise_token!")
        except ValueError:
            pass

        cfg_exp = resolve_vfi_cond_config(dit_checkpoint=ckpt_48, vfi_cond_mode="framewise_token")
        assert cfg_exp["base_in_dim"] == 48 and cfg_exp["in_dim"] == 48
        assert cfg_exp["vfi_use_mask"] is False and cfg_exp["spatial_divisor"] == 32
        assert cfg_exp["is_direct_vfi_ckpt"] is True

        # Reject explicit channel-concat mode or explicit use_mask=True on 48ch ckpt
        for bad_kw in (
            dict(dit_checkpoint=ckpt_48, vfi_cond_mode="framewise"),
            dict(dit_checkpoint=ckpt_48, vfi_cond_mode="framewise_token", vfi_use_mask=True),
        ):
            try:
                resolve_vfi_cond_config(**bad_kw)
                raise AssertionError(f"Expected ValueError for {bad_kw}")
            except ValueError:
                pass

        # 7b) 48ch Full ckpt WITH valid vfi_model_config.json -> auto resolves cleanly
        dir_with_meta = os.path.join(tmp, "with_meta_48")
        os.makedirs(dir_with_meta, exist_ok=True)
        ckpt_48_m = os.path.join(dir_with_meta, "step-40.safetensors")
        st_save_file({"patch_embedding.weight": torch.zeros(3072, 48, 1, 2, 2)}, ckpt_48_m)
        cfg_path = save_vfi_model_config(
            dir_with_meta, vfi_cond_mode="framewise_token", vfi_use_mask=True, base_in_dim=48
        )
        with open(cfg_path, "r", encoding="utf-8") as f:
            saved_json = json.load(f)
        assert saved_json["in_dim"] == 48 and saved_json["vfi_use_mask"] is False
        assert saved_json["vfi_token_use_mask"] is False and saved_json["vfi_token_use_stream_emb"] is False

        cfg_auto = resolve_vfi_cond_config(dit_checkpoint=ckpt_48_m, vfi_cond_mode="auto")
        assert cfg_auto["vfi_cond_mode"] == "framewise_token" and cfg_auto["in_dim"] == 48 and cfg_auto["vfi_use_mask"] is False

        # 7c) Pure LoRA (no patch_embedding.weight) WITH & WITHOUT vfi_model_config.json / training_args.json
        dir_lora_nometa = os.path.join(tmp, "lora_no_meta")
        os.makedirs(dir_lora_nometa, exist_ok=True)
        lora_pure = os.path.join(dir_lora_nometa, "step-40.safetensors")
        st_save_file({"blocks.0.self_attn.q.lora_A.default.weight": torch.zeros(4, 3072)}, lora_pure)
        try:
            resolve_vfi_cond_config(lora_checkpoint=lora_pure, vfi_cond_mode="auto")
            raise AssertionError("Pure LoRA without metadata MUST NOT guess vfi_cond_mode in auto mode!")
        except ValueError:
            pass
        # Pure LoRA without metadata & only default 1.3B base_model_id MUST refuse to guess 16ch vs 48ch
        try:
            resolve_vfi_cond_config(
                lora_checkpoint=lora_pure,
                vfi_cond_mode="framewise_token",
                base_model_id="Wan-AI/Wan2.1-T2V-1.3B",
            )
            raise AssertionError("Pure LoRA without reliable backbone hint MUST refuse to guess 16ch!")
        except ValueError:
            pass
        cfg_lora_exp = resolve_vfi_cond_config(
            lora_checkpoint=lora_pure, vfi_cond_mode="framewise_token", vae_path="/models/Wan2.2_VAE.pth"
        )
        assert cfg_lora_exp["base_in_dim"] == 48 and cfg_lora_exp["in_dim"] == 48 and cfg_lora_exp["vfi_use_mask"] is False

        # Pure LoRA with ONLY legacy `training_args.json` (`model_id_with_origin_paths` referencing 5B) -> MUST resolve 48ch!
        dir_lora_targs = os.path.join(tmp, "lora_training_args_5b")
        os.makedirs(dir_lora_targs, exist_ok=True)
        lora_targs = os.path.join(dir_lora_targs, "step-40.safetensors")
        st_save_file({"blocks.0.self_attn.q.lora_A.default.weight": torch.zeros(4, 3072)}, lora_targs)
        with open(os.path.join(dir_lora_targs, "training_args.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "vfi_cond_mode": "framewise_token",
                    "vfi_use_mask": False,
                    "model_id_with_origin_paths": (
                        "Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,"
                        "Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth"
                    ),
                },
                f,
            )
        cfg_lora_targs = resolve_vfi_cond_config(
            lora_checkpoint=lora_targs,
            vfi_cond_mode="auto",
            base_model_id="Wan-AI/Wan2.1-T2V-1.3B",
        )
        assert cfg_lora_targs["base_in_dim"] == 48 and cfg_lora_targs["in_dim"] == 48
        assert cfg_lora_targs["vfi_cond_mode"] == "framewise_token"

        dir_lora_meta = os.path.join(tmp, "lora_with_meta")
        os.makedirs(dir_lora_meta, exist_ok=True)
        lora_pure_m = os.path.join(dir_lora_meta, "step-40.safetensors")
        st_save_file({"blocks.0.self_attn.q.lora_A.default.weight": torch.zeros(4, 3072)}, lora_pure_m)
        save_vfi_model_config(dir_lora_meta, vfi_cond_mode="framewise_token", base_in_dim=48)
        cfg_lora_auto = resolve_vfi_cond_config(lora_checkpoint=lora_pure_m, vfi_cond_mode="auto")
        assert cfg_lora_auto["base_in_dim"] == 48 and cfg_lora_auto["in_dim"] == 48
        assert cfg_lora_auto["vfi_cond_mode"] == "framewise_token"
        cfg_lora_same = resolve_vfi_cond_config(lora_checkpoint=lora_pure_m, vfi_cond_mode="framewise_token")
        assert cfg_lora_same["in_dim"] == 48

        # Cross-family explicit override on pure LoRA (`framewise_token` -> `framewise`/`repeat`/`pre_interp`) MUST fail!
        for bad_override in ("framewise", "repeat", "pre_interp"):
            try:
                resolve_vfi_cond_config(lora_checkpoint=lora_pure_m, vfi_cond_mode=bad_override)
                raise AssertionError(
                    f"Pure 5B token LoRA MUST reject cross-family explicit override `{bad_override}`!"
                )
            except ValueError:
                pass

        # Reverse cross-family explicit override (`framewise` 100ch metadata -> `framewise_token`) MUST also fail!
        dir_lora_ch = os.path.join(tmp, "lora_channel_meta")
        os.makedirs(dir_lora_ch, exist_ok=True)
        lora_ch = os.path.join(dir_lora_ch, "step-40.safetensors")
        st_save_file({"blocks.0.self_attn.q.lora_A.default.weight": torch.zeros(4, 3072)}, lora_ch)
        save_vfi_model_config(dir_lora_ch, vfi_cond_mode="framewise", vfi_use_mask=True, base_in_dim=48)
        try:
            resolve_vfi_cond_config(lora_checkpoint=lora_ch, vfi_cond_mode="framewise_token")
            raise AssertionError("Channel-concat LoRA metadata MUST reject explicit `framewise_token` override!")
        except ValueError:
            pass

        # 7d) Corrupted / contradictory metadata MUST Fail-Fast
        corrupt_cases = [
            ("bad_json", "{not valid json", 48),
            ("mask_true", json.dumps({"base_in_dim": 48, "in_dim": 48, "vfi_cond_mode": "framewise_token", "vfi_use_mask": True}), 48),
            ("mode_repeat_on_48", json.dumps({"base_in_dim": 48, "in_dim": 48, "vfi_cond_mode": "repeat", "vfi_use_mask": False}), 48),
            ("base_vs_indim_conflict", json.dumps({"base_in_dim": 48, "in_dim": 36, "vfi_cond_mode": "framewise", "vfi_use_mask": True}), 48),
            ("token_mode_on_100ch", json.dumps({"base_in_dim": 48, "in_dim": 48, "vfi_cond_mode": "framewise_token", "vfi_use_mask": False}), 100),
            ("invalid_mode_name", json.dumps({"base_in_dim": 48, "in_dim": 48, "vfi_cond_mode": "nonexistent_mode", "vfi_use_mask": False}), 48),
        ]
        for case_name, raw_text, ckpt_ch in corrupt_cases:
            cdir = os.path.join(tmp, f"corrupt_{case_name}")
            os.makedirs(cdir, exist_ok=True)
            cckpt = os.path.join(cdir, "step-10.safetensors")
            st_save_file({"patch_embedding.weight": torch.zeros(3072, ckpt_ch, 1, 2, 2)}, cckpt)
            with open(os.path.join(cdir, "vfi_model_config.json"), "w", encoding="utf-8") as f:
                f.write(raw_text)
            try:
                resolve_vfi_cond_config(dit_checkpoint=cckpt, vfi_cond_mode="auto")
                raise AssertionError(f"Expected ValueError for corrupted metadata case `{case_name}`")
            except ValueError:
                pass

        # 8) Verify `launch_vfi_training_task` stats: checkpoint save time excluded from `update_s`
        #    AND `log_train_stats=False` performs zero `.item()` / `.detach()` reads on `loss`
        import time
        import accelerate

        class _TinyDataset(torch.utils.data.Dataset):
            load_from_cache = False
            sampling_weights = None

            def __len__(self):
                return 8

            def __getitem__(self, idx):
                return {"x": torch.ones(4)}

        loss_read_counts = {"direct_item": 0, "derived_item": 0, "detach": 0}

        class _SpyLossTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, base_tensor):
                return torch.Tensor._make_subclass(cls, base_tensor, require_grad=base_tensor.requires_grad)

            def item(self):
                if getattr(self, "_is_direct_loss", False):
                    loss_read_counts["direct_item"] += 1
                else:
                    loss_read_counts["derived_item"] += 1
                return super().item()

            def detach(self):
                loss_read_counts["detach"] += 1
                return super().detach()

        class _TinyModel(torch.nn.Module):
            def __init__(self, spy=False):
                super().__init__()
                self.w = torch.nn.Parameter(torch.ones(4))
                self.spy = spy

            def trainable_modules(self):
                return self.parameters()

            def forward(self, data, inputs=None):
                out = ((self.w - 0.5) ** 2).mean()
                if self.spy:
                    # Keep autograd graph intact while intercepting direct `.item()` / `.detach()`
                    out_spy = out.as_subclass(_SpyLossTensor)
                    out_spy._is_direct_loss = True
                    return out_spy
                return out

        class _TinyLogger:
            def __init__(self, out_dir, save_delay_s=0.0):
                self.out_dir = out_dir
                self.num_steps = 0
                self.save_delay_s = save_delay_s

            def save_model(self, accelerator, model, file_name):
                if self.save_delay_s > 0:
                    time.sleep(self.save_delay_s)
                p = os.path.join(self.out_dir, file_name)
                os.makedirs(self.out_dir, exist_ok=True)
                with open(p, "wb") as f:
                    f.write(b"ok")

            def on_step_end(self, accelerator, model, save_steps, loss=None):
                self.num_steps += 1
                if save_steps is not None and self.num_steps % save_steps == 0:
                    self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

            def on_epoch_end(self, accelerator, model, epoch_id):
                self.save_model(accelerator, model, f"epoch-{epoch_id}.safetensors")

            def on_training_end(self, accelerator, model, save_steps):
                if save_steps is not None and self.num_steps % save_steps != 0:
                    self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

        # 8a) `log_train_stats=True` with slow `step-4` save: save time MUST be excluded from `update_durations_s`
        smoke_out = os.path.join(tmp, "smoke_stats")
        os.makedirs(smoke_out, exist_ok=True)
        smoke_acc = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        smoke_args = SimpleNamespace(
            output_path=smoke_out,
            gradient_accumulation_steps=2,
            num_epochs=2,
            max_train_steps=2,
            save_steps=4,
            learning_rate=1e-2,
            weight_decay=0.0,
            warm_up_steps=1,
            customized_optimizer=None,
            dataset_num_workers=0,
            enable_model_cpu_offload=False,
            enable_optimizer_cpu_offload=False,
            cpu_offload_split_threshold=None,
            use_manifest_weights=False,
            log_train_stats=True,
        )
        loss_read_counts["direct_item"] = 0
        loss_read_counts["derived_item"] = 0
        loss_read_counts["detach"] = 0
        launch_vfi_training_task(
            smoke_acc, _TinyDataset(), _TinyModel(spy=True), _TinyLogger(smoke_out, save_delay_s=0.06), smoke_args
        )
        assert loss_read_counts["direct_item"] == 0, (
            f"Even with log_train_stats=True, micro-step loss must not call `.item()` directly: {loss_read_counts}"
        )
        assert loss_read_counts["detach"] == 4
        assert loss_read_counts["derived_item"] == 7, (
            f"Expected derived GPU accum reads only at 2 sync_gradients boundaries (3x2) + final summary (1), got {loss_read_counts}"
        )
        stats_file = os.path.join(smoke_out, "train_stats_summary.json")
        assert os.path.isfile(stats_file), "Expected `train_stats_summary.json` when `--log_train_stats` is set!"
        with open(stats_file, "r", encoding="utf-8") as f:
            st_data = json.load(f)
        assert st_data["completed_updates"] == 2
        assert st_data["logger_micro_steps"] == 4
        assert st_data["all_ranks_finite"] is True
        assert st_data["per_rank_nonfinite_micro_steps"] == [0]
        assert len(st_data["update_durations_s"]) == 2
        assert len(st_data["checkpoint_save_durations_s"]) == 1
        assert st_data["checkpoint_save_durations_s"][0] >= 0.05, f"Expected save duration >= 0.05s, got {st_data}"
        assert st_data["total_checkpoint_save_s"] >= 0.05
        assert st_data["update_durations_s"][-1] < 0.045, (
            f"Checkpoint save time leaked into update_durations_s: {st_data}"
        )
        assert st_data["mean_update_s_steady"] < 0.045
        assert resolve_final_checkpoint_path(smoke_out, expected_max_train_steps=2) == os.path.join(smoke_out, "step-4.safetensors")

        # 8b) `log_train_stats=False`: zero `.item()` and zero `.detach()` reads on `loss`, no stats file written
        nostats_out = os.path.join(tmp, "no_stats_run")
        os.makedirs(nostats_out, exist_ok=True)
        nostats_acc = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        nostats_args = SimpleNamespace(**vars(smoke_args))
        nostats_args.output_path = nostats_out
        nostats_args.log_train_stats = False
        loss_read_counts["direct_item"] = 0
        loss_read_counts["derived_item"] = 0
        loss_read_counts["detach"] = 0
        launch_vfi_training_task(
            nostats_acc, _TinyDataset(), _TinyModel(spy=True), _TinyLogger(nostats_out), nostats_args
        )
        assert (
            loss_read_counts["direct_item"] == 0
            and loss_read_counts["derived_item"] == 0
            and loss_read_counts["detach"] == 0
        ), (
            f"`log_train_stats=False` must never read/sync loss scalar, got {loss_read_counts}"
        )
        assert not os.path.exists(os.path.join(nostats_out, "train_stats_summary.json"))
    print("  -> Passed!")


def test_framewise_token_asymmetric_kv_cache():
    print("[Test 14] Verifying asymmetric `framewise_token` + Condition KV-Cache (zero-leakage, fp32/bf16 parity, O(1) stale guards, CFG, chunking, seed & hash isolation)...")
    import copy
    import json
    import warnings
    from types import SimpleNamespace
    import accelerate
    from safetensors.torch import save_file as st_save_file
    from diffsynth.diffusion import FlowMatchScheduler
    from diffsynth.diffusion.base_pipeline import PipelineUnit
    from diffsynth.models.wan_video_dit import (
        VfiCondKVCache,
        prefill_vfi_cond_kv_cache,
    )
    from diffsynth.models.wan_video_vfi import is_vfi_asymmetric_token_mode
    from examples.wanvideo.vfi.train_vfi import WanVFITrainingModule, launch_vfi_training_task
    from examples.wanvideo.vfi.infer_vfi import (
        build_infer_run_config,
        compute_infer_run_config_hash,
        run_vfi_inference_preprocessed,
        summarize_latency_records,
    )

    torch.manual_seed(1234)
    dit = _make_mini_wan_dit(
        in_dim=48,
        out_dim=48,
        seperated_timestep=True,
        fuse_vae_embedding_in_latents=False,
        require_vae_embedding=False,
    ).eval()
    expand_wan_dit_for_vfi(dit, in_dim=48, base_in_dim=48, vfi_cond_mode="framewise_token")

    # ------------------------------------------------------------------
    # 1) Zero-leakage proof: Cond stream is strictly invariant to Target & timestep under `asymmetric`
    # ------------------------------------------------------------------
    lat_a = torch.randn(1, 48, 5, 4, 4)
    lat_b = torch.randn(1, 48, 5, 4, 4) * 50.0 + 17.0
    cond_a = torch.randn(1, 48, 5, 4, 4)
    cond_idx_4x = compute_vfi_cond_frame_indices(num_cond_frames=5, target_latent_t=5, vfi_stride=4)
    ctx_a = torch.randn(1, 4, 64)
    t_100 = torch.tensor([100.0])
    t_900 = torch.tensor([900.0])
    num_tgt_tokens = 5 * 2 * 2

    captured_cond = []

    def _capture_cond_hook(_mod, _inp, out):
        captured_cond.append(out[:, num_tgt_tokens:].detach().clone())

    handles = [blk.register_forward_hook(_capture_cond_hook) for blk in dit.blocks]
    try:
        with torch.no_grad():
            captured_cond.clear()
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
            )
            asym_cond_run1 = list(captured_cond)

            captured_cond.clear()
            _ = model_fn_wan_video(
                dit=dit, latents=lat_b, timestep=t_900, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
            )
            asym_cond_run2 = list(captured_cond)

            for blk_i, (c1, c2) in enumerate(zip(asym_cond_run1, asym_cond_run2)):
                diff = (c1 - c2).abs().max().item()
                assert diff == 0.0, f"Asymmetric cond stream leaked Target/timestep at block {blk_i}: diff={diff}"

            # Sanity check: under bidirectional, perturbing Target/timestep MUST change cond stream
            captured_cond.clear()
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="bidirectional",
            )
            bidir_cond_1 = list(captured_cond)
            captured_cond.clear()
            _ = model_fn_wan_video(
                dit=dit, latents=lat_b, timestep=t_900, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="bidirectional",
            )
            bidir_cond_2 = list(captured_cond)
            assert (bidir_cond_1[-1] - bidir_cond_2[-1]).abs().max().item() > 1e-4, (
                "Bidirectional sanity check failed: cond stream did not depend on target!"
            )
    finally:
        for h in handles:
            h.remove()

    # ------------------------------------------------------------------
    # 2) fp32 exact parity (model_fn_wan_video & WanModel.forward, B=1/B=2, 4x & 8x sparse)
    # ------------------------------------------------------------------
    for bs in (1, 2):
        for stride, n_cond in ((4, 5), (8, 3)):
            lat = torch.randn(bs, 48, 5, 4, 4)
            cond = torch.randn(bs, 48, n_cond, 4, 4)
            c_idx = compute_vfi_cond_frame_indices(num_cond_frames=n_cond, target_latent_t=5, vfi_stride=stride)
            ctx = torch.randn(bs, 4, 64)
            ts = torch.full((bs,), 350.0)
            with torch.no_grad():
                out_uncached = model_fn_wan_video(
                    dit=dit, latents=lat, timestep=ts, context=ctx,
                    vfi_cond_mode="framewise_token", vfi_cond_latents=cond,
                    vfi_cond_frame_indices=c_idx, vfi_token_attn_mode="asymmetric",
                )
                cache = prefill_vfi_cond_kv_cache(
                    dit, vfi_cond_latents=cond, vfi_cond_frame_indices=c_idx, context=ctx
                )
                out_cached = model_fn_wan_video(
                    dit=dit, latents=lat, timestep=ts, context=ctx,
                    vfi_cond_mode="framewise_token", vfi_cond_latents=cond,
                    vfi_cond_frame_indices=c_idx, vfi_token_attn_mode="asymmetric",
                    vfi_cond_kv_cache=cache,
                )
                diff_fn = (out_uncached - out_cached).abs().max().item()
                assert diff_fn < 1e-5, f"model_fn fp32 mismatch (B={bs}, stride={stride}): {diff_fn}"

                # Direct WanModel.forward parity
                out_dit_uncached = dit(
                    lat, ts, ctx,
                    vfi_cond_latents=cond, vfi_cond_frame_indices=c_idx,
                    vfi_token_attn_mode="asymmetric",
                )
                out_dit_cached = dit(
                    lat, ts, ctx,
                    vfi_cond_latents=cond, vfi_cond_frame_indices=c_idx,
                    vfi_token_attn_mode="asymmetric", vfi_cond_kv_cache=cache,
                )
                diff_dit = (out_dit_uncached - out_dit_cached).abs().max().item()
                assert diff_dit < 1e-5, f"WanModel.forward fp32 mismatch (B={bs}, stride={stride}): {diff_dit}"
                cache.clear()

    # ------------------------------------------------------------------
    # 3) Real bf16 single-step & 10-step FlowMatchScheduler multi-step cumulative error check
    # ------------------------------------------------------------------
    bf16_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dit_bf16 = copy.deepcopy(dit).to(device=bf16_dev, dtype=torch.bfloat16).eval()
    lat0_bf16 = torch.randn(1, 48, 5, 4, 4, device=bf16_dev, dtype=torch.bfloat16)
    cond_bf16 = torch.randn(1, 48, 5, 4, 4, device=bf16_dev, dtype=torch.bfloat16)
    ctx_bf16 = torch.randn(1, 4, 64, device=bf16_dev, dtype=torch.bfloat16)
    sched_u = FlowMatchScheduler("Wan")
    sched_c = FlowMatchScheduler("Wan")
    sched_u.set_timesteps(10, shift=5.0)
    sched_c.set_timesteps(10, shift=5.0)
    with torch.no_grad():
        x_u = lat0_bf16.clone()
        x_c = lat0_bf16.clone()
        cache_bf16 = prefill_vfi_cond_kv_cache(
            dit_bf16, vfi_cond_latents=cond_bf16, vfi_cond_frame_indices=cond_idx_4x,
            context=ctx_bf16, dtype=torch.bfloat16, device=bf16_dev,
        )
        for step_i, ts_val in enumerate(sched_u.timesteps):
            ts_t = ts_val.unsqueeze(0).to(device=bf16_dev, dtype=torch.bfloat16)
            pred_u = model_fn_wan_video(
                dit=dit_bf16, latents=x_u, timestep=ts_t, context=ctx_bf16,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_bf16,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
            )
            pred_c = model_fn_wan_video(
                dit=dit_bf16, latents=x_c, timestep=ts_t, context=ctx_bf16,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_bf16,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_bf16,
            )
            if step_i == 0:
                step0_max = (pred_u.float() - pred_c.float()).abs().max().item()
                assert step0_max < 5e-2, f"bf16 step-0 mismatch too large: {step0_max}"
            x_u = sched_u.step(pred_u, sched_u.timesteps[step_i], x_u)
            x_c = sched_c.step(pred_c, sched_c.timesteps[step_i], x_c)
        multi_mean_diff = (x_u.float() - x_c.float()).abs().mean().item()
        multi_max_diff = (x_u.float() - x_c.float()).abs().max().item()
        assert multi_mean_diff < 5e-3 and multi_max_diff < 5e-2, (
            f"bf16 10-step cumulative error too large: mean={multi_mean_diff:.6f}, max={multi_max_diff:.6f}"
        )
        cache_bf16.clear()

    # ------------------------------------------------------------------
    # 4) Training gradient flow, Gradient Checkpointing parity & inference-only guard
    # ------------------------------------------------------------------
    dit_tr1 = copy.deepcopy(dit).train()
    dit_tr2 = copy.deepcopy(dit).train()
    lat_tr = torch.randn(1, 48, 5, 4, 4, requires_grad=True)
    cond_tr1 = torch.randn(1, 48, 5, 4, 4, requires_grad=True)
    cond_tr2 = cond_tr1.detach().clone().requires_grad_(True)
    ctx_tr = torch.randn(1, 4, 64)
    ts_tr = torch.tensor([500.0])

    out_no_gc = model_fn_wan_video(
        dit=dit_tr1, latents=lat_tr, timestep=ts_tr, context=ctx_tr,
        use_gradient_checkpointing=False,
        vfi_cond_mode="framewise_token", vfi_cond_latents=cond_tr1,
        vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
    )
    loss_no_gc = out_no_gc.pow(2).mean()
    loss_no_gc.backward()

    out_gc = model_fn_wan_video(
        dit=dit_tr2, latents=lat_tr.detach().clone().requires_grad_(True), timestep=ts_tr, context=ctx_tr,
        use_gradient_checkpointing=True,
        vfi_cond_mode="framewise_token", vfi_cond_latents=cond_tr2,
        vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
    )
    loss_gc = out_gc.pow(2).mean()
    loss_gc.backward()

    assert abs(loss_no_gc.item() - loss_gc.item()) < 1e-5
    assert cond_tr1.grad is not None and torch.isfinite(cond_tr1.grad).all() and cond_tr1.grad.abs().max().item() > 0
    assert (cond_tr1.grad - cond_tr2.grad).abs().max().item() < 1e-5
    for pname in (
        "patch_embedding.weight",
        "blocks.0.self_attn.q.weight",
        "blocks.0.self_attn.k.weight",
        "blocks.0.self_attn.v.weight",
        "blocks.0.self_attn.o.weight",
        "blocks.0.cross_attn.q.weight",
        "blocks.0.ffn.0.weight",
        "time_embedding.0.weight",
    ):
        p1 = dict(dit_tr1.named_parameters())[pname]
        p2 = dict(dit_tr2.named_parameters())[pname]
        assert p1.grad is not None and torch.isfinite(p1.grad).all() and p1.grad.abs().max().item() > 0, (
            f"Missing/zero grad on `{pname}` under asymmetric training!"
        )
        assert (p1.grad - p2.grad).abs().max().item() < 1e-5, f"GC grad mismatch on `{pname}`!"

    # Inference-only guard: autograd enabled or gradient checkpointing MUST fail
    with torch.no_grad():
        cache_ro = prefill_vfi_cond_kv_cache(
            dit, vfi_cond_latents=cond_a, vfi_cond_frame_indices=cond_idx_4x, context=ctx_a
        )
    try:
        _ = prefill_vfi_cond_kv_cache(dit, vfi_cond_latents=cond_a, vfi_cond_frame_indices=cond_idx_4x, context=ctx_a)
        raise AssertionError("Expected RuntimeError calling prefill with grad enabled!")
    except RuntimeError:
        pass
    try:
        _ = model_fn_wan_video(
            dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
            vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
            vfi_cond_kv_cache=cache_ro,
        )
        raise AssertionError("Expected RuntimeError using vfi_cond_kv_cache with grad enabled!")
    except RuntimeError:
        pass
    with torch.no_grad():
        try:
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                use_gradient_checkpointing=True,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_ro,
            )
            raise AssertionError("Expected RuntimeError combining vfi_cond_kv_cache with gradient checkpointing!")
        except RuntimeError:
            pass

    # WanVFITrainingModule.forward MUST reject `vfi_cond_kv_cache`
    tm_guard = WanVFITrainingModule.__new__(WanVFITrainingModule)
    torch.nn.Module.__init__(tm_guard)
    tm_guard.pipe = SimpleNamespace(device="cpu", torch_dtype=torch.float32, units=[])
    tm_guard.task = "sft:train"
    tm_guard.vfi_cond_mode = "framewise_token"
    tm_guard.vfi_token_attn_mode = "asymmetric"
    tm_guard.vfi_stride = 4
    tm_guard.vfi_use_mask = False
    try:
        tm_guard.forward(
            {},
            inputs=(
                {
                    "vfi_cond_mode": "framewise_token",
                    "vfi_cond_latents": cond_a,
                    "vfi_cond_frame_indices": cond_idx_4x,
                    "vfi_cond_kv_cache": cache_ro,
                },
                {"context": ctx_a},
                {},
            ),
        )
        raise AssertionError("Expected ValueError passing vfi_cond_kv_cache to WanVFITrainingModule.forward!")
    except ValueError as err:
        assert "inference-only" in str(err)

    # ------------------------------------------------------------------
    # 5) P1-4: O(1) zero-sync cache invalidation / stale reuse rejection tests
    # ------------------------------------------------------------------
    with torch.no_grad():
        cond_same_shape_diff_vid = torch.randn_like(cond_a)
        ctx_same_shape_diff_txt = torch.randn_like(ctx_a)
        # 5a) Same-size different video -> ValueError
        try:
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_same_shape_diff_vid,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_ro,
            )
            raise AssertionError("Expected ValueError for same-shape different condition video!")
        except ValueError as err:
            assert "vfi_cond_latents" in str(err)

        # 5b) Same video, different text prompt -> ValueError
        try:
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_same_shape_diff_txt,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_ro,
            )
            raise AssertionError("Expected ValueError for same video with different text context!")
        except ValueError as err:
            assert "context" in str(err)

        # 5c) CFG positive/negative cache swap -> ValueError
        cache_nega = prefill_vfi_cond_kv_cache(
            dit, vfi_cond_latents=cond_a, vfi_cond_frame_indices=cond_idx_4x, context=ctx_same_shape_diff_txt
        )
        try:
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_nega,
            )
            raise AssertionError("Expected ValueError when swapping CFG negative cache onto positive branch!")
        except ValueError as err:
            assert "context" in str(err)
        cache_nega.clear()

        # 5d) In-place mutation of bound condition video -> _version changes -> ValueError
        cond_mut = cond_a.clone()
        cache_mut = prefill_vfi_cond_kv_cache(
            dit, vfi_cond_latents=cond_mut, vfi_cond_frame_indices=cond_idx_4x, context=ctx_a
        )
        cond_mut.add_(0.25)
        try:
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_mut,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_mut,
            )
            raise AssertionError("Expected ValueError on in-place mutation of vfi_cond_latents!")
        except ValueError as err:
            assert "vfi_cond_latents" in str(err)
        cache_mut.clear()

        # 5e) DiT switch (`dit2`) or in-place weight mutation -> ValueError
        dit_other = copy.deepcopy(dit).eval()
        try:
            _ = model_fn_wan_video(
                dit=dit_other, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_ro,
            )
            raise AssertionError("Expected ValueError when DiT instance switched!")
        except ValueError as err:
            assert "DiT" in str(err)

        cache_wmut = prefill_vfi_cond_kv_cache(
            dit_other, vfi_cond_latents=cond_a, vfi_cond_frame_indices=cond_idx_4x, context=ctx_a
        )
        dit_other.blocks[0].self_attn.k.weight.add_(1e-3)
        try:
            _ = model_fn_wan_video(
                dit=dit_other, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_wmut,
            )
            raise AssertionError("Expected ValueError when DiT weights mutated in-place!")
        except ValueError as err:
            assert "DiT" in str(err)
        cache_wmut.clear()

        # 5f) Bidirectional mode + KV cache -> ValueError; cleared cache -> ValueError
        try:
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="bidirectional",
                vfi_cond_kv_cache=cache_ro,
            )
            raise AssertionError("Expected ValueError combining bidirectional with vfi_cond_kv_cache!")
        except ValueError:
            pass
        cache_ro.clear()
        try:
            _ = model_fn_wan_video(
                dit=dit, latents=lat_a, timestep=t_100, context=ctx_a,
                vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
                vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
                vfi_cond_kv_cache=cache_ro,
            )
            raise AssertionError("Expected ValueError reusing cleared cache!")
        except ValueError:
            pass

        # 5g) Future `dit.vfi_token_cond_embed` hook guard
        dit_hook = copy.deepcopy(dit).eval()
        dit_hook.vfi_token_cond_embed = lambda xt, xc, meta: (xt, xc)
        try:
            _ = prefill_vfi_cond_kv_cache(
                dit_hook, vfi_cond_latents=cond_a, vfi_cond_frame_indices=cond_idx_4x, context=ctx_a
            )
            raise AssertionError("Expected NotImplementedError when hook lacks `is_cond_target_independent=True`!")
        except NotImplementedError:
            pass

        def _indep_hook(xt, xc, meta):
            return (xt + 0.1 if xt is not None else None), (xc - 0.1 if xc is not None else None)

        _indep_hook.is_cond_target_independent = True
        dit_hook.vfi_token_cond_embed = _indep_hook
        cache_hk = prefill_vfi_cond_kv_cache(
            dit_hook, vfi_cond_latents=cond_a, vfi_cond_frame_indices=cond_idx_4x, context=ctx_a
        )
        out_hk_u = model_fn_wan_video(
            dit=dit_hook, latents=lat_a, timestep=t_100, context=ctx_a,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
            vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
        )
        out_hk_c = model_fn_wan_video(
            dit=dit_hook, latents=lat_a, timestep=t_100, context=ctx_a,
            vfi_cond_mode="framewise_token", vfi_cond_latents=cond_a,
            vfi_cond_frame_indices=cond_idx_4x, vfi_token_attn_mode="asymmetric",
            vfi_cond_kv_cache=cache_hk,
        )
        assert (out_hk_u - out_hk_c).abs().max().item() < 1e-5
        cache_hk.clear()

    # ------------------------------------------------------------------
    # 6) End-to-end WanVideoPipeline.__call__ (CFG 1.0 / 2.5 split / 2.5 merge, consecutive calls, multi-chunk)
    # ------------------------------------------------------------------
    import diffsynth.pipelines.wan_video as wan_video_mod

    class _MiniVAE48(torch.nn.Module):
        z_dim = 48
        upsampling_factor = 16
        model = SimpleNamespace(z_dim=48, clear_cache=lambda: None)

        def single_encode(self, x, device):
            b = x.shape[0]
            # Deterministic pixel-dependent latent so different videos produce different latents
            h_l, w_l = x.shape[3] // 16, x.shape[4] // 16
            pooled = torch.nn.functional.adaptive_avg_pool2d(x[:, :, 0], (h_l, w_l))
            return pooled.repeat(1, 16, 1, 1).unsqueeze(2).to(device=device)

        def decode(self, z, device, tiled=False, tile_size=None, tile_stride=None):
            b, c, t, h, w = z.shape
            nf = (t - 1) * 4 + 1
            base = z[:, :3].mean(dim=2, keepdim=True).expand(b, 3, nf, h, w)
            return torch.nn.functional.interpolate(
                base.reshape(b * nf, 3, h, w), size=(h * 16, w * 16), mode="nearest"
            ).reshape(b, nf, 3, h * 16, w * 16).permute(0, 2, 1, 3, 4).clamp(-1.0, 1.0)

    class _StubPromptEmbedder(PipelineUnit):
        def __init__(self):
            super().__init__(
                seperate_cfg=True,
                input_params_posi={"prompt": "prompt", "positive": "positive"},
                input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
                output_params=("context",),
            )

        def process(self, pipe, prompt, positive):
            val = float((sum(ord(ch) for ch in str(prompt or "")) % 97) + (1 if positive else 101)) / 100.0
            return {"context": torch.full((1, 4, 64), val, dtype=pipe.torch_dtype, device=pipe.device)}

    pipe_e2e = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    pipe_e2e.dit = copy.deepcopy(dit).eval()
    pipe_e2e.vae = _MiniVAE48()
    pipe_e2e.height_division_factor = 32
    pipe_e2e.width_division_factor = 32
    pipe_e2e.units = [
        _StubPromptEmbedder() if u.__class__.__name__ == "WanVideoUnit_PromptEmbedder" else u
        for u in pipe_e2e.units
    ]

    orig_prefill = wan_video_mod.prefill_vfi_cond_kv_cache
    prefill_counter = {"n": 0}

    def _counting_prefill(*p_args, **p_kwargs):
        prefill_counter["n"] += 1
        return orig_prefill(*p_args, **p_kwargs)

    wan_video_mod.prefill_vfi_cond_kv_cache = _counting_prefill
    try:
        kf_vid1 = [Image.fromarray(np.full((64, 64, 3), 30 + i * 25, dtype=np.uint8)) for i in range(3)]
        kf_vid2 = [Image.fromarray(np.full((64, 64, 3), 200 - i * 35, dtype=np.uint8)) for i in range(3)]
        for cfg_s, cfg_m, exp_prefills in ((1.0, False, 1), (2.5, False, 2), (2.5, True, 1)):
            ts_cached: dict = {}
            prefill_counter["n"] = 0
            out_c = pipe_e2e(
                prompt="smooth cat", negative_prompt="blurry",
                vfi_video=kf_vid1, vfi_stride=4, vfi_cond_mode="framewise_token",
                vfi_token_attn_mode="asymmetric", vfi_use_kv_cache=True,
                height=64, width=64, cfg_scale=cfg_s, cfg_merge=cfg_m,
                num_inference_steps=3, seed=7, tiled=False, output_type="floatpoint",
                progress_bar_cmd=lambda it: it, timing_stats=ts_cached,
            )
            assert prefill_counter["n"] == exp_prefills, (
                f"Expected {exp_prefills} prefills for cfg_scale={cfg_s}, cfg_merge={cfg_m}, got {prefill_counter['n']}"
            )
            assert ts_cached.get("vfi_cond_prefill_s") is not None and ts_cached["vfi_cond_prefill_s"] >= 0.0
            assert ts_cached.get("dit_denoise_s") is not None and ts_cached.get("dit_denoise_per_step_s") is not None
            out_u = pipe_e2e(
                prompt="smooth cat", negative_prompt="blurry",
                vfi_video=kf_vid1, vfi_stride=4, vfi_cond_mode="framewise_token",
                vfi_token_attn_mode="asymmetric", vfi_use_kv_cache=False,
                height=64, width=64, cfg_scale=cfg_s, cfg_merge=cfg_m,
                num_inference_steps=3, seed=7, tiled=False, output_type="floatpoint",
                progress_bar_cmd=lambda it: it,
            )
            diff_pipe = (out_c - out_u).abs().max().item()
            assert diff_pipe < 1e-5, f"Pipeline CFG ({cfg_s}, merge={cfg_m}) mismatch: {diff_pipe}"

        # Consecutive calls with different video & different prompt: must freshly prefill and match uncached
        prefill_counter["n"] = 0
        out_v2_c = pipe_e2e(
            prompt="fast ocean waves", negative_prompt="blurry",
            vfi_video=kf_vid2, vfi_stride=4, vfi_cond_mode="framewise_token",
            vfi_token_attn_mode="asymmetric", vfi_use_kv_cache=True,
            height=64, width=64, cfg_scale=1.0, num_inference_steps=3, seed=7,
            tiled=False, output_type="floatpoint", progress_bar_cmd=lambda it: it,
        )
        assert prefill_counter["n"] == 1
        out_v2_u = pipe_e2e(
            prompt="fast ocean waves", negative_prompt="blurry",
            vfi_video=kf_vid2, vfi_stride=4, vfi_cond_mode="framewise_token",
            vfi_token_attn_mode="asymmetric", vfi_use_kv_cache=False,
            height=64, width=64, cfg_scale=1.0, num_inference_steps=3, seed=7,
            tiled=False, output_type="floatpoint", progress_bar_cmd=lambda it: it,
        )
        assert (out_v2_c - out_v2_u).abs().max().item() < 1e-5

        # Multi-chunk sliding window via `infer_vfi.py:run_vfi_inference_preprocessed` (5 kf, chunk=3 -> 2 chunks)
        kf_5 = [Image.fromarray(np.full((64, 64, 3), 20 + i * 40, dtype=np.uint8)) for i in range(5)]
        chunk_args = SimpleNamespace(
            vfi_stride=4, vfi_trained_stride=4, vfi_stride_policy="auto",
            vfi_channel_order="latent_first", vfi_cond_mode="framewise_token",
            vfi_pre_interp_mode="linear", vfi_use_mask=False,
            vfi_token_attn_mode="asymmetric", disable_vfi_kv_cache=False,
            chunk_low_frames=3, prompt="chunk test", negative_prompt="",
            cfg_scale=1.0, num_inference_steps=2, sigma_shift=5.0, seed=11,
            tiled=False, tile_size_h=30, tile_size_w=52, tile_stride_h=15, tile_stride_w=26,
        )
        prefill_counter["n"] = 0
        chunk_stats_c: dict = {}
        frames_chunk_c = run_vfi_inference_preprocessed(
            pipe_e2e, kf_5, (0, 0, 0, 0), chunk_args, show_progress=False, timing_stats=chunk_stats_c
        )
        assert prefill_counter["n"] == 2, f"Expected 2 chunk prefills, got {prefill_counter['n']}"
        assert len(frames_chunk_c) == 17
        assert chunk_stats_c.get("num_chunks") == 2
        assert chunk_stats_c.get("vfi_cond_prefill_s") is not None and chunk_stats_c["vfi_cond_prefill_s"] >= 0.0
        assert chunk_stats_c.get("dit_denoise_s") is not None and chunk_stats_c.get("dit_denoise_per_step_s") is not None

        chunk_args_u = SimpleNamespace(**{**vars(chunk_args), "disable_vfi_kv_cache": True})
        frames_chunk_u = run_vfi_inference_preprocessed(
            pipe_e2e, kf_5, (0, 0, 0, 0), chunk_args_u, show_progress=False, timing_stats={}
        )
        for fi, (im_c, im_u) in enumerate(zip(frames_chunk_c, frames_chunk_u)):
            assert np.array_equal(np.asarray(im_c), np.asarray(im_u)), f"Chunked cached vs uncached frame {fi} mismatch!"

        lat_sum = summarize_latency_records([{
            "e2e_s": 1.0, "encoder_s": 0.1, "dit_s": 0.7, "dit_per_step_s": 0.175,
            "decoder_s": 0.2, "vfi_cond_prefill_s": 0.05, "dit_denoise_s": 0.65,
            "dit_denoise_per_step_s": 0.1625, "num_output_frames": 17, "num_inference_steps": 4,
            "resolution": "64x64", "is_steady_state": True,
        }])
        assert abs(lat_sum["all_clips"]["mean_vfi_cond_prefill_s"] - 0.05) < 1e-9
        assert abs(lat_sum["all_clips"]["mean_dit_denoise_per_step_s"] - 0.1625) < 1e-9
    finally:
        wan_video_mod.prefill_vfi_cond_kv_cache = orig_prefill

    # ------------------------------------------------------------------
    # 7) P1-3: Config resolution, `infer_vfi.py` hash isolation, and `--seed` training reproducibility
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        # 7a) Legacy `vfi_model_config.json` without `vfi_token_attn_mode` defaults to `bidirectional`
        d_old = os.path.join(tmp, "old_ft")
        os.makedirs(d_old, exist_ok=True)
        ckpt_old = os.path.join(d_old, "step-12500.safetensors")
        st_save_file({"patch_embedding.weight": torch.zeros(3072, 48, 1, 2, 2)}, ckpt_old)
        with open(os.path.join(d_old, "vfi_model_config.json"), "w", encoding="utf-8") as f:
            json.dump({"base_in_dim": 48, "in_dim": 48, "vfi_cond_mode": "framewise_token", "vfi_use_mask": False, "vfi_stride": 4}, f)
        r_old_auto = resolve_vfi_cond_config(dit_checkpoint=ckpt_old, vfi_cond_mode="auto", vfi_token_attn_mode="auto")
        assert r_old_auto["vfi_token_attn_mode"] == "bidirectional"

        # Explicit asymmetric override on bidirectional checkpoint warns and succeeds
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r_old_override = resolve_vfi_cond_config(
                dit_checkpoint=ckpt_old, vfi_cond_mode="auto", vfi_token_attn_mode="asymmetric"
            )
        assert r_old_override["vfi_token_attn_mode"] == "asymmetric"
        assert any("overrides checkpoint trained topology" in str(w.message) for w in caught)

        # 7b) Saved asymmetric config auto-resolves to `asymmetric`
        d_asym = os.path.join(tmp, "asym_ft")
        os.makedirs(d_asym, exist_ok=True)
        ckpt_asym = os.path.join(d_asym, "step-4000.safetensors")
        st_save_file({"patch_embedding.weight": torch.zeros(3072, 48, 1, 2, 2)}, ckpt_asym)
        save_vfi_model_config(
            d_asym, vfi_cond_mode="framewise_token", vfi_use_mask=False,
            vfi_stride=4, base_in_dim=48, vfi_token_attn_mode="asymmetric",
        )
        r_asym = resolve_vfi_cond_config(dit_checkpoint=ckpt_asym, vfi_cond_mode="auto", vfi_token_attn_mode="auto")
        assert r_asym["vfi_token_attn_mode"] == "asymmetric"

        # 7c) Channel-concat + `asymmetric` MUST fail-fast; channel-concat returns `vfi_token_attn_mode=None`
        d_fw = os.path.join(tmp, "fw_100")
        os.makedirs(d_fw, exist_ok=True)
        ckpt_fw = os.path.join(d_fw, "step-12500.safetensors")
        st_save_file({"patch_embedding.weight": torch.zeros(3072, 100, 1, 2, 2)}, ckpt_fw)
        save_vfi_model_config(d_fw, vfi_cond_mode="framewise", vfi_use_mask=True, base_in_dim=48)
        r_fw = resolve_vfi_cond_config(dit_checkpoint=ckpt_fw, vfi_cond_mode="auto", vfi_token_attn_mode="auto")
        assert r_fw["vfi_token_attn_mode"] is None
        assert not is_vfi_asymmetric_token_mode("framewise", r_fw["vfi_token_attn_mode"])
        try:
            resolve_vfi_cond_config(dit_checkpoint=ckpt_fw, vfi_cond_mode="auto", vfi_token_attn_mode="asymmetric")
            raise AssertionError("Expected ValueError for channel-concat + asymmetric!")
        except ValueError:
            pass

        # 7d) `infer_vfi.py` hash preservation for repeat/pre_interp/framewise/bidir & isolation for asym cached/uncached
        base_inf = SimpleNamespace(
            gt_video="dummy.mp4", dit_checkpoint=ckpt_fw, lora_checkpoint=None, lora_alpha=1.0,
            vfi_in_dim=100, vfi_cond_mode="repeat", vfi_pre_interp_mode="linear",
            vfi_use_mask=True, vfi_channel_order="latent_first", vfi_token_attn_mode=None,
            disable_vfi_kv_cache=False, vfi_stride=4, vfi_trained_stride=4, vfi_stride_policy="auto",
            spatial_mode="resize_crop", height=480, width=832, first_clip_only=True,
            num_low_frames=None, num_gt_frames=None, chunk_low_frames=17, cfg_scale=1.0,
            num_inference_steps=50, sigma_shift=5.0, seed=0, replace_keyframes=False, tiled=False,
        )
        for ch_mode in ("repeat", "pre_interp", "framewise"):
            cfg_ch = build_infer_run_config(SimpleNamespace(**{**vars(base_inf), "vfi_cond_mode": ch_mode}))
            assert "vfi_token_attn_mode" not in cfg_ch and "vfi_use_kv_cache" not in cfg_ch, (
                f"Historical channel mode `{ch_mode}` config hash must not gain token attn keys: {cfg_ch}"
            )
        cfg_ft_bidir = build_infer_run_config(
            SimpleNamespace(**{
                **vars(base_inf), "dit_checkpoint": ckpt_old, "vfi_in_dim": 48,
                "vfi_cond_mode": "framewise_token", "vfi_use_mask": False,
                "vfi_token_attn_mode": "bidirectional", "disable_vfi_kv_cache": False,
            })
        )
        assert "vfi_token_attn_mode" not in cfg_ft_bidir and "vfi_use_kv_cache" not in cfg_ft_bidir
        cfg_ft_asym_kv = build_infer_run_config(
            SimpleNamespace(**{
                **vars(base_inf), "dit_checkpoint": ckpt_old, "vfi_in_dim": 48,
                "vfi_cond_mode": "framewise_token", "vfi_use_mask": False,
                "vfi_token_attn_mode": "asymmetric", "disable_vfi_kv_cache": False,
            })
        )
        cfg_ft_asym_no_kv = build_infer_run_config(
            SimpleNamespace(**{
                **vars(base_inf), "dit_checkpoint": ckpt_old, "vfi_in_dim": 48,
                "vfi_cond_mode": "framewise_token", "vfi_use_mask": False,
                "vfi_token_attn_mode": "asymmetric", "disable_vfi_kv_cache": True,
            })
        )
        assert cfg_ft_asym_kv["vfi_token_attn_mode"] == "asymmetric" and cfg_ft_asym_kv["vfi_use_kv_cache"] is True
        assert cfg_ft_asym_no_kv["vfi_token_attn_mode"] == "asymmetric" and cfg_ft_asym_no_kv["vfi_use_kv_cache"] is False
        hashes = {
            compute_infer_run_config_hash(cfg_ft_bidir),
            compute_infer_run_config_hash(cfg_ft_asym_kv),
            compute_infer_run_config_hash(cfg_ft_asym_no_kv),
        }
        assert len(hashes) == 3, "Expected strictly distinct infer_vfi hashes for bidir vs asym_kv vs asym_no_kv!"

        # 7e) Seeded training determinism check (`--seed 42` reproduces identical order, noise & final weights)
        class _SeedDataset(torch.utils.data.Dataset):
            load_from_cache = False

            def __len__(self):
                return 8

            def __getitem__(self, idx):
                return {"val": float(idx + 1)}

        class _SeedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor([1.0, -0.5]))

            def trainable_modules(self):
                return self.parameters()

            def forward(self, data):
                noise = torch.randn(2)
                return ((self.w * data["val"] - noise) ** 2).mean()

        class _StubLogger:
            def __init__(self, out_dir):
                self.out_dir = out_dir
                self.num_steps = 0

            def save_model(self, accelerator, model, file_name):
                p = os.path.join(self.out_dir, file_name)
                st_save_file({"w": model.w.detach().cpu()}, p)

            def on_step_end(self, accelerator, model, save_steps, loss=None):
                self.num_steps += 1
                if save_steps is not None and self.num_steps % save_steps == 0:
                    self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

            def on_epoch_end(self, accelerator, model, epoch_id):
                pass

            def on_training_end(self, accelerator, model, save_steps):
                pass

        final_ws = []
        seen_orders = []
        for run_i in range(2):
            r_dir = os.path.join(tmp, f"seed_run_{run_i}")
            os.makedirs(r_dir, exist_ok=True)
            acc_s = accelerate.Accelerator(gradient_accumulation_steps=1, cpu=True)
            m_s = _SeedModel()
            order_buf = []
            orig_fwd = m_s.forward

            def _rec_fwd(data, _orig=orig_fwd, _buf=order_buf):
                _buf.append(data["val"])
                return _orig(data)

            m_s.forward = _rec_fwd
            args_s = SimpleNamespace(
                output_path=r_dir, gradient_accumulation_steps=1, num_epochs=2, max_train_steps=4,
                save_steps=None, learning_rate=1e-2, weight_decay=0.0, warm_up_steps=1,
                customized_optimizer=None, dataset_num_workers=0,
                enable_model_cpu_offload=False, enable_optimizer_cpu_offload=False,
                cpu_offload_split_threshold=None, use_manifest_weights=False,
                log_train_stats=True, seed=42,
            )
            launch_vfi_training_task(acc_s, _SeedDataset(), m_s, _StubLogger(r_dir), args_s)
            final_ws.append(m_s.w.detach().clone())
            seen_orders.append(order_buf)
            with open(os.path.join(r_dir, "train_stats_summary.json"), "r", encoding="utf-8") as f:
                st_s = json.load(f)
            assert st_s.get("seed") == 42, f"Expected seed=42 in train_stats_summary.json, got {st_s}"
        assert seen_orders[0] == seen_orders[1] and len(seen_orders[0]) == 4, (
            f"Seeded DataLoader sample order diverged: {seen_orders}"
        )
        assert torch.equal(final_ws[0], final_ws[1]), (
            f"Seeded training runs diverged: {final_ws[0]} vs {final_ws[1]}"
        )
    print("  -> Passed!")


if __name__ == "__main__":
    test_latent_alignment_and_phase_mask_480p()
    test_registered_model_hash()
    test_zero_init_equivalence_and_training_modes()
    test_fixed_prompt_cache_and_480p_dataset()
    test_folder_discovery_sharding_and_comparison_export()
    test_pre_interp_framewise_32ch_and_config_autoresolve()
    test_wan22_ti2v_5b_100ch_and_96ch_vfi()
    test_atomic_save_skip_existing_and_chunk_count()
    test_offline_wan_asset_resolution_and_step_budget_check()
    test_passthrough_video_io_no_cfr_duplicates()
    test_review_fixes_final_ckpt_infer_refresh_dit_forward_and_corrupt_probe()
    test_codex_review_fixes_budget_grad_accum_infer_guard_and_chunk_timing()
    test_framewise_token_concat_mode()
    test_framewise_token_asymmetric_kv_cache()
    print("\nAll VFI 480p (Wan2.1 16/32/36ch & Wan2.2-TI2V-5B 48/96/100ch), token/asymmetric KV-cache & multi-GPU tests passed!")
