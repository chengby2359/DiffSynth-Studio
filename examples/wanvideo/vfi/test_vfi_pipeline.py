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
    import warnings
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
    import warnings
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
    import warnings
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
            captured["t_mod_pos"] = args[2].detach().clone() if args[2] is not None else None
            captured["freqs"] = args[3].detach().clone()
            captured["t_mod_seq"] = kwargs.get("t_mod_seq").detach().clone() if kwargs.get("t_mod_seq") is not None else None
            captured["vfi_t_mod_cond"] = (
                kwargs.get("vfi_t_mod_cond").detach().clone() if kwargs.get("vfi_t_mod_cond") is not None else None
            )
            captured["vfi_t_mod_split"] = kwargs.get("vfi_t_mod_split")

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
        # Compact zero-bloat split AdaLN avoids materializing (B, L, 6, dim) when SP is inactive
        assert captured["t_mod_seq"] is None, "Compact split AdaLN should not materialize 4D `t_mod_seq` outside SP!"
        assert captured["t_mod_pos"] is not None and captured["t_mod_pos"].shape == (1, 6, dit_tok.dim)
        assert captured["vfi_t_mod_cond"] is not None and captured["vfi_t_mod_cond"].shape == (1, 6, dit_tok.dim)
        assert captured["vfi_t_mod_split"] == L_tgt

        with torch.no_grad():
            t_exp_tgt = dit_tok.time_projection(
                dit_tok.time_embedding(sinusoidal_embedding_1d(dit_tok.freq_dim, ts).to(latents.dtype))
            ).unflatten(1, (6, dit_tok.dim))
            t_exp_zero = dit_tok.time_projection(
                dit_tok.time_embedding(sinusoidal_embedding_1d(dit_tok.freq_dim, torch.zeros_like(ts)).to(latents.dtype))
            ).unflatten(1, (6, dit_tok.dim))
        assert torch.allclose(captured["t_mod_pos"], t_exp_tgt, atol=1e-6)
        assert torch.allclose(captured["vfi_t_mod_cond"], t_exp_zero, atol=1e-6)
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


def test_vfi_motion_weight_physical_robustness():
    print("[Test 15] Verifying motion weight physical robustness (static noise, brightness flicker, affine camera stripping, 2% small fast target & top-5% window selection)...")
    from vfi_loss import (
        build_vfi_motion_weights,
        compute_flow_motion_map_from_bidirectional_flows,
        compute_ltd_latent_motion_map,
        compute_struct_residual_motion_map,
        select_top_tail_motion_window,
    )

    torch.manual_seed(2026)
    b, f_len, h_px, w_px = 1, 17, 128, 128
    t_lat, h_lat, w_lat = 5, 8, 8
    alpha = 1.5

    # ------------------------------------------------------------------
    # (a) Static noisy video: all 3 sources stay near uniform W ≈ 1.0
    # ------------------------------------------------------------------
    yy = torch.linspace(-1.0, 1.0, h_px).view(1, 1, 1, h_px, 1)
    xx = torch.linspace(-1.0, 1.0, w_px).view(1, 1, 1, 1, w_px)
    base_pattern = 0.5 * torch.sin(4.0 * xx) * torch.cos(4.0 * yy)  # (1, 1, 1, H, W)
    static_noisy = (base_pattern.expand(b, 3, f_len, h_px, w_px) + 0.015 * torch.randn(b, 3, f_len, h_px, w_px)).clamp(-1.0, 1.0)

    # Flow proxy with tiny estimation noise (~0.15 px on 128x128)
    tiny_f_fwd = 0.15 * torch.randn(4, 2, h_px, w_px)
    tiny_f_bwd = -tiny_f_fwd + 0.05 * torch.randn(4, 2, h_px, w_px)
    zero_occ = torch.zeros(4, 1, h_px, w_px)
    m_flow_static = compute_flow_motion_map_from_bidirectional_flows(
        tiny_f_fwd, tiny_f_bwd, zero_occ, zero_occ,
        batch_size=1, num_intervals=4, target_latent_t=t_lat, target_hw=(h_lat, w_lat), vfi_stride=4,
    )
    w_flow_static, _, st_flow_static = build_vfi_motion_weights(m_flow_static, alpha=alpha)
    assert float(w_flow_static.min()) >= 0.95 and float(w_flow_static.max()) <= 1.15, (
        f"Static noisy flow weights drifted from 1.0: min={w_flow_static.min()}, max={w_flow_static.max()}"
    )
    assert float(st_flow_static["motion_top5_ratio"]) <= 1.12

    m_struct_static = compute_struct_residual_motion_map(
        static_noisy, target_latent_t=t_lat, target_hw=(h_lat, w_lat), vfi_stride=4
    )
    w_struct_static, _, st_struct_static = build_vfi_motion_weights(m_struct_static, alpha=alpha)
    assert float(w_struct_static.min()) >= 0.95 and float(w_struct_static.max()) <= 1.15, (
        f"Static noisy struct_residual weights drifted from 1.0: min={w_struct_static.min()}, max={w_struct_static.max()}"
    )
    assert float(st_struct_static["motion_top5_ratio"]) <= 1.12

    z_static = torch.randn(1, 48, 1, h_lat, w_lat).expand(1, 48, t_lat, h_lat, w_lat).clone()
    z_static = z_static + 0.015 * torch.randn_like(z_static)
    m_ltd_static = compute_ltd_latent_motion_map(z_static)
    w_ltd_static, _, st_ltd_static = build_vfi_motion_weights(m_ltd_static, alpha=alpha)
    assert float(w_ltd_static.min()) >= 0.95 and float(w_ltd_static.max()) <= 1.15, (
        f"Static noisy LTD weights drifted from 1.0: min={w_ltd_static.min()}, max={w_ltd_static.max()}"
    )
    assert float(st_ltd_static["motion_top5_ratio"]) <= 1.12

    # ------------------------------------------------------------------
    # (b) Global brightness-flickering static video: struct_residual immune vs naive raw RGB diff
    # ------------------------------------------------------------------
    base_clean = (0.35 * torch.sin(5.0 * xx) * torch.cos(5.0 * yy)).expand(b, 3, f_len, h_px, w_px).clone()
    flicker_deltas = torch.tensor(
        [0.0, 0.25, -0.25, 0.20, -0.15, 0.25, -0.22, 0.18, 0.0, -0.25, 0.25, -0.20, 0.15, -0.25, 0.22, -0.18, 0.0],
        dtype=torch.float32,
    ).view(1, 1, f_len, 1, 1)
    flicker_vid = (base_clean + flicker_deltas).clamp(-1.0, 1.0)
    # Confirm no pixel clipped so additive shift is exact
    assert float((base_clean + flicker_deltas).abs().max()) < 0.99

    naive_lin = pre_interpolate_vfi_pixel(flicker_vid[:, :, ::4], vfi_stride=4, mode="linear")
    naive_rgb_err = float((flicker_vid - naive_lin).abs().mean())
    assert naive_rgb_err > 0.10, f"Expected naive RGB residual to be strongly fooled by flicker, got {naive_rgb_err}"

    m_struct_flicker = compute_struct_residual_motion_map(
        flicker_vid, target_latent_t=t_lat, target_hw=(h_lat, w_lat), vfi_stride=4
    )
    w_struct_flicker, _, _ = build_vfi_motion_weights(m_struct_flicker, alpha=alpha)
    assert float(m_struct_flicker.max()) < 1e-4, (
        f"`struct_residual` falsely triggered on global brightness flicker: max={m_struct_flicker.max()}"
    )
    assert float((w_struct_flicker - 1.0).abs().max()) < 1e-3

    # ------------------------------------------------------------------
    # (c) Rigid camera pan + localized fast foreground object: affine stripping boosts FG over BG
    # ------------------------------------------------------------------
    cam_flow_fwd = torch.zeros(4, 2, h_px, w_px)
    cam_flow_fwd[:, 0] = 6.0   # uniform horizontal pan
    cam_flow_fwd[:, 1] = 2.0   # uniform vertical tilt
    # Fast foreground object in latent region [2:4, 2:4] -> pixels [32:64, 32:64]
    cam_flow_fwd[:, 0, 32:64, 32:64] = 26.0
    cam_flow_fwd[:, 1, 32:64, 32:64] = -10.0
    cam_flow_bwd = -cam_flow_fwd

    m_stripped = compute_flow_motion_map_from_bidirectional_flows(
        cam_flow_fwd, cam_flow_bwd, zero_occ, zero_occ,
        batch_size=1, num_intervals=4, target_latent_t=t_lat, target_hw=(h_lat, w_lat),
        vfi_stride=4, fg_ratio=0.7, occ_weight=0.0,
    )
    w_stripped, _, _ = build_vfi_motion_weights(m_stripped, alpha=alpha, dilate_kernel=1)
    fg_w = float(w_stripped[0, 0, 1:, 2:4, 2:4].mean())
    bg_w = float(w_stripped[0, 0, 1:, 6:8, 6:8].mean())
    assert fg_w > bg_w * 1.5 and fg_w > 1.5, (
        f"Affine camera stripping failed to separate fast FG from panning BG: fg_w={fg_w:.3f}, bg_w={bg_w:.3f}"
    )

    m_nostrip = compute_flow_motion_map_from_bidirectional_flows(
        cam_flow_fwd, cam_flow_bwd, zero_occ, zero_occ,
        batch_size=1, num_intervals=4, target_latent_t=t_lat, target_hw=(h_lat, w_lat),
        vfi_stride=4, fg_ratio=0.0, occ_weight=0.0,
    )
    w_nostrip, _, _ = build_vfi_motion_weights(m_nostrip, alpha=alpha, dilate_kernel=1)
    fg_bg_ratio_stripped = fg_w / max(bg_w, 1e-6)
    fg_bg_ratio_nostrip = float(w_nostrip[0, 0, 1:, 2:4, 2:4].mean()) / max(
        float(w_nostrip[0, 0, 1:, 6:8, 6:8].mean()), 1e-6
    )
    assert fg_bg_ratio_stripped > fg_bg_ratio_nostrip * 1.25, (
        f"Expected affine camera stripping to improve FG/BG contrast: stripped={fg_bg_ratio_stripped:.3f} vs raw={fg_bg_ratio_nostrip:.3f}"
    )

    # ------------------------------------------------------------------
    # (d1) 2%-area high-speed small target on static background (18x18 px on 128x128 = 1.98% area):
    #      physical scale normalization keeps start/midpoint/end weight near full (1 + alpha) = 2.5
    # ------------------------------------------------------------------
    small_static_fwd = torch.zeros(4, 2, h_px, w_px)
    small_static_bwd = torch.zeros(4, 2, h_px, w_px)
    # Start box [48:66, 16:34] (latent row 3, col 1) -> End box [48:66, 80:98] (latent row 3, col 5)
    # Midpoint trajectory passes through latent row 3, cols 2, 3, 4!
    small_static_fwd[2, 0, 48:66, 16:34] = 64.0
    small_static_bwd[2, 0, 48:66, 80:98] = -64.0

    m_small_pure = compute_flow_motion_map_from_bidirectional_flows(
        small_static_fwd, small_static_bwd, zero_occ, zero_occ,
        batch_size=1, num_intervals=4, target_latent_t=t_lat, target_hw=(h_lat, w_lat),
        vfi_stride=4, fg_ratio=0.7, occ_weight=0.0,
    )
    w_small_pure, _, _ = build_vfi_motion_weights(m_small_pure, alpha=alpha, dilate_kernel=1)
    w_start = float(w_small_pure[0, 0, 3, 3, 1])
    w_mid = float(w_small_pure[0, 0, 3, 3, 3])
    w_end = float(w_small_pure[0, 0, 3, 3, 5])
    w_bg_t3 = float(w_small_pure[0, 0, 3, 0, 0])
    assert w_start >= 2.25 and w_end >= 2.25, (
        f"2% small fast target lost weight on static bg (expected >=2.25): start={w_start:.3f}, end={w_end:.3f}"
    )
    assert w_mid >= 2.25, (
        f"Intermediate trajectory splatting missed midpoint cell (expected >=2.25): mid={w_mid:.3f}"
    )
    assert w_mid > w_bg_t3 * 2.2, f"Midpoint {w_mid:.3f} should strongly exceed static bg {w_bg_t3:.3f}"

    # ------------------------------------------------------------------
    # (d2) Window selection under competing full-frame wobble: global mean fails, top-5% tail picks slot 3
    # ------------------------------------------------------------------
    small_wob_fwd = small_static_fwd.clone()
    small_wob_bwd = small_static_bwd.clone()
    for k_wob in (0, 1, 3):
        small_wob_fwd[k_wob, 0] = 5.0
        small_wob_bwd[k_wob, 0] = -5.0
    m_small_wob = compute_flow_motion_map_from_bidirectional_flows(
        small_wob_fwd, small_wob_bwd, zero_occ, zero_occ,
        batch_size=1, num_intervals=4, target_latent_t=t_lat, target_hw=(h_lat, w_lat),
        vfi_stride=4, fg_ratio=0.7, occ_weight=0.0,
    )
    _, m_small_eff, _ = build_vfi_motion_weights(m_small_wob, alpha=alpha, dilate_kernel=1)

    global_slot_means = m_small_eff[0, 0, 1:].mean(dim=(-2, -1))  # slots 1..4
    best_global_slot = int(torch.argmax(global_slot_means).item()) + 1
    assert best_global_slot != 3, (
        f"Synthetic scene design check: expected global mean to be fooled by full-frame wobble, got slot {best_global_slot} (means={global_slot_means.tolist()})"
    )
    best_tail_starts, _ = select_top_tail_motion_window(m_small_eff, window_chunks=1, tail_frac=0.05, min_start=1)
    assert int(best_tail_starts[0].item()) == 3, (
        f"Top-5% tail window selector failed to pick small-target slot 3, got {int(best_tail_starts[0].item())}"
    )
    print("  -> Passed!")


def test_vfi_stage1_loss_modes_backward_and_cache_failfast():
    print("[Test 16] Verifying Stage-1 loss parity, flow_pwc/struct_residual/ltd backward (framewise 100ch & framewise_token 48ch), frozen flow export isolation, temp_lat semantics, and .pth cache Fail-Fast...")
    from types import SimpleNamespace
    from diffsynth.diffusion import FlowMatchScheduler
    from train_vfi import WanVFITrainingModule
    from vfi_loss import VFILossConfig, VFILossEngine

    class _TinyVAE48(torch.nn.Module):
        z_dim = 48
        upsampling_factor = 16
        model = SimpleNamespace(z_dim=48, clear_cache=lambda: None)

        def encode(self, x, device, tiled=False, tile_size=None, tile_stride=None):
            b, _, f, h, w = x.shape
            t_l = (f - 1) // 4 + 1
            h_l, w_l = h // 16, w // 16
            x_sub = x[:, :, ::4]  # (B, 3, t_l, H, W)
            pooled = torch.nn.functional.adaptive_avg_pool2d(
                x_sub.permute(0, 2, 1, 3, 4).reshape(b * t_l, 3, h, w), (h_l, w_l)
            ).reshape(b, t_l, 3, h_l, w_l).permute(0, 2, 1, 3, 4)
            return pooled.repeat(1, 16, 1, 1, 1).to(device=device)

        def single_encode(self, x, device):
            h_l, w_l = x.shape[3] // 16, x.shape[4] // 16
            pooled = torch.nn.functional.adaptive_avg_pool2d(x[:, :, 0], (h_l, w_l))
            return pooled.repeat(1, 16, 1, 1).unsqueeze(2).to(device=device)

    def _make_stub_training_module(cond_mode: str, loss_cfg: VFILossConfig):
        dit = _make_mini_wan_dit(
            in_dim=48,
            out_dim=48,
            seperated_timestep=(cond_mode == "framewise_token"),
            fuse_vae_embedding_in_latents=False,
            require_vae_embedding=False,
        )
        use_mask = (cond_mode != "framewise_token")
        in_dim = compute_vfi_in_dim(base_in_dim=48, use_mask=use_mask, vfi_cond_mode=cond_mode)
        expand_wan_dit_for_vfi(dit, in_dim=in_dim, base_in_dim=48, vfi_cond_mode=cond_mode)
        dit.train()
        dit.requires_grad_(True)

        pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
        pipe.dit = dit
        pipe.vae = _TinyVAE48()
        pipe.vae.eval()
        pipe.vae.requires_grad_(False)
        pipe.scheduler = FlowMatchScheduler("Wan")
        pipe.scheduler.set_timesteps(1000, training=True)
        pipe.height_division_factor = 32
        pipe.width_division_factor = 32
        pipe.units = [u for u in pipe.units if u.__class__.__name__ != "WanVideoUnit_PromptEmbedder"]

        mod = object.__new__(WanVFITrainingModule)
        torch.nn.Module.__init__(mod)
        mod.pipe = pipe
        mod.task = "sft"
        mod.vfi_stride = 4
        mod.vfi_channel_order = "latent_first"
        mod.vfi_cond_mode = cond_mode
        mod.vfi_pre_interp_mode = "linear"
        mod.vfi_use_mask = use_mask
        mod.vfi_token_attn_mode = "bidirectional"
        mod.vfi_base_in_dim = 48
        mod.vfi_in_dim = in_dim
        mod.use_fixed_prompt = True
        mod.fixed_prompt = DEFAULT_VFI_FIXED_PROMPT
        mod.cached_prompt_context = torch.randn(1, 4, 64)
        mod.use_gradient_checkpointing = False
        mod.use_gradient_checkpointing_offload = False
        mod.extra_inputs = []
        mod.fp8_models = None
        mod.tiled = False
        mod.tile_size = (30, 52)
        mod.tile_stride = (15, 26)
        mod.max_timestep_boundary = 1.0
        mod.min_timestep_boundary = 0.0
        mod.last_loss_components = None
        mod.vfi_loss_config = loss_cfg
        mod.vfi_loss_engine = VFILossEngine(loss_cfg) if loss_cfg.uses_custom_engine() else None

        def _sft_fn(p, ish, ipo, ine):
            if mod.vfi_loss_engine is None:
                mod.last_loss_components = None
                return FlowMatchSFTLoss(p, **ish, **ipo)
            lv, lm = mod.vfi_loss_engine.compute_loss(p, ish, ipo, ine)
            mod.last_loss_components = lm
            return lv

        mod.task_to_loss = {"sft": _sft_fn, "sft:train": _sft_fn}
        return mod

    # Build a synthetic moving-block 9-frame PIL video (64x64 -> 4x4 latent, T_lat=3)
    gt_pil = []
    for t in range(9):
        arr = np.full((64, 64, 3), 30, dtype=np.uint8)
        x0 = 4 + t * 5
        arr[20:36, x0 : x0 + 16] = 220
        gt_pil.append(Image.fromarray(arr))
    sample = {"video": gt_pil, "vfi_video": gt_pil[::4]}

    # ------------------------------------------------------------------
    # (a) Exact numerical parity: `standard` FlowMatchSFTLoss vs VFILossEngine(standard)
    # ------------------------------------------------------------------
    mod_std = _make_stub_training_module("framewise_token", VFILossConfig(loss_mode="standard"))
    engine_std = VFILossEngine(VFILossConfig(loss_mode="standard"))
    inputs_std = mod_std.get_pipeline_inputs(sample)
    for unit in mod_std.pipe.units:
        inputs_std = mod_std.pipe.unit_runner(unit, mod_std.pipe, *inputs_std)

    torch.manual_seed(777)
    loss_ref = FlowMatchSFTLoss(mod_std.pipe, **inputs_std[0], **inputs_std[1])
    torch.manual_seed(777)
    loss_eng, metrics_std = engine_std.compute_loss(mod_std.pipe, inputs_std[0], inputs_std[1])
    assert abs(float(loss_ref.item()) - float(loss_eng.item())) < 1e-6, (
        f"`standard` mode mismatch vs FlowMatchSFTLoss: ref={loss_ref.item()} vs eng={loss_eng.item()}"
    )
    assert abs(float(metrics_std["motion_w_mean"].item()) - 1.0) < 1e-6

    # ------------------------------------------------------------------
    # (b) Forward + backward + optimizer update across all 3 motion sources x 2 cond modes
    #     + verify frozen PWC-Net stays untouched & absent from trainable checkpoint export
    # ------------------------------------------------------------------
    for cond_mode in ("framewise", "framewise_token"):
        for src in ("flow_pwc", "struct_residual", "ltd"):
            cfg = VFILossConfig(
                loss_mode="vfi_motion",
                motion_weight_source=src,
                motion_alpha=1.5,
                motion_flow_proxy_size=(128, 128),
                lambda_temp_lat=0.15 if src == "flow_pwc" else 0.0,
                allow_random_flow_init_for_test=True,
            )
            mod = _make_stub_training_module(cond_mode, cfg)
            dit_w_before = mod.pipe.dit.patch_embedding.weight.detach().clone()

            pwc_before = None
            if src == "flow_pwc":
                pwc_model = mod.vfi_loss_engine.flow_estimator._scorer.model
                pwc_before = {k: v.detach().clone() for k, v in pwc_model.state_dict().items()}
                # Confirm PWC-Net is NOT registered in nn.Module parameter tree or state_dict
                for pname, _ in mod.named_parameters():
                    assert "pwc" not in pname.lower() and "flow" not in pname.lower() and "moduleextractor" not in pname.lower(), (
                        f"Frozen flow parameter leaked into module.named_parameters(): {pname}"
                    )
                exported = mod.export_trainable_state_dict(mod.state_dict(), remove_prefix="pipe.dit.")
                assert len(exported) > 0
                for ek in exported:
                    assert "pwc" not in ek.lower() and "moduleextractor" not in ek.lower(), (
                        f"Frozen flow weight leaked into export_trainable_state_dict(): {ek}"
                    )

            opt = torch.optim.AdamW(mod.trainable_modules(), lr=1e-2)
            opt.zero_grad()
            loss_val = mod(sample)
            assert torch.isfinite(loss_val) and float(loss_val.item()) > 0.0, (
                f"Non-finite or zero loss for ({cond_mode}, {src}): {loss_val}"
            )
            assert mod.last_loss_components is not None
            for mk in ("fm", "temp_lat", "sigma", "motion_w_mean", "motion_w_p95", "motion_w_max", "motion_top5_ratio"):
                assert mk in mod.last_loss_components and torch.isfinite(mod.last_loss_components[mk]), (
                    f"Missing or non-finite metric `{mk}` for ({cond_mode}, {src})"
                )
            loss_val.backward()
            assert mod.pipe.dit.patch_embedding.weight.grad is not None
            assert float(mod.pipe.dit.patch_embedding.weight.grad.abs().max()) > 0.0
            opt.step()
            assert float((mod.pipe.dit.patch_embedding.weight.detach() - dit_w_before).abs().max()) > 0.0, (
                f"DiT patch_embedding did not update for ({cond_mode}, {src})"
            )

            if pwc_before is not None:
                pwc_model = mod.vfi_loss_engine.flow_estimator._scorer.model
                for p in pwc_model.parameters():
                    assert not p.requires_grad and p.grad is None
                for k, v_old in pwc_before.items():
                    assert torch.equal(v_old, pwc_model.state_dict()[k]), (
                        f"Frozen PWC-Net weight `{k}` mutated during training step!"
                    )

    # ------------------------------------------------------------------
    # (c) Latent velocity temporal-difference semantics (`temp_lat` & `temp_lat_2nd`)
    # ------------------------------------------------------------------
    class _ControlledPipe:
        def __init__(self, err_tensor):
            self.device = "cpu"
            self.torch_dtype = torch.float32
            self.in_iteration_models = ()
            self.scheduler = FlowMatchScheduler("Wan")
            self.scheduler.set_timesteps(1000, training=True)
            self._err = err_tensor

        def model_fn(self, **kwargs):
            # Recover exact training_target = (latents - (1 - sigma) * x0) / sigma - x0
            ts = kwargs["timestep"]
            tid = torch.argmin((self.scheduler.timesteps - ts.cpu()).abs())
            sigma = self.scheduler.sigmas[tid]
            x0 = kwargs["input_latents"]
            xt = kwargs["latents"]
            noise = (xt - (1.0 - sigma) * x0) / sigma.clamp(min=1e-6)
            v_target = noise - x0
            return v_target + self._err

    x0_dummy = torch.randn(1, 16, 5, 4, 4)
    eng_temp = VFILossEngine(
        VFILossConfig(
            loss_mode="vfi_motion",
            motion_weight_source="none",
            motion_alpha=0.0,
            lambda_temp_lat=0.15,
            lambda_temp_lat_2nd=0.05,
        )
    )
    # Zero error -> zero temp_lat & zero temp_lat_2nd
    torch.manual_seed(11)
    l_zero, m_zero = eng_temp.compute_loss(
        _ControlledPipe(torch.zeros_like(x0_dummy)),
        {"input_latents": x0_dummy, "min_timestep_boundary": 0.1, "max_timestep_boundary": 0.9},
        {},
    )
    assert float(l_zero.item()) < 1e-10 and float(m_zero["temp_lat"].item()) < 1e-10 and float(m_zero["temp_lat_2nd"].item()) < 1e-10

    # Equal-magnitude correlated (+c, +c, +c, +c, +c) vs anti-correlated (+c, -c, +c, -c, +c) errors
    base_e = torch.full((1, 16, 1, 4, 4), 0.5)
    e_corr = base_e.expand(1, 16, 5, 4, 4).clone()
    signs = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0]).view(1, 1, 5, 1, 1)
    e_anti = base_e * signs

    torch.manual_seed(99)
    l_corr, m_corr = eng_temp.compute_loss(
        _ControlledPipe(e_corr),
        {"input_latents": x0_dummy, "min_timestep_boundary": 0.1, "max_timestep_boundary": 0.9},
        {},
    )
    torch.manual_seed(99)
    l_anti, m_anti = eng_temp.compute_loss(
        _ControlledPipe(e_anti),
        {"input_latents": x0_dummy, "min_timestep_boundary": 0.1, "max_timestep_boundary": 0.9},
        {},
    )
    assert abs(float(m_corr["fm"].item()) - float(m_anti["fm"].item())) < 1e-6, "Same MSE must give equal fm loss!"
    assert float(m_corr["temp_lat"].item()) < 1e-10, f"Correlated error should yield 0 temp_lat, got {m_corr['temp_lat']}"
    assert float(m_anti["temp_lat"].item()) > float(m_anti["fm"].item()), (
        f"Anti-correlated error should incur strong temp_lat penalty: temp={m_anti['temp_lat']}, fm={m_anti['fm']}"
    )
    assert float(l_anti.item()) > float(l_corr.item())

    # ------------------------------------------------------------------
    # (d) `.pth` cache (`sft:train`) Fail-Fast for flow_pwc & struct_residual vs pass for ltd & none
    # ------------------------------------------------------------------
    cached_inputs_shared = {
        "input_latents": torch.randn(1, 48, 3, 4, 4),
        "vfi_cond_latents": torch.randn(1, 48, 3, 4, 4),
        "vfi_cond_frame_indices": compute_vfi_cond_frame_indices(3, 3, 4),
        "vfi_cond_mode": "framewise_token",
        "vfi_stride": 4,
        "vfi_use_mask": False,
        "vfi_token_attn_mode": "bidirectional",
        "y": None,
        "cfg_scale": 1,
        "use_gradient_checkpointing": False,
        "use_gradient_checkpointing_offload": False,
        "max_timestep_boundary": 1.0,
        "min_timestep_boundary": 0.0,
    }
    cached_inputs_posi = {"context": torch.randn(1, 4, 64)}

    for fail_src in ("flow_pwc", "struct_residual"):
        mod_fail = _make_stub_training_module(
            "framewise_token",
            VFILossConfig(
                loss_mode="vfi_motion",
                motion_weight_source=fail_src,
                motion_alpha=1.5,
                allow_random_flow_init_for_test=True,
            ),
        )
        mod_fail.task = "sft:train"
        mod_fail.pipe.units = []
        try:
            mod_fail({}, inputs=(dict(cached_inputs_shared), dict(cached_inputs_posi), {}))
            raise AssertionError(f"Expected ValueError for `{fail_src}` on `.pth` cache without `input_video`!")
        except ValueError as err:
            assert "input_video" in str(err) or "ltd" in str(err)

    for ok_src, ok_alpha, ok_lt in (("ltd", 1.5, 0.0), ("none", 0.0, 0.15)):
        mod_ok = _make_stub_training_module(
            "framewise_token",
            VFILossConfig(
                loss_mode="vfi_motion",
                motion_weight_source=ok_src,
                motion_alpha=ok_alpha,
                lambda_temp_lat=ok_lt,
            ),
        )
        mod_ok.task = "sft:train"
        mod_ok.pipe.units = []
        loss_ok = mod_ok({}, inputs=(dict(cached_inputs_shared), dict(cached_inputs_posi), {}))
        assert torch.isfinite(loss_ok) and float(loss_ok.item()) > 0.0

    print("  -> Passed!")


def test_vfi_reserved_timestep_and_shift_interface():
    print("[Test 17] Verifying reserved timestep sampling & sigma-shift interface (default zero-regression, shift=3.0 low-noise share, logit_normal distribution, disable_bell_weight & CLI round-trip)...")
    from diffsynth.diffusion import FlowMatchScheduler
    from train_vfi import build_vfi_loss_config_from_args, wan_vfi_parser
    from vfi_loss import VFILossConfig, VFILossEngine, sample_vfi_timestep_id

    # 1) Default zero-regression: native Wan shift=5.0
    sched_native = FlowMatchScheduler("Wan")
    sched_native.set_timesteps(1000, training=True)
    sched_copy = FlowMatchScheduler("Wan")
    sched_copy.set_timesteps(1000, training=True)
    default_cfg = VFILossConfig()
    assert not default_cfg.is_non_default_timestep_config()
    assert not default_cfg.uses_custom_engine()
    if default_cfg.train_sigma_shift is not None:
        sched_copy.set_timesteps(1000, training=True, shift=float(default_cfg.train_sigma_shift))
    assert torch.equal(sched_native.sigmas, sched_copy.sigmas)
    assert torch.equal(sched_native.linear_timesteps_weights, sched_copy.linear_timesteps_weights)

    low_share_shift5 = float((sched_native.sigmas <= 0.5).float().mean().item())
    assert abs(low_share_shift5 - (1.0 / 6.0)) < 0.005, (
        f"Expected ~16.7% sigma<=0.5 under shift=5.0, got {low_share_shift5:.4f}"
    )

    # 2) `train_sigma_shift=3.0` raises sigma <= 0.5 share from 16.7% to 25.0%
    sched_s3 = FlowMatchScheduler("Wan")
    sched_s3.set_timesteps(1000, training=True, shift=3.0)
    low_share_shift3 = float((sched_s3.sigmas <= 0.5).float().mean().item())
    assert abs(low_share_shift3 - 0.25) < 0.005, (
        f"Expected ~25.0% sigma<=0.5 under shift=3.0, got {low_share_shift3:.4f}"
    )

    # 3) `logit_normal` sampling distribution over 4,000 draws
    gen0 = torch.Generator().manual_seed(42)
    sigmas_ln0 = [
        float(sched_native.sigmas[sample_vfi_timestep_id(
            sched_native, sampling_mode="logit_normal", logit_normal_mean=0.0, logit_normal_std=1.0, generator=gen0
        )].item())
        for _ in range(4000)
    ]
    mean_ln0 = float(np.mean(sigmas_ln0))
    std_ln0 = float(np.std(sigmas_ln0))
    assert 0.47 <= mean_ln0 <= 0.53, f"Expected logit_normal(0, 1) mean near 0.50, got {mean_ln0:.4f}"
    assert 0.18 <= std_ln0 <= 0.23, f"Expected logit_normal(0, 1) std near 0.208, got {std_ln0:.4f}"

    gen_neg = torch.Generator().manual_seed(43)
    sigmas_ln_neg = [
        float(sched_native.sigmas[sample_vfi_timestep_id(
            sched_native, sampling_mode="logit_normal", logit_normal_mean=-0.8, logit_normal_std=1.0, generator=gen_neg
        )].item())
        for _ in range(2000)
    ]
    mean_ln_neg = float(np.mean(sigmas_ln_neg))
    assert mean_ln_neg < 0.38, f"Expected logit_normal(-0.8, 1) mean < 0.38, got {mean_ln_neg:.4f}"

    # 4) `disable_bell_weight=True` forces scheduler weight to exact 1.0
    class _FixedErrPipe:
        def __init__(self):
            self.device = "cpu"
            self.torch_dtype = torch.float32
            self.in_iteration_models = ()
            self.scheduler = FlowMatchScheduler("Wan")
            self.scheduler.set_timesteps(1000, training=True)

        def model_fn(self, **kwargs):
            ts = kwargs["timestep"]
            tid = torch.argmin((self.scheduler.timesteps - ts.cpu()).abs())
            sigma = self.scheduler.sigmas[tid]
            x0 = kwargs["input_latents"]
            xt = kwargs["latents"]
            noise = (xt - (1.0 - sigma) * x0) / sigma.clamp(min=1e-6)
            return (noise - x0) + 0.5  # exact constant error = 0.5 -> MSE = 0.25

    x0 = torch.randn(1, 16, 3, 4, 4)
    p_bell = _FixedErrPipe()
    eng_nobell = VFILossEngine(VFILossConfig(loss_mode="standard", disable_bell_weight=True))
    eng_bell = VFILossEngine(VFILossConfig(loss_mode="standard", disable_bell_weight=False))
    torch.manual_seed(55)
    loss_nobell, _ = eng_nobell.compute_loss(p_bell, {"input_latents": x0}, {})
    torch.manual_seed(55)
    loss_bell, _ = eng_bell.compute_loss(p_bell, {"input_latents": x0}, {})
    assert abs(float(loss_nobell.item()) - 0.25) < 1e-6, (
        f"Expected exact unweighted MSE=0.25 with disable_bell_weight=True, got {loss_nobell.item()}"
    )
    assert abs(float(loss_bell.item()) - float(loss_nobell.item())) > 1e-4

    # 5) CLI parser round-trip
    parser = wan_vfi_parser()
    default_args = parser.parse_args(["--dataset_base_path", "/tmp/dummy"])
    cfg_def = build_vfi_loss_config_from_args(default_args)
    assert cfg_def.loss_mode == "standard" and not cfg_def.uses_custom_engine()

    custom_args = parser.parse_args([
        "--dataset_base_path", "/tmp/dummy",
        "--vfi_loss_mode", "vfi_motion",
        "--vfi_motion_weight_source", "struct_residual",
        "--vfi_motion_alpha", "1.8",
        "--vfi_lambda_temp_lat", "0.15",
        "--vfi_train_sigma_shift", "3.0",
        "--vfi_timestep_sampling", "logit_normal",
        "--vfi_logit_normal_mean", "-0.4",
        "--vfi_logit_normal_std", "0.9",
        "--vfi_disable_bell_weight",
    ])
    cfg_cust = build_vfi_loss_config_from_args(custom_args)
    assert cfg_cust.loss_mode == "vfi_motion"
    assert cfg_cust.motion_weight_source == "struct_residual"
    assert abs(cfg_cust.motion_alpha - 1.8) < 1e-6
    assert abs(cfg_cust.lambda_temp_lat - 0.15) < 1e-6
    assert abs(cfg_cust.train_sigma_shift - 3.0) < 1e-6
    assert cfg_cust.timestep_sampling == "logit_normal"
    assert abs(cfg_cust.logit_normal_mean - (-0.4)) < 1e-6
    assert abs(cfg_cust.logit_normal_std - 0.9) < 1e-6
    assert cfg_cust.disable_bell_weight is True
    print("  -> Passed!")


def test_vfi_launch_training_task_component_logging():
    print("[Test 18] Verifying end-to-end `launch_vfi_training_task` 4-microstep loop & per-component CSV / train_stats_summary.json logging...")
    import csv
    import json
    import warnings
    from types import SimpleNamespace
    import accelerate
    from diffsynth.diffusion import FlowMatchScheduler, ModelLogger
    from vfi_loss import VFILossConfig, VFILossEngine

    class _MiniLoopDataset(torch.utils.data.Dataset):
        load_from_cache = False
        sampling_weights = None

        def __len__(self):
            return 4

        def __getitem__(self, idx):
            # 9-frame 64x64 clip with moving block
            vid = torch.full((1, 3, 9, 64, 64), -0.6, dtype=torch.float32)
            for t in range(9):
                x0 = 6 + (t * 4 + idx * 2) % 36
                vid[:, :, t, 20:36, x0 : x0 + 16] = 0.8
            return {"gt_tensor": vid, "x0": torch.randn(1, 16, 3, 4, 4)}

    class _MiniLoopModel(torch.nn.Module):
        def __init__(self, loss_cfg: VFILossConfig):
            super().__init__()
            self.proj = torch.nn.Conv3d(16, 16, kernel_size=1)
            self.vfi_loss_config = loss_cfg
            self.vfi_loss_engine = VFILossEngine(loss_cfg)
            self.last_loss_components = None

            self._pipe = SimpleNamespace(
                device="cpu",
                torch_dtype=torch.float32,
                in_iteration_models=(),
                scheduler=FlowMatchScheduler("Wan"),
                model_fn=lambda **kw: self.proj(kw["latents"]),
            )
            self._pipe.scheduler.set_timesteps(1000, training=True)

        def trainable_modules(self):
            return self.parameters()

        def export_trainable_state_dict(self, state_dict, remove_prefix=None):
            return state_dict

        def forward(self, data, inputs=None):
            ish = {
                "input_latents": data["x0"],
                "vfi_gt_video_tensor": data["gt_tensor"],
                "vfi_stride": 4,
                "min_timestep_boundary": 0.0,
                "max_timestep_boundary": 1.0,
            }
            loss_val, comps = self.vfi_loss_engine.compute_loss(self._pipe, ish, {})
            self.last_loss_components = comps
            return loss_val

    with tempfile.TemporaryDirectory() as tmp:
        loss_cfg = VFILossConfig(
            loss_mode="vfi_motion",
            motion_weight_source="struct_residual",
            motion_alpha=1.5,
            lambda_temp_lat=0.15,
        )
        acc = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        model = _MiniLoopModel(loss_cfg)
        logger = ModelLogger(tmp, enable_csv_log=True, enable_tensorboard_log=False)
        args = SimpleNamespace(
            output_path=tmp,
            gradient_accumulation_steps=2,
            num_epochs=1,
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
            seed=42,
            vfi_cond_mode="framewise_token",
            vfi_token_attn_mode="bidirectional",
            vfi_loss_mode="vfi_motion",
        )
        launch_vfi_training_task(acc, _MiniLoopDataset(), model, logger, args)

        # 1) Check loss.csv has finite entries for all required component keys
        csv_path = os.path.join(tmp, "loss.csv")
        assert os.path.isfile(csv_path), f"Expected `{csv_path}` to exist!"
        csv_keys: dict[str, list[float]] = {}
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                val = float(row["value"])
                assert np.isfinite(val), f"Non-finite CSV value for row={row}"
                csv_keys.setdefault(row["key"], []).append(val)
        for req_k in ("loss", "loss/fm", "loss/temp_lat", "stats/sigma", "stats/motion_w_p95", "stats/motion_w_max", "stats/motion_top5_ratio"):
            assert req_k in csv_keys and len(csv_keys[req_k]) >= 2, (
                f"Missing or incomplete CSV entries for `{req_k}`: keys={list(csv_keys.keys())}"
            )
        assert max(csv_keys["stats/motion_w_max"]) > 1.05, (
            f"Expected moving block clip to produce elevated motion_w_max > 1.05, got {csv_keys['stats/motion_w_max']}"
        )

        # 2) Check train_stats_summary.json
        stats_path = os.path.join(tmp, "train_stats_summary.json")
        assert os.path.isfile(stats_path), f"Expected `{stats_path}` to exist!"
        with open(stats_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        assert summary["completed_updates"] == 2
        assert summary["logger_micro_steps"] == 4
        assert summary["all_ranks_finite"] is True
        assert summary["vfi_loss_config"]["loss_mode"] == "vfi_motion"
        mlc = summary["mean_loss_components"]
        assert isinstance(mlc, dict)
        for req_k in ("loss/fm", "loss/temp_lat", "stats/sigma", "stats/motion_w_p95", "stats/motion_top5_ratio"):
            assert req_k in mlc and np.isfinite(mlc[req_k]), (
                f"Missing or non-finite `{req_k}` in train_stats_summary.json: {mlc}"
            )

        # 3) Check final_checkpoint.json resolved cleanly
        assert resolve_final_checkpoint_path(tmp, expected_max_train_steps=2) == os.path.join(tmp, "step-4.safetensors")
    print("  -> Passed!")


def test_vfi_stateful_pause_resume_and_graceful_stop():
    print("[Test 19] Verifying stateful pause/resume (full optimizer+scheduler+RNG+cursor bit-exact parity, STOP file, epoch boundary, CSV/TB purge & guardrails)...")
    import csv
    import json
    import shutil
    from types import SimpleNamespace
    import accelerate
    from diffsynth.diffusion.logger import ModelLogger
    from train_vfi import (
        RESUME_STATES_SUBDIR,
        inspect_stop_file,
        read_resume_state_pointer,
        resolve_resume_state_dir,
        truncate_csv_log_after_step,
        wan_vfi_parser,
    )

    class _IndexedDataset(torch.utils.data.Dataset):
        load_from_cache = False
        sampling_weights = None

        def __init__(self, n_items: int):
            self.n_items = n_items
            g = torch.Generator().manual_seed(999)
            self.xs = torch.randn(n_items, 4, generator=g)
            self.ys = torch.randn(n_items, 2, generator=g)

        def __len__(self):
            return self.n_items

        def __getitem__(self, idx):
            return {"x": self.xs[idx], "y": self.ys[idx], "idx": int(idx)}

    class _DeterministicToyModel(torch.nn.Module):
        def __init__(self, seen_log=None, on_forward_cb=None):
            super().__init__()
            self.seen_log = seen_log
            self.on_forward_cb = on_forward_cb
            self._forward_calls = 0
            g = torch.Generator().manual_seed(2026)
            self.lin = torch.nn.Linear(4, 2)
            with torch.no_grad():
                self.lin.weight.copy_(torch.randn(2, 4, generator=g))
                self.lin.bias.copy_(torch.randn(2, generator=g))

        def trainable_modules(self):
            return self.parameters()

        def export_trainable_state_dict(self, state_dict, remove_prefix=None):
            return state_dict

        def forward(self, data):
            self._forward_calls += 1
            if self.seen_log is not None:
                self.seen_log.append(int(data["idx"]))
            if self.on_forward_cb is not None:
                self.on_forward_cb(self._forward_calls)
            # Also sample global torch RNG to verify RNG state restoration across pause/resume!
            noise = torch.randn_like(data["y"]) * 0.05
            pred = self.lin(data["x"])
            return ((pred - (data["y"] + noise)) ** 2).mean()

    def _make_args(out_dir: str, manifest_path: str, **overrides):
        base = dict(
            output_path=out_dir,
            dataset_metadata_path=manifest_path,
            gradient_accumulation_steps=2,
            num_epochs=3,
            max_train_steps=7,
            save_steps=6,
            learning_rate=1e-2,
            weight_decay=1e-2,
            warm_up_steps=4,
            customized_optimizer=None,
            dataset_num_workers=0,
            enable_model_cpu_offload=False,
            enable_optimizer_cpu_offload=False,
            cpu_offload_split_threshold=None,
            use_manifest_weights=False,
            enable_csv_log=True,
            log_train_stats=True,
            seed=123,
            vfi_cond_mode="framewise_token",
            vfi_token_attn_mode="bidirectional",
            vfi_use_mask=False,
            vfi_loss_mode="standard",
            auto_resume=False,
            resume_state_dir=None,
            save_state_every_updates=None,
            stop_file=None,
            enable_graceful_stop=False,
            save_weights_on_stop=False,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def _read_csv_losses(path: str) -> list[tuple[int, float]]:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["key"] == "loss":
                    rows.append((int(r["step"]), float(r["value"])))
        return rows

    with tempfile.TemporaryDirectory() as tmpdir:
        manifest_file = os.path.join(tmpdir, "manifest_hfr.jsonl")
        with open(manifest_file, "w", encoding="utf-8") as f:
            f.write('{"path": "a.mp4"}\n{"path": "b.mp4"}\n')

        # 1) Reference continuous run: 0 -> 7 updates (14 micro-steps across epoch 0 -> epoch 1)
        ref_dir = os.path.join(tmpdir, "ref_continuous")
        ref_seen: list[int] = []
        ref_model = _DeterministicToyModel(seen_log=ref_seen)
        ref_acc = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        ref_logger = ModelLogger(ref_dir, enable_csv_log=True, enable_tensorboard_log=False)
        launch_vfi_training_task(
            ref_acc,
            _IndexedDataset(10),
            ref_model,
            ref_logger,
            args=_make_args(ref_dir, manifest_file),
        )
        assert len(ref_seen) == 14
        ref_losses = _read_csv_losses(os.path.join(ref_dir, "loss.csv"))
        assert [s for s, _ in ref_losses] == list(range(1, 15))
        ref_w = ref_model.lin.weight.detach().clone()
        ref_b = ref_model.lin.bias.detach().clone()

        # 2) Multi-segment pause/resume run in ONE shared `res_dir`:
        #    Seg 1: 0 -> 2 updates (micro 4), STOP file (empty -> no unaligned safetensors)
        #    Seg 2: 2 -> 5 updates (micro 10, exact end of epoch 0!), STOP file with `save_weights`
        #    Crash injection: append orphaned steps 11, 12 to loss.csv
        #    Seg 3: 5 -> 7 updates (micro 14, into epoch 1!) -> completes and must match Reference bit-exact!
        res_dir = os.path.join(tmpdir, "res_paused")
        stop_path = os.path.join(res_dir, "STOP")
        res_seen: list[int] = []

        # Segment 1: pause at micro-step 4 (update 2)
        def _cb_seg1(count_so_far: int):
            if count_so_far == 4:
                os.makedirs(res_dir, exist_ok=True)
                open(stop_path, "w", encoding="utf-8").close()

        m1 = _DeterministicToyModel(seen_log=res_seen, on_forward_cb=_cb_seg1)
        acc1 = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        lg1 = ModelLogger(res_dir, enable_csv_log=True, enable_tensorboard_log=False)
        launch_vfi_training_task(
            acc1,
            _IndexedDataset(10),
            m1,
            lg1,
            args=_make_args(res_dir, manifest_file, auto_resume=True, save_state_every_updates=2),
        )
        assert not os.path.exists(stop_path), "STOP file should be cleaned up after graceful pause!"
        assert read_final_checkpoint_metadata(res_dir) is None, "Paused run must NOT write final_checkpoint.json!"
        assert not os.path.exists(os.path.join(res_dir, "step-4.safetensors")), "Empty STOP should not litter unaligned safetensors!"
        ptr1 = read_resume_state_pointer(res_dir)
        assert ptr1 is not None and ptr1["status"] == "paused"
        assert ptr1["completed_updates"] == 2 and ptr1["logger_micro_steps"] == 4
        assert ptr1["next_epoch_id"] == 0 and ptr1["next_epoch_micro_steps"] == 4
        assert os.listdir(os.path.join(res_dir, RESUME_STATES_SUBDIR)) == ["state_step-4"]

        # Segment 2: auto-resume from update 2 -> pause at micro-step 10 (update 5, exact end of epoch 0!) with save_weights
        seg2_seen: list[int] = []

        def _cb_seg2(count_so_far: int):
            if count_so_far == 6:  # 4 already done + 6 more = micro-step 10 (exact epoch 0 end)
                with open(stop_path, "w", encoding="utf-8") as f:
                    f.write("save_weights\n")

        m2 = _DeterministicToyModel(seen_log=seg2_seen, on_forward_cb=_cb_seg2)
        acc2 = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        lg2 = ModelLogger(res_dir, enable_csv_log=True, enable_tensorboard_log=False)
        launch_vfi_training_task(
            acc2,
            _IndexedDataset(10),
            m2,
            lg2,
            args=_make_args(res_dir, manifest_file, auto_resume=True, save_state_every_updates=2),
        )
        res_seen.extend(seg2_seen)
        assert lg2.tensorboard_purge_step == 5, f"Expected purge_step=5 (4+1), got {lg2.tensorboard_purge_step}"
        assert os.path.isfile(os.path.join(res_dir, "step-6.safetensors"))
        assert os.path.isfile(os.path.join(res_dir, "step-10.safetensors")), "STOP with `save_weights` must export step-10.safetensors!"
        ptr2 = read_resume_state_pointer(res_dir)
        assert ptr2 is not None and ptr2["status"] == "paused"
        assert ptr2["completed_updates"] == 5 and ptr2["logger_micro_steps"] == 10
        assert ptr2["next_epoch_id"] == 1 and ptr2["next_epoch_micro_steps"] == 0, (
            f"Exact end-of-epoch pause must advance cursor to (epoch=1, batch=0), got {ptr2}"
        )
        assert os.listdir(os.path.join(res_dir, RESUME_STATES_SUBDIR)) == ["state_step-10"], (
            f"Expected single rolling state dir, got {os.listdir(os.path.join(res_dir, RESUME_STATES_SUBDIR))}"
        )

        # Simulate ungraceful crash orphan rows (> step 10) in loss.csv before Segment 3
        csv_path = os.path.join(res_dir, "loss.csv")
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            f.write("11,loss,999.0\n12,loss,888.0\n")

        # Segment 3: auto-resume from (epoch=1, batch=0) -> completes at update 7 (micro-step 14)
        seg3_seen: list[int] = []
        m3 = _DeterministicToyModel(seen_log=seg3_seen)
        acc3 = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        lg3 = ModelLogger(res_dir, enable_csv_log=True, enable_tensorboard_log=False)
        launch_vfi_training_task(
            acc3,
            _IndexedDataset(10),
            m3,
            lg3,
            args=_make_args(res_dir, manifest_file, auto_resume=True, save_state_every_updates=2),
        )
        res_seen.extend(seg3_seen)
        assert lg3.tensorboard_purge_step == 11, f"Expected purge_step=11 (10+1), got {lg3.tensorboard_purge_step}"

        # BIT-EXACT PARITY CHECKS vs continuous Reference run!
        assert res_seen == ref_seen, f"Data order diverged across pause/resume!\n  ref={ref_seen}\n  res={res_seen}"
        res_losses = _read_csv_losses(csv_path)
        assert [s for s, _ in res_losses] == list(range(1, 15)), f"Expected clean monotonic steps 1..14, got {res_losses}"
        max_loss_diff = max(abs(a[1] - b[1]) for a, b in zip(ref_losses, res_losses))
        assert max_loss_diff < 1e-6, f"Per-step loss diverged across pause/resume: max_diff={max_loss_diff}"
        w_diff = float((m3.lin.weight.detach() - ref_w).abs().max().item())
        b_diff = float((m3.lin.bias.detach() - ref_b).abs().max().item())
        assert w_diff < 1e-6 and b_diff < 1e-6, (
            f"Final weights diverged across pause/resume (optimizer/LR/RNG mismatch): w_diff={w_diff}, b_diff={b_diff}"
        )

        fin_meta = read_final_checkpoint_metadata(res_dir)
        assert fin_meta is not None and fin_meta["completed_updates"] == 7 and fin_meta["logger_micro_steps"] == 14
        assert fin_meta["final_checkpoint_name"] == "step-14.safetensors"
        ptr3 = read_resume_state_pointer(res_dir)
        assert ptr3 is not None and ptr3["status"] == "completed" and ptr3["completed_updates"] == 7

        # 3) Idempotent re-run when already completed at max_train_steps=7 -> 0 work done
        noop_seen: list[int] = []
        acc_noop = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        lg_noop = ModelLogger(res_dir, enable_csv_log=True, enable_tensorboard_log=False)
        launch_vfi_training_task(
            acc_noop,
            _IndexedDataset(10),
            _DeterministicToyModel(seen_log=noop_seen),
            lg_noop,
            args=_make_args(res_dir, manifest_file, auto_resume=True, max_train_steps=7),
        )
        assert len(noop_seen) == 0, f"Completed run should do 0 extra batches, got {len(noop_seen)}"

        # 4) Extend target budget seamlessly (7 -> 9 updates, micro-steps 15..18)
        ext_seen: list[int] = []
        acc_ext = accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True)
        lg_ext = ModelLogger(res_dir, enable_csv_log=True, enable_tensorboard_log=False)
        launch_vfi_training_task(
            acc_ext,
            _IndexedDataset(10),
            _DeterministicToyModel(seen_log=ext_seen),
            lg_ext,
            args=_make_args(res_dir, manifest_file, auto_resume=True, max_train_steps=9),
        )
        assert len(ext_seen) == 4
        ext_losses = _read_csv_losses(csv_path)
        assert [s for s, _ in ext_losses] == list(range(1, 19))
        assert resolve_final_checkpoint_path(res_dir, expected_max_train_steps=9) == os.path.join(res_dir, "step-18.safetensors")

        # 5) Compatibility guardrails & corrupt pointer fail-fast
        # 5a) Attention topology mismatch (`asymmetric` vs saved `bidirectional`) must fail fast
        raised_attn = False
        try:
            launch_vfi_training_task(
                accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True),
                _IndexedDataset(10),
                _DeterministicToyModel(),
                ModelLogger(res_dir, enable_csv_log=False, enable_tensorboard_log=False),
                args=_make_args(res_dir, manifest_file, auto_resume=True, max_train_steps=12, vfi_token_attn_mode="asymmetric"),
            )
        except ValueError as err:
            assert "vfi_token_attn_mode" in str(err)
            raised_attn = True
        assert raised_attn, "Expected ValueError when resuming with mismatched vfi_token_attn_mode!"

        # 5b) Manifest change must fail fast
        manifest_alt = os.path.join(tmpdir, "manifest_changed.jsonl")
        with open(manifest_alt, "w", encoding="utf-8") as f:
            f.write('{"path": "different.mp4"}\n')
        raised_sha = False
        try:
            launch_vfi_training_task(
                accelerate.Accelerator(gradient_accumulation_steps=2, cpu=True),
                _IndexedDataset(10),
                _DeterministicToyModel(),
                ModelLogger(res_dir, enable_csv_log=False, enable_tensorboard_log=False),
                args=_make_args(res_dir, manifest_alt, auto_resume=True, max_train_steps=12),
            )
        except ValueError as err:
            assert "dataset_manifest_sha256" in str(err)
            raised_sha = True
        assert raised_sha, "Expected ValueError when resuming with a different dataset manifest!"

        # 5c) Missing target directory referenced by latest_resume_state.json must raise FileNotFoundError
        shutil.rmtree(os.path.join(res_dir, RESUME_STATES_SUBDIR))
        raised_missing = False
        try:
            resolve_resume_state_dir(res_dir, auto_resume=True)
        except FileNotFoundError:
            raised_missing = True
        assert raised_missing, "Missing state dir under existing latest_resume_state.json must fail fast!"

        # 6) Stop-file inspection & CLI round-trip
        sf_plain = os.path.join(tmpdir, "STOP_plain")
        sf_w = os.path.join(tmpdir, "STOP_w")
        open(sf_plain, "w", encoding="utf-8").close()
        with open(sf_w, "w", encoding="utf-8") as f:
            f.write("save_weights\n")
        assert inspect_stop_file(sf_plain) == (True, False)
        assert inspect_stop_file(sf_w) == (True, True)
        assert inspect_stop_file(os.path.join(tmpdir, "NO_SUCH_STOP")) == (False, False)

        parser = wan_vfi_parser()
        parsed = parser.parse_args([
            "--dataset_base_path", "/tmp/dummy",
            "--auto_resume",
            "--save_state_every_updates", "250",
            "--stop_file", "/tmp/my_stop",
            "--enable_graceful_stop",
            "--save_weights_on_stop",
        ])
        assert parsed.auto_resume is True
        assert parsed.save_state_every_updates == 250
        assert parsed.stop_file == "/tmp/my_stop"
        assert parsed.enable_graceful_stop is True
        assert parsed.save_weights_on_stop is True

        # 7) Verify ModelLogger forwards `tensorboard_purge_step` to SummaryWriter(log_dir=..., purge_step=...)
        import types as _types
        tb_captured = {}

        class _FakeSummaryWriter:
            def __init__(self, **kw):
                tb_captured.update(kw)

            def add_scalar(self, k, v, s):
                tb_captured.setdefault("scalars", []).append((k, float(v), int(s)))

            def close(self):
                tb_captured["closed"] = True

        fake_tb_mod = _types.ModuleType("torch.utils.tensorboard")
        fake_tb_mod.SummaryWriter = _FakeSummaryWriter
        prev_tb_mod = sys.modules.get("torch.utils.tensorboard")
        sys.modules["torch.utils.tensorboard"] = fake_tb_mod
        try:
            tb_logger = ModelLogger(
                os.path.join(tmpdir, "tb_test"),
                enable_tensorboard_log=True,
                enable_csv_log=False,
                tensorboard_purge_step=1401,
            )
            tb_logger.num_steps = 1400
            tb_logger.init_loggers()
            assert tb_captured.get("purge_step") == 1401, f"Expected purge_step=1401, got {tb_captured}"
            tb_logger.loggers[0].log("loss", 0.25, 1401)
            tb_logger.close_loggers()
            assert tb_captured.get("closed") is True
            assert tb_captured["scalars"] == [("loss", 0.25, 1401)]
        finally:
            if prev_tb_mod is None:
                sys.modules.pop("torch.utils.tensorboard", None)
            else:
                sys.modules["torch.utils.tensorboard"] = prev_tb_mod
    print("  -> Passed!")


def test_wan_vae38_functional_single_slot_decoder_and_grad_ckpt():
    print("[Test 20] Verifying WanVideoVAE38 functional single-slot decoder (W_pre=3 parity, untouched _feat_map, checkpoint grad match & B=2 distinct slots)...")
    from types import SimpleNamespace
    from diffsynth.models.wan_video_vae import VideoVAE38_
    from examples.wanvideo.vfi.vfi_roi_loss import decode_wan_vae_single_slot_functional

    torch.manual_seed(2026)
    z_dim = 4
    vae_model = VideoVAE38_(
        dim=16,
        z_dim=z_dim,
        dec_dim=16,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        attn_scales=[],
        temperal_downsample=[False, True, True],
        dropout=0.0,
    ).eval().requires_grad_(False)
    scale = [torch.zeros(z_dim), torch.ones(z_dim)]
    mini_vae = SimpleNamespace(model=vae_model, scale=scale, z_dim=z_dim, upsampling_factor=16)

    # Full 5-slot latent (T_lat=5 -> 17 pixel frames, 32x32 spatial -> 2x2 latent)
    z_full = torch.randn(1, z_dim, 5, 2, 2, dtype=torch.float32)
    with torch.no_grad():
        full_decoded = torch.clamp(vae_model.decode(z_full, scale), -1.0, 1.0)
    assert full_decoded.shape == (1, 3, 17, 32, 32), f"Unexpected full decode shape: {tuple(full_decoded.shape)}"

    # Install a sentinel on `vae_model._feat_map` to prove functional decode NEVER touches/mutates it
    feat_map_sentinel = ["UNTOUCHED_SENTINEL"]
    vae_model._feat_map = feat_map_sentinel

    # 1) For k_star in {1, 2, 3}, W_pre=3 starts at slot 0 -> MUST be bit-exact to full decode!
    for k_star in (1, 2, 3):
        slot_dec = decode_wan_vae_single_slot_functional(
            mini_vae, z_full, torch.tensor([k_star], dtype=torch.long), warmup_slots=3, grad_ckpt=False
        )
        assert slot_dec.shape == (1, 3, 4, 32, 32)
        expected = full_decoded[:, :, 4 * k_star - 3 : 4 * k_star + 1]
        diff = float((slot_dec - expected).abs().max().item())
        assert diff < 1e-5, f"Expected bit-exact match for k_star={k_star} with W_pre=3, got max_diff={diff}"
        assert vae_model._feat_map is feat_map_sentinel and vae_model._feat_map == ["UNTOUCHED_SENTINEL"], (
            "Functional decoder must NEVER touch or mutate vae.model._feat_map!"
        )

    # 2) For k_star = 4 (truncated warmup s0=1..3), must run cleanly with finite output & small boundary diff
    slot_dec4 = decode_wan_vae_single_slot_functional(
        mini_vae, z_full, torch.tensor([4], dtype=torch.long), warmup_slots=3, grad_ckpt=False
    )
    assert slot_dec4.shape == (1, 3, 4, 32, 32) and torch.isfinite(slot_dec4).all()

    # 3) Gradient checkpointing (`use_reentrant=False`) must match uncheckpointed gradients w.r.t. z_full with zero inplace errors
    z_a = z_full.clone().requires_grad_(True)
    z_b = z_full.clone().requires_grad_(True)
    target = torch.randn(1, 3, 4, 32, 32)
    out_a = decode_wan_vae_single_slot_functional(mini_vae, z_a, torch.tensor([2]), warmup_slots=3, grad_ckpt=False)
    ((out_a - target) ** 2).mean().backward()
    out_b = decode_wan_vae_single_slot_functional(mini_vae, z_b, torch.tensor([2]), warmup_slots=3, grad_ckpt=True)
    ((out_b - target) ** 2).mean().backward()
    assert z_a.grad is not None and z_b.grad is not None
    grad_diff = float((z_a.grad - z_b.grad).abs().max().item())
    assert grad_diff < 1e-5, f"Checkpointed single-slot VAE grad diverged: max_diff={grad_diff}"
    # Warmup slots must receive zero gradient while target slot k*=2 receives non-zero gradient
    assert float(z_b.grad[:, :, :2].abs().max().item()) == 0.0
    assert float(z_b.grad[:, :, 2].abs().max().item()) > 1e-6
    assert float(z_b.grad[:, :, 3:].abs().max().item()) == 0.0

    # 4) B=2 with distinct per-sample slots [1, 3]
    z_b2 = torch.cat([z_full, -0.5 * z_full], dim=0)
    out_b2 = decode_wan_vae_single_slot_functional(
        mini_vae, z_b2, torch.tensor([1, 3], dtype=torch.long), warmup_slots=3, grad_ckpt=False
    )
    assert out_b2.shape == (2, 3, 4, 32, 32)
    assert float((out_b2[0:1] - full_decoded[:, :, 1:5]).abs().max().item()) < 1e-5
    with torch.no_grad():
        full_b1 = torch.clamp(vae_model.decode(-0.5 * z_full, scale), -1.0, 1.0)
    assert float((out_b2[1:2] - full_b1[:, :, 9:13]).abs().max().item()) < 1e-5
    print("  -> Passed!")


def test_vfi_decoded_roi_aligned_loss_gate_and_ckpt_purity():
    print("[Test 21] Verifying Stage-2 Motion-RoI Pixel+LPIPS+DINOv3 loss (sync gate, Wan midpoint, keyframes-only guard, visual PNG, grad ratios & ckpt purity)...")
    import tempfile
    from types import SimpleNamespace
    from diffsynth.diffusion import FlowMatchScheduler
    from diffsynth.models.wan_video_vae import VideoVAE38_
    from examples.wanvideo.vfi.train_vfi import (
        WanVFITrainingModule,
        build_vfi_loss_config_from_args,
        wan_vfi_parser,
    )
    from examples.wanvideo.vfi.vfi_loss import VFILossConfig, VFILossEngine
    from examples.wanvideo.vfi.vfi_roi_loss import (
        RankSynchronizedStratifiedGate,
        VFIOfflineDifferentiableLPIPS,
        VFIOfflineDINOv3Teacher,
        _lazy_extract_slot_gt_rgb,
        compute_wan_midpoint_sigma,
    )

    # 1) Analytic Wan midpoint closed-form check: u_mid = 0.5 * u_t => sigma_u = 5*sigma / (10 - 4*sigma)
    sched = FlowMatchScheduler("Wan")
    sched.set_timesteps(1000, training=True)
    sig_625 = torch.tensor(0.625)
    assert abs(float(compute_wan_midpoint_sigma(sig_625, shift=5.0).item()) - (5.0 / 12.0)) < 1e-6
    sig_tiny = torch.tensor(0.01)
    ratio_tiny = float(compute_wan_midpoint_sigma(sig_tiny, shift=5.0).item()) / 0.01
    assert 0.499 <= ratio_tiny <= 0.505, f"Expected sigma_u/sigma_t -> 0.5 as sigma->0, got {ratio_tiny}"

    # 2) RankSynchronizedStratifiedGate: 8 ranks 100% identical gate flags, strict 1/4 per grad_accum=4,
    #    unbiased marginal distribution, bit-exact state_dict resume!
    gates = [RankSynchronizedStratifiedGate(gate_sigma=0.625, base_seed=42, grad_accum=4) for _ in range(8)]
    rank_gens = [torch.Generator().manual_seed(100 + r) for r in range(8)]
    hits_r0 = []
    t_ids_r0 = []
    for step in range(400):
        step_hits = []
        for r in range(8):
            tid, hit = gates[r].sample_timestep_id(sched, rank_generator=rank_gens[r])
            step_hits.append(hit)
            if r == 0:
                hits_r0.append(hit)
                t_ids_r0.append(int(tid.item()))
                sig_v = float(sched.sigmas[int(tid.item())].item())
                if hit:
                    assert sig_v <= 0.625 + 1e-6
                else:
                    assert sig_v > 0.625 - 1e-6
        assert len(set(step_hits)) == 1, f"All 8 ranks must share identical gate_hit at step {step}: {step_hits}"
    for cyc in range(100):
        assert sum(hits_r0[cyc * 4 : (cyc + 1) * 4]) == 1, f"Expected exactly 1 hit per 4-step cycle at cyc={cyc}"
    assert abs(sum(hits_r0) / float(len(hits_r0)) - 0.25) < 1e-9

    # State dict resume bit-exact check
    g_a = RankSynchronizedStratifiedGate(gate_sigma=0.625, base_seed=77, grad_accum=4)
    for _ in range(7):
        g_a.sample_timestep_id(sched)
    saved_st = g_a.state_dict()
    g_b = RankSynchronizedStratifiedGate(gate_sigma=0.625, base_seed=999, grad_accum=1)
    g_b.load_state_dict(saved_st)
    for _ in range(20):
        _, ha = g_a.sample_timestep_id(sched)
        _, hb = g_b.sample_timestep_id(sched)
        assert ha == hb, "Resumed sync gate diverged from continuous run!"

    # 3) Zero-loss identity check (pred == gt => Pix/LPIPS/DINOv3 == 0) + anti-dilution 5% target weighting
    lpips_t = VFIOfflineDifferentiableLPIPS(net="alex", allow_random_init_for_test=True)
    dino_t = VFIOfflineDINOv3Teacher(allow_random_init_for_test=True)
    img_a = torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0)
    roi_map = torch.full((2, 1, 4, 4), 0.05)
    roi_map[:, :, 1, 1] = 1.05  # localized fast motion patch
    assert float(lpips_t.compute_roi_loss(img_a, img_a, roi_map).item()) < 1e-6
    assert float(dino_t.compute_roi_mse_loss(img_a, img_a, roi_map).item()) < 1e-5
    img_b = (img_a + 0.3 * torch.randn_like(img_a)).clamp(-1.0, 1.0)
    assert float(lpips_t.compute_roi_loss(img_b, img_a, roi_map).item()) > 0.0
    assert float(dino_t.compute_roi_mse_loss(img_b, img_a, roi_map).item()) > 0.0

    # 4) Critical regression guard: `gt_keyframes_only=True` with k_star=1 MUST ignore subsampled 17-keyframe tensor
    #    and slice true raw frames [1, 2, 3, 4] instead of keyframes [4, 8, 12, 16]!
    raw_17_pil = [Image.fromarray(np.full((64, 64, 3), i * 10, dtype=np.uint8)) for i in range(17)]
    fake_kf_tensor = torch.full((1, 3, 5, 64, 64), 0.99, dtype=torch.float32)  # wrong sentinel value!
    stub_pre_pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
    extracted = _lazy_extract_slot_gt_rgb(
        pipe=stub_pre_pipe,
        raw_input_video=raw_17_pil,
        gt_video_tensor=fake_kf_tensor,
        target_slots=torch.tensor([1], dtype=torch.long),
        vfi_stride=4,
        device=torch.device("cpu"),
        gt_keyframes_only=True,
    )
    # Frame values 10, 20, 30, 40 mapped to [-1, 1]: (v/255)*2 - 1
    expected_vals = [((v / 255.0) * 2.0 - 1.0) for v in (10, 20, 30, 40)]
    for ti, ev in enumerate(expected_vals):
        got = float(extracted[0, 0, ti, 0, 0].item())
        assert abs(got - ev) < 1e-2, f"gt_keyframes_only guard failed at frame {ti}: got={got}, expected={ev}"

    # 5) End-to-end backward (1step + 2step_midpoint + has_first_frame=False/True) + smoke visual PNG + ckpt purity
    class _MiniVAE38Wrapper(torch.nn.Module):
        def __init__(self, z_dim=48):
            super().__init__()
            self.z_dim = z_dim
            self.upsampling_factor = 16
            self.model = VideoVAE38_(
                dim=16, z_dim=z_dim, dec_dim=16, dim_mult=[1, 2, 2, 2],
                num_res_blocks=1, attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0,
            ).eval().requires_grad_(False)
            self.scale = [torch.zeros(z_dim), torch.ones(z_dim)]

        def encode(self, x, device, tiled=False, tile_size=None, tile_stride=None):
            b, _, f, h, w = x.shape
            t_l = (f - 1) // 4 + 1
            h_l, w_l = h // 16, w // 16
            x_sub = x[:, :, ::4]
            pooled = torch.nn.functional.adaptive_avg_pool2d(
                x_sub.permute(0, 2, 1, 3, 4).reshape(b * t_l, 3, h, w), (h_l, w_l)
            ).reshape(b, t_l, 3, h_l, w_l).permute(0, 2, 1, 3, 4)
            return pooled.repeat(1, self.z_dim // 3, 1, 1, 1).to(device=device)

        def single_encode(self, x, device):
            h_l, w_l = x.shape[3] // 16, x.shape[4] // 16
            pooled = torch.nn.functional.adaptive_avg_pool2d(x[:, :, 0], (h_l, w_l))
            return pooled.repeat(1, self.z_dim // 3, 1, 1).unsqueeze(2).to(device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        for ep_mode in ("1step", "2step_midpoint"):
            vis_dir = os.path.join(tmpdir, f"vis_{ep_mode}")
            dit = _make_mini_wan_dit(
                in_dim=48, out_dim=48, seperated_timestep=False,
                fuse_vae_embedding_in_latents=False, require_vae_embedding=False,
            )
            in_dim = compute_vfi_in_dim(base_in_dim=48, use_mask=True, vfi_cond_mode="framewise")
            expand_wan_dit_for_vfi(dit, in_dim=in_dim, base_in_dim=48, vfi_cond_mode="framewise")
            dit.train().requires_grad_(True)

            pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
            pipe.dit = dit
            pipe.vae = _MiniVAE38Wrapper(z_dim=48)
            pipe.scheduler = FlowMatchScheduler("Wan")
            pipe.scheduler.set_timesteps(1000, training=True)
            pipe.height_division_factor = 32
            pipe.width_division_factor = 32
            pipe.units = [u for u in pipe.units if u.__class__.__name__ != "WanVideoUnit_PromptEmbedder"]

            loss_cfg = VFILossConfig(
                loss_mode="vfi_motion",
                motion_weight_source="flow_pwc",
                motion_alpha=1.5,
                motion_flow_proxy_size=(64, 64),
                allow_random_flow_init_for_test=True,
                allow_random_roi_teachers_for_test=True,
                lambda_roi_pix=0.5,
                lambda_roi_lpips=0.15,
                lambda_roi_dino=0.10,
                roi_gate_sigma=1.0,  # force 100% gate hit in unit test
                roi_endpoint_mode=ep_mode,
                roi_vae_warmup_slots=3,
                roi_vae_grad_checkpoint=True,
                roi_log_grad_norms=True,
                roi_debug_vis_dir=vis_dir,
                roi_debug_vis_max_saves=1,
            )
            engine = VFILossEngine(loss_cfg)
            engine.configure_runtime(base_seed=42, grad_accum=4, is_main_process=True)

            mod = object.__new__(WanVFITrainingModule)
            torch.nn.Module.__init__(mod)
            mod.pipe = pipe
            mod.task = "sft"
            mod.vfi_stride = 4
            mod.vfi_channel_order = "latent_first"
            mod.vfi_cond_mode = "framewise"
            mod.vfi_pre_interp_mode = "linear"
            mod.vfi_use_mask = True
            mod.vfi_token_attn_mode = "bidirectional"
            mod.vfi_base_in_dim = 48
            mod.vfi_in_dim = in_dim
            mod.use_fixed_prompt = True
            mod.fixed_prompt = DEFAULT_VFI_FIXED_PROMPT
            mod.cached_prompt_context = torch.randn(1, 4, 64)
            mod.use_gradient_checkpointing = False
            mod.use_gradient_checkpointing_offload = False
            mod.extra_inputs = []
            mod.fp8_models = None
            mod.tiled = False
            mod.tile_size = (30, 52)
            mod.tile_stride = (15, 26)
            mod.max_timestep_boundary = 1.0
            mod.min_timestep_boundary = 0.0
            mod.last_loss_components = None
            mod.vfi_loss_config = loss_cfg
            mod.vfi_loss_engine = engine

            def _sft_fn(p, ish, ipo, ine, _m=mod):
                lv, lm = _m.vfi_loss_engine.compute_loss(p, ish, ipo, ine)
                _m.last_loss_components = lm
                return lv

            mod.task_to_loss = {"sft": _sft_fn, "sft:train": _sft_fn}

            # Synthetic 9-frame 64x64 video (T_lat=3, 4x4 latent & 4x4 DINOv3 patch grid)
            vid_9 = []
            for ti in range(9):
                arr = np.full((64, 64, 3), 40, dtype=np.uint8)
                x0 = 4 + ti * 5
                arr[16:40, x0 : min(64, x0 + 16), :] = 220
                vid_9.append(Image.fromarray(arr))

            loss_val = mod({"video": vid_9, "prompt": DEFAULT_VFI_FIXED_PROMPT})
            assert torch.isfinite(loss_val) and float(loss_val.item()) > 0.0
            loss_val.backward()
            has_nonzero_grad = any(
                p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
                for p in dit.parameters()
            )
            assert has_nonzero_grad, f"Expected non-zero finite DiT gradients in ep_mode={ep_mode}!"
            assert mod.last_loss_components is not None
            for k_req in ("roi_pix", "roi_lpips", "roi_dino", "roi_total", "roi_gate_hit", "roi_jac_w", "roi_grad_ratio_pix"):
                assert k_req in mod.last_loss_components, f"Missing metric `{k_req}`"
            assert float(mod.last_loss_components["roi_gate_hit"].item()) == 1.0

            # Verify visual comparison PNG created cleanly (max_saves=1 respected even on 2nd call)
            pngs = [f for f in os.listdir(vis_dir) if f.endswith(".png")]
            assert len(pngs) == 1, f"Expected 1 smoke visual PNG in {vis_dir}, got {pngs}"
            with Image.open(os.path.join(vis_dir, pngs[0])) as im_vis:
                assert im_vis.size == (4 * 64 + 3 * 4, 34 + 24 + 4 * 64 + 3 * 4), f"Unexpected vis PNG size: {im_vis.size}"
            dit.zero_grad()
            _ = mod({"video": vid_9, "prompt": DEFAULT_VFI_FIXED_PROMPT})
            assert len([f for f in os.listdir(vis_dir) if f.endswith(".png")]) == 1, "max_saves=1 was exceeded!"

            # Non-main process must write zero visual PNGs
            vis_rank1 = os.path.join(tmpdir, f"vis_rank1_{ep_mode}")
            loss_cfg.roi_debug_vis_dir = vis_rank1
            engine.configure_runtime(base_seed=42, grad_accum=4, is_main_process=False)
            _ = mod({"video": vid_9, "prompt": DEFAULT_VFI_FIXED_PROMPT})
            assert not os.path.exists(vis_rank1), "Non-main rank must NOT write debug visual PNGs!"

            # Exported trainable state_dict purity check (0 LPIPS / DINOv3 / PWC-Net keys!)
            exported = mod.export_trainable_state_dict(mod.state_dict(), remove_prefix="pipe.dit.")
            bad_keys = [k for k in exported if any(tok in k.lower() for tok in ("lpips", "dino", "pwc", "vae", "aux"))]
            assert len(bad_keys) == 0, f"Frozen teacher keys leaked into exported DiT checkpoint: {bad_keys}"

            # Also verify `has_first_frame=True` (fuse_vae_embedding_in_latents / first-frame pinned) path!
            if ep_mode == "1step":
                dit.zero_grad()
                z_lat_ff = torch.randn(1, 48, 3, 4, 4)
                y_ff = torch.cat([z_lat_ff.clone(), torch.zeros(1, 4, 3, 4, 4)], dim=1)
                ff_shared = {
                    "input_latents": z_lat_ff,
                    "first_frame_latents": z_lat_ff[:, :, 0:1].clone(),
                    "y": y_ff,
                    "vfi_cond_mode": "framewise",
                    "vfi_raw_input_video": vid_9,
                    "vfi_gt_video_tensor": pipe.preprocess_video(vid_9[::4]),
                    "vfi_gt_keyframes_only": True,
                    "vfi_stride": 4,
                    "vfi_channel_order": "latent_first",
                    "vfi_use_mask": True,
                    "use_gradient_checkpointing": False,
                    "use_gradient_checkpointing_offload": False,
                }
                loss_ff, metrics_ff = engine.compute_loss(
                    pipe, ff_shared, {"context": mod.cached_prompt_context}, {}
                )
                assert torch.isfinite(loss_ff) and float(metrics_ff["roi_gate_hit"].item()) == 1.0
                loss_ff.backward()
                assert any(
                    p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0
                    for p in dit.parameters()
                ), "Expected non-zero finite DiT gradients under has_first_frame=True!"

    # 6) Verify `flow_sea_raft` backend path (batched fwd+bwd + Mixture-of-Laplace uncertainty) -> Stage-2 Motion-RoI
    from examples.wanvideo.vfi.vfi_loss import VFIOfflineFlowMotionEstimator

    class _FakeSeaRaftModel(torch.nn.Module):
        def forward(self, im1_255, im2_255, iters=4, test_mode=True):
            assert float(im1_255.max().item()) > 1.5, "SEA-RAFT must receive [0, 255] scale inputs!"
            b_sz, _, hh, ww = im1_255.shape
            flow = torch.zeros((b_sz, 2, hh, ww), device=im1_255.device, dtype=torch.float32)
            flow[:, 0, hh // 4 : hh // 2, ww // 4 : ww // 2] = 18.0
            info = torch.zeros((b_sz, 4, hh, ww), device=im1_255.device, dtype=torch.float32)
            info[:, 0] = 2.0  # favor high-var component
            info[:, 2, hh // 4 : hh // 2, ww // 4 : ww // 2] = 2.5
            return {"flow": [flow], "info": [info]}

    sea_est = VFIOfflineFlowMotionEstimator.__new__(VFIOfflineFlowMotionEstimator)
    sea_est.backend = "sea_raft"
    sea_est.proxy_size = (64, 64)
    sea_est.sea_raft_iters = 4
    sea_est.batch_size = 4
    sea_est.custom_flow_fn = None
    sea_est._loaded_device = torch.device("cpu")
    sea_est._scorer = SimpleNamespace(
        model=_FakeSeaRaftModel().eval(),
        device=torch.device("cpu"),
        use_amp=False,
        proxy_h=64,
        proxy_w=64,
        sea_raft_var_min=0.0,
        sea_raft_var_max=10.0,
    )
    a_test = torch.full((3, 3, 64, 64), 0.5)
    b_test = torch.full((3, 3, 64, 64), 0.7)
    fl_f, fl_b, oc_f, oc_b = sea_est.predict_bidirectional_keyframe_flows(a_test, b_test)
    assert fl_f.shape == (3, 2, 64, 64) and fl_b.shape == (3, 2, 64, 64)
    assert oc_f.shape == (3, 1, 64, 64) and oc_b.shape == (3, 1, 64, 64)
    assert float(oc_f.max().item()) > 0.5 and float(oc_f.min().item()) == 0.0

    # 7) CLI parser & build_vfi_loss_config_from_args round-trip (including `flow_sea_raft`)
    parser = wan_vfi_parser()
    parsed = parser.parse_args([
        "--dataset_base_path", "/tmp/dummy",
        "--vfi_loss_mode", "vfi_motion",
        "--vfi_motion_weight_source", "flow_sea_raft",
        "--vfi_sea_raft_repo_dir", "/DATA/cby/project/SEA-RAFT",
        "--vfi_sea_raft_ckpt_path", "/DATA/cby/model.safetensors",
        "--vfi_sea_raft_cfg", "config/eval/spring-M.json",
        "--vfi_sea_raft_iters", "4",
        "--vfi_lambda_roi_pix", "0.5",
        "--vfi_lambda_roi_lpips", "0.15",
        "--vfi_lambda_roi_dino", "0.10",
        "--vfi_roi_lpips_net", "vgg",
        "--vfi_dinov3_model_path", "/tmp/dinov3",
        "--vfi_roi_gate_sigma", "0.625",
        "--vfi_roi_endpoint_mode", "2step_midpoint",
        "--vfi_roi_vae_warmup_slots", "3",
        "--vfi_roi_bg_floor", "0.05",
        "--vfi_roi_jacobian_mode", "bounded_inv_sigma",
        "--vfi_roi_jacobian_sigma_floor", "0.15",
        "--vfi_roi_log_grad_norms",
        "--vfi_roi_debug_vis_dir", "/tmp/vis",
        "--vfi_roi_debug_vis_max_saves", "6",
    ])
    cfg_rt = build_vfi_loss_config_from_args(parsed)
    assert cfg_rt.uses_decoded_roi() is True
    assert cfg_rt.motion_weight_source == "flow_sea_raft"
    assert cfg_rt.sea_raft_repo_dir == "/DATA/cby/project/SEA-RAFT"
    assert cfg_rt.sea_raft_ckpt_path == "/DATA/cby/model.safetensors"
    assert cfg_rt.sea_raft_cfg == "config/eval/spring-M.json" and cfg_rt.sea_raft_iters == 4
    assert cfg_rt.lambda_roi_pix == 0.5 and cfg_rt.lambda_roi_lpips == 0.15 and cfg_rt.lambda_roi_dino == 0.10
    assert cfg_rt.roi_lpips_net == "vgg" and cfg_rt.dinov3_model_path == "/tmp/dinov3"
    assert cfg_rt.roi_endpoint_mode == "2step_midpoint" and cfg_rt.roi_jacobian_mode == "bounded_inv_sigma"
    assert cfg_rt.roi_log_grad_norms is True and cfg_rt.roi_debug_vis_dir == "/tmp/vis" and cfg_rt.roi_debug_vis_max_saves == 6
    print("  -> Passed!")


def test_compact_split_adaln_rope_fp32_and_multistride_config():
    print("[Test 22] Verifying compact split AdaLN fwd/bwd equivalence, fp32 RoPE, pixel-budget VAE chunking & multi-stride config...")
    import json
    import warnings
    from safetensors.torch import save_file as st_save_file
    from diffsynth.models.wan_video_dit import (
        build_vfi_aligned_3d_rope_freqs,
        build_vfi_cond_t_mod,
        build_vfi_separated_t_mod_seq,
        rope_apply,
        sinusoidal_embedding_1d,
    )
    from diffsynth.models.wan_video_vfi import (
        encode_vfi_keyframes_framewise,
        resolve_wan_vfi_exec_stride,
    )

    torch.manual_seed(123)
    dit = _make_mini_wan_dit(
        in_dim=48, out_dim=48, seperated_timestep=True,
        fuse_vae_embedding_in_latents=False, require_vae_embedding=False,
    ).train()
    expand_wan_dit_for_vfi(dit, in_dim=48, base_in_dim=48, vfi_cond_mode="framewise_token")

    # 1) Compact split AdaLN vs 4D t_mod_seq: exact forward & backward equivalence for bidir and asym
    block = dit.blocks[0]
    n_tgt, n_cond = 12, 8
    x_in = torch.randn(2, n_tgt + n_cond, dit.dim, requires_grad=True)
    ctx = torch.randn(2, 6, dit.dim)
    ts = torch.tensor([300.0, 700.0])
    t_emb = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, ts))
    t_mod_tgt = dit.time_projection(t_emb).unflatten(1, (6, dit.dim))
    t_mod_cond = build_vfi_cond_t_mod(dit, ts, x_in.dtype)
    t_mod_seq = build_vfi_separated_t_mod_seq(dit, ts, t_mod_tgt, n_tgt, n_cond, x_in.dtype)
    freqs = build_vfi_aligned_3d_rope_freqs(dit, 3, 2, 2, torch.tensor([0, 2]), 2, 2, x_in.device)

    for asym_split in (None, n_tgt):
        x1 = x_in.detach().clone().requires_grad_(True)
        tm1 = t_mod_tgt.detach().clone().requires_grad_(True)
        tc1 = t_mod_cond.detach().clone().requires_grad_(True)
        dit.zero_grad(set_to_none=True)
        out_compact = block(
            x1, ctx, tm1, freqs,
            vfi_t_mod_cond=tc1,
            vfi_t_mod_split=n_tgt,
            vfi_asymmetric_split=asym_split,
        )
        out_compact.pow(2).mean().backward()
        g_x1 = x1.grad.detach().clone()
        g_tm1 = tm1.grad.detach().clone()
        g_tc1 = tc1.grad.detach().clone()
        g_mod1 = block.modulation.grad.detach().clone()

        x2 = x_in.detach().clone().requires_grad_(True)
        tm2 = t_mod_tgt.detach().clone().requires_grad_(True)
        tc2 = t_mod_cond.detach().clone().requires_grad_(True)
        t_seq2 = torch.cat([
            tm2.unsqueeze(1).expand(-1, n_tgt, -1, -1),
            tc2.unsqueeze(1).expand(-1, n_cond, -1, -1),
        ], dim=1)
        dit.zero_grad(set_to_none=True)
        out_seq = block(
            x2, ctx, None, freqs,
            t_mod_seq=t_seq2,
            vfi_asymmetric_split=asym_split,
        )
        out_seq.pow(2).mean().backward()

        assert (out_compact - out_seq).abs().max().item() < 1e-6, f"Forward mismatch (asym={asym_split})"
        assert (g_x1 - x2.grad).abs().max().item() < 1e-6, f"dX mismatch (asym={asym_split})"
        assert (g_tm1 - tm2.grad).abs().max().item() < 1e-6, f"dt_mod_tgt mismatch (asym={asym_split})"
        assert (g_tc1 - tc2.grad).abs().max().item() < 1e-6, f"dt_mod_cond mismatch (asym={asym_split})"
        assert (g_mod1 - block.modulation.grad).abs().max().item() < 1e-6, f"dModulation mismatch (asym={asym_split})"

    # 2) rope_apply fp32 vs fp64 reference accuracy
    q_f32 = torch.randn(1, n_tgt + n_cond, dit.dim, dtype=torch.float32)
    q_f64 = q_f32.double()
    r32 = rope_apply(q_f32, freqs, block.self_attn.num_heads)
    r64 = rope_apply(q_f64, freqs, block.self_attn.num_heads).float()
    assert (r32 - r64).abs().max().item() < 1e-5
    q_bf16 = q_f32.bfloat16()
    r_bf16 = rope_apply(q_bf16, freqs, block.self_attn.num_heads)
    assert r_bf16.dtype == torch.bfloat16
    assert (r_bf16.float() - rope_apply(q_bf16.double(), freqs, block.self_attn.num_heads).bfloat16().float()).abs().max().item() == 0.0

    # 3) Pixel-budget adaptive chunking in `encode_vfi_keyframes_framewise`
    seen_chunks = []

    class _ChunkTrackVAE:
        upsampling_factor = 16

        class _M:
            def clear_cache(self):
                pass

        model = _M()

        def single_encode(self, frames_bt, device):
            seen_chunks.append(int(frames_bt.shape[0]))
            b_n, _, t, h, w = frames_bt.shape
            return frames_bt.mean(dim=(1, 3, 4), keepdim=True).expand(b_n, 48, 1, h // 16, w // 16).clone()

    px_1080 = torch.randn(1, 3, 5, 1056, 1920)
    z_out = encode_vfi_keyframes_framewise(_ChunkTrackVAE(), px_1080, device="cpu", batch_chunk_size=8, max_batch_pixels=4_200_000)
    assert z_out.shape == (1, 48, 5, 66, 120)
    assert max(seen_chunks) <= 2, f"1080p keyframes must auto-chunk to <=2 frames per batch, got {seen_chunks}"

    # 4) Multi-stride `vfi_trained_strides` persistence, auto-resolution, and execution stride resolution
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_p = os.path.join(tmpdir, "step-4000.safetensors")
        st_save_file({"patch_embedding.weight": torch.zeros(3072, 100, 1, 2, 2)}, ckpt_p)
        cfg_p = save_vfi_model_config(
            tmpdir,
            vfi_cond_mode="framewise",
            vfi_use_mask=True,
            vfi_stride=4,
            base_in_dim=48,
            vfi_trained_strides=[16, 4, 8],
        )
        with open(cfg_p, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        assert raw_cfg["vfi_stride"] == 4
        assert raw_cfg["vfi_trained_strides"] == [4, 8, 16]

        resolved = resolve_vfi_cond_config(dit_checkpoint=ckpt_p)
        assert resolved["vfi_stride"] == 4
        assert resolved["vfi_trained_strides"] == [4, 8, 16]

    for s_nat in (4, 8, 16):
        sp = resolve_wan_vfi_exec_stride(s_nat, trained_strides=[4, 8, 16], warn_on_exceed=True)
        assert sp["exec_stride"] == s_nat and sp["subsample"] == 1 and sp["adapted"] is False
    sp_2x = resolve_wan_vfi_exec_stride(2, trained_strides=[4, 8, 16])
    assert sp_2x["exec_stride"] == 4 and sp_2x["subsample"] == 2 and sp_2x["adapted"] is True
    try:
        resolve_wan_vfi_exec_stride(3, trained_strides=[4, 8, 16])
        raise AssertionError("Expected ValueError for non-dividing 3x under [4, 8, 16]")
    except ValueError:
        pass
    with warnings.catch_warnings(record=True) as rec_w:
        warnings.simplefilter("always")
        sp_32 = resolve_wan_vfi_exec_stride(32, trained_strides=[4, 8, 16], warn_on_exceed=True)
        assert sp_32["exec_stride"] == 32 and sp_32["adapted"] is False and len(rec_w) == 1
    print("  -> Passed!")


def test_multi_res_multi_stride_bucketing_dataset_and_trainer():
    print("[Test 23] Verifying native-res prober, Token-Budget bucketing, zero-upscale pools, 8-rank sync sampler, retry safety & multi-stride fwd/bwd...")
    import json
    import warnings
    from types import SimpleNamespace
    from accelerate.data_loader import BatchSamplerShard, SkipBatchSampler
    from examples.wanvideo.vfi.data_curation.enrich_manifest_resolution import enrich_manifest_file
    from examples.wanvideo.vfi.vfi_buckets import (
        SynchronizedVFIBucketSampler,
        assign_entries_to_bucket_pools,
        build_vfi_bucket_specs,
        compute_bucket_config_fingerprint,
        decode_bucket_task_id,
    )
    from examples.wanvideo.vfi.train_vfi import (
        WanVFITrainingModule,
        validate_resume_state_compatibility,
        wan_vfi_parser,
    )

    # 1) Token-Budget bucket generation for both `framewise` and `framewise_token`
    b_fw, td_fw, st_fw, pruned_fw = build_vfi_bucket_specs(
        vfi_cond_mode="framewise", spatial_divisor=32, max_num_frames=65, max_tokens=40_000,
    )
    assert td_fw == {"480p": (480, 832), "720p": (704, 1280), "1080p": (1056, 1920)}
    assert st_fw == [4, 8, 16]
    assert len(pruned_fw) == 0, f"framewise up to 1080p 65f (33.7k tok) must not be pruned at 40k: {pruned_fw}"
    assert any(b.name == "1080p_65f_4x" for b in b_fw)
    assert any(b.name == "480p_5f_4x" for b in b_fw)
    assert abs(sum(b.weight for b in b_fw) - 1.0) < 1e-9

    b_ft, _, st_ft, pruned_ft = build_vfi_bucket_specs(
        vfi_cond_mode="framewise_token", spatial_divisor=32, max_num_frames=65, max_tokens=40_000,
    )
    assert st_ft == [4, 8, 16]
    assert max(b.est_tokens for b in b_ft) <= 40_000
    assert any(b.name == "1080p_33f_4x" for b in b_ft)
    assert any(b.name == "1080p_49f_8x" for b in b_ft)
    assert not any(b.name == "1080p_65f_4x" for b in b_ft), "1080p 65f 4x (67.3k tok) must be pruned under max_tokens=40k!"
    assert len(pruned_ft) >= 4

    # 2) Zero-upscale `native_tier` pool assignment
    orig_w = np.array([1920] * 10 + [1280] * 10 + [768] * 4 + [832] * 4, dtype=np.int32)
    orig_h = np.array([1080] * 10 + [720] * 10 + [768] * 4 + [480] * 4, dtype=np.int32)
    fb, pools, audit = assign_entries_to_bucket_pools(
        b_fw, td_fw, orig_w, orig_h, res_sampling_mode="native_tier", world_size=8,
    )
    assert audit["native_tier_counts"] == {"480p": 8, "720p": 10, "1080p": 10}
    for b in fb:
        p = pools[b.bucket_id]
        if b.res_tier == "1080p":
            assert set(p.tolist()) == set(range(0, 10)), "1080p must contain ONLY native >=1056x1920 clips!"
        elif b.res_tier == "720p":
            assert set(p.tolist()) == set(range(10, 20)), "720p native_tier must route native 720p clips (SportsSloMo etc.) to 720p!"
        else:
            assert set(p.tolist()) == set(range(0, 28)), "480p anti-forgetting pool must include all clips!"
        # Strictly verify zero upscaling on 720p & 1080p
        if b.res_tier in ("720p", "1080p"):
            assert np.all(orig_h[p] >= b.height) and np.all(orig_w[p] >= b.width)

    # Also verify default `allow_downscale` pool assignment (720p includes native 720p + downscaled 1080p; 1080p strictly >=1080p)
    fb_ds, pools_ds, _ = assign_entries_to_bucket_pools(
        b_fw, td_fw, orig_w, orig_h, res_sampling_mode="allow_downscale", world_size=8,
    )
    for b in fb_ds:
        p = pools_ds[b.bucket_id]
        if b.res_tier == "1080p":
            assert set(p.tolist()) == set(range(0, 10))
        elif b.res_tier == "720p":
            assert set(p.tolist()) == set(range(0, 20)), "allow_downscale 720p must mix native 720p + downscaled 1080p with zero upscaling!"
        else:
            assert set(p.tolist()) == set(range(0, 28))

    # 3) 8-GPU SynchronizedVFIBucketSampler alignment with Accelerate BatchSamplerShard & SkipBatchSampler
    world_size = 8
    sampler = SynchronizedVFIBucketSampler(
        buckets=fb, bucket_pools=pools, dataset_len=28 * 16, world_size=world_size, base_seed=42,
    )
    sampler.set_epoch(0)
    per_rank_batches = []
    for r in range(world_size):
        bs = torch.utils.data.BatchSampler(sampler, batch_size=1, drop_last=False)
        shard = BatchSamplerShard(bs, num_processes=world_size, process_index=r, split_batches=False, even_batches=True)
        per_rank_batches.append([batch[0] for batch in shard])

    n_steps = len(per_rank_batches[0])
    assert n_steps == sampler.num_micro_steps_per_epoch
    for step_i in range(n_steps):
        bids_at_step = {decode_bucket_task_id(per_rank_batches[r][step_i], len(fb))[1] for r in range(world_size)}
        assert len(bids_at_step) == 1, f"Desynced bucket across ranks at micro-step {step_i}: {bids_at_step}"

    # Verify exact cursor resumption via SkipBatchSampler
    skip_k = 7
    bs0 = torch.utils.data.BatchSampler(sampler, batch_size=1, drop_last=False)
    shard0 = BatchSamplerShard(bs0, num_processes=world_size, process_index=3, split_batches=False, even_batches=True)
    skipped = [batch[0] for batch in SkipBatchSampler(shard0, skip_batches=skip_k)]
    assert skipped == per_rank_batches[3][skip_k:], "SkipBatchSampler must reproduce exact post-skip sequence!"

    # 4) Offline native-resolution prober + OpenVidHDVFIDataset dynamic decode + corrupt same-bucket retry
    with tempfile.TemporaryDirectory() as tmpdir:
        src_1080 = os.path.join(tmpdir, "src_1080")
        src_720 = os.path.join(tmpdir, "src_720")
        os.makedirs(src_1080, exist_ok=True)
        os.makedirs(src_720, exist_ok=True)

        records = []
        # Small 32-divisible mock dims (`64x128` = "1080p"-tier stand-in, `32x64` = "720p"-tier stand-in)
        for ci, (root_d, src_name, w_px, h_px) in enumerate([
            (src_1080, "inter4k", 128, 64),
            (src_1080, "inter4k", 128, 64),
            (src_720, "sportsslomo", 64, 32),
            (src_720, "sportsslomo", 64, 32),
        ]):
            clip_dir = os.path.join(root_d, f"clip_{ci}")
            os.makedirs(clip_dir, exist_ok=True)
            for fi in range(65):
                im = Image.fromarray(np.full((h_px, w_px, 3), (fi * 3 + ci * 20) % 255, dtype=np.uint8))
                im.save(os.path.join(clip_dir, f"{fi:05d}.png"))
            records.append({
                "clip_id": f"{src_name}_{ci}",
                "source_dataset": src_name,
                "path": f"clip_{ci}",
                "start_frame": 0,
                "end_frame": 64,
                "sample_stride": 1,
                "num_frames": 65,
                "media_type": "frame_dir",
            })
        # Add 1 broken 1080p entry (missing folder) to test same-bucket retry!
        records.append({
            "clip_id": "inter4k_corrupt",
            "source_dataset": "inter4k",
            "path": "missing_clip_dir",
            "start_frame": 0,
            "end_frame": 64,
            "sample_stride": 1,
            "num_frames": 65,
            "media_type": "frame_dir",
            "orig_width": 128,
            "orig_height": 64,
        })

        manifest_p = os.path.join(tmpdir, "manifest.jsonl")
        with open(manifest_p, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        base_spec = f"inter4k={src_1080},sportsslomo={src_720}"
        probe_stats = enrich_manifest_file(
            metadata_path=manifest_p,
            base_path=base_spec,
            in_place=True,
            num_workers=2,
            spatial_divisor=32,
        )
        assert probe_stats["probed_unique_ok"] == 4
        assert os.path.isfile(manifest_p + ".res_cache.json")

        ds = OpenVidHDVFIDataset(
            base_path=base_spec,
            metadata_path=manifest_p,
            num_frames=65,
            vfi_stride=4,
            height=32,
            width=64,
            spatial_divisor=32,
            allow_variable_buckets=True,
            min_num_frames=5,
        )
        w_loaded, h_loaded = ds.get_native_resolutions()
        assert w_loaded.tolist() == [128, 128, 64, 64, 128]
        assert h_loaded.tolist() == [64, 64, 32, 32, 64]

        test_buckets, test_td, _, _ = build_vfi_bucket_specs(
            res_buckets_str="32x64,64x128",
            res_weights_str="32x64:0.5,64x128:0.5",
            strides_str="4,8,16",
            stride_weights_str="4:0.5,8:0.3,16:0.2",
            length_schedule_str="32x64=9:0.2,17:0.4,33:0.4;64x128=17:0.5,33:0.5",
            vfi_cond_mode="framewise",
            spatial_divisor=32,
            max_num_frames=65,
            max_tokens=0,
        )
        final_b, final_p, _ = assign_entries_to_bucket_pools(
            test_buckets, test_td, w_loaded, h_loaded, res_sampling_mode="native_tier", world_size=1,
        )
        ds.configure_buckets(final_b, final_p)

        # Force corrupt sample idx=4 on a 64x128 bucket -> must retry inside 64x128 pool and preserve exact bucket shape & stride!
        b_hi = next(b for b in final_b if b.height == 64 and b.vfi_stride == 16)
        from examples.wanvideo.vfi.vfi_buckets import encode_bucket_task_id
        corrupt_task = encode_bucket_task_id(4, b_hi.bucket_id, len(final_b))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sample_recovered = ds[corrupt_task]
        assert len(sample_recovered["video"]) == b_hi.num_frames
        assert sample_recovered["video"][0].size == (128, 64)
        assert sample_recovered["vfi_stride"] == 16
        assert len(sample_recovered["vfi_video"]) == (b_hi.num_frames - 1) // 16 + 1
        assert sample_recovered["vfi_bucket_name"] == b_hi.name

        # 5) End-to-end forward + backward for BOTH `framewise` (100ch) and `framewise_token` (48ch bidir & asym)
        #    across variable resolutions, lengths (5f/9f/17f/33f), and strides (4x/8x/16x)
        class _MiniVAE48(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.z_dim = 48
                self.upsampling_factor = 16
                self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

                class _M:
                    z_dim = 48

                    def clear_cache(self):
                        pass

                self.model = _M()

            def encode(self, videos, device, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
                outs = []
                for v in videos:
                    _, t, h, w = v.shape
                    t_lat = (t - 1) // 4 + 1
                    outs.append(torch.zeros((48, t_lat, h // 16, w // 16), dtype=v.dtype, device=device))
                return torch.stack(outs, dim=0)

            def single_encode(self, frames_bt, device):
                b_n, _, _, h, w = frames_bt.shape
                return torch.zeros((b_n, 48, 1, h // 16, w // 16), dtype=frames_bt.dtype, device=device)

        from diffsynth.diffusion.loss import FlowMatchSFTLoss
        from diffsynth.pipelines.wan_video import (
            WanVideoUnit_InputVideoEmbedder,
            WanVideoUnit_NoiseInitializer,
        )
        for cond_mode, attn_mode, use_mask in (
            ("framewise", "bidirectional", True),
            ("framewise_token", "bidirectional", False),
            ("framewise_token", "asymmetric", False),
        ):
            mini_pipe = WanVideoPipeline(device="cpu", torch_dtype=torch.float32)
            mini_pipe.vae = _MiniVAE48()
            mini_pipe.scheduler.set_timesteps(1000, training=True)
            mini_pipe.dit = _make_mini_wan_dit(
                in_dim=48, out_dim=48, seperated_timestep=True,
                fuse_vae_embedding_in_latents=False, require_vae_embedding=False,
            )
            in_ch = 100 if cond_mode == "framewise" else 48
            expand_wan_dit_for_vfi(
                mini_pipe.dit, in_dim=in_ch, base_in_dim=48, use_mask=use_mask, vfi_cond_mode=cond_mode,
            )
            mini_pipe.units = [
                WanVideoUnit_VFIShapeInitializer(),
                WanVideoUnit_NoiseInitializer(),
                WanVideoUnit_InputVideoEmbedder(),
                WanVideoUnit_VFIEmbedder(),
            ]

            trainer_mod = WanVFITrainingModule.__new__(WanVFITrainingModule)
            torch.nn.Module.__init__(trainer_mod)
            trainer_mod.pipe = mini_pipe
            trainer_mod.use_gradient_checkpointing = True
            trainer_mod.use_gradient_checkpointing_offload = False
            trainer_mod.extra_inputs = []
            trainer_mod.task = "sft"
            trainer_mod.vfi_stride = 4
            trainer_mod.vfi_trained_strides = [4, 8, 16]
            trainer_mod.vfi_channel_order = "latent_first"
            trainer_mod.vfi_cond_mode = cond_mode
            trainer_mod.vfi_pre_interp_mode = "linear"
            trainer_mod.vfi_use_mask = use_mask
            trainer_mod.vfi_token_attn_mode = attn_mode
            trainer_mod.tiled = False
            trainer_mod.vfi_tiled_min_pixels = 0
            trainer_mod.tile_size = (30, 52)
            trainer_mod.tile_stride = (15, 26)
            trainer_mod.max_timestep_boundary = 1.0
            trainer_mod.min_timestep_boundary = 0.0
            trainer_mod.use_fixed_prompt = True
            trainer_mod.fixed_prompt = "test"
            trainer_mod.cached_prompt_context = torch.randn(1, 6, 64)
            trainer_mod.vfi_loss_engine = None
            trainer_mod.last_loss_components = None
            trainer_mod.task_to_loss = {
                "sft": lambda pipe, s, p, n: FlowMatchSFTLoss(pipe, **s, **p),
            }

            for nf_case, stride_case, h_case, w_case in (
                (5, 4, 32, 64),
                (9, 8, 32, 64),
                (17, 16, 64, 128),
                (33, 8, 64, 128),
            ):
                gt_im = [Image.fromarray(np.zeros((h_case, w_case, 3), dtype=np.uint8)) for _ in range(nf_case)]
                sample_d = {
                    "video": gt_im,
                    "vfi_video": gt_im[::stride_case],
                    "vfi_stride": stride_case,
                    "prompt": "test",
                }
                mini_pipe.dit.zero_grad(set_to_none=True)
                loss = trainer_mod(sample_d)
                assert torch.isfinite(loss), f"Non-finite loss for {cond_mode}/{attn_mode} ({nf_case}f, {stride_case}x)"
                loss.backward()
                assert mini_pipe.dit.patch_embedding.weight.grad is not None

        # 6) Resume compatibility guard for `vfi_bucket_fingerprint` & CLI parser round-trip
        bfp_a = compute_bucket_config_fingerprint(final_b, "native_tier", 40_000, False)
        bfp_b = compute_bucket_config_fingerprint(final_b, "allow_downscale", 40_000, False)
        assert bfp_a != bfp_b
        base_ts = {
            "world_size": 8,
            "gradient_accumulation_steps": 4,
            "dataset_len": 100,
            "dataset_manifest_sha256": "abc",
            "use_manifest_weights": False,
            "vfi_cond_mode": "framewise",
            "vfi_token_attn_mode": "bidirectional",
            "vfi_use_mask": True,
            "vfi_bucket_fingerprint": bfp_a,
        }
        validate_resume_state_compatibility(
            base_ts, world_size=8, grad_accum=4, dataset_len=100, manifest_sha256="abc",
            use_manifest_weights=False, vfi_cond_mode="framewise", vfi_token_attn_mode="bidirectional",
            vfi_use_mask=True, vfi_bucket_fingerprint=bfp_a,
        )
        try:
            validate_resume_state_compatibility(
                base_ts, world_size=8, grad_accum=4, dataset_len=100, manifest_sha256="abc",
                use_manifest_weights=False, vfi_cond_mode="framewise", vfi_token_attn_mode="bidirectional",
                vfi_use_mask=True, vfi_bucket_fingerprint=bfp_b,
            )
            raise AssertionError("Expected ValueError on mismatched vfi_bucket_fingerprint!")
        except ValueError:
            pass

        parser = wan_vfi_parser()
        p_args = parser.parse_args([
            "--dataset_base_path", "/tmp/x",
            "--vfi_cond_mode", "framewise",
            "--vfi_multi_bucket",
            "--vfi_res_buckets", "480p,720p,1080p",
            "--vfi_res_bucket_weights", "480p:0.2,720p:0.4,1080p:0.4",
            "--vfi_strides", "4,8,16",
            "--vfi_stride_weights", "4:0.5,8:0.3,16:0.2",
            "--vfi_res_sampling_mode", "native_tier",
            "--vfi_max_tokens", "40000",
            "--vfi_tiled_min_pixels", "1500000",
        ])
        assert p_args.vfi_multi_bucket is True
        assert p_args.vfi_res_buckets == "480p,720p,1080p"
        assert p_args.vfi_strides == "4,8,16"
        assert p_args.vfi_max_tokens == 40000
        assert p_args.vfi_tiled_min_pixels == 1500000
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
    test_vfi_motion_weight_physical_robustness()
    test_vfi_stage1_loss_modes_backward_and_cache_failfast()
    test_vfi_reserved_timestep_and_shift_interface()
    test_vfi_launch_training_task_component_logging()
    test_vfi_stateful_pause_resume_and_graceful_stop()
    test_wan_vae38_functional_single_slot_decoder_and_grad_ckpt()
    test_vfi_decoded_roi_aligned_loss_gate_and_ckpt_purity()
    test_compact_split_adaln_rope_fp32_and_multistride_config()
    test_multi_res_multi_stride_bucketing_dataset_and_trainer()
    print("\nAll VFI (480p/720p/1080p multi-bucket, 4x/8x/16x, Wan2.1 16/32/36ch & Wan2.2-TI2V-5B 48/96/100ch), token/asymmetric KV-cache, Stage-1 & Stage-2 decoded Motion-RoI loss, stateful pause/resume & multi-GPU tests passed!")
