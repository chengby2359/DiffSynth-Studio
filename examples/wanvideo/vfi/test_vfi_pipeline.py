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
    evaluate_vfi_predictions,
    pad_frames_to_multiple_of_16,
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


if __name__ == "__main__":
    test_latent_alignment_and_phase_mask_480p()
    test_registered_model_hash()
    test_zero_init_equivalence_and_training_modes()
    test_fixed_prompt_cache_and_480p_dataset()
    print("\nAll VFI 480p & fixed-prompt cache unit tests passed successfully!")
