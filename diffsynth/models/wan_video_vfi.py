import torch
import torch.nn as nn
from typing import Optional, Union
from .wan_video_dit import WanModel
from ..core.loader import load_state_dict
from ..core.vram.layers import AutoWrappedModule


# Affirmative, domain-neutral VFI prompt tailored for Wan2.1 UMT5-XXL pretraining distribution:
# avoids negative artifact tokens ("jitter", "ghosting") in positive cross-attention and avoids
# lighting biases ("volumetric lighting" god-rays) while reinforcing smooth trajectory & structural fidelity.
DEFAULT_VFI_FIXED_PROMPT = (
    "A high-quality video sequence featuring smooth, seamless, and continuous motion from start to finish. "
    "All movements follow a natural, physically accurate, and stable trajectory with uniform temporal pacing. "
    "Subjects and backgrounds maintain strict structural integrity, crisp edges, sharp fine textures, "
    "and consistent lighting across every frame with high temporal coherence."
)

DEFAULT_VFI_NEGATIVE_PROMPT = (
    "jitter, ghosting, motion blur, flickering, frame jumping, morphing, distortion, "
    "warping, inconsistent lighting, blurry details, low quality, compression artifacts"
)


def build_vfi_phase_mask(
    batch_size: int,
    latent_t: int,
    lat_h: int,
    lat_w: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    vfi_stride: int = 4,
) -> torch.Tensor:
    """
    Build the 4-channel keyframe phase mask of shape (B, 4, T, h, w) for Wan2.1 VAE (temporal factor = 4).

    When vfi_stride == 4 (keyframes at pixel indices 0, 4, 8, ..., 4*(T-1)):
      - t = 0 corresponds to frame 0 replicated 4x in Wan causal VAE mask convention -> [1, 1, 1, 1]
      - t >= 1 corresponds to 4-frame chunks [4t-3, 4t-2, 4t-1, 4t], where only the 4th frame (4t)
        is a keyframe -> [0, 0, 0, 1]
    For general vfi_stride >= 1, constructs the exact pixel-level keyframe indicator of length
    4*(T-1) + 1 and folds it into (B, 4, T, h, w).
    """
    if latent_t < 1:
        raise ValueError(f"latent_t must be >= 1, got {latent_t}.")
    if vfi_stride == 4:
        mask = torch.zeros((batch_size, 4, latent_t, lat_h, lat_w), dtype=dtype, device=device)
        mask[:, :, 0, :, :] = 1.0
        if latent_t > 1:
            mask[:, 3, 1:, :, :] = 1.0
        return mask

    num_pixel_frames = (latent_t - 1) * 4 + 1
    frame_indicator = torch.zeros((batch_size, num_pixel_frames, lat_h, lat_w), dtype=dtype, device=device)
    frame_indicator[:, 0::vfi_stride, :, :] = 1.0
    folded = torch.cat(
        [torch.repeat_interleave(frame_indicator[:, 0:1], repeats=4, dim=1), frame_indicator[:, 1:]],
        dim=1,
    )
    folded = folded.view(batch_size, latent_t, 4, lat_h, lat_w).transpose(1, 2).contiguous()
    return folded


def align_low_fps_latents(z_low: torch.Tensor, vfi_stride: int = 4) -> torch.Tensor:
    """
    Temporally align low-FPS VAE latents z_low of shape (B, C, T_low, h, w) with high-FPS target latents.

    - Keep the first temporal slice z_low[:, :, :1] unchanged (1 -> 1).
    - Repeat each of the remaining T_low - 1 slices `vfi_stride` times consecutively along T
      via repeat_interleave, producing T = 1 + vfi_stride * (T_low - 1).
      Example: T_low = 5, vfi_stride = 4 -> T = 1 + 4 * 4 = 17.
    """
    if z_low.ndim != 5:
        raise ValueError(f"Expected 5D latent tensor (B, C, T_low, H, W), got shape {tuple(z_low.shape)}.")
    if z_low.shape[2] <= 1:
        return z_low
    z_first = z_low[:, :, :1, :, :]
    z_rest = torch.repeat_interleave(z_low[:, :, 1:, :, :], repeats=vfi_stride, dim=2)
    return torch.cat([z_first, z_rest], dim=2)


def build_vfi_condition_y(
    z_low: torch.Tensor,
    vfi_stride: int = 4,
    channel_order: str = "mask_first",
) -> torch.Tensor:
    """
    Build the 20-channel condition tensor `y` of shape (B, 20, T, h, w) to be concatenated
    with the 16-channel noisy target latents `x` along dim=1 (yielding 36 input channels).

    Args:
        z_low: Low-FPS VAE latents of shape (B, 16, T_low, h, w).
        vfi_stride: Temporal interpolation factor (default: 4).
        channel_order:
            - "mask_first" (default, matches Wan2.1 native `y` convention): [mask(4), z_cond(16)]
            - "latent_first": [z_cond(16), mask(4)]
    """
    z_cond = align_low_fps_latents(z_low, vfi_stride=vfi_stride)
    batch_size, _, latent_t, lat_h, lat_w = z_cond.shape
    mask = build_vfi_phase_mask(
        batch_size=batch_size,
        latent_t=latent_t,
        lat_h=lat_h,
        lat_w=lat_w,
        dtype=z_cond.dtype,
        device=z_cond.device,
        vfi_stride=vfi_stride,
    )
    if channel_order == "mask_first":
        return torch.cat([mask, z_cond], dim=1)
    elif channel_order == "latent_first":
        return torch.cat([z_cond, mask], dim=1)
    else:
        raise ValueError(f"Unsupported channel_order `{channel_order}`. Expected 'mask_first' or 'latent_first'.")


def expand_wan_dit_for_vfi(dit: WanModel, in_dim: int = 36, base_in_dim: int = 16) -> WanModel:
    """
    Expand Wan2.1-T2V DiT `patch_embedding` from `base_in_dim` (16) to `in_dim` (36) channels:
      - Preserves pretrained weights in `[:, :16]` and bias.
      - Zero-initializes newly added channels `[:, 16:]` so step-0 forward is identical to base T2V.
      - Handles both raw `nn.Conv3d` and VRAM-managed `AutoWrappedModule(nn.Conv3d)`.
      - Configures `require_vae_embedding = True` and `require_clip_embedding = False`.
    """
    dit.require_vae_embedding = True
    dit.require_clip_embedding = False
    if dit.in_dim == in_dim:
        return dit
    if dit.in_dim != base_in_dim:
        raise ValueError(
            f"Cannot expand WanModel with in_dim={dit.in_dim}; expected {base_in_dim} (base T2V) or {in_dim} (already expanded)."
        )

    is_wrapped = isinstance(dit.patch_embedding, AutoWrappedModule)
    old_conv: nn.Conv3d = dit.patch_embedding.module if is_wrapped else dit.patch_embedding

    new_conv = nn.Conv3d(
        in_channels=in_dim,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        device=old_conv.weight.device,
        dtype=old_conv.weight.dtype,
    )
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :base_in_dim].copy_(old_conv.weight)
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)

    if is_wrapped:
        dit.patch_embedding.module = new_conv
        if getattr(dit.patch_embedding, "disk_offload", False):
            dit.patch_embedding.required_params = [name for name, _ in new_conv.named_parameters()]
    else:
        dit.patch_embedding = new_conv

    dit.in_dim = in_dim
    return dit


def extract_patch_embedding_state_dict(state_dict: dict, prefix: str = "pipe.dit.") -> dict:
    """
    Extract `patch_embedding.weight` and `patch_embedding.bias` from a checkpoint dictionary,
    supporting stripped, `pipe.dit.`-prefixed, and `AutoWrappedModule` (`patch_embedding.module.*`) keys.
    """
    patch_sd = {}
    for key, value in state_dict.items():
        clean_key = key[len(prefix):] if key.startswith(prefix) else key
        if clean_key in ("patch_embedding.weight", "patch_embedding.module.weight"):
            patch_sd["weight"] = value
        elif clean_key in ("patch_embedding.bias", "patch_embedding.module.bias"):
            patch_sd["bias"] = value
    return patch_sd


def load_vfi_lora_and_patch_embedding(
    pipe,
    checkpoint: Union[str, dict],
    alpha: float = 1.0,
    hotload: Optional[bool] = None,
    in_dim: int = 36,
    verbose: int = 1,
):
    """
    Load a VFI LoRA checkpoint that jointly stores:
      1) 36-channel `patch_embedding.{weight,bias}`
      2) LoRA adapter weights (`lora_A` / `lora_B`) on `pipe.dit`.
    """
    expand_wan_dit_for_vfi(pipe.dit, in_dim=in_dim)
    state_dict = (
        load_state_dict(checkpoint, torch_dtype=pipe.torch_dtype, device=pipe.device)
        if isinstance(checkpoint, str)
        else checkpoint
    )
    patch_sd = extract_patch_embedding_state_dict(state_dict)
    if len(patch_sd) > 0:
        target_conv = (
            pipe.dit.patch_embedding.module
            if isinstance(pipe.dit.patch_embedding, AutoWrappedModule)
            else pipe.dit.patch_embedding
        )
        patch_sd = {
            k: v.to(device=target_conv.weight.device, dtype=target_conv.weight.dtype)
            for k, v in patch_sd.items()
        }
        target_conv.load_state_dict(patch_sd, strict=False)
        if verbose >= 1:
            print(f"[VFI] Loaded 36-channel `patch_embedding` ({list(patch_sd.keys())}) from checkpoint.")
    else:
        if verbose >= 1:
            print("[VFI] Warning: No `patch_embedding` keys found in LoRA checkpoint; channels 16:36 remain as initialized.")

    pipe.load_lora(pipe.dit, state_dict=state_dict, alpha=alpha, hotload=hotload, verbose=verbose)


@torch.no_grad()
def encode_wan_prompt_context(
    tokenizer,
    text_encoder: nn.Module,
    prompt: str,
    out_dtype: torch.dtype = torch.bfloat16,
    out_device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """
    Encode a single text prompt into Wan2.1 UMT5 context tensor of shape (1, 512, 4096),
    zeroing out padded positions identically to `WanVideoUnit_PromptEmbedder.encode_prompt`.
    """
    te_device = next(text_encoder.parameters()).device
    ids, mask = tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids = ids.to(te_device)
    mask = mask.to(te_device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    prompt_emb = text_encoder(ids, mask)
    for i, v in enumerate(seq_lens):
        prompt_emb[:, v:] = 0
    return prompt_emb.detach().to(dtype=out_dtype, device=out_device)


def save_cached_prompt_context(path: str, prompt: str, context: torch.Tensor):
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"prompt": prompt, "context": context.detach().cpu()}, path)


def load_cached_prompt_context(
    path: str,
    dtype: torch.dtype = torch.bfloat16,
    device: Union[str, torch.device] = "cpu",
) -> tuple[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, torch.Tensor):
        return "", payload.to(dtype=dtype, device=device)
    prompt = payload.get("prompt", "")
    context = payload["context"].to(dtype=dtype, device=device)
    return prompt, context


