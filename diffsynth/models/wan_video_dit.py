import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
from einops import rearrange
from .wan_video_camera_controller import SimpleAdapter
from ..core.attention import attention_forward
from ..core.distributed import SequenceParallelState, parallel_context, sequence_parallel_recipe
from ..core.gradient import gradient_checkpoint_forward
from .wantodance import WanToDanceRotaryEmbedding, WanToDanceMusicEncoderLayer

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False
    
    
def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, compatibility_mode=False):
    q = rearrange(q, "b s (n d) -> b s n d", n=num_heads)
    k = rearrange(k, "b s (n d) -> b s n d", n=num_heads)
    v = rearrange(v, "b s (n d) -> b s n d", n=num_heads)
    x = attention_forward(
        q, k, v,
        q_pattern="b s n d", k_pattern="b s n d", v_pattern="b s n d", out_pattern="b s n d",
        compatibility_mode=compatibility_mode,
    )
    return rearrange(x, "b s n d -> b s (n d)", n=num_heads)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    complex_dtype = torch.complex128 if work_dtype == torch.float64 else torch.complex64
    x_out = torch.view_as_complex(x.to(work_dtype).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    if freqs.dtype != complex_dtype:
        freqs = freqs.to(complex_dtype)
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


def validate_vfi_token_cond_inputs(
    latents: torch.Tensor,
    vfi_cond_latents: Optional[torch.Tensor],
    vfi_cond_frame_indices: Optional[torch.Tensor],
    y: Optional[torch.Tensor] = None,
    target_f: Optional[int] = None,
    max_rope_t: Optional[int] = None,
) -> torch.Tensor:
    """
    Strictly validate inputs for token-concat VFI (`framewise_token`):
      - Both `vfi_cond_latents` and `vfi_cond_frame_indices` must be provided together.
      - Channel-concat condition `y` must be `None`.
      - `vfi_cond_latents` must be 5D `(B, C_z, N_low, H_lat, W_lat)` matching `latents` channel & spatial dims.
      - `vfi_cond_frame_indices` must be 1D integer indices of length `N_low`, strictly increasing
        (no slot collisions), and within `[0, target_f)` and `[0, max_rope_t)`.
    Returns validated 1D `torch.LongTensor` indices.
    """
    if vfi_cond_latents is None or vfi_cond_frame_indices is None:
        raise ValueError(
            "Token-concat VFI requires both `vfi_cond_latents` and `vfi_cond_frame_indices` to be non-None "
            f"(got vfi_cond_latents={'None' if vfi_cond_latents is None else tuple(vfi_cond_latents.shape)}, "
            f"vfi_cond_frame_indices={'None' if vfi_cond_frame_indices is None else type(vfi_cond_frame_indices).__name__})."
        )
    if y is not None:
        raise ValueError(
            "Token-concat VFI requires `y` to be `None`; cannot combine channel-concat `y` with `vfi_cond_latents`."
        )
    if not isinstance(vfi_cond_latents, torch.Tensor) or vfi_cond_latents.ndim != 5:
        raise ValueError(
            f"`vfi_cond_latents` must be a 5D tensor (B, C, N_low, H, W), got "
            f"{type(vfi_cond_latents).__name__} {getattr(vfi_cond_latents, 'shape', None)}."
        )
    if latents.ndim != 5:
        raise ValueError(f"`latents` must be a 5D tensor (B, C, T, H, W), got shape {tuple(latents.shape)}.")
    if vfi_cond_latents.shape[0] != latents.shape[0]:
        raise ValueError(
            f"Batch size mismatch between `latents` ({latents.shape[0]}) and `vfi_cond_latents` ({vfi_cond_latents.shape[0]})."
        )
    if vfi_cond_latents.shape[1] != latents.shape[1]:
        raise ValueError(
            f"Channel mismatch between `latents` ({latents.shape[1]}) and `vfi_cond_latents` ({vfi_cond_latents.shape[1]})."
        )
    if vfi_cond_latents.shape[3:] != latents.shape[3:]:
        raise ValueError(
            f"Spatial latent size mismatch between `latents` {tuple(latents.shape[3:])} "
            f"and `vfi_cond_latents` {tuple(vfi_cond_latents.shape[3:])}."
        )
    if vfi_cond_latents.shape[2] < 1:
        raise ValueError(f"`vfi_cond_latents` must have at least 1 temporal frame, got shape {tuple(vfi_cond_latents.shape)}.")

    if isinstance(vfi_cond_frame_indices, torch.Tensor):
        if vfi_cond_frame_indices.dtype == torch.bool or vfi_cond_frame_indices.is_floating_point() or vfi_cond_frame_indices.is_complex():
            raise ValueError(
                f"`vfi_cond_frame_indices` must have an integer dtype, got {vfi_cond_frame_indices.dtype}."
            )
        idx = vfi_cond_frame_indices.to(dtype=torch.long)
    else:
        raw_list = list(vfi_cond_frame_indices)
        for v in raw_list:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"`vfi_cond_frame_indices` elements must be integers, got {type(v).__name__}: {v!r}.")
        idx = torch.tensor(raw_list, dtype=torch.long)

    if idx.ndim != 1 or idx.shape[0] != vfi_cond_latents.shape[2]:
        raise ValueError(
            f"`vfi_cond_frame_indices` must be a 1D tensor of length {vfi_cond_latents.shape[2]}, "
            f"got shape {tuple(idx.shape)}."
        )
    if int(idx[0].item()) < 0:
        raise ValueError(f"`vfi_cond_frame_indices` must be >= 0, got min={int(idx.min().item())}.")
    if idx.shape[0] > 1 and not bool((idx[1:] > idx[:-1]).all().item()):
        raise ValueError(
            f"`vfi_cond_frame_indices` must be strictly increasing (no temporal slot collisions), "
            f"got {idx.detach().cpu().tolist()}."
        )
    max_idx = int(idx[-1].item())
    if target_f is not None and max_idx >= int(target_f):
        raise ValueError(
            f"`vfi_cond_frame_indices` max index {max_idx} is out of bounds for target latent frames `target_f={target_f}`."
        )
    if max_rope_t is not None and max_idx >= int(max_rope_t):
        raise ValueError(
            f"`vfi_cond_frame_indices` max index {max_idx} exceeds precomputed 3D RoPE table length `{max_rope_t}`."
        )
    return idx


VFI_TOKEN_ATTN_MODES = ("bidirectional", "asymmetric")


def normalize_vfi_token_attn_mode(mode: Optional[str], default: str = "bidirectional") -> str:
    """Validate and normalize `vfi_token_attn_mode` (`bidirectional` or `asymmetric`)."""
    eff = default if mode is None else str(mode)
    if eff not in VFI_TOKEN_ATTN_MODES:
        raise ValueError(
            f"Unsupported `vfi_token_attn_mode='{mode}'`; expected one of {VFI_TOKEN_ATTN_MODES}."
        )
    return eff


def _tensor_binding_token(t: Optional[torch.Tensor]) -> Optional[Tuple]:
    """
    Zero-sync O(1) tensor identity and in-place mutation token:
      `(id, data_ptr, storage_offset, shape, stride, dtype, device, _version)`.
    Holding a reference to the bound tensor while the cache is alive prevents Python/CUDA
    allocator recycling of `id(t)` or `data_ptr()`, while `t._version` detects in-place writes
    with zero GPU->CPU synchronization.
    """
    if t is None:
        return None
    return (
        id(t),
        int(t.data_ptr()),
        int(t.storage_offset()),
        tuple(t.shape),
        tuple(t.stride()),
        t.dtype,
        t.device,
        int(t._version),
    )


def _dit_state_binding_token(dit: "WanModel") -> Tuple:
    """
    Zero-sync O(1) snapshot of DiT instance identity, parameter count, representative weight
    versions, and hotloaded LoRA attachments. Detects `dit -> dit2` swaps, `load_state_dict`,
    LoRA injection/merge/clear, and in-place weight mutations without GPU->CPU synchronization.
    """
    hotload_sig = tuple(
        (id(m), len(m.lora_A_weights), tuple(id(w) for w in m.lora_A_weights))
        for m in dit.modules()
        if hasattr(m, "lora_A_weights") and len(m.lora_A_weights) > 0
    )
    param_count = sum(1 for _ in dit.parameters())
    probe_mods = [dit.patch_embedding]
    if len(dit.blocks) > 0:
        probe_mods.append(dit.blocks[0].self_attn.k)
        probe_mods.append(dit.blocks[-1].self_attn.k)
    if hasattr(dit, "head") and hasattr(dit.head, "head"):
        probe_mods.append(dit.head.head)
    probe_sig = []
    for m in probe_mods:
        if getattr(m, "disk_offload", False):
            probe_sig.append((id(m), "disk_offload"))
            continue
        raw = getattr(m, "module", m)
        w = getattr(raw, "weight", None)
        if isinstance(w, torch.Tensor):
            probe_sig.append((id(m), id(w), int(w._version)))
        else:
            probe_sig.append((id(m), None))
    return (id(dit), len(dit.blocks), param_count, tuple(probe_sig), hotload_sig)


def _repeat_batch_for_vfi(tensor: torch.Tensor, target_batch: int, name: str) -> torch.Tensor:
    src_batch = int(tensor.shape[0])
    if src_batch == target_batch:
        return tensor
    if src_batch <= 0 or target_batch % src_batch != 0:
        raise ValueError(
            f"Cannot repeat `{name}` batch size {src_batch} to match target batch size {target_batch}."
        )
    repeat_factor = target_batch // src_batch
    return torch.cat([tensor] * repeat_factor, dim=0)


@dataclass
class VfiCondKVCache:
    """
    Inference-only transient KV-Cache storing prefilled `(k_cond, v_cond)` (post-`norm_k` and
    post-3D-RoPE) across all DiT blocks for asymmetric `framewise_token` VFI.
    Strictly bound to the exact DiT state, condition latents, frame indices, text context,
    and optional CLIP feature via zero-sync O(1) tokens.
    """
    dit_state_token: Tuple
    layers: List[Tuple[torch.Tensor, torch.Tensor]]
    batch_size: int
    num_cond_tokens: int
    cond_channels: int
    cond_spatial_hw: Tuple[int, int]
    cond_grid_hw: Tuple[int, int]
    cond_frame_indices: Tuple[int, ...]
    max_cond_frame_idx: int
    cond_latents_token: Tuple
    cond_indices_token: Optional[Tuple]
    context_token: Tuple
    clip_feature_token: Optional[Tuple]
    embed_hook_id: Optional[int]
    token_cond_meta: Optional[dict]
    dtype: torch.dtype
    device: torch.device
    _cond_latents_ref: Optional[torch.Tensor] = field(default=None, repr=False)
    _cond_indices_ref: Optional[torch.Tensor] = field(default=None, repr=False)
    _context_ref: Optional[torch.Tensor] = field(default=None, repr=False)
    _clip_feature_ref: Optional[torch.Tensor] = field(default=None, repr=False)

    def clear(self) -> None:
        """Release all cached K/V tensors and source tensor references immediately."""
        self.layers.clear()
        self._cond_latents_ref = None
        self._cond_indices_ref = None
        self._context_ref = None
        self._clip_feature_ref = None


def build_vfi_target_3d_rope_freqs(
    dit: "WanModel",
    f: int,
    h: int,
    w: int,
    device: torch.device,
) -> torch.Tensor:
    """Build 3D RoPE frequencies for target tokens `(0..f-1, 0..h-1, 0..w-1)`."""
    return torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1).to(device=device)


def build_vfi_cond_3d_rope_freqs(
    dit: "WanModel",
    f_cond_indices: torch.Tensor,
    h_cond: int,
    w_cond: int,
    device: torch.device,
) -> torch.Tensor:
    """Build 3D RoPE frequencies for condition tokens `(f_cond_indices[k], 0..h_cond-1, 0..w_cond-1)`."""
    f_cond = int(f_cond_indices.shape[0])
    idx_rope = f_cond_indices.to(device=dit.freqs[0].device, dtype=torch.long)
    if int(idx_rope.max().item()) >= dit.freqs[0].shape[0] or int(idx_rope.min().item()) < 0:
        raise ValueError(
            f"`f_cond_indices` out of bounds for RoPE table length {dit.freqs[0].shape[0]}."
        )
    return torch.cat([
        dit.freqs[0][idx_rope].view(f_cond, 1, 1, -1).expand(f_cond, h_cond, w_cond, -1),
        dit.freqs[1][:h_cond].view(1, h_cond, 1, -1).expand(f_cond, h_cond, w_cond, -1),
        dit.freqs[2][:w_cond].view(1, 1, w_cond, -1).expand(f_cond, h_cond, w_cond, -1),
    ], dim=-1).reshape(f_cond * h_cond * w_cond, 1, -1).to(device=device)


def build_vfi_aligned_3d_rope_freqs(
    dit: "WanModel",
    f: int,
    h: int,
    w: int,
    f_cond_indices: torch.Tensor,
    h_cond: int,
    w_cond: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Build spatio-temporally aligned 3D RoPE frequencies for `[x_target, x_cond]`:
      - Target tokens: `(0..f-1, 0..h-1, 0..w-1)`
      - Condition tokens: `(f_cond_indices[k], 0..h_cond-1, 0..w_cond-1)`
    Ensures `(Δt, Δh, Δw) == (0, 0, 0)` between each condition keyframe and its aligned target latent slot,
    preserving exact length and resolution invariance.
    """
    if (h_cond, w_cond) != (h, w):
        raise ValueError(
            f"Patchified spatial grid mismatch between target {(h, w)} and condition {(h_cond, w_cond)}."
        )
    freqs_target = build_vfi_target_3d_rope_freqs(dit, f, h, w, device)
    freqs_cond = build_vfi_cond_3d_rope_freqs(dit, f_cond_indices, h_cond, w_cond, device)
    return torch.cat([freqs_target, freqs_cond], dim=0)


def is_vfi_sequence_parallel_active() -> bool:
    """Return True when DiffSynth Ulysses/SequenceParallel block hooks are active."""
    return (
        parallel_context.get_sequence_group() is not None
        and not SequenceParallelState.is_disabled()
    )


def build_vfi_cond_t_mod(
    dit: "WanModel",
    timestep: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Compute compact condition-stream 3D AdaLN modulation `t_mod_cond` of shape `(B, 6, dim)`
    at fixed `timestep = 0` without materializing a `(B, L, 6, dim)` sequence tensor.
    """
    t_zero = torch.zeros_like(timestep)
    t_cond = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, t_zero).to(dtype=dtype))
    return dit.time_projection(t_cond).unflatten(1, (6, dit.dim))


def build_vfi_separated_t_mod_seq(
    dit: "WanModel",
    timestep: torch.Tensor,
    t_mod_target: torch.Tensor,
    num_target_tokens: int,
    num_cond_tokens: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Construct per-token 4D AdaLN modulation `t_mod_seq` of shape `(B, L_tgt + L_cond, 6, dim)`:
      - First `num_target_tokens` tokens receive `t_mod_target` (computed from diffusion `timestep`).
      - Remaining `num_cond_tokens` condition tokens receive `t_mod_cond` (computed from fixed `timestep = 0`).
    """
    if t_mod_target.ndim != 3:
        raise ValueError(
            f"`t_mod_target` must be a 3D tensor (B, 6, dim), got shape {tuple(t_mod_target.shape)}."
        )
    if timestep.shape[0] != t_mod_target.shape[0]:
        raise ValueError(
            f"Batch size mismatch between `timestep` ({timestep.shape[0]}) and `t_mod_target` ({t_mod_target.shape[0]})."
        )
    t_mod_cond = build_vfi_cond_t_mod(dit, timestep, dtype)
    return torch.cat([
        t_mod_target.unsqueeze(1).expand(-1, int(num_target_tokens), -1, -1),
        t_mod_cond.unsqueeze(1).expand(-1, int(num_cond_tokens), -1, -1),
    ], dim=1)


def apply_vfi_token_cond_embeddings(
    dit: "WanModel",
    x_target: Optional[torch.Tensor],
    x_cond: Optional[torch.Tensor],
    vfi_token_cond_meta: Optional[dict] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Reserved post-patchify extensibility hook for future token-level Stream Embedding / Phase Mask
    ablations. Acts as a zero-overhead identity when `dit.vfi_token_cond_embed` is not attached.
    """
    embed_fn = getattr(dit, "vfi_token_cond_embed", None)
    if embed_fn is None:
        return x_target, x_cond
    return embed_fn(x_target, x_cond, vfi_token_cond_meta)


def check_vfi_embed_hook_kv_cache_compatible(dit: "WanModel") -> Optional[int]:
    """
    Verify that any attached `dit.vfi_token_cond_embed` hook explicitly declares
    `is_cond_target_independent = True` before enabling Condition KV-Cache.
    Returns `None` when no hook is attached, or `id(embed_fn)` when compatible.
    """
    embed_fn = getattr(dit, "vfi_token_cond_embed", None)
    if embed_fn is None:
        return None
    if not bool(getattr(embed_fn, "is_cond_target_independent", False)):
        raise NotImplementedError(
            "Condition KV-Cache cannot be enabled when `dit.vfi_token_cond_embed` is attached "
            "without explicitly declaring `is_cond_target_independent = True` (condition stream "
            "embeddings may depend on target tokens)."
        )
    return id(embed_fn)


def prefill_vfi_cond_kv_cache(
    dit: "WanModel",
    vfi_cond_latents: torch.Tensor,
    vfi_cond_frame_indices: torch.Tensor,
    context: torch.Tensor,
    clip_feature: Optional[torch.Tensor] = None,
    vfi_token_cond_meta: Optional[dict] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> VfiCondKVCache:
    """
    Run a single inference-only condition-stream forward (`Cond -> Cond`) through `dit` at fixed
    `t_cond = 0` and cache post-`norm_k`, post-3D-RoPE `(k_cond, v_cond)` for all DiT blocks.
    Skips unused `q/attn/o/cross_attn/ffn` on the final block (`kv_only=True`).
    """
    if torch.is_grad_enabled():
        raise RuntimeError(
            "`prefill_vfi_cond_kv_cache` is strictly inference-only and cannot run with autograd enabled."
        )
    if vfi_cond_latents is None or vfi_cond_frame_indices is None:
        raise ValueError("`prefill_vfi_cond_kv_cache` requires non-None `vfi_cond_latents` and `vfi_cond_frame_indices`.")
    if vfi_cond_latents.ndim != 5:
        raise ValueError(f"`vfi_cond_latents` must be 5D (B, C, N_low, H, W), got {tuple(vfi_cond_latents.shape)}.")
    if context is None:
        raise ValueError("`prefill_vfi_cond_kv_cache` requires non-None `context`.")

    embed_hook_id = check_vfi_embed_hook_kv_cache_compatible(dit)
    raw_cond_latents = vfi_cond_latents
    raw_cond_indices = vfi_cond_frame_indices if isinstance(vfi_cond_frame_indices, torch.Tensor) else None
    raw_context = context
    uses_clip = bool(dit.has_image_input and clip_feature is not None and dit.require_clip_embedding)
    raw_clip_feature = clip_feature if uses_clip else None

    cond_idx = validate_vfi_token_cond_inputs(
        latents=raw_cond_latents,
        vfi_cond_latents=raw_cond_latents,
        vfi_cond_frame_indices=vfi_cond_frame_indices,
        y=None,
        target_f=None,
        max_rope_t=dit.freqs[0].shape[0],
    )
    cond_indices_tuple = tuple(int(v) for v in cond_idx.detach().cpu().tolist())
    max_cond_idx = max(cond_indices_tuple)

    run_device = device if device is not None else raw_cond_latents.device
    run_dtype = dtype if dtype is not None else raw_cond_latents.dtype
    target_batch = int(raw_context.shape[0])

    cond_in = _repeat_batch_for_vfi(raw_cond_latents, target_batch, "vfi_cond_latents")
    cond_in = cond_in.to(dtype=run_dtype, device=run_device)

    ctx_emb = dit.text_embedding(raw_context.to(dtype=run_dtype, device=run_device))
    if uses_clip:
        clip_emb = dit.img_emb(raw_clip_feature.to(dtype=run_dtype, device=run_device))
        ctx_emb = torch.cat([clip_emb, ctx_emb], dim=1)

    t_zero = torch.zeros((target_batch,), dtype=run_dtype, device=run_device)
    t_cond = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, t_zero).to(dtype=run_dtype))
    t_mod_cond = dit.time_projection(t_cond).unflatten(1, (6, dit.dim))

    x_cond = dit.patchify(cond_in)
    f_cond, h_cond, w_cond = x_cond.shape[2:]
    x_cond = rearrange(x_cond, "b c f h w -> b (f h w) c").contiguous()
    if embed_hook_id is not None:
        _, x_cond = apply_vfi_token_cond_embeddings(dit, None, x_cond, vfi_token_cond_meta)
    num_cond_tokens = int(x_cond.shape[1])
    freqs_cond = build_vfi_cond_3d_rope_freqs(dit, cond_idx, h_cond, w_cond, x_cond.device)

    cached_layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
    num_blocks = len(dit.blocks)
    for block_id, block in enumerate(dit.blocks):
        is_last = block_id == (num_blocks - 1)
        if is_last:
            _, kv = block(x_cond, ctx_emb, t_mod_cond, freqs_cond, kv_only=True)
        else:
            x_cond, kv = block(x_cond, ctx_emb, t_mod_cond, freqs_cond, return_kv=True)
        cached_layers.append(kv)

    return VfiCondKVCache(
        dit_state_token=_dit_state_binding_token(dit),
        layers=cached_layers,
        batch_size=target_batch,
        num_cond_tokens=num_cond_tokens,
        cond_channels=int(raw_cond_latents.shape[1]),
        cond_spatial_hw=(int(raw_cond_latents.shape[3]), int(raw_cond_latents.shape[4])),
        cond_grid_hw=(int(h_cond), int(w_cond)),
        cond_frame_indices=cond_indices_tuple,
        max_cond_frame_idx=int(max_cond_idx),
        cond_latents_token=_tensor_binding_token(raw_cond_latents),
        cond_indices_token=_tensor_binding_token(raw_cond_indices),
        context_token=_tensor_binding_token(raw_context),
        clip_feature_token=_tensor_binding_token(raw_clip_feature),
        embed_hook_id=embed_hook_id,
        token_cond_meta=vfi_token_cond_meta if embed_hook_id is not None else None,
        dtype=x_cond.dtype,
        device=x_cond.device,
        _cond_latents_ref=raw_cond_latents,
        _cond_indices_ref=raw_cond_indices,
        _context_ref=raw_context,
        _clip_feature_ref=raw_clip_feature,
    )


def validate_vfi_cond_kv_cache(
    cache: VfiCondKVCache,
    dit: "WanModel",
    latents: torch.Tensor,
    vfi_cond_latents: Optional[torch.Tensor],
    vfi_cond_frame_indices,
    raw_context: Optional[torch.Tensor],
    raw_clip_feature: Optional[torch.Tensor] = None,
    vfi_token_cond_meta: Optional[dict] = None,
    y: Optional[torch.Tensor] = None,
) -> None:
    """
    Zero-sync O(1) validity guard ensuring `cache` matches the exact active DiT state,
    condition video tensor, frame indices, text context, optional CLIP feature, and target spatial grid.
    Raises `RuntimeError` if invoked with autograd enabled and `ValueError` on any mismatch.
    """
    if torch.is_grad_enabled():
        raise RuntimeError(
            "`vfi_cond_kv_cache` is strictly inference-only and cannot be used while autograd is enabled."
        )
    if not isinstance(cache, VfiCondKVCache):
        raise ValueError(f"Expected `VfiCondKVCache`, got {type(cache).__name__}.")
    if y is not None:
        raise ValueError("Token-concat VFI with `vfi_cond_kv_cache` requires `y` to be `None`.")
    if len(cache.layers) != len(dit.blocks):
        raise ValueError(
            f"Stale or cleared `vfi_cond_kv_cache`: cached {len(cache.layers)} layers vs DiT {len(dit.blocks)} blocks."
        )
    cur_dit_token = _dit_state_binding_token(dit)
    if cache.dit_state_token != cur_dit_token:
        raise ValueError(
            "Stale `vfi_cond_kv_cache`: DiT instance, weights, or LoRA attachments changed since prefill."
        )
    embed_hook_id = check_vfi_embed_hook_kv_cache_compatible(dit)
    if cache.embed_hook_id != embed_hook_id:
        raise ValueError("Stale `vfi_cond_kv_cache`: `dit.vfi_token_cond_embed` hook changed since prefill.")
    if embed_hook_id is not None and cache.token_cond_meta != vfi_token_cond_meta:
        raise ValueError("Stale `vfi_cond_kv_cache`: `vfi_token_cond_meta` changed since prefill.")

    if vfi_cond_latents is None:
        raise ValueError("`vfi_cond_kv_cache` validation requires `vfi_cond_latents` to be passed.")
    if _tensor_binding_token(vfi_cond_latents) != cache.cond_latents_token:
        raise ValueError(
            "Stale `vfi_cond_kv_cache`: `vfi_cond_latents` tensor identity, layout, or version changed "
            "(e.g. different video, different sliding-window chunk, or in-place mutation)."
        )
    if raw_context is None or _tensor_binding_token(raw_context) != cache.context_token:
        raise ValueError(
            "Stale `vfi_cond_kv_cache`: `context` tensor identity or version changed "
            "(e.g. different text prompt or swapped CFG positive/negative branch)."
        )
    uses_clip = bool(dit.has_image_input and raw_clip_feature is not None and dit.require_clip_embedding)
    cur_clip_token = _tensor_binding_token(raw_clip_feature) if uses_clip else None
    if cur_clip_token != cache.clip_feature_token:
        raise ValueError("Stale `vfi_cond_kv_cache`: `clip_feature` tensor changed since prefill.")

    if int(raw_context.shape[0]) != cache.batch_size:
        raise ValueError(
            f"Stale `vfi_cond_kv_cache`: batch size mismatch ({raw_context.shape[0]} vs cached {cache.batch_size})."
        )
    if latents.ndim != 5:
        raise ValueError(f"Expected 5D target `latents`, got shape {tuple(latents.shape)}.")
    if int(latents.shape[1]) != cache.cond_channels or (int(latents.shape[3]), int(latents.shape[4])) != cache.cond_spatial_hw:
        raise ValueError(
            f"Target `latents` shape {tuple(latents.shape)} does not match cached condition channels/spatial dims "
            f"(C={cache.cond_channels}, HW={cache.cond_spatial_hw})."
        )
    target_f = int(latents.shape[2]) // int(dit.patch_size[0])
    if cache.max_cond_frame_idx >= target_f:
        raise ValueError(
            f"Cached condition max frame index {cache.max_cond_frame_idx} out of bounds for target_f={target_f}."
        )

    # Zero-sync fast-path when caller passes the exact bound index tensor; fallback checks values directly.
    if isinstance(vfi_cond_frame_indices, torch.Tensor) and cache.cond_indices_token is not None:
        if _tensor_binding_token(vfi_cond_frame_indices) == cache.cond_indices_token:
            return
    if vfi_cond_frame_indices is None:
        raise ValueError("`vfi_cond_kv_cache` validation requires `vfi_cond_frame_indices`.")
    if isinstance(vfi_cond_frame_indices, torch.Tensor):
        cur_indices = tuple(int(v) for v in vfi_cond_frame_indices.detach().cpu().tolist())
    else:
        cur_indices = tuple(int(v) for v in vfi_cond_frame_indices)
    if cur_indices != cache.cond_frame_indices:
        raise ValueError(
            f"Stale `vfi_cond_kv_cache`: `vfi_cond_frame_indices` changed ({cur_indices} vs cached {cache.cond_frame_indices})."
        )


def set_to_torch_norm(models):
    for model in models:
        for module in model.modules():
            if isinstance(module, RMSNorm):
                module.use_torch_norm = True


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.use_torch_norm = False
        self.normalized_shape = (dim,)

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        dtype = x.dtype
        if self.use_torch_norm:
            return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)
        else:        
            return self.norm(x.float()).to(dtype) * self.weight


class AttentionModule(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        
    def forward(self, q, k, v):
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads)
        return x


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        
        self.attn = AttentionModule(self.num_heads)

    def forward(
        self,
        x,
        freqs,
        vfi_asymmetric_split: Optional[int] = None,
        vfi_cond_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
        kv_only: bool = False,
    ):
        if vfi_asymmetric_split is not None and vfi_cond_kv is not None:
            raise ValueError("`vfi_asymmetric_split` and `vfi_cond_kv` are mutually exclusive.")
        if kv_only and (vfi_asymmetric_split is not None or vfi_cond_kv is not None):
            raise ValueError("`kv_only=True` cannot be combined with `vfi_asymmetric_split` or `vfi_cond_kv`.")

        k = self.norm_k(self.k(x))
        k = rope_apply(k, freqs, self.num_heads)
        v = self.v(x)
        if kv_only:
            return None, (k, v)

        q = self.norm_q(self.q(x))
        q = rope_apply(q, freqs, self.num_heads)

        if vfi_cond_kv is not None:
            k_cond, v_cond = vfi_cond_kv
            if k_cond.shape[0] != k.shape[0] or v_cond.shape[0] != v.shape[0]:
                raise ValueError(
                    f"Cached condition K/V batch size ({k_cond.shape[0]}, {v_cond.shape[0]}) "
                    f"does not match target batch size {k.shape[0]}."
                )
            k_all = torch.cat([k, k_cond], dim=1)
            v_all = torch.cat([v, v_cond], dim=1)
            out = self.attn(q, k_all, v_all)
        elif vfi_asymmetric_split is not None:
            n_tgt = int(vfi_asymmetric_split)
            seq_len = int(x.shape[1])
            if n_tgt <= 0 or n_tgt >= seq_len:
                raise ValueError(
                    f"`vfi_asymmetric_split={n_tgt}` must be strictly within (0, seq_len={seq_len})."
                )
            out_tgt = self.attn(q[:, :n_tgt].contiguous(), k, v)
            out_cond = self.attn(
                q[:, n_tgt:].contiguous(),
                k[:, n_tgt:].contiguous(),
                v[:, n_tgt:].contiguous(),
            )
            out = torch.cat([out_tgt, out_cond], dim=1)
        else:
            out = self.attn(q, k, v)

        out = self.o(out)
        if return_kv:
            return out, (k, v)
        return out


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)
            
        self.attn = AttentionModule(self.num_heads)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            img = y[:, :257]
            ctx = y[:, 257:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, num_heads=self.num_heads)
            x = x + y
        return self.o(x)


class GateModule(nn.Module):
    def __init__(self,):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual

@sequence_parallel_recipe(
    split_dimensions_for_inputs={"x": 1, "freqs": 0, "t_mod_seq": 1},
    gather_dimensions_for_outputs={"x": 1},
    no_exchange_modules=("cross_attn",),
)
class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(
        self,
        x,
        context,
        t_mod,
        freqs,
        t_mod_seq=None,
        vfi_asymmetric_split: Optional[int] = None,
        vfi_cond_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
        kv_only: bool = False,
        vfi_t_mod_cond: Optional[torch.Tensor] = None,
        vfi_t_mod_split: Optional[int] = None,
    ):
        use_compact_vfi_mod = (vfi_t_mod_cond is not None) or (vfi_t_mod_split is not None)
        if use_compact_vfi_mod:
            if vfi_t_mod_cond is None or vfi_t_mod_split is None:
                raise ValueError("`vfi_t_mod_cond` and `vfi_t_mod_split` must be provided together.")
            if t_mod_seq is not None:
                raise ValueError("`vfi_t_mod_cond` / `vfi_t_mod_split` cannot be combined with `t_mod_seq`.")
            if kv_only:
                raise ValueError("`vfi_t_mod_cond` / `vfi_t_mod_split` cannot be combined with `kv_only=True`.")
            n_tgt = int(vfi_t_mod_split)
            if n_tgt <= 0 or n_tgt >= int(x.shape[1]):
                raise ValueError(
                    f"`vfi_t_mod_split={n_tgt}` must be strictly within (0, seq_len={x.shape[1]})."
                )
            mod = self.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
            shift_msa_t, scale_msa_t, gate_msa_t, shift_mlp_t, scale_mlp_t, gate_mlp_t = (
                mod + t_mod
            ).chunk(6, dim=1)
            shift_msa_c, scale_msa_c, gate_msa_c, shift_mlp_c, scale_mlp_c, gate_mlp_c = (
                mod + vfi_t_mod_cond.to(dtype=t_mod.dtype, device=t_mod.device)
            ).chunk(6, dim=1)

            x_n1 = self.norm1(x)
            input_x = torch.cat([
                modulate(x_n1[:, :n_tgt], shift_msa_t, scale_msa_t),
                modulate(x_n1[:, n_tgt:], shift_msa_c, scale_msa_c),
            ], dim=1)
            if return_kv:
                attn_out, kv = self.self_attn(input_x, freqs, return_kv=True)
            elif vfi_asymmetric_split is not None or vfi_cond_kv is not None:
                attn_out = self.self_attn(
                    input_x,
                    freqs,
                    vfi_asymmetric_split=vfi_asymmetric_split,
                    vfi_cond_kv=vfi_cond_kv,
                )
            else:
                attn_out = self.self_attn(input_x, freqs)
            x = torch.cat([
                self.gate(x[:, :n_tgt], gate_msa_t, attn_out[:, :n_tgt]),
                self.gate(x[:, n_tgt:], gate_msa_c, attn_out[:, n_tgt:]),
            ], dim=1)
            x = x + self.cross_attn(self.norm3(x), context)
            x_n2 = self.norm2(x)
            input_x = torch.cat([
                modulate(x_n2[:, :n_tgt], shift_mlp_t, scale_mlp_t),
                modulate(x_n2[:, n_tgt:], shift_mlp_c, scale_mlp_c),
            ], dim=1)
            ffn_out = self.ffn(input_x)
            x = torch.cat([
                self.gate(x[:, :n_tgt], gate_mlp_t, ffn_out[:, :n_tgt]),
                self.gate(x[:, n_tgt:], gate_mlp_c, ffn_out[:, n_tgt:]),
            ], dim=1)
            if return_kv:
                return x, kv
            return x

        if t_mod_seq is not None:
            t_mod = t_mod_seq
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
            )
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)
        if kv_only:
            _, kv = self.self_attn(input_x, freqs, kv_only=True)
            return None, kv
        if return_kv:
            attn_out, kv = self.self_attn(input_x, freqs, return_kv=True)
        elif vfi_asymmetric_split is not None or vfi_cond_kv is not None:
            attn_out = self.self_attn(
                input_x,
                freqs,
                vfi_asymmetric_split=vfi_asymmetric_split,
                vfi_cond_kv=vfi_cond_kv,
            )
        else:
            attn_out = self.self_attn(input_x, freqs)
        x = self.gate(x, gate_msa, attn_out)
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
        if return_kv:
            return x, kv
        return x


class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        if len(t_mod.shape) == 3:
            shift, scale = (self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(2)).chunk(2, dim=2)
            x = (self.head(self.norm(x) * (1 + scale.squeeze(2)) + shift.squeeze(2)))
        else:
            shift, scale = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod.unsqueeze(1)).chunk(2, dim=1)
            x = (self.head(self.norm(x) * (1 + scale) + shift))
        return x


def wantodance_torch_dfs(model: nn.Module, parent_name='root'):
    module_names, modules = [], []
    current_name = parent_name if parent_name else 'root'
    module_names.append(current_name)
    modules.append(model)
    for name, child in model.named_children():
        if parent_name:
            child_name = f'{parent_name}.{name}'
        else:
            child_name = name
        child_modules, child_names = wantodance_torch_dfs(child, child_name)
        module_names += child_names
        modules += child_modules
    return modules, module_names


class WanToDanceInjector(nn.Module):
    def __init__(self, all_modules, all_modules_names, dim=2048, num_heads=32, inject_layer=[0, 27]):
        super().__init__()
        self.injected_block_id = {}
        injector_id = 0
        for mod_name, mod in zip(all_modules_names, all_modules):
            if isinstance(mod, DiTBlock):
                for inject_id in inject_layer:
                    if f'root.transformer_blocks.{inject_id}' == mod_name:
                        self.injected_block_id[inject_id] = injector_id
                        injector_id += 1

        self.injector = nn.ModuleList(
            [
                CrossAttention(
                    dim=dim,
                    num_heads=num_heads,
                )
                for _ in range(injector_id)
            ]
        )
        self.injector_pre_norm_feat = nn.ModuleList(
            [
                nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6,)
                for _ in range(injector_id)
            ]
        )
        self.injector_pre_norm_vec = nn.ModuleList(
            [
                nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6,)
                for _ in range(injector_id)
            ]
        )


class WanModel(torch.nn.Module):

    _repeated_blocks = ["DiTBlock"]

    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool = False,
        has_ref_conv: bool = False,
        add_control_adapter: bool = False,
        in_dim_control_adapter: int = 24,
        seperated_timestep: bool = False,
        require_vae_embedding: bool = True,
        require_clip_embedding: bool = True,
        fuse_vae_embedding_in_latents: bool = False,
        wantodance_enable_music_inject: bool = False,
        wantodance_music_inject_layers = [0, 4, 8, 12, 16, 20, 24, 27],
        wantodance_enable_refimage: bool = False,
        wantodance_enable_refface: bool = False,
        wantodance_enable_global: bool = False,
        wantodance_enable_dynamicfps: bool = False,
        wantodance_enable_unimodel: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size
        self.seperated_timestep = seperated_timestep
        self.require_vae_embedding = require_vae_embedding
        self.require_clip_embedding = require_clip_embedding
        self.fuse_vae_embedding_in_latents = fuse_vae_embedding_in_latents

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, patch_size, eps)
        head_dim = dim // num_heads

        if wantodance_enable_dynamicfps or wantodance_enable_unimodel:
            end = int(22350 / 8 + 0.5) # 149f * 30fps * 5s = 22350
            self.freqs = precompute_freqs_cis_3d(head_dim, end=end)
        else:
            self.freqs = precompute_freqs_cis_3d(head_dim)

        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if has_ref_conv:
            self.ref_conv = nn.Conv2d(16, dim, kernel_size=(2, 2), stride=(2, 2))
        self.has_image_pos_emb = has_image_pos_emb
        self.has_ref_conv = has_ref_conv
        if add_control_adapter:
            self.control_adapter = SimpleAdapter(in_dim_control_adapter, dim, kernel_size=patch_size[1:], stride=patch_size[1:])
        else:
            self.control_adapter = None

        self.prepare_wantodance(in_dim, dim, num_heads, has_image_pos_emb, out_dim, patch_size, eps,
                                wantodance_enable_music_inject, wantodance_music_inject_layers, wantodance_enable_refimage, wantodance_enable_refface,
                                wantodance_enable_global, wantodance_enable_dynamicfps, wantodance_enable_unimodel)

    def prepare_wantodance(
        self,
        in_dim, dim, num_heads, has_image_pos_emb, out_dim, patch_size, eps,
        wantodance_enable_music_inject: bool = False,
        wantodance_music_inject_layers = [0, 4, 8, 12, 16, 20, 24, 27],
        wantodance_enable_refimage: bool = False,
        wantodance_enable_refface: bool = False,
        wantodance_enable_global: bool = False,
        wantodance_enable_dynamicfps: bool = False,
        wantodance_enable_unimodel: bool = False,
    ):
        if wantodance_enable_music_inject:
            all_modules, all_modules_names = wantodance_torch_dfs(self.blocks, parent_name="root.transformer_blocks")
            self.music_injector = WanToDanceInjector(all_modules, all_modules_names, dim=dim, num_heads=num_heads, inject_layer=wantodance_music_inject_layers)
        if wantodance_enable_refimage:
            self.img_emb_refimage = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if wantodance_enable_refface:
            self.img_emb_refface = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        if wantodance_enable_global or wantodance_enable_dynamicfps or wantodance_enable_unimodel:
            music_feature_dim = 35
            ff_size = 1024
            dropout = 0.1
            latent_dim = 256
            nhead = 4
            activation = F.gelu
            rotary = WanToDanceRotaryEmbedding(dim=latent_dim)
            self.music_projection = nn.Linear(music_feature_dim, latent_dim)
            self.music_encoder = nn.Sequential()
            for _ in range(2):
                self.music_encoder.append(
                    WanToDanceMusicEncoderLayer(
                        d_model=latent_dim,
                        nhead=nhead,
                        dim_feedforward=ff_size,
                        dropout=dropout,
                        activation=activation,
                        batch_first=True,
                        rotary=rotary,
                    )
                )
        if wantodance_enable_unimodel:
            self.patch_embedding_global = nn.Conv3d(in_dim, dim, kernel_size=patch_size, stride=patch_size)
        if wantodance_enable_unimodel:
            self.head_global = Head(dim, out_dim, patch_size, eps)
        self.wantodance_enable_music_inject = wantodance_enable_music_inject
        self.wantodance_enable_refimage = wantodance_enable_refimage
        self.wantodance_enable_refface = wantodance_enable_refface
        self.wantodance_enable_global = wantodance_enable_global
        self.wantodance_enable_dynamicfps = wantodance_enable_dynamicfps
        self.wantodance_enable_unimodel = wantodance_enable_unimodel

    def wantodance_after_transformer_block(self, block_idx, hidden_states):
        if self.wantodance_enable_music_inject:
            if block_idx in self.music_injector.injected_block_id.keys():
                audio_attn_id = self.music_injector.injected_block_id[block_idx]
                audio_emb = self.merged_audio_emb  # b f n c
                num_frames = audio_emb.shape[1]
                input_hidden_states = hidden_states.clone()  # b (f h w) c
                input_hidden_states = rearrange(input_hidden_states, "b (t n) c -> (b t) n c", t=num_frames)
                attn_hidden_states = self.music_injector.injector_pre_norm_feat[audio_attn_id](input_hidden_states)
                audio_emb = rearrange(audio_emb, "b t c -> (b t) 1 c", t=num_frames)
                attn_audio_emb = audio_emb
                residual_out = self.music_injector.injector[audio_attn_id](attn_hidden_states, attn_audio_emb)
                residual_out = rearrange(residual_out, "(b t) n c -> b (t n) c", t=num_frames)
                hidden_states = hidden_states + residual_out
        return hidden_states

    def patchify(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None, enable_wantodance_global=False):
        if enable_wantodance_global:
            x = self.patch_embedding_global(x)
        else:
            x = self.patch_embedding(x)
        if self.control_adapter is not None and control_camera_latents_input is not None:
            y_camera = self.control_adapter(control_camera_latents_input)
            x = [u + v for u, v in zip(x, y_camera)]
            x = x[0].unsqueeze(0)
        return x

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    def forward(self,
                x: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                clip_feature: Optional[torch.Tensor] = None,
                y: Optional[torch.Tensor] = None,
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                vfi_cond_latents: Optional[torch.Tensor] = None,
                vfi_cond_frame_indices: Optional[torch.Tensor] = None,
                vfi_token_cond_meta: Optional[dict] = None,
                vfi_token_attn_mode: Optional[str] = None,
                vfi_cond_kv_cache: Optional[VfiCondKVCache] = None,
                **kwargs,
                ):
        eff_attn_mode = normalize_vfi_token_attn_mode(vfi_token_attn_mode)
        has_vfi_token_cond = (
            (vfi_cond_latents is not None)
            or (vfi_cond_frame_indices is not None)
            or (vfi_cond_kv_cache is not None)
        )
        if not has_vfi_token_cond and eff_attn_mode == "asymmetric":
            raise ValueError("`vfi_token_attn_mode='asymmetric'` is only valid with token-concat VFI inputs.")
        if vfi_cond_kv_cache is not None:
            if eff_attn_mode != "asymmetric":
                raise ValueError("`vfi_cond_kv_cache` requires `vfi_token_attn_mode='asymmetric'`.")
            if use_gradient_checkpointing or use_gradient_checkpointing_offload:
                raise RuntimeError("`vfi_cond_kv_cache` is inference-only and cannot be combined with gradient checkpointing.")

        raw_context = context
        raw_clip_feature = clip_feature
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        cond_idx: Optional[torch.Tensor] = None
        use_cached_vfi = has_vfi_token_cond and (vfi_cond_kv_cache is not None)
        if use_cached_vfi:
            validate_vfi_cond_kv_cache(
                cache=vfi_cond_kv_cache,
                dit=self,
                latents=x,
                vfi_cond_latents=vfi_cond_latents,
                vfi_cond_frame_indices=vfi_cond_frame_indices,
                raw_context=raw_context,
                raw_clip_feature=raw_clip_feature,
                vfi_token_cond_meta=vfi_token_cond_meta,
                y=y,
            )
        elif has_vfi_token_cond:
            cond_idx = validate_vfi_token_cond_inputs(
                latents=x,
                vfi_cond_latents=vfi_cond_latents,
                vfi_cond_frame_indices=vfi_cond_frame_indices,
                y=y,
                target_f=x.shape[2] // self.patch_size[0],
                max_rope_t=self.freqs[0].shape[0],
            )
        elif y is not None and self.require_vae_embedding:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
        if self.has_image_input and clip_feature is not None and self.require_clip_embedding:
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)
        
        x = self.patchify(x)
        f, h, w = x.shape[2:]
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        num_target_tokens = f * h * w
        t_mod_seq: Optional[torch.Tensor] = None
        vfi_t_mod_cond: Optional[torch.Tensor] = None
        vfi_t_mod_split: Optional[int] = None
        vfi_asymmetric_split: Optional[int] = None

        if use_cached_vfi:
            if (h, w) != vfi_cond_kv_cache.cond_grid_hw:
                raise ValueError(
                    f"Patchified target grid {(h, w)} does not match cached condition grid {vfi_cond_kv_cache.cond_grid_hw}."
                )
            if vfi_cond_kv_cache.embed_hook_id is not None:
                x, _ = apply_vfi_token_cond_embeddings(self, x, None, vfi_token_cond_meta)
            freqs = build_vfi_target_3d_rope_freqs(self, f, h, w, x.device)
        elif has_vfi_token_cond:
            x_cond = self.patchify(vfi_cond_latents.to(dtype=x.dtype, device=x.device))
            f_cond, h_cond, w_cond = x_cond.shape[2:]
            x_cond = rearrange(x_cond, 'b c f h w -> b (f h w) c').contiguous()
            x, x_cond = apply_vfi_token_cond_embeddings(self, x, x_cond, vfi_token_cond_meta)
            num_cond_tokens = x_cond.shape[1]
            x = torch.cat([x, x_cond], dim=1)
            freqs = build_vfi_aligned_3d_rope_freqs(
                self, f, h, w, cond_idx, h_cond, w_cond, x.device
            )
            if is_vfi_sequence_parallel_active():
                t_mod_seq = build_vfi_separated_t_mod_seq(
                    self, timestep, t_mod, num_target_tokens, num_cond_tokens, x.dtype
                )
            else:
                vfi_t_mod_cond = build_vfi_cond_t_mod(self, timestep, x.dtype)
                vfi_t_mod_split = num_target_tokens
            if eff_attn_mode == "asymmetric":
                vfi_asymmetric_split = num_target_tokens
        else:
            freqs = build_vfi_target_3d_rope_freqs(self, f, h, w, x.device)

        for block_id, block in enumerate(self.blocks):
            if use_cached_vfi:
                x = block(x, context, t_mod, freqs, vfi_cond_kv=vfi_cond_kv_cache.layers[block_id])
            elif self.training:
                block_kwargs = {}
                if t_mod_seq is not None:
                    block_kwargs["t_mod_seq"] = t_mod_seq
                if vfi_t_mod_cond is not None:
                    block_kwargs["vfi_t_mod_cond"] = vfi_t_mod_cond
                    block_kwargs["vfi_t_mod_split"] = vfi_t_mod_split
                if vfi_asymmetric_split is not None:
                    block_kwargs["vfi_asymmetric_split"] = vfi_asymmetric_split
                x = gradient_checkpoint_forward(
                    block,
                    use_gradient_checkpointing,
                    use_gradient_checkpointing_offload,
                    x, context, t_mod if t_mod_seq is None else None, freqs,
                    **block_kwargs,
                )
            else:
                block_kwargs = {}
                if t_mod_seq is not None:
                    block_kwargs["t_mod_seq"] = t_mod_seq
                if vfi_t_mod_cond is not None:
                    block_kwargs["vfi_t_mod_cond"] = vfi_t_mod_cond
                    block_kwargs["vfi_t_mod_split"] = vfi_t_mod_split
                if vfi_asymmetric_split is not None:
                    block_kwargs["vfi_asymmetric_split"] = vfi_asymmetric_split
                x = block(
                    x, context, t_mod if t_mod_seq is None else None, freqs,
                    **block_kwargs,
                )

        if has_vfi_token_cond and not use_cached_vfi:
            x = x[:, :num_target_tokens]
        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
