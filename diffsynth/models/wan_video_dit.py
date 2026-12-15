import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from einops import rearrange
from .wan_video_camera_controller import SimpleAdapter
from ..core.attention import attention_forward
from ..core.distributed import sequence_parallel_recipe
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
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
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
    f_cond = int(f_cond_indices.shape[0])
    idx_rope = f_cond_indices.to(device=dit.freqs[0].device, dtype=torch.long)
    if int(idx_rope.max().item()) >= dit.freqs[0].shape[0] or int(idx_rope.min().item()) < 0:
        raise ValueError(
            f"`f_cond_indices` out of bounds for RoPE table length {dit.freqs[0].shape[0]}."
        )
    freqs_target = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1)
    freqs_cond = torch.cat([
        dit.freqs[0][idx_rope].view(f_cond, 1, 1, -1).expand(f_cond, h_cond, w_cond, -1),
        dit.freqs[1][:h_cond].view(1, h_cond, 1, -1).expand(f_cond, h_cond, w_cond, -1),
        dit.freqs[2][:w_cond].view(1, 1, w_cond, -1).expand(f_cond, h_cond, w_cond, -1),
    ], dim=-1).reshape(f_cond * h_cond * w_cond, 1, -1)
    return torch.cat([freqs_target, freqs_cond], dim=0).to(device=device)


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
    t_zero = torch.zeros_like(timestep)
    t_cond = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, t_zero).to(dtype=dtype))
    t_mod_cond = dit.time_projection(t_cond).unflatten(1, (6, dit.dim))
    return torch.cat([
        t_mod_target.unsqueeze(1).expand(-1, int(num_target_tokens), -1, -1),
        t_mod_cond.unsqueeze(1).expand(-1, int(num_cond_tokens), -1, -1),
    ], dim=1)


def apply_vfi_token_cond_embeddings(
    dit: "WanModel",
    x_target: torch.Tensor,
    x_cond: torch.Tensor,
    vfi_token_cond_meta: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Reserved post-patchify extensibility hook for future token-level Stream Embedding / Phase Mask
    ablations. Acts as a zero-overhead identity when `dit.vfi_token_cond_embed` is not attached.
    """
    embed_fn = getattr(dit, "vfi_token_cond_embed", None)
    if embed_fn is None:
        return x_target, x_cond
    return embed_fn(x_target, x_cond, vfi_token_cond_meta)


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

    def forward(self, x, freqs):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = self.attn(q, k, v)
        return self.o(x)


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

    def forward(self, x, context, t_mod, freqs, t_mod_seq=None):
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
        x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))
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
                vfi_cond_latents: Optional[torch.Tensor] = None,
                vfi_cond_frame_indices: Optional[torch.Tensor] = None,
                vfi_token_cond_meta: Optional[dict] = None,
                use_gradient_checkpointing: bool = False,
                use_gradient_checkpointing_offload: bool = False,
                **kwargs,
                ):
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        has_vfi_token_cond = (vfi_cond_latents is not None) or (vfi_cond_frame_indices is not None)
        cond_idx: Optional[torch.Tensor] = None
        if has_vfi_token_cond:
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

        if has_vfi_token_cond:
            x_cond = self.patchify(vfi_cond_latents.to(dtype=x.dtype, device=x.device))
            f_cond, h_cond, w_cond = x_cond.shape[2:]
            x_cond = rearrange(x_cond, 'b c f h w -> b (f h w) c').contiguous()
            x, x_cond = apply_vfi_token_cond_embeddings(self, x, x_cond, vfi_token_cond_meta)
            num_cond_tokens = x_cond.shape[1]
            x = torch.cat([x, x_cond], dim=1)
            freqs = build_vfi_aligned_3d_rope_freqs(
                self, f, h, w, cond_idx, h_cond, w_cond, x.device
            )
            t_mod_seq = build_vfi_separated_t_mod_seq(
                self, timestep, t_mod, num_target_tokens, num_cond_tokens, x.dtype
            )
        else:
            freqs = torch.cat([
                self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
            ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        for block in self.blocks:
            if self.training:
                x = gradient_checkpoint_forward(
                    block,
                    use_gradient_checkpointing,
                    use_gradient_checkpointing_offload,
                    x, context, t_mod if t_mod_seq is None else None, freqs,
                    t_mod_seq=t_mod_seq,
                )
            else:
                x = block(x, context, t_mod if t_mod_seq is None else None, freqs, t_mod_seq=t_mod_seq)

        if has_vfi_token_cond:
            x = x[:, :num_target_tokens]
        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x
