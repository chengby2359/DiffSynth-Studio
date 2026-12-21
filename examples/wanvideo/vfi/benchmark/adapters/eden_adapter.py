from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import types
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.adapters.base_adapter import (
    ExternalVFIAdapter,
    interpolate_sequence_via_pairwise_2x,
    run_cli_pair_command,
    torch_load_compat,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkClipTask,
    BenchmarkManifest,
    build_path_fingerprint,
)

# Official evaluation defaults from `bbldCVer/EDEN` (`configs/eval_eden.yaml` & `src/transport/integrators.py`)
OFFICIAL_EDEN_TIMESTEPS = (0.0, 0.75, 1.0)
OFFICIAL_EDEN_COS_SIM_MEAN = 0.990539
OFFICIAL_EDEN_COS_SIM_STD = 0.0608093
OFFICIAL_EDEN_VAE_SCALER = 0.179437
OFFICIAL_EDEN_VAE_SHIFT = 0.770202
OFFICIAL_EDEN_MODEL_ARGS = {
    "in_dim": 3,
    "out_dim": 3,
    "patch_size": 16,
    "latent_dim": 16,
    "hidden_dim": 768,
    "num_heads": 12,
    "mlp_ratio": 4.0,
    "dit_depth": 12,
    "decoder_depth": 4,
    "qkv_bias": False,
    "attn_drop_rate": 0.0,
    "proj_drop_rate": 0.0,
    "use_xformers": True,
    "add_attn_decoder": True,
    "add_attn_type": "temporal_attn",
}
EDEN_ATTN_BACKENDS = ("auto", "xformers", "sdpa", "math")
EDEN_MIXED_PRECISIONS = ("no", "bf16", "fp16")
_PREFERRED_CKPT_NAMES = ("eden.pt", "eden.pth", "model.pt", "model.pth")


class EDENInputPadder:
    """
    Bit-exact equivalent of `EDEN/src/utils/__init__.py:InputPadder`
    (symmetric `mode="replicate"` padding to multiples of `divisor=32`).
    """

    def __init__(self, img_size: tuple[int, int] | list[int], divisor: int = 32):
        self.ht, self.wd = int(img_size[0]), int(img_size[1])
        self.divisor = int(divisor)
        pad_ht = (((self.ht // self.divisor) + 1) * self.divisor - self.ht) % self.divisor
        pad_wd = (((self.wd // self.divisor) + 1) * self.divisor - self.wd) % self.divisor
        self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, pad_ht // 2, pad_ht - pad_ht // 2]

    def pad(self, x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, self._pad, mode="replicate")

    def unpad(self, x: torch.Tensor) -> torch.Tensor:
        ht, wd = int(x.shape[-2]), int(x.shape[-1])
        c = [self._pad[2], ht - self._pad[3], self._pad[0], wd - self._pad[1]]
        return x[..., c[0] : c[1], c[2] : c[3]]


def eden_preprocess_cond(
    x: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Bit-exact equivalent of `EDEN/src/utils/__init__.py:preprocess_cond`."""
    x_flat = x.flatten(1)
    x_mean = torch.mean(x_flat, dim=-1)
    x_std = torch.std(x_flat, dim=-1) + eps
    while len(x_mean.shape) < len(x.shape):
        x_mean, x_std = x_mean.unsqueeze(-1), x_std.unsqueeze(-1)
    x_norm = (x - x_mean) / x_std
    x_mean_0, x_mean_1 = x_mean.chunk(2, dim=0)
    x_std_0, x_std_1 = x_std.chunk(2, dim=0)
    stats = ((x_mean_0 + x_mean_1) / 2, (x_std_0 + x_std_1) / 2)
    return x_norm, stats


def build_eden_timesteps(
    denoise_steps: int = 2,
    timesteps_str: Optional[str] = None,
) -> list[float]:
    """
    Build the Euler ODE integration grid for EDEN:
      - If `timesteps_str` is provided (e.g. `"0.0,0.75,1.0"`), parse and validate strictly increasing
        points in `[0, 1]` with `len >= 2` (`NFE = len(timesteps) - 1`).
      - Else when `denoise_steps == 2` (default), return the exact official EDEN non-uniform schedule
        `[0.0, 0.75, 1.0]` from `EDEN/src/transport/integrators.py` (`dt = [0.75, 0.25]`, 2 NFE).
      - Else return `denoise_steps + 1` uniform grid points from `0.0` to `1.0` (`denoise_steps` NFE).
    """
    if timesteps_str is not None and str(timesteps_str).strip() != "":
        raw_parts = [p.strip() for p in str(timesteps_str).split(",") if p.strip() != ""]
        if len(raw_parts) < 2:
            raise ValueError(
                f"`--timesteps` must contain at least 2 comma-separated floats (e.g. `0.0,0.75,1.0`), got `{timesteps_str}`."
            )
        ts = [float(p) for p in raw_parts]
        for v in ts:
            if not np.isfinite(v) or v < 0.0 or v > 1.0:
                raise ValueError(f"`--timesteps` values must be finite and in [0.0, 1.0], got {ts}.")
        for idx in range(len(ts) - 1):
            if ts[idx] >= ts[idx + 1]:
                raise ValueError(f"`--timesteps` must be strictly increasing, got {ts}.")
        return ts

    steps = int(denoise_steps)
    if steps < 1:
        raise ValueError(f"`--denoise_steps` must be >= 1, got {steps}.")
    if steps == 2:
        return list(OFFICIAL_EDEN_TIMESTEPS)
    return [float(v) for v in torch.linspace(0.0, 1.0, steps=steps + 1, dtype=torch.float32).tolist()]


def _path_within(path: str, root: str) -> bool:
    try:
        abs_p = os.path.normcase(os.path.abspath(path))
        abs_r = os.path.normcase(os.path.abspath(root))
        return os.path.commonpath([abs_p, abs_r]) == abs_r
    except ValueError:
        return False


def _has_xformers() -> bool:
    try:
        from xformers.ops import memory_efficient_attention  # noqa: F401

        return True
    except Exception:
        return False


def _sdpa_supports_scale_kwarg() -> bool:
    if not hasattr(F, "scaled_dot_product_attention"):
        return False
    try:
        return "scale" in inspect.signature(F.scaled_dot_product_attention).parameters
    except (TypeError, ValueError):
        return False


_SDPA_SUPPORTS_SCALE = _sdpa_supports_scale_kwarg()


def resolve_eden_attn_backend(requested: str, device: torch.device) -> str:
    req = str(requested or "auto").lower()
    if req not in EDEN_ATTN_BACKENDS:
        raise ValueError(f"Unsupported `--attn_backend` `{requested}`. Expected one of {EDEN_ATTN_BACKENDS}.")

    is_cuda = device.type == "cuda"
    has_xf = _has_xformers()
    has_sdpa = hasattr(F, "scaled_dot_product_attention")

    if req == "auto":
        if is_cuda and has_xf:
            return "xformers"
        if has_sdpa:
            return "sdpa"
        return "math"
    if req == "xformers":
        if not is_cuda:
            raise RuntimeError("`--attn_backend xformers` requires a CUDA device.")
        if not has_xf:
            raise ImportError(
                "`--attn_backend xformers` was requested, but `xformers` is not installed. "
                "Use `--attn_backend auto` (falls back to PyTorch native SDPA) or install `xformers`."
            )
        return "xformers"
    if req == "sdpa":
        if not has_sdpa:
            raise RuntimeError("`--attn_backend sdpa` requires PyTorch >= 2.0 (`F.scaled_dot_product_attention`).")
        return "sdpa"
    return "math"


def _sdpa_attention_with_xformers(
    self_attn: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """
    Memory-efficient PyTorch SDPA drop-in for `EDEN/src/modules/attention.py:Attention.attention_with_xformers`.
    Inputs `q, k, v` have shape `(B, N, H, D_head)` and output has shape `(B, N, H, D_head)`.
    """
    dropout_p = float(getattr(self_attn, "attn_drop_rate", 0.0)) if self_attn.training else 0.0
    q_h = q.transpose(1, 2)
    k_h = k.transpose(1, 2)
    v_h = v.transpose(1, 2)
    scale = getattr(self_attn, "scale", None)
    default_scale = float(q.shape[-1]) ** -0.5

    if scale is None or abs(float(scale) - default_scale) < 1e-7:
        out = F.scaled_dot_product_attention(q_h, k_h, v_h, dropout_p=dropout_p)
    elif _SDPA_SUPPORTS_SCALE:
        out = F.scaled_dot_product_attention(q_h, k_h, v_h, dropout_p=dropout_p, scale=float(scale))
    else:
        out = F.scaled_dot_product_attention(q_h * (float(scale) / default_scale), k_h, v_h, dropout_p=dropout_p)
    return out.transpose(1, 2).contiguous()


def apply_eden_attn_backend(model: torch.nn.Module, resolved_backend: str) -> None:
    """Bind SDPA onto `Attention` submodules in-memory when `resolved_backend == 'sdpa'` (without editing EDEN files)."""
    if resolved_backend != "sdpa":
        return
    for mod in model.modules():
        if hasattr(mod, "attention_with_xformers") and hasattr(mod, "use_xformers"):
            mod.use_xformers = True
            mod.attention_with_xformers = types.MethodType(_sdpa_attention_with_xformers, mod)


def _import_eden_repo_modules(repo_dir: str):
    """
    Import `EDEN` from `<repo_dir>/src/models/EDEN.py` cleanly WITHOUT executing
    `<repo_dir>/src/utils/__init__.py` (which unconditionally imports `lpips`, `cv2`,
    and `flolpips` -> `cupy`, none of which are used during inference).
    """
    abs_repo = os.path.abspath(repo_dir)
    src_dir = os.path.join(abs_repo, "src")
    utils_dir = os.path.join(src_dir, "utils")
    models_dir = os.path.join(src_dir, "models")
    eden_py = os.path.join(models_dir, "EDEN.py")
    if not os.path.isfile(eden_py):
        raise FileNotFoundError(f"Could not find EDEN model source at `{eden_py}`.")

    if abs_repo in sys.path:
        sys.path.remove(abs_repo)
    sys.path.insert(0, abs_repo)

    # Clear any stale `src` / `src.*` modules loaded from outside `abs_repo`, or if previously
    # loaded without our lightweight `src.utils` shim.
    existing_src = sys.modules.get("src")
    need_clear = False
    if existing_src is not None:
        mod_file = getattr(existing_src, "__file__", None) or ""
        mod_paths = list(getattr(existing_src, "__path__", []) or [])
        in_repo = (mod_file and _path_within(mod_file, abs_repo)) or any(
            _path_within(p, abs_repo) for p in mod_paths
        )
        if not in_repo or not getattr(sys.modules.get("src.utils"), "_eden_lightweight_shim", False):
            need_clear = True
    if need_clear:
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]

    if "src" not in sys.modules:
        src_pkg = types.ModuleType("src")
        src_pkg.__path__ = [src_dir]
        src_pkg.__package__ = "src"
        src_pkg.__file__ = os.path.join(src_dir, "__init__.py")
        sys.modules["src"] = src_pkg
    else:
        src_pkg = sys.modules["src"]

    if "src.utils" not in sys.modules:
        utils_pkg = types.ModuleType("src.utils")
        utils_pkg.__path__ = [utils_dir]
        utils_pkg.__package__ = "src.utils"
        utils_pkg.__file__ = os.path.join(utils_dir, "__init__.py")
        utils_pkg._eden_lightweight_shim = True
        sys.modules["src.utils"] = utils_pkg
        setattr(src_pkg, "utils", utils_pkg)

        emb_mod = importlib.import_module("src.utils.embedding")
        utils_pkg.TimestepEmbedder = emb_mod.TimestepEmbedder
        utils_pkg.get_pos_embedding = emb_mod.get_pos_embedding
        utils_pkg.preprocess_cond = eden_preprocess_cond
        utils_pkg.InputPadder = EDENInputPadder

        dist_py = os.path.join(utils_dir, "distributions.py")
        if os.path.isfile(dist_py):
            dist_mod = importlib.import_module("src.utils.distributions")
            utils_pkg.DiagonalGaussianDistribution = dist_mod.DiagonalGaussianDistribution

    if "src.models" not in sys.modules:
        models_pkg = types.ModuleType("src.models")
        models_pkg.__path__ = [models_dir]
        models_pkg.__package__ = "src.models"
        models_pkg.__file__ = os.path.join(models_dir, "__init__.py")
        sys.modules["src.models"] = models_pkg
        setattr(src_pkg, "models", models_pkg)

    eden_mod = importlib.import_module("src.models.EDEN")
    return eden_mod.EDEN


def _load_eden_config(repo_dir: str, config_path: Optional[str]) -> tuple[dict, Optional[str]]:
    if config_path:
        abs_cfg = os.path.abspath(config_path)
        if not os.path.isfile(abs_cfg):
            raise FileNotFoundError(f"EDEN `--config` file not found: `{abs_cfg}`.")
        with open(abs_cfg, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"EDEN config YAML must parse to a dict, got {type(data).__name__}: `{abs_cfg}`.")
        return data, abs_cfg

    default_cfg = os.path.join(os.path.abspath(repo_dir), "configs", "eval_eden.yaml")
    if os.path.isfile(default_cfg):
        with open(default_cfg, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"EDEN config YAML must parse to a dict, got {type(data).__name__}: `{default_cfg}`.")
        return data, default_cfg
    return {}, None


def _resolve_eden_ckpt_path(
    ckpt_path: Optional[str],
    repo_dir: str,
    yaml_cfg: dict,
) -> str:
    abs_repo = os.path.abspath(repo_dir)
    if ckpt_path:
        abs_ckpt = os.path.abspath(ckpt_path)
        if os.path.isfile(abs_ckpt):
            return abs_ckpt
        if os.path.isdir(abs_ckpt):
            for fname in _PREFERRED_CKPT_NAMES:
                cand = os.path.join(abs_ckpt, fname)
                if os.path.isfile(cand):
                    return cand
            raise FileNotFoundError(
                f"No EDEN checkpoint (`eden.pt`) found inside directory `{abs_ckpt}`. "
                "Download `eden.pt` from https://huggingface.co/zhZ524/EDEN and pass `--ckpt_path /path/to/eden.pt`."
            )
        raise FileNotFoundError(f"EDEN `--ckpt_path` does not exist: `{abs_ckpt}`.")

    candidates: list[str] = []
    cfg_ckpt = yaml_cfg.get("pretrained_eden_path")
    if cfg_ckpt:
        cand = cfg_ckpt if os.path.isabs(str(cfg_ckpt)) else os.path.join(abs_repo, str(cfg_ckpt))
        candidates.append(os.path.abspath(cand))
    candidates.append(os.path.abspath(os.path.join(abs_repo, "checkpoints", "eden.pt")))

    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"Could not auto-discover EDEN checkpoint (checked: {candidates}). "
        "Download `eden.pt` from https://huggingface.co/zhZ524/EDEN and pass `--ckpt_path /path/to/eden.pt`."
    )


def _extract_eden_state_dict(payload, ckpt_path: str) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected checkpoint payload type `{type(payload).__name__}` in `{ckpt_path}`.")

    if "eden" in payload and isinstance(payload["eden"], dict):
        sd = payload["eden"]
    elif "state_dict" in payload and isinstance(payload["state_dict"], dict):
        sd = payload["state_dict"]
    elif "eden_dit" in payload or "eden_vae" in payload:
        found = [k for k in ("eden_dit", "eden_vae") if k in payload]
        raise ValueError(
            f"`{ckpt_path}` contains training-stage key(s) {found}, not the merged inference key `'eden'`. "
            "EDEN evaluation requires the merged `eden.pt` checkpoint from https://huggingface.co/zhZ524/EDEN."
        )
    elif payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
        sd = payload
    else:
        raise ValueError(
            f"Could not locate EDEN state_dict in `{ckpt_path}` (top-level keys: {sorted(payload.keys())[:10]}). "
            "Expected official `eden.pt` with key `'eden'`."
        )

    if sd and all(k.startswith("module.") for k in sd.keys()):
        sd = {k[len("module.") :]: v for k, v in sd.items()}
    return sd


def _seed_all(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


@torch.no_grad()
def run_eden_pair_2x(
    frame0_01: torch.Tensor,
    frame1_01: torch.Tensor,
    model: torch.nn.Module,
    timesteps: list[float],
    latent_dim: int = 16,
    cos_sim_mean: float = OFFICIAL_EDEN_COS_SIM_MEAN,
    cos_sim_std: float = OFFICIAL_EDEN_COS_SIM_STD,
    vae_scaler: float = OFFICIAL_EDEN_VAE_SCALER,
    vae_shift: float = OFFICIAL_EDEN_VAE_SHIFT,
    mixed_precision: str = "no",
) -> tuple[torch.Tensor, int]:
    """
    Official-faithful 2x pair interpolation matching `EDEN/eval.py` & `EDEN/inference.py`:
      1. Compute `difference` cosine-similarity conditioning on UNPADDED `[0, 1]` frames.
      2. Pad `[frame0, frame1]` symmetrically with `mode="replicate"` to multiples of 32 (`EDENInputPadder`).
      3. Integrate velocity ODE over `timesteps` (official default `[0.0, 0.75, 1.0]`, 2 Euler steps)
         via `model.denoise(...)`, counting exact NFE.
      4. Unscale latents `x / vae_scaler + vae_shift`, decode via `model.decode(...)`,
         clamp to `[0, 1]`, and unpad back to exact `(H, W)`.
    """
    if frame0_01.ndim != 4 or frame1_01.ndim != 4 or frame0_01.shape != frame1_01.shape:
        raise ValueError(
            f"Expected matching 4-D `(B, 3, H, W)` tensors, got {tuple(frame0_01.shape)} and {tuple(frame1_01.shape)}."
        )
    if len(timesteps) < 2:
        raise ValueError(f"`timesteps` must contain at least 2 points, got {timesteps}.")
    if float(cos_sim_std) <= 0.0:
        raise ValueError(f"`cos_sim_std` must be > 0, got {cos_sim_std}.")
    if float(vae_scaler) == 0.0:
        raise ValueError(f"`vae_scaler` must be non-zero, got {vae_scaler}.")

    b, _, h, w = frame0_01.shape
    device = frame0_01.device
    f0 = frame0_01.to(dtype=torch.float32)
    f1 = frame1_01.to(dtype=torch.float32)

    # Compute conditioning difference on UNPADDED frames (exact match to `EDEN/eval.py:93` & `inference.py:15-16`)
    difference = (
        (torch.mean(torch.cosine_similarity(f0, f1), dim=[1, 2]) - float(cos_sim_mean)) / float(cos_sim_std)
    ).unsqueeze(1)

    padder = EDENInputPadder((h, w), divisor=32)
    cond_frames = padder.pad(torch.cat((f0, f1), dim=0))
    new_h, new_w = int(cond_frames.shape[-2]), int(cond_frames.shape[-1])

    noise = torch.randn((b, (new_h // 32) * (new_w // 32), int(latent_dim)), device=device, dtype=torch.float32)

    mp = str(mixed_precision or "no").lower()
    if mp == "no":
        amp_ctx = contextlib.nullcontext()
    elif mp in ("bf16", "fp16"):
        amp_dtype = torch.bfloat16 if mp == "bf16" else torch.float16
        if device.type == "cpu" and mp == "fp16":
            raise ValueError("`--mixed_precision fp16` is not supported on CPU; use `no` or `bf16`.")
        amp_ctx = torch.autocast(device_type=device.type, dtype=amp_dtype)
    else:
        raise ValueError(f"Unsupported `--mixed_precision` `{mixed_precision}`. Expected one of {EDEN_MIXED_PRECISIONS}.")

    x = noise
    nfe = 0
    with amp_ctx:
        for t_cur, t_next in zip(timesteps[:-1], timesteps[1:]):
            t_batch = torch.full((b,), float(t_cur), device=device, dtype=torch.float32)
            v = model.denoise(x, t_batch, cond_frames=cond_frames, difference=difference)
            nfe += 1
            dt = float(t_next) - float(t_cur)
            x = x + v.to(dtype=x.dtype) * dt
        denoise_latents = x / float(vae_scaler) + float(vae_shift)
        generated = model.decode(denoise_latents)

    generated = padder.unpad(generated.float().clamp(0.0, 1.0))
    return generated, nfe


class EDENAdapter(ExternalVFIAdapter):
    """
    Adapter for `bbldCVer/EDEN` (CVPR 2025: "EDEN: Enhanced Diffusion for High-quality Large-motion
    Video Frame Interpolation").

    Loads `src/models/EDEN.py:EDEN` directly in-process without importing `inference.py`, `src/utils/cal_metrics.py`,
    `flolpips`, `cupy`, `lpips`, `cv2`, or `torchdiffeq`. Supports automatic `xformers` / PyTorch native `SDPA`
    attention (avoiding 4K OOM even without `xformers`), exact official `InputPadder` (`replicate`, mod-32) +
    unpadded `difference` conditioning, exact official non-uniform 2-step Euler schedule `[0.0, 0.75, 1.0]`,
    recursive bisection to `4x / 8x / 16x`, per-clip deterministic seeding, and `torchrun` multi-GPU execution.
    """

    method_name = "eden"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config",
            type=str,
            default=None,
            help="Optional EDEN YAML config (auto-loads `<repo_dir>/configs/eval_eden.yaml` if present).",
        )
        parser.add_argument(
            "--denoise_steps",
            type=int,
            default=2,
            help="EDEN Euler steps per 2x call (default: 2 -> official schedule `[0.0, 0.75, 1.0]`).",
        )
        parser.add_argument(
            "--timesteps",
            type=str,
            default=None,
            help="Optional explicit comma-separated ODE grid overriding `--denoise_steps` (e.g. `0.0,0.75,1.0`).",
        )
        parser.add_argument(
            "--attn_backend",
            type=str,
            choices=EDEN_ATTN_BACKENDS,
            default="auto",
            help="Attention backend: `auto` (xformers on CUDA if installed, else PyTorch SDPA), `xformers`, `sdpa`, or `math`.",
        )
        parser.add_argument(
            "--mixed_precision",
            type=str,
            choices=EDEN_MIXED_PRECISIONS,
            default="no",
            help="Autocast precision (official `eval_eden.yaml` default: `no` i.e. FP32).",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=0,
            help="Per-clip deterministic RNG seed (official `eval_eden.yaml` default: 0).",
        )
        parser.add_argument("--cos_sim_mean", type=float, default=None, help="Optional override for YAML `cos_sim_mean`.")
        parser.add_argument("--cos_sim_std", type=float, default=None, help="Optional override for YAML `cos_sim_std`.")
        parser.add_argument("--vae_scaler", type=float, default=None, help="Optional override for YAML `vae_scaler`.")
        parser.add_argument("--vae_shift", type=float, default=None, help="Optional override for YAML `vae_shift`.")
        parser.add_argument(
            "--use_official_cli",
            action="store_true",
            help="Legacy fallback invoking `<repo_dir>/inference.py` per pair via subprocess (slow & cuda:0-only; not recommended).",
        )

    def _build_infer_compat_config(self, manifest: BenchmarkManifest) -> dict:
        cfg = super()._build_infer_compat_config(manifest)
        cfg["resolved_ckpt_path"] = getattr(self, "_resolved_ckpt_path", None)
        cfg["resolved_ckpt_fp"] = build_path_fingerprint(getattr(self, "_resolved_ckpt_path", None))
        cfg["resolved_config_path"] = getattr(self, "_resolved_config_path", None)
        cfg["resolved_config_fp"] = build_path_fingerprint(getattr(self, "_resolved_config_path", None))
        cfg["resolved_timesteps"] = list(getattr(self, "timesteps", []))
        cfg["resolved_eden_params"] = {
            "cos_sim_mean": getattr(self, "cos_sim_mean", None),
            "cos_sim_std": getattr(self, "cos_sim_std", None),
            "vae_scaler": getattr(self, "vae_scaler", None),
            "vae_shift": getattr(self, "vae_shift", None),
            "attn_backend": getattr(self, "resolved_attn_backend", None),
            "mixed_precision": getattr(self, "mixed_precision", None),
            "model_args": getattr(self, "resolved_model_args", None),
        }
        return cfg

    def setup_model(self) -> None:
        self.model: Optional[torch.nn.Module] = None
        self._resolved_ckpt_path: Optional[str] = None
        self._resolved_config_path: Optional[str] = None
        self._yaml_cfg: dict = {}

        yaml_cfg, resolved_cfg_path = _load_eden_config(self.repo_dir, self.args.config)
        self._yaml_cfg = yaml_cfg
        self._resolved_config_path = resolved_cfg_path

        self.timesteps = build_eden_timesteps(
            denoise_steps=self.args.denoise_steps,
            timesteps_str=self.args.timesteps,
        )
        self.cos_sim_mean = float(
            self.args.cos_sim_mean
            if self.args.cos_sim_mean is not None
            else yaml_cfg.get("cos_sim_mean", OFFICIAL_EDEN_COS_SIM_MEAN)
        )
        self.cos_sim_std = float(
            self.args.cos_sim_std
            if self.args.cos_sim_std is not None
            else yaml_cfg.get("cos_sim_std", OFFICIAL_EDEN_COS_SIM_STD)
        )
        self.vae_scaler = float(
            self.args.vae_scaler
            if self.args.vae_scaler is not None
            else yaml_cfg.get("vae_scaler", OFFICIAL_EDEN_VAE_SCALER)
        )
        self.vae_shift = float(
            self.args.vae_shift
            if self.args.vae_shift is not None
            else yaml_cfg.get("vae_shift", OFFICIAL_EDEN_VAE_SHIFT)
        )
        self.mixed_precision = str(self.args.mixed_precision or "no").lower()

        model_args = dict(OFFICIAL_EDEN_MODEL_ARGS)
        if isinstance(yaml_cfg.get("model_args"), dict):
            model_args.update(yaml_cfg["model_args"])
        self.latent_dim = int(model_args.get("latent_dim", 16))

        if self.args.cli_template is not None or self.args.use_official_cli:
            if self.args.ckpt_path or yaml_cfg.get("pretrained_eden_path"):
                try:
                    self._resolved_ckpt_path = _resolve_eden_ckpt_path(self.args.ckpt_path, self.repo_dir, yaml_cfg)
                except FileNotFoundError:
                    if self.args.use_official_cli:
                        raise
            self.resolved_attn_backend = "official_cli"
            self.resolved_model_args = model_args
            if self.args.use_official_cli and self.rank == 0:
                print(
                    "[eden] Warning: `--use_official_cli` spawns `<repo_dir>/inference.py` per pair "
                    "(hardcoded `cuda:0`, reloads weights every call, and biases latency/VRAM). "
                    "Prefer default in-process mode without `--use_official_cli`.",
                    flush=True,
                )
            return

        resolved_ckpt_path = _resolve_eden_ckpt_path(self.args.ckpt_path, self.repo_dir, yaml_cfg)
        self._resolved_ckpt_path = resolved_ckpt_path

        target_device = torch.device(self.args.device)
        if target_device.type == "cpu" and self.mixed_precision == "fp16":
            raise ValueError("`--mixed_precision fp16` is not supported on CPU; use `no` or `bf16`.")

        resolved_backend = resolve_eden_attn_backend(self.args.attn_backend, target_device)
        self.resolved_attn_backend = resolved_backend
        model_args["use_xformers"] = resolved_backend in ("xformers", "sdpa")
        self.resolved_model_args = dict(model_args)

        EDENModel = _import_eden_repo_modules(self.repo_dir)
        model = EDENModel(**model_args)

        ckpt_payload = torch_load_compat(resolved_ckpt_path, map_location="cpu")
        state_dict = _extract_eden_state_dict(ckpt_payload, resolved_ckpt_path)
        model.load_state_dict(state_dict, strict=True)
        del ckpt_payload, state_dict

        apply_eden_attn_backend(model, resolved_backend)
        model.to(device=target_device, dtype=torch.float32).eval()
        self.model = model

        if self.rank == 0:
            print(
                f"[eden] Loaded EDEN (ckpt=`{resolved_ckpt_path}`, config=`{resolved_cfg_path or 'builtin'}`, "
                f"timesteps={self.timesteps}, nfe_per_2x={len(self.timesteps) - 1}, "
                f"attn_backend=`{resolved_backend}`, mixed_precision=`{self.mixed_precision}`, "
                f"seed={self.args.seed}, device={target_device}).",
                flush=True,
            )

    def _pil_to_tensor_01(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=self.args.device, dtype=torch.float32)

    @staticmethod
    def _tensor_to_pil_01(ten: torch.Tensor) -> Image.Image:
        arr = (
            ten.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0
        ).round().clip(0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr)

    def _run_official_cli_pair(self, img0: Image.Image, img1: Image.Image) -> tuple[Image.Image, int]:
        script = os.path.join(self.repo_dir, "inference.py")
        if not os.path.isfile(script):
            raise FileNotFoundError(f"Official EDEN script not found: `{script}`.")
        with tempfile.TemporaryDirectory(prefix="vfi_eden_cli_") as tmp_dir:
            f0 = os.path.join(tmp_dir, "frame_0.png")
            f1 = os.path.join(tmp_dir, "frame_1.png")
            out_dir = os.path.join(tmp_dir, "outputs")
            os.makedirs(out_dir, exist_ok=True)
            img0.convert("RGB").save(f0)
            img1.convert("RGB").save(f1)

            cfg_override = dict(self._yaml_cfg)
            cfg_override.setdefault("model_name", "EDEN")
            cfg_override["cos_sim_mean"] = self.cos_sim_mean
            cfg_override["cos_sim_std"] = self.cos_sim_std
            cfg_override["vae_scaler"] = self.vae_scaler
            cfg_override["vae_shift"] = self.vae_shift
            cfg_override["model_args"] = dict(self.resolved_model_args)
            if self._resolved_ckpt_path:
                cfg_override["pretrained_eden_path"] = self._resolved_ckpt_path
            tmp_cfg = os.path.join(tmp_dir, "eval_eden_override.yaml")
            with open(tmp_cfg, "w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg_override, fh)

            subprocess.run(
                [
                    sys.executable,
                    script,
                    "--config",
                    tmp_cfg,
                    "--frame_0_path",
                    f0,
                    "--frame_1_path",
                    f1,
                    "--interpolated_results_dir",
                    out_dir,
                ],
                cwd=self.repo_dir,
                check=True,
            )
            out_img = os.path.join(out_dir, "interpolated.png")
            if not os.path.isfile(out_img):
                raise RuntimeError(f"Official EDEN CLI did not produce `{out_img}`.")
            with Image.open(out_img) as im:
                return im.convert("RGB"), len(self.timesteps) - 1

    @torch.no_grad()
    def _pair_2x(self, img0: Image.Image, img1: Image.Image) -> tuple[Image.Image, int]:
        if self.args.cli_template is not None:
            outs = run_cli_pair_command(
                self.args.cli_template,
                img0,
                img1,
                {
                    "repo_dir": self.repo_dir,
                    "ckpt": self._resolved_ckpt_path or self.args.ckpt_path or "",
                    "interp_factor": 2,
                },
            )
            mid = outs[len(outs) // 2]
            return mid, len(self.timesteps) - 1

        if self.args.use_official_cli:
            return self._run_official_cli_pair(img0, img1)

        if self.model is None:
            raise RuntimeError("EDEN model was not initialized.")

        i0 = self._pil_to_tensor_01(img0)
        i1 = self._pil_to_tensor_01(img1)
        pred, nfe = run_eden_pair_2x(
            frame0_01=i0,
            frame1_01=i1,
            model=self.model,
            timesteps=self.timesteps,
            latent_dim=self.latent_dim,
            cos_sim_mean=self.cos_sim_mean,
            cos_sim_std=self.cos_sim_std,
            vae_scaler=self.vae_scaler,
            vae_shift=self.vae_shift,
            mixed_precision=self.mixed_precision,
        )
        return self._tensor_to_pil_01(pred), nfe

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        _seed_all(self.args.seed)
        # Note: Do NOT pre-pad keyframes at the clip level. Official EDEN computes `difference`
        # (cosine similarity) on unpadded frames and then applies `EDENInputPadder(mode="replicate", divisor=32)`
        # inside each 2x pair call.
        return interpolate_sequence_via_pairwise_2x(
            keyframes,
            task.interp_factor,
            self._pair_2x,
        )


if __name__ == "__main__":
    parser = EDENAdapter.build_arg_parser()
    EDENAdapter(parser.parse_args()).run()
