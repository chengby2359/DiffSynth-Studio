from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import math
import os
import sys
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
    interpolate_sequence_via_arbitrary_pair,
    run_cli_pair_command,
    torch_load_compat,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkClipTask,
    BenchmarkManifest,
    build_path_fingerprint,
)

# Official evaluation defaults from `KAIST-VICLab/BiM-VFI`
# (`cfgs/bim_vfi_benchmark.yaml` & `modules/models/inference_video.py`)
OFFICIAL_BIM_FEAT_CHANNELS = 32
OFFICIAL_BIM_PYR_LEVEL_INIT = 3
BIM_COSTVOL_BACKENDS = ("auto", "cupy", "torch")
_PREFERRED_CKPT_NAMES = ("bim_vfi.pth", "bim_vfi.pt", "model_best.pth", "model.pth", "model.pt")
_BACKWARP_CACHE_MAX_ENTRIES = 64


def costvol_pure_torch(
    ten_one: torch.Tensor,
    ten_two: torch.Tensor,
    kernel_size: int = 9,
) -> torch.Tensor:
    """
    Exact pure-PyTorch equivalent of `BiM-VFI/modules/components/bim_vfi/costvol.py:costvol_func`.

    Important mathematical detail: unlike PWC-Net's channel-mean correlation, BiM-VFI's CUDA kernel
    (`costvol.py:258-271`) computes the unnormalized channel-SUM dot product over a `K x K` window
    in row-major `(dy, dx)` order with zero out-of-bounds padding, cast to FP32 via `@custom_fwd`.
    Iterating shift-by-shift keeps extra peak memory to a single `(B, C, H, W)` buffer even at 4K.
    """
    k = int(kernel_size)
    if k <= 0 or (k % 2) == 0:
        raise ValueError(f"`costvol_pure_torch` requires a positive odd `kernel_size`, got {kernel_size}.")
    if ten_one.ndim != 4 or ten_two.ndim != 4 or ten_one.shape != ten_two.shape:
        raise ValueError(
            f"`costvol_pure_torch` requires matching 4-D `(B, C, H, W)` tensors, "
            f"got {tuple(ten_one.shape)} and {tuple(ten_two.shape)}."
        )

    compute_dtype = torch.float64 if ten_one.dtype == torch.float64 else torch.float32
    t1 = ten_one.to(dtype=compute_dtype)
    t2 = ten_two.to(dtype=compute_dtype)
    b, _, h, w = t1.shape
    r = (k - 1) // 2

    padded_t2 = F.pad(t2, (r, r, r, r), mode="constant", value=0.0)
    out = t1.new_empty((b, k * k, h, w))
    idx = 0
    for dy in range(k):
        for dx in range(k):
            shifted = padded_t2[:, :, dy : dy + h, dx : dx + w]
            out[:, idx] = (t1 * shifted).sum(dim=1)
            idx += 1
    return out


class _PureTorchCostVolFunc:
    """Drop-in replacement for `BiM-VFI/modules/components/bim_vfi/costvol.py:costvol_func`."""

    @staticmethod
    def apply(ten_one: torch.Tensor, ten_two: torch.Tensor, int_kernel_size: int) -> torch.Tensor:
        return costvol_pure_torch(ten_one, ten_two, kernel_size=int_kernel_size)


def parse_bim_pyr_level_arg(raw: str | int) -> str | int:
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError(f"`--pyr_level` must be `auto` or a positive integer >= 1, got {raw}.")
        return raw
    s = str(raw).strip().lower()
    if s == "auto":
        return "auto"
    try:
        val = int(s)
    except ValueError as exc:
        raise ValueError(f"`--pyr_level` must be `auto` or a positive integer >= 1, got `{raw}`.") from exc
    if val < 1:
        raise ValueError(f"`--pyr_level` must be `auto` or a positive integer >= 1, got `{raw}`.")
    return val


def max_safe_bim_pyr_level(height: int, width: int) -> int:
    """
    Maximum `pyr_level` such that BiM-VFI's coarsest `ResNetPyramid` feature map (`C2`, stride `2^(pyr_level+1)`)
    still has both height and width >= 2, preventing division-by-zero (`2.0 / (1 - 1.0)`) in `backwarp.py`.
    """
    short_side = min(int(height), int(width))
    if short_side < 5:
        raise ValueError(f"Input resolution ({height}x{width}) is too small for BiM-VFI (min side must be >= 5).")
    # `ceil(short_side / 2**(p + 1)) >= 2`  <=>  `short_side > 2**(p + 1)`
    p = 1
    while short_side > (1 << (p + 2)):
        p += 1
    return p


def resolve_bim_pyr_level(pyr_level_spec: str | int, height: int, width: int) -> int:
    """
    Resolve BiM-VFI pyramid depth for `(height, width)`:
      - `"auto"` matches official `BiM-VFI` benchmark & demo resolution settings:
          * `min(H, W) >= 2160` (4K / X-Test):  `7`
          * `min(H, W) >= 1080` (1080p):        `6`
          * `min(H, W) >= 448`  (480p / 720p):  `5` (matches SNU-FILM & `<1080p` demo)
          * `< 448`             (256p Vimeo):   `3`
        clamped safely by `max_safe_bim_pyr_level(height, width)`.
      - Explicit positive integer is validated against `max_safe_bim_pyr_level(height, width)`.
    """
    spec = parse_bim_pyr_level_arg(pyr_level_spec)
    safe_max = max_safe_bim_pyr_level(height, width)

    if spec == "auto":
        short_side = min(int(height), int(width))
        if short_side >= 2160:
            target = 7
        elif short_side >= 1080:
            target = 6
        elif short_side >= 448:
            target = 5
        else:
            target = 3
        return max(1, min(target, safe_max))

    k = int(spec)
    if k > safe_max:
        raise ValueError(
            f"`--pyr_level {k}` is too deep for input resolution {height}x{width}: "
            f"coarsest feature map would shrink to 1px and divide by zero in BiM-VFI `backwarp.py`. "
            f"Maximum safe `pyr_level` for {height}x{width} is {safe_max}, or use `--pyr_level auto`."
        )
    return k


def _probe_cupy_costvol(repo_dir: str, device: torch.device) -> tuple[bool, str]:
    """
    Verify both `cupy` availability and an actual tiny `costvol.py` CUDA kernel launch on `device`
    (catches missing NVRTC / NVCC / CUDA_HOME or incompatible GPU arch cleanly).
    """
    if device.type != "cuda":
        return False, "non-CUDA device"
    costvol_py = os.path.join(os.path.abspath(repo_dir), "modules", "components", "bim_vfi", "costvol.py")
    if not os.path.isfile(costvol_py):
        return False, f"missing `{costvol_py}`"
    try:
        import cupy  # noqa: F401
    except Exception as exc:
        return False, f"cupy import failed ({type(exc).__name__}: {exc})"

    try:
        spec = importlib.util.spec_from_file_location("_bim_vfi_costvol_probe", costvol_py)
        if spec is None or spec.loader is None:
            return False, f"unable to load spec from `{costvol_py}`"
        probe_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe_mod)
        with torch.cuda.device(device):
            a = torch.zeros((1, 4, 4, 4), device=device, dtype=torch.float32)
            b = torch.zeros((1, 4, 4, 4), device=device, dtype=torch.float32)
            out = probe_mod.costvol_func.apply(a, b, 3)
            if tuple(out.shape) != (1, 9, 4, 4):
                return False, f"unexpected probe shape {tuple(out.shape)}"
        return True, "ok"
    except Exception as exc:
        return False, f"cupy kernel launch failed ({type(exc).__name__}: {exc})"


def resolve_bim_costvol_backend(
    requested: str,
    device: torch.device,
    repo_dir: str,
) -> tuple[str, str]:
    req = str(requested or "auto").lower()
    if req not in BIM_COSTVOL_BACKENDS:
        raise ValueError(f"Unsupported `--costvol_backend` `{requested}`. Expected one of {BIM_COSTVOL_BACKENDS}.")

    if req == "torch":
        return "torch", "requested pure-PyTorch costvol"

    if req == "cupy":
        if device.type != "cuda":
            raise RuntimeError("`--costvol_backend cupy` requires a CUDA device.")
        ok, reason = _probe_cupy_costvol(repo_dir, device)
        if not ok:
            raise RuntimeError(
                f"`--costvol_backend cupy` was requested, but CuPy costvol probe failed: {reason}. "
                "Use `--costvol_backend auto` or `--costvol_backend torch` to run without CuPy."
            )
        return "cupy", "verified official CuPy CUDA kernel"

    # req == "auto"
    if device.type != "cuda":
        return "torch", "non-CUDA device -> pure-PyTorch costvol"
    ok, reason = _probe_cupy_costvol(repo_dir, device)
    if ok:
        return "cupy", "auto-selected official CuPy CUDA kernel"
    return "torch", f"auto-fallback to pure-PyTorch costvol ({reason})"


def _import_bim_repo_modules(repo_dir: str, costvol_backend: str):
    """
    Import `BiMVFI` from `<repo_dir>/modules/components/bim_vfi/bim_vfi.py` cleanly WITHOUT executing
    `<repo_dir>/modules/__init__.py` -> `modules/models/base_model.py` (which unconditionally imports
    `wandb`, `ptflops`, `pyiqa`, `lpips`, `stlpips_pytorch`, `tensorboardX`, `moviepy`, `cv2`, `basicsr`,
    and `skimage`, none of which are used during inference).

    When `costvol_backend == "torch"`, binds `modules.components.bim_vfi.costvol` to an exact
    pure-PyTorch implementation before importing `bimfn.py`, eliminating the `cupy` / NVCC dependency.
    """
    abs_repo = os.path.abspath(repo_dir)
    modules_dir = os.path.join(abs_repo, "modules")
    components_dir = os.path.join(modules_dir, "components")
    bim_dir = os.path.join(components_dir, "bim_vfi")
    utils_dir = os.path.join(abs_repo, "utils")

    bim_py = os.path.join(bim_dir, "bim_vfi.py")
    padder_py = os.path.join(utils_dir, "padder.py")
    if not os.path.isfile(bim_py):
        raise FileNotFoundError(f"Could not find BiM-VFI model source at `{bim_py}`.")
    if not os.path.isfile(padder_py):
        raise FileNotFoundError(f"Could not find BiM-VFI InputPadder source at `{padder_py}`.")

    if abs_repo in sys.path:
        sys.path.remove(abs_repo)
    sys.path.insert(0, abs_repo)

    # Clear cached `modules*` if from another repo, non-shim, or different costvol_backend.
    existing_modules = sys.modules.get("modules")
    if (
        existing_modules is None
        or getattr(existing_modules, "_bim_repo_dir", None) != abs_repo
        or getattr(existing_modules, "_bim_costvol_backend", None) != costvol_backend
    ):
        for k in [k for k in sys.modules if k == "modules" or k.startswith("modules.")]:
            del sys.modules[k]

    # Clear cached `utils*` if from another repo or non-shim.
    existing_utils = sys.modules.get("utils")
    if existing_utils is None or getattr(existing_utils, "_bim_repo_dir", None) != abs_repo:
        for k in [k for k in sys.modules if k == "utils" or k.startswith("utils.")]:
            del sys.modules[k]

    if "utils" not in sys.modules:
        utils_pkg = types.ModuleType("utils")
        utils_pkg.__path__ = [utils_dir]
        utils_pkg.__package__ = "utils"
        utils_pkg.__file__ = os.path.join(utils_dir, "__init__.py")
        utils_pkg._bim_repo_dir = abs_repo
        sys.modules["utils"] = utils_pkg

    if "modules" not in sys.modules:
        modules_pkg = types.ModuleType("modules")
        modules_pkg.__path__ = [modules_dir]
        modules_pkg.__package__ = "modules"
        modules_pkg.__file__ = os.path.join(modules_dir, "__init__.py")
        modules_pkg._bim_repo_dir = abs_repo
        modules_pkg._bim_costvol_backend = costvol_backend
        sys.modules["modules"] = modules_pkg
    else:
        modules_pkg = sys.modules["modules"]

    if "modules.components" not in sys.modules:
        comp_pkg = types.ModuleType("modules.components")
        comp_pkg.__path__ = [components_dir]
        comp_pkg.__package__ = "modules.components"
        comp_pkg.__file__ = os.path.join(components_dir, "__init__.py")
        sys.modules["modules.components"] = comp_pkg
        setattr(modules_pkg, "components", comp_pkg)

        comp_py = os.path.join(components_dir, "components.py")
        if os.path.isfile(comp_py):
            comp_mod = importlib.import_module("modules.components.components")
            comp_pkg.components = comp_mod.components
            comp_pkg.register = comp_mod.register
            comp_pkg.make_components = comp_mod.make_components
        else:
            registry: dict = {}

            def _register(name):
                def _decorator(cls):
                    registry[name] = cls
                    return cls

                return _decorator

            comp_pkg.components = registry
            comp_pkg.register = _register
    else:
        comp_pkg = sys.modules["modules.components"]

    if "modules.components.bim_vfi" not in sys.modules:
        bim_pkg = types.ModuleType("modules.components.bim_vfi")
        bim_pkg.__path__ = [bim_dir]
        bim_pkg.__package__ = "modules.components.bim_vfi"
        bim_pkg.__file__ = os.path.join(bim_dir, "__init__.py")
        sys.modules["modules.components.bim_vfi"] = bim_pkg
        setattr(comp_pkg, "bim_vfi", bim_pkg)
    else:
        bim_pkg = sys.modules["modules.components.bim_vfi"]

    if costvol_backend == "torch":
        costvol_shim = types.ModuleType("modules.components.bim_vfi.costvol")
        costvol_shim.__package__ = "modules.components.bim_vfi"
        costvol_shim.costvol_func = _PureTorchCostVolFunc
        costvol_shim._bim_pure_torch_shim = True
        sys.modules["modules.components.bim_vfi.costvol"] = costvol_shim
        setattr(bim_pkg, "costvol", costvol_shim)

    bim_mod = importlib.import_module("modules.components.bim_vfi.bim_vfi")
    backwarp_mod = sys.modules.get("modules.components.bim_vfi.backwarp")
    return bim_mod.BiMVFI, backwarp_mod


def _load_bim_config(repo_dir: str, config_path: Optional[str]) -> tuple[dict, Optional[str]]:
    if config_path:
        abs_cfg = os.path.abspath(config_path)
        if not os.path.isfile(abs_cfg):
            raise FileNotFoundError(f"BiM-VFI `--config` file not found: `{abs_cfg}`.")
        with open(abs_cfg, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"BiM-VFI config YAML must parse to a dict, got {type(data).__name__}: `{abs_cfg}`.")
        return data, abs_cfg

    default_cfg = os.path.join(os.path.abspath(repo_dir), "cfgs", "bim_vfi_benchmark.yaml")
    if os.path.isfile(default_cfg):
        with open(default_cfg, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"BiM-VFI config YAML must parse to a dict, got {type(data).__name__}: `{default_cfg}`.")
        return data, default_cfg
    return {}, None


def _resolve_bim_ckpt_path(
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
                f"No BiM-VFI checkpoint ({', '.join(_PREFERRED_CKPT_NAMES)}) found inside directory `{abs_ckpt}`. "
                "Download `bim_vfi.pth` from official KAIST-VICLab/BiM-VFI and pass `--ckpt_path /path/to/bim_vfi.pth`."
            )
        raise FileNotFoundError(f"BiM-VFI `--ckpt_path` does not exist: `{abs_ckpt}`.")

    candidates: list[str] = []
    cfg_resume = yaml_cfg.get("resume")
    if cfg_resume:
        cand = str(cfg_resume)
        if not os.path.isabs(cand):
            cand = os.path.join(abs_repo, cand)
        candidates.append(os.path.abspath(cand))
    for rel in (
        os.path.join("pretrained", "bim_vfi.pth"),
        os.path.join("checkpoints", "bim_vfi.pth"),
        "bim_vfi.pth",
    ):
        cand = os.path.abspath(os.path.join(abs_repo, rel))
        if cand not in candidates:
            candidates.append(cand)

    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"Could not auto-discover BiM-VFI checkpoint (checked: {candidates}). "
        "Download `bim_vfi.pth` from official KAIST-VICLab/BiM-VFI and pass `--ckpt_path /path/to/bim_vfi.pth`."
    )


def _extract_bim_state_dict(payload, ckpt_path: str) -> dict[str, torch.Tensor]:
    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected checkpoint payload type `{type(payload).__name__}` in `{ckpt_path}`.")

    if "model" in payload and isinstance(payload["model"], dict):
        sd = payload["model"]
    elif "state_dict" in payload and isinstance(payload["state_dict"], dict):
        sd = payload["state_dict"]
    elif payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
        sd = payload
    else:
        raise ValueError(
            f"Could not locate BiM-VFI state_dict in `{ckpt_path}` "
            f"(top-level keys: {sorted(payload.keys())[:10]}). Expected key `'model'` or `'state_dict'`."
        )

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k[len("module.") :] if k.startswith("module.") else k
        cleaned[nk] = v
    return cleaned


class BiMVFIAdapter(ExternalVFIAdapter):
    """
    Adapter for `KAIST-VICLab/BiM-VFI` (CVPR 2025: "BiM-VFI: Bidirectional Motion Field-Guided
    Frame Interpolation for Video with Non-uniform Motions").

    Loads `<repo_dir>/modules/components/bim_vfi/bim_vfi.py:BiMVFI` directly in-process without
    importing `modules/models/base_model.py` (no `wandb`, `pyiqa`, `basicsr`, `stlpips`, `lpips`,
    `ptflops`, `moviepy`, or `cv2` dependency) and with automatic pure-PyTorch `costvol` fallback
    when `cupy` is unavailable. Passes unpadded `[0, 1]` frames so BiM-VFI's own normalization and
    `InputPadder(divisor=2^(pyr_level+1))` execute bit-exact to official evaluation, selects
    resolution-adaptive `pyr_level` (`auto`: 256p->3, 480/720p->5, 1080p->6, 4K->7), and supports
    single-GPU or `torchrun` multi-GPU execution.
    """

    method_name = "bim_vfi"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config",
            type=str,
            default=None,
            help="Optional BiM-VFI YAML config (auto-loads `<repo_dir>/cfgs/bim_vfi_benchmark.yaml` if present).",
        )
        parser.add_argument(
            "--pyr_level",
            type=str,
            default="auto",
            help=(
                "Pyramid levels: `auto` (default, official resolution policy: 3 for <=256p, 5 for 480p/720p, "
                "6 for 1080p, 7 for 4K) or an explicit positive integer (e.g. `5`, `6`, `7`)."
            ),
        )
        parser.add_argument(
            "--feat_channels",
            type=int,
            default=None,
            help="Optional override for `BiMVFI(feat_channels=...)` (defaults to YAML `model.args.feat_channels` or 32).",
        )
        parser.add_argument(
            "--costvol_backend",
            type=str,
            choices=BIM_COSTVOL_BACKENDS,
            default="auto",
            help="Cost-volume backend: `auto` (official CuPy CUDA kernel if working, else exact pure-PyTorch), `cupy`, or `torch`.",
        )

    def _build_infer_compat_config(self, manifest: BenchmarkManifest) -> dict:
        cfg = super()._build_infer_compat_config(manifest)
        cfg["resolved_ckpt_path"] = getattr(self, "_resolved_ckpt_path", None)
        cfg["resolved_ckpt_fp"] = build_path_fingerprint(getattr(self, "_resolved_ckpt_path", None))
        cfg["resolved_config_path"] = getattr(self, "_resolved_config_path", None)
        cfg["resolved_config_fp"] = build_path_fingerprint(getattr(self, "_resolved_config_path", None))
        cfg["resolved_bim_params"] = {
            "pyr_level": getattr(self, "pyr_level_spec", None),
            "feat_channels": getattr(self, "feat_channels", None),
            "costvol_backend": getattr(self, "resolved_costvol_backend", None),
        }
        return cfg

    def setup_model(self) -> None:
        self.model: Optional[torch.nn.Module] = None
        self._resolved_ckpt_path: Optional[str] = None
        self._resolved_config_path: Optional[str] = None
        self._backwarp_cache: Optional[dict] = None
        self.target_device = torch.device(self.args.device)

        yaml_cfg, resolved_cfg_path = _load_bim_config(self.repo_dir, self.args.config)
        self._resolved_config_path = resolved_cfg_path
        self.pyr_level_spec = parse_bim_pyr_level_arg(self.args.pyr_level)

        yaml_model_args = (yaml_cfg.get("model") or {}).get("args") or {}
        raw_fc = (
            self.args.feat_channels
            if self.args.feat_channels is not None
            else yaml_model_args.get("feat_channels", OFFICIAL_BIM_FEAT_CHANNELS)
        )
        self.feat_channels = int(raw_fc)
        if self.feat_channels <= 0:
            raise ValueError(f"`--feat_channels` must be positive, got {self.feat_channels}.")

        if self.args.cli_template is not None:
            if self.args.ckpt_path or yaml_cfg.get("resume"):
                try:
                    self._resolved_ckpt_path = _resolve_bim_ckpt_path(self.args.ckpt_path, self.repo_dir, yaml_cfg)
                except FileNotFoundError:
                    pass
            self.resolved_costvol_backend = "cli_template"
            return

        if self.target_device.type == "cuda":
            torch.cuda.set_device(self.target_device)

        resolved_ckpt_path = _resolve_bim_ckpt_path(self.args.ckpt_path, self.repo_dir, yaml_cfg)
        self._resolved_ckpt_path = resolved_ckpt_path

        resolved_backend, backend_reason = resolve_bim_costvol_backend(
            self.args.costvol_backend,
            self.target_device,
            self.repo_dir,
        )
        self.resolved_costvol_backend = resolved_backend

        BiMVFI, backwarp_mod = _import_bim_repo_modules(self.repo_dir, costvol_backend=resolved_backend)
        if backwarp_mod is not None and isinstance(getattr(backwarp_mod, "objBackwarpcache", None), dict):
            self._backwarp_cache = backwarp_mod.objBackwarpcache

        init_pyr = int(self.pyr_level_spec) if isinstance(self.pyr_level_spec, int) else OFFICIAL_BIM_PYR_LEVEL_INIT
        model = BiMVFI(pyr_level=init_pyr, feat_channels=self.feat_channels)

        ckpt_payload = torch_load_compat(resolved_ckpt_path, map_location="cpu")
        state_dict = _extract_bim_state_dict(ckpt_payload, resolved_ckpt_path)
        model.load_state_dict(state_dict, strict=True)
        del ckpt_payload, state_dict

        model.to(device=self.target_device, dtype=torch.float32).eval()
        model.requires_grad_(False)
        self.model = model

        if self.rank == 0:
            print(
                f"[bim_vfi] Loaded BiM-VFI (ckpt=`{resolved_ckpt_path}`, config=`{resolved_cfg_path or 'builtin'}`, "
                f"pyr_level={self.pyr_level_spec}, feat_channels={self.feat_channels}, "
                f"costvol_backend=`{resolved_backend}` [{backend_reason}], device={self.target_device}).",
                flush=True,
            )

    def _pil_to_tensor_01(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=self.target_device, dtype=torch.float32)

    @staticmethod
    def _tensor_to_pil_01(ten: torch.Tensor) -> Image.Image:
        arr = (
            ten.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0
        ).round().clip(0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr)

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        if self.args.cli_template is not None:
            return interpolate_sequence_via_arbitrary_pair(
                keyframes,
                task.interp_factor,
                lambda a, b, factor: (
                    run_cli_pair_command(
                        self.args.cli_template,
                        a,
                        b,
                        {
                            "repo_dir": self.repo_dir,
                            "ckpt": self._resolved_ckpt_path or self.args.ckpt_path or "",
                            "interp_factor": factor,
                        },
                    ),
                    factor - 1,
                ),
            )

        if self.model is None:
            raise RuntimeError("BiM-VFI model was not initialized.")
        if not keyframes:
            raise ValueError("`keyframes` must be non-empty.")

        # Note: Do NOT pre-pad keyframes externally. Official `BiMVFI.forward` computes `tenMean_` / `tenStd_`
        # on unpadded `[0, 1]` frames first, then pads in normalized space using `InputPadder(divisor=2^(pyr_level+1))`
        # and unpads back to the exact original `(H, W)`.
        width, height = keyframes[0].size
        pyr_level = resolve_bim_pyr_level(self.pyr_level_spec, height=height, width=width)
        kf_tensor_cache = {id(im): self._pil_to_tensor_01(im) for im in keyframes}

        def _get_tensor(im: Image.Image) -> torch.Tensor:
            cached = kf_tensor_cache.get(id(im))
            return cached if cached is not None else self._pil_to_tensor_01(im)

        dev_ctx = torch.cuda.device(self.target_device) if self.target_device.type == "cuda" else contextlib.nullcontext()

        def _interval_fn(img0: Image.Image, img1: Image.Image, factor: int) -> tuple[list[Image.Image], int]:
            i0 = _get_tensor(img0)
            i1 = _get_tensor(img1)
            mids: list[Image.Image] = []
            for m in range(1, factor):
                t_tensor = torch.tensor(
                    [float(m) / float(factor)],
                    dtype=torch.float32,
                    device=self.target_device,
                ).view(1, 1, 1, 1)
                res = self.model(
                    img0=i0,
                    img1=i1,
                    time_step=t_tensor,
                    pyr_level=pyr_level,
                    run_with_gt=False,
                )
                pred = res["imgt_pred"] if isinstance(res, dict) else res
                mids.append(self._tensor_to_pil_01(pred))
            return mids, factor - 1

        try:
            with dev_ctx:
                return interpolate_sequence_via_arbitrary_pair(keyframes, task.interp_factor, _interval_fn)
        finally:
            if self._backwarp_cache is not None and len(self._backwarp_cache) > _BACKWARP_CACHE_MAX_ENTRIES:
                self._backwarp_cache.clear()


if __name__ == "__main__":
    parser = BiMVFIAdapter.build_arg_parser()
    BiMVFIAdapter(parser.parse_args()).run()
