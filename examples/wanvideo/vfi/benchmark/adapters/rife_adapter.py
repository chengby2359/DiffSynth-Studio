from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
import types
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.adapters.base_adapter import (
    ExternalVFIAdapter,
    interpolate_sequence_via_arbitrary_pair,
    interpolate_sequence_via_pairwise_2x,
    run_cli_pair_command,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkClipTask,
    pad_frames_for_divisor,
    unpad_frames,
)


def _resolve_rife_ckpt_dir(repo_dir: str, ckpt_path: Optional[str]) -> str:
    raw = os.path.abspath(ckpt_path or os.path.join(repo_dir, "train_log"))
    ckpt_dir = os.path.dirname(raw) if os.path.isfile(raw) else raw
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(
            f"RIFE checkpoint directory not found: `{ckpt_dir}`. "
            "Download a Practical-RIFE v4.x model package and place its `*.py` files and `flownet.pkl` in `train_log/`."
        )
    has_direct = os.path.isfile(os.path.join(ckpt_dir, "RIFE_HDv3.py")) or os.path.isfile(
        os.path.join(ckpt_dir, "flownet.pkl")
    )
    nested = os.path.join(ckpt_dir, "train_log")
    if not has_direct and os.path.isdir(nested):
        if os.path.isfile(os.path.join(nested, "RIFE_HDv3.py")) or os.path.isfile(os.path.join(nested, "flownet.pkl")):
            ckpt_dir = nested
    return ckpt_dir


def _import_rife_model_class(repo_dir: str, ckpt_dir: str):
    """
    Import `Model` from a Practical-RIFE weight directory (`RIFE_HDv3.py`, `IFNet_HDv3.py`, `flownet.pkl`),
    supporting arbitrary `--ckpt_path` directory names outside `<repo_dir>/train_log` while keeping
    `<repo_dir>/model/warplayer.py` resolvable via `from model.warplayer import warp`.
    """
    abs_repo = os.path.abspath(repo_dir)
    abs_ckpt = os.path.abspath(ckpt_dir)

    # Keep `ckpt_dir` on sys.path (for bare `from IFNet_HDv3 import *`), with `repo_dir` first for `model.warplayer`.
    for path_entry in (abs_ckpt, abs_repo):
        if path_entry in sys.path:
            sys.path.remove(path_entry)
        sys.path.insert(0, path_entry)

    # Clear stale cached `model` module if it was imported from outside `repo_dir`.
    existing_model_pkg = sys.modules.get("model")
    if existing_model_pkg is not None:
        mod_file = getattr(existing_model_pkg, "__file__", None) or ""
        mod_paths = list(getattr(existing_model_pkg, "__path__", []) or [])
        in_repo = (mod_file and os.path.abspath(mod_file).startswith(abs_repo)) or any(
            os.path.abspath(p).startswith(abs_repo) for p in mod_paths
        )
        if not in_repo:
            for k in [k for k in sys.modules if k == "model" or k.startswith("model.")]:
                del sys.modules[k]

    rife_hdv3_py = os.path.join(abs_ckpt, "RIFE_HDv3.py")
    if os.path.isfile(rife_hdv3_py):
        # Bind synthetic `train_log` package to `abs_ckpt` so `from train_log.IFNet_HDv3 import *` works
        # even when `--ckpt_path` is stored outside `<repo_dir>/train_log` or under a custom folder name.
        for k in [k for k in sys.modules if k == "train_log" or k.startswith("train_log.")]:
            del sys.modules[k]
        pkg = types.ModuleType("train_log")
        pkg.__path__ = [abs_ckpt]
        pkg.__package__ = "train_log"
        sys.modules["train_log"] = pkg
        mod = importlib.import_module("train_log.RIFE_HDv3")
        return mod.Model

    try:
        from model.RIFE import Model

        return Model
    except ImportError as exc:
        raise FileNotFoundError(
            f"Could not find `RIFE_HDv3.py` in `{abs_ckpt}` (nor `model/RIFE.py` in `{abs_repo}`). "
            "Practical-RIFE ships `RIFE_HDv3.py`, `IFNet_HDv3.py`, and `flownet.pkl` inside each downloaded model zip; "
            "extract them into `--ckpt_path` (e.g. `<repo_dir>/train_log`)."
        ) from exc


class RIFEAdapter(ExternalVFIAdapter):
    """
    Adapter for `hzwer/Practical-RIFE` (and `megvii-research/ECCV2022-RIFE`).
    Supports both arbitrary-timestep RIFE v4.x (`model.inference(I0, I1, timestep=t, scale=s)`)
    and legacy recursive 2x RIFE v3 (`model.inference(I0, I1, scale=s)`).
    """

    method_name = "rife"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--scale",
            type=float,
            default=1.0,
            help="RIFE optical-flow pyramid scale (official values: 0.25, 0.5, 1.0, 2.0, 4.0; 0.5 recommended for 4K).",
        )
        parser.add_argument("--force_recursive_2x", action="store_true", help="Use recursive 2x calls instead of timestep=t.")

    def _detect_inference_signature(self) -> None:
        try:
            self.model_version = float(getattr(self.model, "version", 0.0))
        except (TypeError, ValueError):
            self.model_version = 0.0

        sig = inspect.signature(self.model.inference)
        params = list(sig.parameters.values())
        param_names = [p.name for p in params]
        self._has_scale_arg = "scale" in param_names

        if "timestep" in param_names:
            self._time_kwarg: Optional[str] = "timestep"
            self._supports_arbitrary_t = True
        elif "ratio" in param_names:
            self._time_kwarg = "ratio"
            self._supports_arbitrary_t = True
        elif self.model_version >= 3.9 and len(params) >= 3:
            self._time_kwarg = "__positional__"
            self._supports_arbitrary_t = True
        else:
            self._time_kwarg = None
            self._supports_arbitrary_t = False

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.model = None
            return
        if self.args.scale <= 0:
            raise ValueError(f"`--scale` must be positive, got {self.args.scale}.")
        if self.args.scale not in (0.25, 0.5, 1.0, 2.0, 4.0):
            print(
                f"[rife] Warning: `--scale={self.args.scale}` is outside official Practical-RIFE set "
                "[0.25, 0.5, 1.0, 2.0, 4.0]."
            )

        ckpt_dir = _resolve_rife_ckpt_dir(self.repo_dir, self.args.ckpt_path)
        flownet_pkl = os.path.join(ckpt_dir, "flownet.pkl")
        if not os.path.isfile(flownet_pkl):
            raise FileNotFoundError(
                f"Missing `flownet.pkl` inside `{ckpt_dir}`. "
                "Please download a Practical-RIFE weight archive and place `*.py` + `flownet.pkl` in that directory."
            )

        ModelCls = _import_rife_model_class(self.repo_dir, ckpt_dir)
        self.model = ModelCls()

        # Practical-RIFE's `load_model()` calls raw `torch.load(...)` without `map_location` or `weights_only=False`.
        # Redirect temporarily so PyTorch 2.6+ and non-cuda:0 / CPU `--device` targets load cleanly without cuda:0 spikes.
        orig_torch_load = torch.load

        def _compat_cpu_load(f, *args, **kwargs):
            if len(args) >= 1:
                args = ("cpu",) + args[1:]
                kwargs.pop("map_location", None)
            else:
                kwargs["map_location"] = "cpu"
            if "weights_only" not in kwargs:
                try:
                    return orig_torch_load(f, *args, weights_only=False, **kwargs)
                except TypeError:
                    return orig_torch_load(f, *args, **kwargs)
            return orig_torch_load(f, *args, **kwargs)

        torch.load = _compat_cpu_load
        try:
            self.model.load_model(ckpt_dir, -1)
        finally:
            torch.load = orig_torch_load

        target_device = torch.device(self.args.device)
        moved_any = False
        for attr in vars(self.model).values():
            if isinstance(attr, nn.Module):
                attr.to(device=target_device)
                attr.eval()
                attr.requires_grad_(False)
                moved_any = True
        if isinstance(self.model, nn.Module):
            self.model.to(device=target_device)
            self.model.eval()
            self.model.requires_grad_(False)
            moved_any = True
        if not moved_any and hasattr(self.model, "device"):
            self.model.device()
        if hasattr(self.model, "eval"):
            self.model.eval()

        self._detect_inference_signature()
        mode_str = "recursive_2x" if (self.args.force_recursive_2x or not self._supports_arbitrary_t) else "arbitrary_t"
        print(
            f"[rife] Loaded Practical-RIFE (version={self.model_version}, mode={mode_str}, "
            f"scale={self.args.scale}, device={target_device}) from `{ckpt_dir}`."
        )

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.args.device)

    def _tensor_to_pil(self, ten: torch.Tensor) -> Image.Image:
        arr = (ten.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr)

    def _infer_midpoint(self, i0: torch.Tensor, i1: torch.Tensor) -> torch.Tensor:
        if self._has_scale_arg:
            return self.model.inference(i0, i1, scale=self.args.scale)
        return self.model.inference(i0, i1)

    def _infer_timestep(self, i0: torch.Tensor, i1: torch.Tensor, t_val: float) -> torch.Tensor:
        if self._time_kwarg == "__positional__":
            if self._has_scale_arg:
                return self.model.inference(i0, i1, t_val, self.args.scale)
            return self.model.inference(i0, i1, t_val)
        kwargs = {self._time_kwarg: t_val}
        if self._has_scale_arg:
            kwargs["scale"] = self.args.scale
        return self.model.inference(i0, i1, **kwargs)

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        if self.args.cli_template is not None:
            return interpolate_sequence_via_pairwise_2x(
                keyframes,
                task.interp_factor,
                lambda a, b: (
                    run_cli_pair_command(
                        self.args.cli_template,
                        a,
                        b,
                        {"repo_dir": self.repo_dir, "ckpt": self.args.ckpt_path or "", "interp_factor": 2},
                    )[0],
                    1,
                ),
            )

        # Match official `Practical-RIFE/inference_video.py`: `tmp = max(128, int(128 / scale))`.
        # RIFE v4.25/v4.26 uses 5 flow blocks (`scale_list=[16, 8, 4, 2, 1]/scale`), which requires 128-divisibility
        # (32-divisibility leaves 480x832 unpadded and crashes inside the 1/16 pyramid block).
        divisor = max(128, int(round(128.0 / max(self.args.scale, 0.125))))
        padded_kf, pads = pad_frames_for_divisor(keyframes, divisor=divisor)
        kf_tensor_cache = {id(im): self._pil_to_tensor(im) for im in padded_kf}

        def _get_tensor(im: Image.Image) -> torch.Tensor:
            cached = kf_tensor_cache.get(id(im))
            return cached if cached is not None else self._pil_to_tensor(im)

        use_recursive_2x = self.args.force_recursive_2x or not self._supports_arbitrary_t
        if use_recursive_2x:
            pred_pad, nfe = interpolate_sequence_via_pairwise_2x(
                padded_kf,
                task.interp_factor,
                lambda a, b: (self._tensor_to_pil(self._infer_midpoint(_get_tensor(a), _get_tensor(b))), 1),
            )
            return unpad_frames(pred_pad, pads), nfe

        def _interval_fn(img0: Image.Image, img1: Image.Image, factor: int) -> tuple[list[Image.Image], int]:
            i0 = _get_tensor(img0)
            i1 = _get_tensor(img1)
            mids: list[Image.Image] = []
            for m in range(1, factor):
                t_val = float(m) / float(factor)
                out = self._infer_timestep(i0, i1, t_val)
                mids.append(self._tensor_to_pil(out))
            return mids, factor - 1

        pred_pad, nfe = interpolate_sequence_via_arbitrary_pair(padded_kf, task.interp_factor, _interval_fn)
        return unpad_frames(pred_pad, pads), nfe


if __name__ == "__main__":
    parser = RIFEAdapter.build_arg_parser()
    RIFEAdapter(parser.parse_args()).run()
