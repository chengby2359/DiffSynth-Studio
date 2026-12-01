from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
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
    pad_frames_for_divisor,
    unpad_frames,
)


class GIMMVFIAdapter(ExternalVFIAdapter):
    """
    Adapter for `GSeanCDAT/GIMM-VFI` (NeurIPS 2024: Generalizable Implicit Motion Modeling for VFI).
    Supports continuous arbitrary-timestep interpolation across adjacent keyframe pairs.
    """

    method_name = "gimm_vfi"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config_path",
            type=str,
            default=None,
            help="Path to GIMM-VFI YAML config (e.g. `configs/gimmvfi/gimmvfi_r_arb.yaml`).",
        )
        parser.add_argument("--ds_factor", type=float, default=1.0, help="Motion encoder downsample factor (0.5 for 4K).")

    @staticmethod
    def _resolve_existing_weight(raw_path: str, search_dirs: list[str]) -> str:
        if os.path.isfile(raw_path):
            return raw_path
        bname = os.path.basename(raw_path)
        for base in search_dirs:
            for cand in (os.path.join(base, raw_path), os.path.join(base, bname)):
                if os.path.isfile(cand):
                    return os.path.abspath(cand)
        return raw_path

    @staticmethod
    def _resolve_cfg_weight_paths(node, search_dirs: list[str]) -> None:
        """
        Rewrite missing relative `.pt`/`.pth`/`.ckpt` paths inside GIMM-VFI YAML configs
        (e.g. `pretrained_ckpt/raft-things.pth` or `flowformer_sintel.pth`) to existing files
        under `ckpt_dir` or `repo_dir`.
        """
        from omegaconf import DictConfig, ListConfig

        if isinstance(node, DictConfig):
            for key in list(node.keys()):
                val = node[key]
                if isinstance(val, (DictConfig, ListConfig)):
                    GIMMVFIAdapter._resolve_cfg_weight_paths(val, search_dirs)
                elif isinstance(val, str) and val.lower().endswith((".pt", ".pth", ".ckpt", ".safetensors")):
                    resolved = GIMMVFIAdapter._resolve_existing_weight(val, search_dirs)
                    if resolved != val:
                        node[key] = resolved
        elif isinstance(node, ListConfig):
            for item in node:
                if isinstance(item, (DictConfig, ListConfig)):
                    GIMMVFIAdapter._resolve_cfg_weight_paths(item, search_dirs)

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.model = None
            return
        if not self.args.ckpt_path:
            raise ValueError("`GIMMVFIAdapter` requires `--ckpt_path` (e.g. `gimmvfi_r_arb.pt` or `gimmvfi_f_arb.pt`).")

        # Official `GSeanCDAT/GIMM-VFI` puts `models/` under `<repo_dir>/src/models/`.
        src_dir = os.path.join(self.repo_dir, "src")
        if os.path.isdir(src_dir):
            if src_dir in sys.path:
                sys.path.remove(src_dir)
            sys.path.insert(0, src_dir)

        # Clear any previously cached implicit namespace packages `models`/`utils` (e.g. DiffSynth-Studio/models/)
        for pkg_name in ("models", "utils"):
            existing_mod = sys.modules.get(pkg_name)
            if existing_mod is not None and getattr(existing_mod, "__file__", None) is None:
                del sys.modules[pkg_name]

        from omegaconf import OmegaConf
        from models import create_model

        cfg_path = self.args.config_path or os.path.join(self.repo_dir, "configs", "gimmvfi", "gimmvfi_r_arb.yaml")
        try:
            from utils.config import augment_defaults, load_config

            cfg = augment_defaults(load_config(cfg_path))
        except ImportError:
            cfg = OmegaConf.load(cfg_path)

        ckpt_dir = os.path.dirname(os.path.abspath(self.args.ckpt_path))
        search_dirs = [ckpt_dir, self.repo_dir, os.path.join(self.repo_dir, "pretrained_ckpt")]
        self._resolve_cfg_weight_paths(cfg, search_dirs=search_dirs)

        arch_cfg = cfg.arch if hasattr(cfg, "arch") else cfg
        # `GIMM-VFI` hardcodes relative paths like `pretrained_ckpt/raft-things.pth` or
        # `pretrained_ckpt/flowformer_sintel.pth` inside `initialize_RAFT()` / `initialize_Flowformer()`.
        # Also `FlowFormer`'s `twins_svt_large(pretrained=True)` triggers a `timm` download even though
        # `flowformer_sintel.pth` + `gimmvfi_f_arb*.pt` immediately overwrite 100% of weights.
        orig_torch_load = torch.load
        timm_mod = None
        orig_timm_create = None
        try:
            import timm as _timm

            timm_mod = _timm
            orig_timm_create = _timm.create_model
        except ImportError:
            pass

        def _redirect_torch_load(f, *args, **kwargs):
            if isinstance(f, str) and not os.path.isfile(f):
                f = self._resolve_existing_weight(f, search_dirs)
            return orig_torch_load(f, *args, **kwargs)

        def _offline_timm_create(*args, **kwargs):
            kwargs["pretrained"] = False
            return orig_timm_create(*args, **kwargs)

        torch.load = _redirect_torch_load
        if timm_mod is not None and orig_timm_create is not None:
            timm_mod.create_model = _offline_timm_create
        try:
            created = create_model(arch_cfg)
        finally:
            torch.load = orig_torch_load
            if timm_mod is not None and orig_timm_create is not None:
                timm_mod.create_model = orig_timm_create
        model = created[0] if isinstance(created, tuple) else created

        ckpt = torch_load_compat(self.args.ckpt_path, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        self.model = model.to(self.args.device).eval()

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.args.device)

    def _tensor_to_pil(self, ten: torch.Tensor) -> Image.Image:
        arr = (ten.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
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
                        {"repo_dir": self.repo_dir, "ckpt": self.args.ckpt_path or "", "interp_factor": factor},
                    ),
                    1,
                ),
            )

        padded_kf, pads = pad_frames_for_divisor(keyframes, divisor=32)

        def _interval_fn(img0: Image.Image, img1: Image.Image, factor: int) -> tuple[list[Image.Image], int]:
            i0 = self._pil_to_tensor(img0)
            i1 = self._pil_to_tensor(img1)
            xs = torch.stack([i0, i1], dim=2)  # (1, 3, 2, H, W)
            coord_inputs = [
                (
                    self.model.sample_coord_input(
                        1,
                        i0.shape[-2:],
                        [float(m) / float(factor)],
                        device=xs.device,
                        upsample_ratio=self.args.ds_factor,
                    ),
                    None,
                )
                for m in range(1, factor)
            ]
            timesteps = [float(m) / float(factor) * torch.ones(1, device=xs.device) for m in range(1, factor)]
            all_outputs = self.model(xs, coord_inputs, t=timesteps, ds_factor=self.args.ds_factor)
            mids = [self._tensor_to_pil(out_t) for out_t in all_outputs["imgt_pred"]]
            return mids, 1

        pred_pad, nfe = interpolate_sequence_via_arbitrary_pair(padded_kf, task.interp_factor, _interval_fn)
        return unpad_frames(pred_pad, pads), nfe


if __name__ == "__main__":
    parser = GIMMVFIAdapter.build_arg_parser()
    GIMMVFIAdapter(parser.parse_args()).run()
