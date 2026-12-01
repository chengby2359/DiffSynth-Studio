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

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.model = None
            return
        if not self.args.ckpt_path:
            raise ValueError("`GIMMVFIAdapter` requires `--ckpt_path` (e.g. `gimmvfi_r_arb.pt` or `gimmvfi_f_arb.pt`).")

        from omegaconf import OmegaConf
        from models import create_model

        cfg_path = self.args.config_path or os.path.join(self.repo_dir, "configs", "gimmvfi", "gimmvfi_r_arb.yaml")
        cfg = OmegaConf.load(cfg_path)
        model, _ = create_model(cfg.arch)
        ckpt = torch_load_compat(self.args.ckpt_path, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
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
