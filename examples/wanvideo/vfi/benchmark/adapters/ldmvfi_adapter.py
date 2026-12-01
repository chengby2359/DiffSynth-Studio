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
    interpolate_sequence_via_pairwise_2x,
    run_cli_pair_command,
    torch_load_compat,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkClipTask,
    pad_frames_for_divisor,
    unpad_frames,
)


class LDMVFIAdapter(ExternalVFIAdapter):
    """
    Adapter for `danier97/LDMVFI` (AAAI 2024: "LDMVFI: Video Frame Interpolation with Latent Diffusion Models").
    Uses VQ-FIGAN (`f=32`) + MaxViT U-Net DDIM sampling, generalizing to 4x / 8x / 16x via recursive bisection
    (matching LDMVFI Appendix I).
    """

    method_name = "ldmvfi"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config_path",
            type=str,
            default=None,
            help="Path to LDMVFI YAML config (defaults to `configs/ldm/ldmvfi-vqflow-f32-c256-concat_max.yaml`).",
        )
        parser.add_argument("--ddim_steps", type=int, default=200, help="DDIM steps per 2x call (paper default: 200; fast: 20-50).")

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.model = None
            self.sampler = None
            return
        if not self.args.ckpt_path:
            raise ValueError("`LDMVFIAdapter` requires `--ckpt_path` pointing to `ldmvfi-vqflow-f32-c256-concat_max.ckpt`.")

        from omegaconf import OmegaConf
        from ldm.util import instantiate_from_config
        from ldm.models.diffusion.ddim import DDIMSampler

        cfg_path = self.args.config_path or os.path.join(
            self.repo_dir, "configs", "ldm", "ldmvfi-vqflow-f32-c256-concat_max.yaml"
        )
        config = OmegaConf.load(cfg_path)
        pl_sd = torch_load_compat(self.args.ckpt_path, map_location="cpu")
        sd = pl_sd["state_dict"] if "state_dict" in pl_sd else pl_sd
        model = instantiate_from_config(config.model)
        model.load_state_dict(sd, strict=False)
        self.model = model.to(self.args.device).eval()
        self.sampler = DDIMSampler(self.model)

    def _pil_to_m11(self, img: Image.Image) -> torch.Tensor:
        arr = (np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5) - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.args.device)

    def _m11_to_pil(self, ten: torch.Tensor) -> Image.Image:
        arr = (((ten.squeeze(0).clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).detach().cpu().numpy()).round().astype(np.uint8)
        return Image.fromarray(arr)

    @torch.no_grad()
    def _pair_2x(self, img0: Image.Image, img1: Image.Image) -> tuple[Image.Image, int]:
        if self.args.cli_template is not None:
            outs = run_cli_pair_command(
                self.args.cli_template,
                img0,
                img1,
                {"repo_dir": self.repo_dir, "ckpt": self.args.ckpt_path or "", "interp_factor": 2},
            )
            return outs[len(outs) // 2], self.args.ddim_steps

        x0 = self._pil_to_m11(img0)
        x1 = self._pil_to_m11(img1)
        c_prev, phi_prev = self.model.encode_first_stage(x0, return_inter=True)
        c_next, phi_next = self.model.encode_first_stage(x1, return_inter=True)
        cond = {"c_prev": c_prev, "c_next": c_next, "phi_prev": phi_prev, "phi_next": phi_next}
        latent_shape = tuple(c_prev.shape[1:])
        samples, _ = self.sampler.sample(
            S=self.args.ddim_steps,
            conditioning=cond,
            batch_size=1,
            shape=latent_shape,
            verbose=False,
            eta=0.0,
        )
        pred = self.model.decode_first_stage(samples, xc=(x0, x1), phi=(phi_prev, phi_next))
        return self._m11_to_pil(pred), self.args.ddim_steps

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        # LDMVFI f=32 MaxViT requires spatial dimensions divisible by 64
        padded_kf, pads = pad_frames_for_divisor(keyframes, divisor=64)
        pred_pad, total_nfe = interpolate_sequence_via_pairwise_2x(
            padded_kf,
            task.interp_factor,
            self._pair_2x,
        )
        return unpad_frames(pred_pad, pads), total_nfe


if __name__ == "__main__":
    parser = LDMVFIAdapter.build_arg_parser()
    LDMVFIAdapter(parser.parse_args()).run()
