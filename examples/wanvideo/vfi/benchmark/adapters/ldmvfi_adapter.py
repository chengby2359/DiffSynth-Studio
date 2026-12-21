from __future__ import annotations

import argparse
import os
import random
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
    BenchmarkManifest,
    build_path_fingerprint,
)


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LDMVFIAdapter(ExternalVFIAdapter):
    """
    Adapter for `danier97/LDMVFI` (AAAI 2024: "LDMVFI: Video Frame Interpolation with Latent Diffusion Models").
    Uses VQ-FIGAN (`f=32`) + MaxViT U-Net DDIM sampling, generalizing to 4x / 8x / 16x via recursive bisection
    (matching LDMVFI Appendix I).

    Note: `VQFlowNet` decoder depends on `cupy_module/dsepconv.py` (`cupy`). Run inference inside an isolated
    LDMVFI Conda environment (with `cupy`, `taming-transformers`, `omegaconf`), then switch back to
    `diffsynth-studio` for unified offline evaluation via `evaluate_benchmark.py --offline`.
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
        parser.add_argument(
            "--ddim_steps",
            type=int,
            default=200,
            help="DDIM steps per 2x call (official default: 200; fast: 20-50).",
        )
        parser.add_argument(
            "--ddim_eta",
            type=float,
            default=1.0,
            help="DDIM eta per 2x call (aligned with official `evaluate.py` default: 1.0; deterministic: 0.0).",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=0,
            help="Base random seed reset per clip for reproducible DDIM sampling across ranks and resumes.",
        )

    def _resolve_config_path(self) -> str:
        return os.path.abspath(
            self.args.config_path
            or os.path.join(self.repo_dir, "configs", "ldm", "ldmvfi-vqflow-f32-c256-concat_max.yaml")
        )

    def _build_infer_compat_config(self, manifest: BenchmarkManifest) -> dict:
        cfg = super()._build_infer_compat_config(manifest)
        cfg_path = self._resolve_config_path()
        cfg["resolved_config_path"] = cfg_path
        cfg["resolved_config_fp"] = build_path_fingerprint(cfg_path)
        return cfg

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.model = None
            self.sampler = None
            return
        if not self.args.ckpt_path:
            raise ValueError("`LDMVFIAdapter` requires `--ckpt_path` pointing to `ldmvfi-vqflow-f32-c256-concat_max.ckpt`.")

        if torch.cuda.is_available() and str(self.args.device).startswith("cuda"):
            torch.cuda.set_device(torch.device(self.args.device))

        from omegaconf import OmegaConf
        from ldm.util import instantiate_from_config
        from ldm.models.diffusion.ddim import DDIMSampler

        cfg_path = self._resolve_config_path()
        config = OmegaConf.load(cfg_path)
        pl_sd = torch_load_compat(self.args.ckpt_path, map_location="cpu")
        sd = pl_sd["state_dict"] if "state_dict" in pl_sd else pl_sd
        model = instantiate_from_config(config.model)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print(
                f"[ldmvfi] Checkpoint loaded with {len(missing)} missing and {len(unexpected)} unexpected keys.",
                flush=True,
            )
        self.model = model.to(self.args.device).eval()
        self.sampler = DDIMSampler(self.model)

    def _reset_first_stage_pad_state(self) -> None:
        """
        Work around `VQFlowNetInterface.encode()` never clearing `h_padded` / `w_padded` / `pad_h` / `pad_w`
        when a subsequent frame is already divisible by `min_side` (512, or 256 for `h0 <= 256`).
        """
        fs = getattr(self.model, "first_stage_model", None)
        if fs is None:
            return
        for attr, val in (("h_padded", False), ("w_padded", False), ("pad_h", 0), ("pad_w", 0)):
            if hasattr(fs, attr):
                setattr(fs, attr, val)

    def _pil_to_m11(self, img: Image.Image) -> torch.Tensor:
        arr = (np.asarray(img.convert("RGB"), dtype=np.float32) / 127.5) - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.args.device)

    def _m11_to_pil(self, ten: torch.Tensor) -> Image.Image:
        arr = (
            (((ten.squeeze(0).clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).detach().cpu().numpy())
            .round()
            .astype(np.uint8)
        )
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
        self._reset_first_stage_pad_state()

        # Align strictly with official `evaluate.py` / `ldm/data/testsets.py` / `interpolate_yuv.py`.
        with self.model.ema_scope():
            xc = {"prev_frame": x0, "next_frame": x1}
            c, phi_prev_list, phi_next_list = self.model.get_learned_conditioning(xc)
            latent_shape = (self.model.channels, c.shape[2], c.shape[3])
            samples, _ = self.sampler.sample(
                S=self.args.ddim_steps,
                conditioning=c,
                batch_size=c.shape[0],
                shape=latent_shape,
                verbose=False,
                eta=self.args.ddim_eta,
            )
            pred = self.model.decode_first_stage(samples, xc, phi_prev_list, phi_next_list)
            pred = torch.clamp(pred, min=-1.0, max=1.0)
        return self._m11_to_pil(pred), self.args.ddim_steps

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        _set_deterministic_seed(int(self.args.seed))
        # `VQFlowNetInterface.encode()` performs internal reflect padding to `min_side=512` (256 if h<=256)
        # and unpads in `decode()`, so no external pre-padding is needed here.
        return interpolate_sequence_via_pairwise_2x(
            keyframes,
            task.interp_factor,
            self._pair_2x,
        )


if __name__ == "__main__":
    parser = LDMVFIAdapter.build_arg_parser()
    LDMVFIAdapter(parser.parse_args()).run()
