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
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkClipTask,
    pad_frames_for_divisor,
    unpad_frames,
)


class EDENAdapter(ExternalVFIAdapter):
    """
    Adapter for `bbldCVer/EDEN` (CVPR 2025: "EDEN: Enhanced Diffusion for High-quality Large-motion
    Video Frame Interpolation").

    Following LDF-VFI (CVPR 2026, Sec. 4.2), EDEN performs 2-step diffusion for 2x interpolation,
    and generalizes to 4x / 8x / 16x via recursive bisection (`interpolate_sequence_via_pairwise_2x`),
    accumulating exact diffusion NFE (`2 * (N_key - 1) * (R - 1)`).

    Supports:
      1. In-process Python model execution (loads EDEN weights once on GPU for accurate steady-state speed).
      2. Official CLI fallback (`--use_official_cli` or custom `--cli_template` invoking `inference.py`).
    """

    method_name = "eden"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--denoise_steps", type=int, default=2, help="EDEN diffusion steps per 2x call (default: 2).")
        parser.add_argument(
            "--use_official_cli",
            action="store_true",
            help="Invoke `python inference.py --frame_0_path ... --frame_1_path ...` per pair instead of in-process import.",
        )

    def setup_model(self) -> None:
        if self.args.use_official_cli and self.args.cli_template is None:
            script = os.path.join(self.repo_dir, "inference.py")
            self.args.cli_template = (
                f'"{sys.executable}" "{script}" '
                '--frame_0_path "{frame0}" --frame_1_path "{frame1}" --interpolated_results_dir "{out_dir}"'
            )

        if self.args.cli_template is not None:
            self.eden_runner = None
            return

        # Attempt in-process EDEN pipeline initialization from `bbldCVer/EDEN`
        ckpt_dir = self.args.ckpt_path or os.path.join(self.repo_dir, "checkpoints")
        try:
            import inference as eden_infer

            if hasattr(eden_infer, "EDENPipeline"):
                self.eden_runner = eden_infer.EDENPipeline(ckpt_dir=ckpt_dir, device=self.args.device)
            elif hasattr(eden_infer, "load_model"):
                self.eden_runner = eden_infer.load_model(ckpt_dir, device=self.args.device)
            else:
                raise AttributeError("`inference.py` does not expose `EDENPipeline` or `load_model`; pass `--use_official_cli`.")
        except Exception as e:
            raise RuntimeError(
                f"In-process EDEN import failed ({e}). Either run inside EDEN's Conda env or pass `--use_official_cli`."
            ) from e

    def _pil_to_tensor_01(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.args.device)

    def _tensor_to_pil_01(self, ten: torch.Tensor) -> Image.Image:
        arr = (ten.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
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
            mid = outs[len(outs) // 2]
            return mid, self.args.denoise_steps

        i0 = self._pil_to_tensor_01(img0)
        i1 = self._pil_to_tensor_01(img1)
        if callable(self.eden_runner):
            pred = self.eden_runner(i0, i1, num_steps=self.args.denoise_steps)
        else:
            pred = self.eden_runner.interpolate(i0, i1, num_steps=self.args.denoise_steps)
        if isinstance(pred, Image.Image):
            return pred.convert("RGB"), self.args.denoise_steps
        return self._tensor_to_pil_01(pred), self.args.denoise_steps

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        padded_kf, pads = pad_frames_for_divisor(keyframes, divisor=32)
        pred_pad, total_nfe = interpolate_sequence_via_pairwise_2x(
            padded_kf,
            task.interp_factor,
            self._pair_2x,
        )
        return unpad_frames(pred_pad, pads), total_nfe


if __name__ == "__main__":
    parser = EDENAdapter.build_arg_parser()
    EDENAdapter(parser.parse_args()).run()
