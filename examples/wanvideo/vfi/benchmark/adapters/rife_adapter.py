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
    interpolate_sequence_via_pairwise_2x,
    run_cli_pair_command,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    BenchmarkClipTask,
    pad_frames_for_divisor,
    unpad_frames,
)


class RIFEAdapter(ExternalVFIAdapter):
    """
    Adapter for `hzwer/Practical-RIFE` (and `megvii-research/ECCV2022-RIFE`).
    Supports both arbitrary-timestep RIFE v4.x (`model.inference(I0, I1, timestep=t)`)
    and legacy recursive 2x RIFE v3 (`model.inference(I0, I1)`).
    """

    method_name = "rife"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--scale", type=float, default=1.0, help="RIFE optical-flow pyramid scale (0.5 recommended for 4K).")
        parser.add_argument("--force_recursive_2x", action="store_true", help="Use recursive 2x calls instead of timestep=t.")

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.model = None
            return
        ckpt_dir = self.args.ckpt_path or os.path.join(self.repo_dir, "train_log")
        if os.path.isfile(ckpt_dir):
            ckpt_dir = os.path.dirname(ckpt_dir)
        train_log_sys = os.path.join(self.repo_dir, "train_log")
        if os.path.isdir(train_log_sys) and train_log_sys not in sys.path:
            sys.path.insert(0, train_log_sys)

        try:
            from train_log.RIFE_HDv3 import Model
        except ImportError:
            from model.RIFE import Model

        self.model = Model()
        self.model.load_model(ckpt_dir, -1)
        self.model.eval()
        self.model.device()

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.args.device)

    def _tensor_to_pil(self, ten: torch.Tensor) -> Image.Image:
        arr = (ten.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr)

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

        divisor = max(32, int(round(32.0 / max(self.args.scale, 0.125))))
        padded_kf, pads = pad_frames_for_divisor(keyframes, divisor=divisor)

        if self.args.force_recursive_2x:
            pred_pad, nfe = interpolate_sequence_via_pairwise_2x(
                padded_kf,
                task.interp_factor,
                lambda a, b: (self._tensor_to_pil(self.model.inference(self._pil_to_tensor(a), self._pil_to_tensor(b), scale=self.args.scale)), 1),
            )
            return unpad_frames(pred_pad, pads), nfe

        def _interval_fn(img0: Image.Image, img1: Image.Image, factor: int) -> tuple[list[Image.Image], int]:
            i0 = self._pil_to_tensor(img0)
            i1 = self._pil_to_tensor(img1)
            mids: list[Image.Image] = []
            for m in range(1, factor):
                t_val = float(m) / float(factor)
                try:
                    out = self.model.inference(i0, i1, timestep=t_val, scale=self.args.scale)
                except TypeError:
                    # Fallback for older RIFE versions without `timestep` argument
                    if factor == 2:
                        out = self.model.inference(i0, i1, scale=self.args.scale)
                    else:
                        raise
                mids.append(self._tensor_to_pil(out))
            return mids, factor - 1

        pred_pad, nfe = interpolate_sequence_via_arbitrary_pair(padded_kf, task.interp_factor, _interval_fn)
        return unpad_frames(pred_pad, pads), nfe


if __name__ == "__main__":
    parser = RIFEAdapter.build_arg_parser()
    RIFEAdapter(parser.parse_args()).run()
