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


class BiMVFIAdapter(ExternalVFIAdapter):
    """
    Adapter for `KAIST-VICLab/BiM-VFI` (CVPR 2025: Bidirectional Motion Field-Guided Frame Interpolation).
    """

    method_name = "bim_vfi"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--pyr_level", type=int, default=3, help="Pyramid levels (3 for 480p/720p, 4 for 1080p, 5 for 4K).")

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.model = None
            return
        if not self.args.ckpt_path:
            raise ValueError("`BiMVFIAdapter` requires `--ckpt_path` pointing to BiM-VFI `.pth` weights.")

        from modules.components.bim_vfi import BiMVFI

        self.model = BiMVFI(pyr_level=self.args.pyr_level)
        ckpt = torch_load_compat(self.args.ckpt_path, map_location="cpu")
        sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to(self.args.device).eval()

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
                    factor - 1,
                ),
            )

        divisor = 2 ** (self.args.pyr_level + 2)
        padded_kf, pads = pad_frames_for_divisor(keyframes, divisor=max(32, divisor))

        def _interval_fn(img0: Image.Image, img1: Image.Image, factor: int) -> tuple[list[Image.Image], int]:
            i0 = self._pil_to_tensor(img0)
            i1 = self._pil_to_tensor(img1)
            mids: list[Image.Image] = []
            for m in range(1, factor):
                t_tensor = torch.tensor([float(m) / float(factor)], dtype=torch.float32, device=self.args.device).view(1, 1, 1, 1)
                res = self.model(img0=i0, img1=i1, time_step=t_tensor, pyr_level=self.args.pyr_level)
                pred = res["imgt_pred"] if isinstance(res, dict) else res
                mids.append(self._tensor_to_pil(pred))
            return mids, factor - 1

        pred_pad, nfe = interpolate_sequence_via_arbitrary_pair(padded_kf, task.interp_factor, _interval_fn)
        return unpad_frames(pred_pad, pads), nfe


if __name__ == "__main__":
    parser = BiMVFIAdapter.build_arg_parser()
    BiMVFIAdapter(parser.parse_args()).run()
