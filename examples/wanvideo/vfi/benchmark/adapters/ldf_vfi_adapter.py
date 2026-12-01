from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import torch
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.adapters.base_adapter import ExternalVFIAdapter
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    IMAGE_EXTENSIONS,
    BenchmarkClipTask,
    pad_frames_for_divisor,
    unpad_frames,
)


class LDFVFIAdapter(ExternalVFIAdapter):
    """
    Adapter for `xypeng9903/LDF-VFI` (CVPR 2026: "Towards Holistic Modeling for Video Frame Interpolation
    with Auto-regressive Diffusion Transformers").

    Processes full multi-frame keyframe sequences holistically via skip-concatenate auto-regressive chunks
    and conditional Wan2.1 VAE decoding (`--cond_vae_path`).
    """

    method_name = "ldf_vfi"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--cond_vae_path", type=str, default=None, help="Path to `Wan2.1_VAE_cond_v2.pth`.")
        parser.add_argument("--sample_steps", type=int, default=16, help="Euler ODE steps per chunk (default: 16).")
        parser.add_argument("--chunk_len", type=int, default=20, help="LDF-VFI temporal chunk length (default: 20).")
        parser.add_argument("--sigma_shift", type=float, default=8.0, help="Timestep shift (default: 8.0 in LDF-VFI).")

    def setup_model(self) -> None:
        if self.args.cli_template is not None:
            self.pipeline = None
            return
        try:
            import infer as ldf_infer

            self.pipeline = ldf_infer.build_ldf_vfi_pipeline(
                model_path=self.args.ckpt_path,
                vae_path=self.args.cond_vae_path,
                device=self.args.device,
            )
        except Exception:
            # Fallback to sequence-level CLI invocation if repo entry script differs
            self.pipeline = None

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        padded_kf, pads = pad_frames_for_divisor(keyframes, divisor=16)
        est_chunks = max(1, (task.num_frames + self.args.chunk_len - 1) // self.args.chunk_len)
        est_nfe = est_chunks * self.args.sample_steps

        if self.pipeline is not None:
            pred_pad = self.pipeline(
                low_fps_frames=padded_kf,
                interp_factor=task.interp_factor,
                num_steps=self.args.sample_steps,
                shift=self.args.sigma_shift,
            )
            return unpad_frames(pred_pad, pads), est_nfe

        if not self.args.cli_template:
            raise RuntimeError(
                "LDF-VFI Python entry `infer.build_ldf_vfi_pipeline` was not found; provide `--cli_template` "
                "using `{in_dir}`, `{out_dir}`, `{repo_dir}`, `{ckpt}`, `{vae}`, `{interp_factor}`, `{steps}`."
            )

        with tempfile.TemporaryDirectory(prefix="vfi_ldf_seq_") as tmp_dir:
            in_dir = os.path.join(tmp_dir, "input_low")
            out_dir = os.path.join(tmp_dir, "output_high")
            os.makedirs(in_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)
            for idx, im in enumerate(padded_kf):
                im.convert("RGB").save(os.path.join(in_dir, f"{idx:04d}.png"))

            cmd = self.args.cli_template.format(
                repo_dir=self.repo_dir,
                ckpt=self.args.ckpt_path or "",
                vae=self.args.cond_vae_path or "",
                in_dir=in_dir,
                out_dir=out_dir,
                interp_factor=task.interp_factor,
                steps=self.args.sample_steps,
            )
            subprocess.run(cmd, shell=True, check=True)

            out_files = sorted(
                os.path.join(out_dir, fn)
                for fn in os.listdir(out_dir)
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTENSIONS
            )
            pred_pad = []
            for p in out_files[: task.num_frames]:
                with Image.open(p) as im:
                    pred_pad.append(im.convert("RGB"))
            return unpad_frames(pred_pad, pads), est_nfe


if __name__ == "__main__":
    parser = LDFVFIAdapter.build_arg_parser()
    LDFVFIAdapter(parser.parse_args()).run()
