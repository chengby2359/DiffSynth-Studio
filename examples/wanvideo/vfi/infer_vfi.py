import argparse
import json
import math
import os
import sys
from typing import Optional

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core import load_state_dict
from diffsynth.core.data.operators import ImageCropAndResize
from diffsynth.core.loader.file import load_keys_dict
from diffsynth.diffusion.base_pipeline import PipelineUnit
from diffsynth.models.wan_video_vfi import (
    DEFAULT_VFI_FIXED_PROMPT,
    DEFAULT_VFI_NEGATIVE_PROMPT,
    expand_wan_dit_for_vfi,
    load_cached_prompt_context,
    load_vfi_lora_and_patch_embedding,
)
from diffsynth.pipelines.wan_video import (
    ModelConfig,
    WanVideoPipeline,
    WanVideoUnit_PromptEmbedder,
)
from diffsynth.utils.data import save_video


class WanVideoUnit_CachedPromptEmbedder(PipelineUnit):
    """
    Lightweight replacement for `WanVideoUnit_PromptEmbedder` during single-branch (`cfg_scale == 1.0`)
    inference when a pre-cached fixed prompt embedding `.pt` is available, skipping the 9.5GB UMT5 load.
    """

    def __init__(self, cached_context: torch.Tensor):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt", "positive": "positive"},
            input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
            output_params=("context",),
        )
        self.cached_context = cached_context

    def process(self, pipe: WanVideoPipeline, prompt, positive) -> dict:
        return {"context": self.cached_context.to(device=pipe.device, dtype=pipe.torch_dtype)}


def read_video_frames(video_path: str, max_frames: Optional[int] = None) -> tuple[list[Image.Image], float]:
    reader = imageio.get_reader(video_path)
    try:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 16.0))
        frames = []
        for idx, raw in enumerate(reader):
            if max_frames is not None and idx >= max_frames:
                break
            frames.append(Image.fromarray(raw).convert("RGB"))
        return frames, fps
    finally:
        reader.close()


def pad_frames_to_multiple_of_16(frames: list[Image.Image]) -> tuple[list[Image.Image], tuple[int, int, int, int]]:
    w, h = frames[0].size
    pad_h = (16 - (h % 16)) % 16
    pad_w = (16 - (w % 16)) % 16
    if pad_h == 0 and pad_w == 0:
        return frames, (0, 0, 0, 0)

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    padded = []
    for img in frames:
        arr = np.asarray(img)
        arr_pad = np.pad(
            arr,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="reflect",
        )
        padded.append(Image.fromarray(arr_pad))
    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def unpad_frames(frames: list[Image.Image], pads: tuple[int, int, int, int]) -> list[Image.Image]:
    pad_top, pad_bottom, pad_left, pad_right = pads
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return frames
    w, h = frames[0].size
    return [
        img.crop((pad_left, pad_top, w - pad_right, h - pad_bottom))
        for img in frames
    ]


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def _gaussian_kernel_2d(window_size: int = 11, sigma: float = 1.5, channels: int = 3, device="cpu") -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g).unsqueeze(0).unsqueeze(0)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(img1: np.ndarray, img2: np.ndarray, device: str = "cpu") -> float:
    x = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32, device=device)
    y = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32, device=device)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    window = _gaussian_kernel_2d(11, 1.5, channels=3, device=device)
    pad = 5

    mu_x = F.conv2d(x, window, padding=pad, groups=3)
    mu_y = F.conv2d(y, window, padding=pad, groups=3)
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(x * x, window, padding=pad, groups=3) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, window, padding=pad, groups=3) - mu_y_sq
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=3) - mu_xy

    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return float(ssim_map.mean().item())


def evaluate_vfi_predictions(
    pred_frames: list[Image.Image],
    gt_frames: list[Image.Image],
    vfi_stride: int = 4,
    metric_device: str = "cpu",
) -> dict:
    n = min(len(pred_frames), len(gt_frames))
    psnr_all, ssim_all = [], []
    psnr_inter, ssim_inter = [], []
    psnr_key, ssim_key = [], []

    for i in range(n):
        pred_np = np.asarray(pred_frames[i])
        gt_np = np.asarray(gt_frames[i])
        p = compute_psnr(pred_np, gt_np)
        s = compute_ssim(pred_np, gt_np, device=metric_device)
        psnr_all.append(p)
        ssim_all.append(s)
        if i % vfi_stride == 0:
            psnr_key.append(p)
            ssim_key.append(s)
        else:
            psnr_inter.append(p)
            ssim_inter.append(s)

    return {
        "num_evaluated_frames": n,
        "psnr_all": float(np.mean(psnr_all)),
        "ssim_all": float(np.mean(ssim_all)),
        "psnr_interpolated": float(np.mean(psnr_inter)) if psnr_inter else None,
        "ssim_interpolated": float(np.mean(ssim_inter)) if ssim_inter else None,
        "psnr_keyframes": float(np.mean(psnr_key)) if psnr_key else None,
        "ssim_keyframes": float(np.mean(ssim_key)) if ssim_key else None,
    }


def _resolve_cached_prompt_context(args) -> Optional[torch.Tensor]:
    """
    Use pre-cached prompt embedding (skipping 9.5GB UMT5 load) if:
      1) `--cached_prompt_emb_path` is explicitly provided (with `cfg_scale == 1.0`), OR
      2) `cfg_scale == 1.0` and a sibling `fixed_prompt_context.pt` exists next to `--dit_checkpoint`
         or `--lora_checkpoint` whose saved prompt matches `args.prompt`.
    """
    if args.cfg_scale != 1.0:
        if args.cached_prompt_emb_path is not None:
            print("[VFI] Note: `--cfg_scale != 1.0` requires negative prompt encoding; loading UMT5 text encoder.")
        return None

    if args.cached_prompt_emb_path is not None:
        _, ctx = load_cached_prompt_context(args.cached_prompt_emb_path, dtype=torch.bfloat16, device="cpu")
        print(f"[VFI] Loaded cached prompt embedding from `{args.cached_prompt_emb_path}` (skipping UMT5 load).")
        return ctx

    for ckpt_arg in (args.dit_checkpoint, args.lora_checkpoint):
        if ckpt_arg is not None:
            sibling = os.path.join(os.path.dirname(os.path.abspath(ckpt_arg)), "fixed_prompt_context.pt")
            if os.path.isfile(sibling):
                saved_prompt, ctx = load_cached_prompt_context(sibling, dtype=torch.bfloat16, device="cpu")
                if saved_prompt == args.prompt:
                    print(f"[VFI] Auto-detected matching `fixed_prompt_context.pt` at `{sibling}` (skipping UMT5 load).")
                    return ctx
    return None


def build_vfi_pipeline(args) -> WanVideoPipeline:
    vram_kwargs = {}
    if args.low_vram:
        vram_kwargs = {
            "offload_dtype": torch.float8_e4m3fn if args.fp8_offload else torch.bfloat16,
            "offload_device": "cpu",
            "onload_dtype": torch.float8_e4m3fn if args.fp8_offload else torch.bfloat16,
            "onload_device": "cpu",
            "preparing_dtype": torch.float8_e4m3fn if args.fp8_offload else torch.bfloat16,
            "preparing_device": args.device,
            "computation_dtype": torch.bfloat16,
            "computation_device": args.device,
        }

    cached_context = _resolve_cached_prompt_context(args)

    # Check if `dit_checkpoint` can be directly auto-loaded via registered 36-ch model_hash
    direct_36ch_ckpt = False
    if args.dit_checkpoint is not None:
        keys_dict = load_keys_dict(args.dit_checkpoint)
        if "patch_embedding.weight" in keys_dict and list(keys_dict["patch_embedding.weight"])[1] == 36:
            direct_36ch_ckpt = True

    model_configs = []
    if direct_36ch_ckpt:
        model_configs.append(ModelConfig(path=args.dit_checkpoint, **vram_kwargs))
    elif args.base_dit_path is not None:
        model_configs.append(ModelConfig(path=args.base_dit_path, **vram_kwargs))
    else:
        model_configs.append(
            ModelConfig(
                model_id=args.base_model_id,
                origin_file_pattern="diffusion_pytorch_model*.safetensors",
                **vram_kwargs,
            )
        )

    if cached_context is None:
        if args.t5_path is not None:
            model_configs.append(ModelConfig(path=args.t5_path, **vram_kwargs))
        else:
            model_configs.append(
                ModelConfig(
                    model_id=args.base_model_id,
                    origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
                    **vram_kwargs,
                )
            )

    if args.vae_path is not None:
        model_configs.append(ModelConfig(path=args.vae_path, **vram_kwargs))
    else:
        model_configs.append(
            ModelConfig(
                model_id=args.base_model_id,
                origin_file_pattern="Wan2.1_VAE.pth",
                **vram_kwargs,
            )
        )

    if cached_context is not None:
        tokenizer_config = None
    elif args.tokenizer_path is not None:
        tokenizer_config = ModelConfig(path=args.tokenizer_path)
    else:
        tokenizer_config = ModelConfig(model_id=args.base_model_id, origin_file_pattern="google/umt5-xxl/")

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        vram_limit=args.vram_limit,
    )

    if cached_context is not None:
        pipe.units = [
            WanVideoUnit_CachedPromptEmbedder(cached_context)
            if isinstance(u, WanVideoUnit_PromptEmbedder)
            else u
            for u in pipe.units
        ]

    expand_wan_dit_for_vfi(pipe.dit, in_dim=36)

    if args.dit_checkpoint is not None and not direct_36ch_ckpt:
        state_dict = load_state_dict(args.dit_checkpoint, torch_dtype=torch.bfloat16, device="cpu")
        cleaned = {
            (k[len("pipe.dit."):] if k.startswith("pipe.dit.") else k): v
            for k, v in state_dict.items()
        }
        pipe.dit.load_state_dict(cleaned, strict=True)
        print(f"[VFI] Loaded full 36-channel DiT checkpoint from `{args.dit_checkpoint}`.")

    if args.lora_checkpoint is not None:
        load_vfi_lora_and_patch_embedding(
            pipe,
            checkpoint=args.lora_checkpoint,
            alpha=args.lora_alpha,
            in_dim=36,
        )

    return pipe


def run_vfi_inference(
    pipe: WanVideoPipeline,
    low_fps_frames: list[Image.Image],
    args,
) -> list[Image.Image]:
    if args.spatial_mode == "pad":
        proc_frames, pads = pad_frames_to_multiple_of_16(low_fps_frames)
    else:
        cropper = ImageCropAndResize(
            height=args.height,
            width=args.width,
            max_pixels=args.height * args.width,
            height_division_factor=16,
            width_division_factor=16,
        )
        proc_frames = [cropper(f) for f in low_fps_frames]
        pads = (0, 0, 0, 0)

    w_proc, h_proc = proc_frames[0].size
    chunk_size = args.chunk_low_frames

    if chunk_size is None or chunk_size <= 0 or len(proc_frames) <= chunk_size:
        out_frames = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            vfi_video=proc_frames,
            vfi_stride=args.vfi_stride,
            vfi_channel_order=args.vfi_channel_order,
            height=h_proc,
            width=w_proc,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            seed=args.seed,
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
        )
        return unpad_frames(out_frames, pads)

    if chunk_size < 2:
        raise ValueError(f"--chunk_low_frames must be >= 2, got {chunk_size}.")
    step = chunk_size - 1
    merged_frames: list[Image.Image] = []
    start = 0
    chunk_idx = 0
    while start < len(proc_frames) - 1:
        end = min(start + chunk_size, len(proc_frames))
        sub_low = proc_frames[start:end]
        print(f"[VFI] Interpolating chunk {chunk_idx}: low-FPS frames [{start}..{end - 1}] ({len(sub_low)} frames)")
        sub_out = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            vfi_video=sub_low,
            vfi_stride=args.vfi_stride,
            vfi_channel_order=args.vfi_channel_order,
            height=h_proc,
            width=w_proc,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            seed=(args.seed if args.seed is None else args.seed + chunk_idx),
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
        )
        sub_out = unpad_frames(sub_out, pads)
        if chunk_idx == 0:
            merged_frames.extend(sub_out)
        else:
            merged_frames.extend(sub_out[1:])
        if end == len(proc_frames):
            break
        start += step
        chunk_idx += 1

    return merged_frames


def parse_args():
    parser = argparse.ArgumentParser(description="Wan2.1-T2V-1.3B Video Frame Interpolation (VFI) 480p inference & evaluation.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input_video", type=str, help="Path to a low-FPS input video to interpolate.")
    group.add_argument("--gt_video", type=str, help="Path to a high-FPS ground-truth video (subsamples [::vfi_stride] and evaluates PSNR/SSIM).")

    parser.add_argument("--output_path", type=str, default="output_vfi_480p.mp4", help="Output video save path.")
    parser.add_argument("--metrics_output", type=str, default=None, help="Optional JSON file path to save quantitative metrics in --gt_video mode.")
    parser.add_argument("--num_gt_frames", type=int, default=65, help="Max GT frames to load in --gt_video mode (set <=0 to load entire video).")

    # Model & Checkpoint options
    parser.add_argument("--base_model_id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B", help="Base ModelScope/HF model ID.")
    parser.add_argument("--base_dit_path", type=str, default=None, help="Optional local path to base 16-ch DiT safetensors.")
    parser.add_argument("--t5_path", type=str, default=None, help="Optional local path to UMT5 weights.")
    parser.add_argument("--vae_path", type=str, default=None, help="Optional local path to Wan2.1 VAE weights.")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Optional local path to UMT5 tokenizer directory.")
    parser.add_argument("--dit_checkpoint", type=str, default=None, help="Path to full-finetuned 36-channel VFI DiT checkpoint (.safetensors).")
    parser.add_argument("--lora_checkpoint", type=str, default=None, help="Path to VFI LoRA + patch_embedding checkpoint (.safetensors).")
    parser.add_argument("--lora_alpha", type=float, default=1.0, help="LoRA scaling factor.")
    parser.add_argument("--cached_prompt_emb_path", type=str, default=None, help="Optional path to `fixed_prompt_context.pt` to skip loading UMT5 when --cfg_scale=1.0.")

    # Generation & 480p VFI options
    parser.add_argument("--vfi_stride", type=int, default=4, help="Frame interpolation factor (default: 4).")
    parser.add_argument("--vfi_channel_order", choices=["mask_first", "latent_first"], default="latent_first", help="Channel order inside 20-ch `y`: `latent_first` (default, [z_cond(16), mask(4)]) or `mask_first` ([mask(4), z_cond(16)]).")
    parser.add_argument("--chunk_low_frames", type=int, default=17, help="Max low-FPS frames per inference window (default: 17 -> 65 output frames; set 0 to disable chunking).")
    parser.add_argument("--spatial_mode", choices=["resize_crop", "pad"], default="resize_crop", help="`resize_crop` (default): center-crop & resize input to 480p (--height 480 --width 832); `pad`: reflect-pad native resolution to multiple of 16.")
    parser.add_argument("--height", type=int, default=480, help="Target 480p height when --spatial_mode=resize_crop (default: 480).")
    parser.add_argument("--width", type=int, default=832, help="Target 480p width when --spatial_mode=resize_crop (default: 832).")
    parser.add_argument("--prompt", type=str, default=DEFAULT_VFI_FIXED_PROMPT, help="Text prompt (defaults to the fixed VFI prompt used in training).")
    parser.add_argument("--negative_prompt", type=str, default=DEFAULT_VFI_NEGATIVE_PROMPT, help="Negative prompt (used when --cfg_scale > 1.0).")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale (default: 1.0 to match fixed-prompt single-branch training).")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of Euler flow-matching denoising steps.")
    parser.add_argument("--sigma_shift", type=float, default=5.0, help="FlowMatchScheduler shift for Wan (default: 5.0).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--output_fps", type=float, default=None, help="Output video FPS (defaults to input_fps * vfi_stride, or gt_fps in --gt_video mode).")
    parser.add_argument("--replace_keyframes", default=False, action="store_true", help="Optional post-processing: replace keyframe indices (0, stride, ...) with exact input frames.")

    # Device & VRAM management
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--low_vram", default=False, action="store_true", help="Enable layer-level CPU offload for low-VRAM GPUs.")
    parser.add_argument("--fp8_offload", default=False, action="store_true", help="Combine --low_vram with FP8 weight storage.")
    parser.add_argument("--vram_limit", type=float, default=None, help="Optional VRAM budget in GB when --low_vram is enabled.")
    parser.add_argument("--tiled", default=False, action="store_true", help="Enable spatial tiled VAE encode/decode (not required on A100 @ 480p).")
    parser.add_argument("--tile_size_h", type=int, default=30)
    parser.add_argument("--tile_size_w", type=int, default=52)
    parser.add_argument("--tile_stride_h", type=int, default=15)
    parser.add_argument("--tile_stride_w", type=int, default=26)
    return parser.parse_args()


def main():
    args = parse_args()
    pipe = build_vfi_pipeline(args)

    if args.input_video is not None:
        low_fps_frames, in_fps = read_video_frames(args.input_video)
        print(
            f"[VFI] Loaded low-FPS input `{args.input_video}`: {len(low_fps_frames)} frames @ {in_fps:.2f} fps, raw_size={low_fps_frames[0].size}"
        )
        pred_frames = run_vfi_inference(pipe, low_fps_frames, args)
        if args.replace_keyframes:
            if args.spatial_mode == "resize_crop":
                cropper = ImageCropAndResize(
                    height=args.height, width=args.width, max_pixels=args.height * args.width,
                    height_division_factor=16, width_division_factor=16,
                )
                ref_low = [cropper(f) for f in low_fps_frames]
            else:
                ref_low = low_fps_frames
            for k_idx, src_frame in enumerate(ref_low):
                out_idx = k_idx * args.vfi_stride
                if out_idx < len(pred_frames) and src_frame.size == pred_frames[out_idx].size:
                    pred_frames[out_idx] = src_frame

        out_fps = args.output_fps if args.output_fps is not None else in_fps * args.vfi_stride
        os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
        save_video(pred_frames, args.output_path, fps=out_fps, quality=7)
        print(
            f"[VFI] Saved interpolated video ({len(pred_frames)} frames @ {out_fps:.2f} fps, size={pred_frames[0].size}) to `{args.output_path}`."
        )
    else:
        max_f = args.num_gt_frames if args.num_gt_frames and args.num_gt_frames > 0 else None
        gt_frames, gt_fps = read_video_frames(args.gt_video, max_frames=max_f)
        if args.spatial_mode == "resize_crop":
            cropper = ImageCropAndResize(
                height=args.height,
                width=args.width,
                max_pixels=args.height * args.width,
                height_division_factor=16,
                width_division_factor=16,
            )
            gt_frames = [cropper(f) for f in gt_frames]
        valid_gt_len = ((len(gt_frames) - 1) // args.vfi_stride) * args.vfi_stride + 1
        gt_frames = gt_frames[:valid_gt_len]
        low_fps_frames = gt_frames[::args.vfi_stride]

        print(
            f"[VFI] Evaluating on GT `{args.gt_video}`: {len(gt_frames)} GT frames -> {len(low_fps_frames)} low-FPS keyframes, eval_size={gt_frames[0].size}"
        )
        pred_frames = run_vfi_inference(pipe, low_fps_frames, args)
        if args.replace_keyframes:
            for k_idx, src_frame in enumerate(low_fps_frames):
                out_idx = k_idx * args.vfi_stride
                if out_idx < len(pred_frames):
                    pred_frames[out_idx] = src_frame

        metrics = evaluate_vfi_predictions(
            pred_frames, gt_frames, vfi_stride=args.vfi_stride, metric_device=args.device
        )
        print("[VFI] Quantitative Evaluation Results:")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))

        if args.metrics_output is not None:
            os.makedirs(os.path.dirname(os.path.abspath(args.metrics_output)), exist_ok=True)
            with open(args.metrics_output, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)

        out_fps = args.output_fps if args.output_fps is not None else gt_fps
        os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
        save_video(pred_frames, args.output_path, fps=out_fps, quality=7)
        print(
            f"[VFI] Saved reconstructed video ({len(pred_frames)} frames @ {out_fps:.2f} fps, size={pred_frames[0].size}) to `{args.output_path}`."
        )


if __name__ == "__main__":
    main()
