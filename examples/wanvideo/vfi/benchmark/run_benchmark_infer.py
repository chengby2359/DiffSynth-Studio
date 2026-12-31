import argparse
import datetime
import json
import os
import sys
import traceback
from typing import Optional

os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

import imageio
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core.loader.file import load_keys_dict
from diffsynth.models.wan_video_vfi import (
    DEFAULT_VFI_FIXED_PROMPT,
    DEFAULT_VFI_NEGATIVE_PROMPT,
    VFI_ALL_SUPPORTED_IN_DIMS,
    VFI_COND_MODES,
    VFI_PRE_INTERP_MODES,
    VFI_RIFEPreInterpolator,
    VFI_STRIDE_POLICIES,
    VFI_SUPPORTED_IN_DIMS,
    VFI_TOKEN_ATTN_MODES,
    discover_local_wan_asset,
    expand_wan_dit_for_vfi,
    is_vfi_asymmetric_token_mode,
    is_vfi_token_cond_mode,
    load_cached_prompt_context,
    load_vfi_lora_and_patch_embedding,
    resolve_vfi_cond_config,
    resolve_vfi_rife_ckpt_paths,
    resolve_wan_vfi_exec_stride,
    validate_vfi_vae_compatibility,
)
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from examples.wanvideo.vfi.benchmark.efficiency_profiler import (
    TaskEfficiencyProfiler,
    measure_task_tflops_once,
    query_device_memory_gib,
    reset_device_peak_memory,
    save_efficiency_summary,
    sync_and_perf_counter,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    CLIP_META_FILENAME,
    CLIP_META_VERSION,
    SPATIAL_PROTOCOLS,
    BenchmarkClipTask,
    BenchmarkManifest,
    build_path_fingerprint,
    clip_prediction_dir,
    compute_infer_config_hash,
    enable_offline_environment,
    extract_input_keyframes,
    format_spatial_target_size,
    has_complete_clip_outputs,
    is_first_window_manifest,
    is_offline_mode,
    load_persisted_clip_efficiency_records,
    load_task_input_and_gt_frames,
    pad_frames_for_divisor,
    prepare_fresh_overwrite_dir,
    resolve_tri_state_bool,
    save_clip_outputs,
    save_input_low_video_if_needed,
    should_allow_legacy_unmarked_clips,
    unpad_frames,
    validate_skip_existing_run_meta,
    write_json_atomic,
)
from examples.wanvideo.vfi.infer_vfi import (
    WanVideoUnit_CachedPromptEmbedder,
    build_side_by_side_frames,
)
from examples.wanvideo.vfi.video_io import write_video_frames_mp4_silent

NATIVE_METHODS = ("wan_vfi", "wan_vae_oracle", "wan2.2_vae_oracle", "wan_fun_inp", "linear", "nearest")


def init_distributed(args) -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
        # Pure CPU-side `barrier` / `all_gather_object` only: use `gloo` to avoid NCCL's 480s watchdog abort.
        backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=datetime.timedelta(hours=12),
            )
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


# ======================================================================================
# Zero-Parameter Mathematical Anchors (`linear` & `nearest`)
# ======================================================================================
def interpolate_naive_sequence(
    keyframes: list[Image.Image],
    keyframe_positions: list[int],
    num_frames: int,
    mode: str = "linear",
) -> list[Image.Image]:
    if len(keyframes) != len(keyframe_positions):
        raise ValueError("`keyframes` length must match `keyframe_positions` length.")
    out: list[Optional[Image.Image]] = [None] * num_frames
    for k_img, pos in zip(keyframes, keyframe_positions):
        out[pos] = k_img.convert("RGB")

    for seg_i in range(len(keyframe_positions) - 1):
        p0 = keyframe_positions[seg_i]
        p1 = keyframe_positions[seg_i + 1]
        arr0 = np.asarray(keyframes[seg_i].convert("RGB"), dtype=np.float32)
        arr1 = np.asarray(keyframes[seg_i + 1].convert("RGB"), dtype=np.float32)
        span = float(p1 - p0)
        for t in range(p0 + 1, p1):
            alpha = float(t - p0) / span
            if mode == "nearest":
                chosen = keyframes[seg_i] if alpha < 0.5 else keyframes[seg_i + 1]
                out[t] = chosen.convert("RGB")
            elif mode == "linear":
                blended = np.clip(np.round((1.0 - alpha) * arr0 + alpha * arr1), 0, 255).astype(np.uint8)
                out[t] = Image.fromarray(blended)
            else:
                raise ValueError(f"Unsupported naive mode `{mode}`.")
    return [f for f in out if f is not None]


# ======================================================================================
# Pipeline Builders (100% Offline-Ready)
# ======================================================================================
def _build_vram_kwargs(args) -> dict:
    if not args.low_vram:
        return {}
    storage_dtype = torch.float8_e4m3fn if args.fp8_offload else torch.bfloat16
    return {
        "offload_dtype": storage_dtype,
        "offload_device": "cpu",
        "onload_dtype": storage_dtype,
        "onload_device": "cpu",
        "preparing_dtype": storage_dtype,
        "preparing_device": args.device,
        "computation_dtype": torch.bfloat16,
        "computation_device": args.device,
    }


def resolve_vfi_prompt_cache_path(args) -> Optional[str]:
    """
    Resolve the effective `fixed_prompt_context.pt` path used under `cfg_scale == 1.0`
    (explicit `--cached_prompt_emb_path` or auto-discovered sibling next to the checkpoint).
    """
    if float(getattr(args, "cfg_scale", 1.0)) != 1.0:
        return None
    explicit = getattr(args, "cached_prompt_emb_path", None)
    if explicit is not None:
        return os.path.abspath(str(explicit))

    prompt_str = getattr(args, "prompt", None)
    for ckpt_arg in (getattr(args, "dit_checkpoint", None), getattr(args, "lora_checkpoint", None)):
        if ckpt_arg:
            sibling = os.path.join(os.path.dirname(os.path.abspath(ckpt_arg)), "fixed_prompt_context.pt")
            if os.path.isfile(sibling):
                try:
                    saved_prompt, _ = load_cached_prompt_context(sibling, dtype=torch.bfloat16, device="cpu")
                except Exception:
                    continue
                if saved_prompt == prompt_str:
                    return sibling
    return None


def _resolve_vfi_prompt_cache(args, rank: int = 0) -> Optional[torch.Tensor]:
    cache_path = resolve_vfi_prompt_cache_path(args)
    if cache_path is None:
        return None
    if getattr(args, "cached_prompt_emb_path", None) is not None:
        if not os.path.isfile(cache_path):
            raise FileNotFoundError(f"`--cached_prompt_emb_path` not found: `{cache_path}`")
        _, ctx = load_cached_prompt_context(cache_path, dtype=torch.bfloat16, device="cpu")
        return ctx
    if os.path.isfile(cache_path):
        _, ctx = load_cached_prompt_context(cache_path, dtype=torch.bfloat16, device="cpu")
        if rank == 0:
            print(f"[BenchInfer] Reusing `fixed_prompt_context.pt` at `{cache_path}` (skipping UMT5).")
        return ctx
    return None


def apply_resolved_wan_vfi_config(args) -> dict:
    resolved = resolve_vfi_cond_config(
        dit_checkpoint=getattr(args, "dit_checkpoint", None),
        lora_checkpoint=getattr(args, "lora_checkpoint", None),
        vfi_cond_mode=getattr(args, "vfi_cond_mode", "auto"),
        vfi_pre_interp_mode=getattr(args, "vfi_pre_interp_mode", "auto"),
        vfi_use_mask=getattr(args, "vfi_use_mask", None),
        vfi_channel_order=getattr(args, "vfi_channel_order", "auto"),
        base_dit_path=getattr(args, "base_dit_path", None),
        base_model_id=getattr(args, "base_model_id", None),
        vae_path=getattr(args, "vae_path", None),
        vfi_token_attn_mode=getattr(args, "vfi_token_attn_mode", "auto"),
    )
    args.vfi_base_in_dim = resolved["base_in_dim"]
    args.vfi_in_dim = resolved["in_dim"]
    args.vfi_use_mask = resolved["vfi_use_mask"]
    args.vfi_cond_mode = resolved["vfi_cond_mode"]
    args.vfi_pre_interp_mode = resolved["vfi_pre_interp_mode"]
    args.vfi_channel_order = resolved["vfi_channel_order"]
    args.vfi_token_attn_mode = resolved["vfi_token_attn_mode"]
    explicit_trained_stride = getattr(args, "vfi_trained_stride", None)
    if explicit_trained_stride is not None:
        args.vfi_trained_stride = int(explicit_trained_stride)
        args.vfi_trained_strides = [int(explicit_trained_stride)]
    else:
        resolved_strides = list(resolved.get("vfi_trained_strides") or [int(resolved.get("vfi_stride", 4))])
        args.vfi_trained_strides = [int(s) for s in resolved_strides]
        args.vfi_trained_stride = int(args.vfi_trained_strides[0])
    args.vfi_spatial_divisor = resolved["spatial_divisor"]
    args.vfi_default_base_model_id = resolved["default_base_model_id"]
    args.vfi_default_vae_filename = resolved["default_vae_filename"]
    return resolved


def build_wan_vfi_pipeline(args, rank: int = 0) -> WanVideoPipeline:
    if not hasattr(args, "vfi_in_dim"):
        apply_resolved_wan_vfi_config(args)
    vram_kwargs = _build_vram_kwargs(args)
    cached_ctx = _resolve_vfi_prompt_cache(args, rank=rank)
    offline = is_offline_mode(args.offline)
    base_in_dim = int(getattr(args, "vfi_base_in_dim", 16))
    default_base_model_id = getattr(args, "vfi_default_base_model_id", "Wan-AI/Wan2.1-T2V-1.3B")
    default_vae_filename = getattr(args, "vfi_default_vae_filename", "Wan2.1_VAE.pth")
    effective_base_model_id = (
        default_base_model_id
        if (args.base_model_id == "Wan-AI/Wan2.1-T2V-1.3B" and base_in_dim == 48)
        else args.base_model_id
    )

    direct_vfi_ckpt = False
    if args.dit_checkpoint is not None:
        keys_dict = load_keys_dict(args.dit_checkpoint)
        if (
            "patch_embedding.weight" in keys_dict
            and int(list(keys_dict["patch_embedding.weight"])[1]) in VFI_ALL_SUPPORTED_IN_DIMS
        ):
            direct_vfi_ckpt = True

    cfgs = []
    if direct_vfi_ckpt:
        cfgs.append(ModelConfig(path=args.dit_checkpoint, **vram_kwargs))
    else:
        effective_base_dit = args.base_dit_path or discover_local_wan_asset("base_dit", base_in_dim=base_in_dim)
        if effective_base_dit is not None:
            cfgs.append(ModelConfig(path=effective_base_dit, **vram_kwargs))
        else:
            if offline:
                raise ValueError(
                    f"Offline `wan_vfi` requires `--dit_checkpoint` ({VFI_ALL_SUPPORTED_IN_DIMS}ch) or `--base_dit_path`."
                )
            cfgs.append(
                ModelConfig(
                    model_id=effective_base_model_id,
                    origin_file_pattern="diffusion_pytorch_model*.safetensors",
                    **vram_kwargs,
                )
            )

    if cached_ctx is None:
        effective_t5 = args.t5_path or discover_local_wan_asset("t5", base_in_dim=base_in_dim)
        if effective_t5 is not None:
            cfgs.append(ModelConfig(path=effective_t5, **vram_kwargs))
        else:
            if offline:
                raise ValueError(
                    "Offline `wan_vfi` without `fixed_prompt_context.pt` (or with `--cfg_scale != 1.0`) requires `--t5_path`."
                )
            cfgs.append(
                ModelConfig(
                    model_id=effective_base_model_id,
                    origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
                    **vram_kwargs,
                )
            )

    effective_vae = args.vae_path or discover_local_wan_asset("vae", base_in_dim=base_in_dim)
    if effective_vae is not None:
        if rank == 0 and args.vae_path is None:
            print(f"[BenchInfer] Auto-selected local VAE for {args.vfi_in_dim}ch VFI (z_dim={base_in_dim}): `{effective_vae}`")
        cfgs.append(ModelConfig(path=effective_vae, **vram_kwargs))
    else:
        if offline:
            raise ValueError(
                f"Offline `wan_vfi` ({args.vfi_in_dim}ch, z_dim={base_in_dim}) requires `--vae_path` pointing to local `{default_vae_filename}` / `.safetensors`."
            )
        cfgs.append(
            ModelConfig(
                model_id=effective_base_model_id,
                origin_file_pattern=default_vae_filename,
                **vram_kwargs,
            )
        )

    if cached_ctx is not None:
        tok_cfg = None
    else:
        effective_tok = args.tokenizer_path or discover_local_wan_asset("tokenizer", base_in_dim=base_in_dim)
        if effective_tok is not None:
            tok_cfg = ModelConfig(path=effective_tok)
        else:
            if offline:
                raise ValueError("Offline `wan_vfi` without prompt cache requires `--tokenizer_path`.")
            tok_cfg = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=cfgs,
        tokenizer_config=tok_cfg,
        vram_limit=args.vram_limit,
    )
    validate_vfi_vae_compatibility(pipe.vae, expected_base_in_dim=base_in_dim, vfi_in_dim=args.vfi_in_dim)

    if cached_ctx is not None:
        pipe.units = [
            WanVideoUnit_CachedPromptEmbedder(cached_ctx)
            if u.__class__.__name__ == "WanVideoUnit_PromptEmbedder"
            else u
            for u in pipe.units
        ]
    expand_wan_dit_for_vfi(
        pipe.dit,
        in_dim=args.vfi_in_dim,
        base_in_dim=base_in_dim,
        vfi_cond_mode=args.vfi_cond_mode,
    )
    if args.dit_checkpoint is not None and not direct_vfi_ckpt:
        from diffsynth.core import load_state_dict

        state_dict = load_state_dict(args.dit_checkpoint, torch_dtype=torch.bfloat16, device="cpu")
        cleaned = {
            (k[len("pipe.dit.") :] if k.startswith("pipe.dit.") else k): v
            for k, v in state_dict.items()
        }
        pipe.dit.load_state_dict(cleaned, strict=True)

    if args.lora_checkpoint is not None:
        load_vfi_lora_and_patch_embedding(
            pipe,
            checkpoint=args.lora_checkpoint,
            alpha=args.lora_alpha,
            in_dim=args.vfi_in_dim,
            vfi_cond_mode=args.vfi_cond_mode,
            verbose=(1 if rank == 0 else 0),
        )

    if args.vfi_cond_mode == "pre_interp" and args.vfi_pre_interp_mode == "rife":
        pipe.vfi_rife_interpolator = VFI_RIFEPreInterpolator(
            repo_dir=getattr(args, "vfi_rife_repo_dir", None),
            ckpt_path=getattr(args, "vfi_rife_ckpt_path", None),
            scale=getattr(args, "vfi_rife_scale", 1.0),
        )
    else:
        pipe.vfi_rife_interpolator = None
    if pipe.dit is not None:
        pipe.dit.eval()
    return pipe


def build_wan_vae_oracle_pipeline(args, rank: int = 0) -> WanVideoPipeline:
    vram_kwargs = _build_vram_kwargs(args)
    offline = is_offline_mode(args.offline)
    is_wan22 = args.method == "wan2.2_vae_oracle"
    oracle_base_in_dim = 48 if is_wan22 else 16
    default_vae_filename = "Wan2.2_VAE.pth" if is_wan22 else "Wan2.1_VAE.pth"
    default_model_id = "Wan-AI/Wan2.2-TI2V-5B" if is_wan22 else args.base_model_id

    effective_vae = args.vae_path or discover_local_wan_asset("vae", base_in_dim=oracle_base_in_dim)
    if effective_vae is not None:
        if rank == 0 and args.vae_path is None:
            print(f"[BenchInfer] Auto-selected local VAE for `{args.method}`: `{effective_vae}`")
        vae_cfg = ModelConfig(path=effective_vae, **vram_kwargs)
    else:
        if offline:
            raise ValueError(
                f"Offline `{args.method}` requires `--vae_path` pointing to local `{default_vae_filename}` / `.safetensors`."
            )
        vae_cfg = ModelConfig(model_id=default_model_id, origin_file_pattern=default_vae_filename, **vram_kwargs)

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=[vae_cfg],
        tokenizer_config=None,
        vram_limit=args.vram_limit,
    )
    if is_wan22 and pipe.vae is not None and int(getattr(pipe.vae, "z_dim", 16)) != 48:
        raise ValueError(
            f"`wan2.2_vae_oracle` requires Wan2.2 VAE (`WanVideoVAE38`, z_dim=48), but loaded z_dim={pipe.vae.z_dim}."
        )
    return pipe


def build_wan_fun_inp_pipeline(args) -> WanVideoPipeline:
    vram_kwargs = _build_vram_kwargs(args)
    offline = is_offline_mode(args.offline)
    inp_model_id = args.inp_model_id
    cfgs = []

    if args.base_dit_path is not None:
        cfgs.append(ModelConfig(path=args.base_dit_path, **vram_kwargs))
    else:
        if offline:
            raise ValueError("Offline `wan_fun_inp` requires `--base_dit_path` pointing to local InP/FLF2V DiT weights.")
        cfgs.append(ModelConfig(model_id=inp_model_id, origin_file_pattern="diffusion_pytorch_model*.safetensors", **vram_kwargs))

    if args.t5_path is not None:
        cfgs.append(ModelConfig(path=args.t5_path, **vram_kwargs))
    else:
        if offline:
            raise ValueError("Offline `wan_fun_inp` requires `--t5_path`.")
        cfgs.append(ModelConfig(model_id=inp_model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", **vram_kwargs))

    if args.vae_path is not None:
        cfgs.append(ModelConfig(path=args.vae_path, **vram_kwargs))
    else:
        if offline:
            raise ValueError("Offline `wan_fun_inp` requires `--vae_path`.")
        cfgs.append(ModelConfig(model_id=inp_model_id, origin_file_pattern="Wan2.1_VAE.pth", **vram_kwargs))

    if args.clip_path is not None:
        cfgs.append(ModelConfig(path=args.clip_path, **vram_kwargs))
    else:
        if offline:
            raise ValueError("Offline `wan_fun_inp` requires `--clip_path` (models_clip_open-clip-xlm-roberta-large-vit-huge-14).")
        cfgs.append(
            ModelConfig(
                model_id=inp_model_id,
                origin_file_pattern="models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
                **vram_kwargs,
            )
        )

    if args.tokenizer_path is not None:
        tok_cfg = ModelConfig(path=args.tokenizer_path)
    else:
        if offline:
            raise ValueError("Offline `wan_fun_inp` requires `--tokenizer_path`.")
        tok_cfg = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")

    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=cfgs,
        tokenizer_config=tok_cfg,
        vram_limit=args.vram_limit,
    )


# ======================================================================================
# Per-Clip Execution Logic Across Native Methods
# ======================================================================================
def _run_wan_vfi_on_padded(
    pipe: WanVideoPipeline,
    padded_keyframes: list[Image.Image],
    interp_factor: int,
    args,
    show_progress: bool,
) -> tuple[list[Image.Image], int, dict]:
    w_proc, h_proc = padded_keyframes[0].size
    pbar = tqdm if show_progress else (lambda x: x)
    chunk_size = args.chunk_low_frames
    cfg_mult = 2 if args.cfg_scale != 1.0 else 1
    vfi_cond_mode = getattr(args, "vfi_cond_mode", "repeat")
    vfi_pre_interp_mode = getattr(args, "vfi_pre_interp_mode", "linear")
    vfi_use_mask = getattr(args, "vfi_use_mask", True)
    vfi_token_attn_mode = getattr(args, "vfi_token_attn_mode", None)
    vfi_use_kv_cache = bool(not getattr(args, "disable_vfi_kv_cache", False))
    rife_interp = getattr(pipe, "vfi_rife_interpolator", None)
    stride_spec = resolve_wan_vfi_exec_stride(
        target_stride=interp_factor,
        trained_stride=int(getattr(args, "vfi_trained_stride", 4) or 4),
        trained_strides=getattr(args, "vfi_trained_strides", None),
        policy=str(getattr(args, "vfi_stride_policy", "auto") or "auto"),
    )
    exec_stride = int(stride_spec["exec_stride"])
    subsample = int(stride_spec["subsample"])

    vfi_token_extra_kwargs = {}
    if is_vfi_asymmetric_token_mode(vfi_cond_mode, vfi_token_attn_mode):
        vfi_token_extra_kwargs["vfi_token_attn_mode"] = "asymmetric"
        vfi_token_extra_kwargs["vfi_use_kv_cache"] = vfi_use_kv_cache

    if chunk_size is None or chunk_size <= 0 or len(padded_keyframes) <= chunk_size:
        stage_stats: dict = {}
        out_frames = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            vfi_video=padded_keyframes,
            vfi_stride=exec_stride,
            vfi_channel_order=args.vfi_channel_order,
            vfi_cond_mode=vfi_cond_mode,
            vfi_pre_interp_mode=vfi_pre_interp_mode,
            vfi_use_mask=vfi_use_mask,
            vfi_rife_interpolator=rife_interp,
            height=h_proc,
            width=w_proc,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            seed=args.seed,
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
            progress_bar_cmd=pbar,
            timing_stats=stage_stats,
            **vfi_token_extra_kwargs,
        )
        if subsample > 1:
            out_frames = out_frames[::subsample]
        nfe = int(args.num_inference_steps * cfg_mult)
        return out_frames, nfe, stage_stats

    step = chunk_size - 1
    merged: list[Image.Image] = []
    agg_stage = {"encoder_s": 0.0, "dit_s": 0.0, "decoder_s": 0.0}
    agg_prefill_s = 0.0
    agg_denoise_s = 0.0
    has_prefill_stats = False
    agg_vram_max: dict[str, float] = {}
    total_nfe = 0
    start = 0
    chunk_idx = 0
    while start < len(padded_keyframes) - 1:
        end = min(start + chunk_size, len(padded_keyframes))
        sub_low = padded_keyframes[start:end]
        sub_stats: dict = {}
        sub_out = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            vfi_video=sub_low,
            vfi_stride=exec_stride,
            vfi_channel_order=args.vfi_channel_order,
            vfi_cond_mode=vfi_cond_mode,
            vfi_pre_interp_mode=vfi_pre_interp_mode,
            vfi_use_mask=vfi_use_mask,
            vfi_rife_interpolator=rife_interp,
            height=h_proc,
            width=w_proc,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            seed=(args.seed if args.seed is None else args.seed + chunk_idx),
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
            progress_bar_cmd=pbar,
            timing_stats=sub_stats,
            **vfi_token_extra_kwargs,
        )
        if subsample > 1:
            sub_out = sub_out[::subsample]
        for k in ("encoder_s", "dit_s", "decoder_s"):
            agg_stage[k] += float(sub_stats.get(k, 0.0))
        if sub_stats.get("vfi_cond_prefill_s") is not None:
            has_prefill_stats = True
            agg_prefill_s += float(sub_stats["vfi_cond_prefill_s"])
            agg_denoise_s += float(
                sub_stats.get(
                    "dit_denoise_s",
                    max(0.0, float(sub_stats.get("dit_s", 0.0)) - float(sub_stats["vfi_cond_prefill_s"])),
                )
            )
        for vk in (
            "vram_alloc_post_prefill_gib",
            "vram_alloc_post_cache_free_gib",
            "vram_peak_post_prefill_gib",
            "vram_peak_post_denoise_gib",
            "vram_peak_post_decode_gib",
        ):
            if sub_stats.get(vk) is not None:
                val = float(sub_stats[vk])
                agg_vram_max[vk] = max(agg_vram_max.get(vk, val), val)
        total_nfe += int(args.num_inference_steps * cfg_mult)
        if chunk_idx == 0:
            merged.extend(sub_out)
        else:
            merged.extend(sub_out[1:])
        if end == len(padded_keyframes):
            break
        start += step
        chunk_idx += 1

    total_steps = max(1, (chunk_idx + 1) * args.num_inference_steps)
    agg_stage["dit_per_step_s"] = agg_stage["dit_s"] / total_steps
    if has_prefill_stats:
        agg_stage["vfi_cond_prefill_s"] = agg_prefill_s
        agg_stage["dit_denoise_s"] = agg_denoise_s
        agg_stage["dit_denoise_per_step_s"] = agg_denoise_s / total_steps
    agg_stage.update(agg_vram_max)
    return merged, total_nfe, agg_stage


@torch.no_grad()
def _run_wan_vae_oracle_on_padded(
    pipe: WanVideoPipeline,
    padded_gt_frames: list[Image.Image],
    args,
) -> tuple[list[Image.Image], int, dict]:
    orig_len = len(padded_gt_frames)
    rem = (orig_len - 1) % 4
    if rem != 0:
        pad_tail = 4 - rem
        work_frames = padded_gt_frames + [padded_gt_frames[-1]] * pad_tail
    else:
        work_frames = padded_gt_frames

    pipe.load_models_to_device(["vae"])
    t0 = sync_and_perf_counter(pipe.device)
    pixel = pipe.preprocess_video(work_frames)
    z = pipe.vae.encode(
        pixel,
        device=pipe.device,
        tiled=args.tiled,
        tile_size=(args.tile_size_h, args.tile_size_w),
        tile_stride=(args.tile_stride_h, args.tile_stride_w),
    ).to(dtype=pipe.torch_dtype, device=pipe.device)
    t1 = sync_and_perf_counter(pipe.device)
    rec = pipe.vae.decode(
        z,
        device=pipe.device,
        tiled=args.tiled,
        tile_size=(args.tile_size_h, args.tile_size_w),
        tile_stride=(args.tile_stride_h, args.tile_stride_w),
    )
    out_frames = pipe.vae_output_to_video(rec)[:orig_len]
    t2 = sync_and_perf_counter(pipe.device)
    stage = {
        "encoder_s": float(t1 - t0),
        "dit_s": 0.0,
        "dit_per_step_s": 0.0,
        "decoder_s": float(t2 - t1),
    }
    return out_frames, 0, stage


def _run_wan_fun_inp_on_padded(
    pipe: WanVideoPipeline,
    padded_keyframes: list[Image.Image],
    interp_factor: int,
    args,
    show_progress: bool,
) -> tuple[list[Image.Image], int, dict]:
    """
    Evaluate `Wan2.1-Fun-1.3B-InP` / `Wan2.1-FLF2V` across adjacent keyframe pairs:
      - Wan 3D VAE requires `gen_len % 4 == 1`.
      - When `interp_factor % 4 == 0` (4x -> 5f, 8x -> 9f, 16x -> 17f), generates exact `interp_factor + 1` frames per pair.
      - When `interp_factor == 2` (3f), generates `5` frames (4x) and uniformly samples `[0, 2, 4]` (following ArbInterp Sec. 4.3).
    """
    w_proc, h_proc = padded_keyframes[0].size
    pbar = tqdm if show_progress else (lambda x: x)
    cfg_mult = 2 if args.cfg_scale != 1.0 else 1

    if interp_factor % 4 == 0:
        gen_len = interp_factor + 1
        subsample_stride = 1
    elif interp_factor == 2:
        gen_len = 5
        subsample_stride = 2
    else:
        mult = ((interp_factor + 3) // 4) * 4
        gen_len = mult + 1
        subsample_stride = 0

    merged: list[Image.Image] = []
    total_nfe = 0
    for seg_i in range(len(padded_keyframes) - 1):
        img0 = padded_keyframes[seg_i]
        img1 = padded_keyframes[seg_i + 1]
        sub_out = pipe(
            prompt=args.inp_prompt,
            negative_prompt=args.negative_prompt,
            input_image=img0,
            end_image=img1,
            height=h_proc,
            width=w_proc,
            num_frames=gen_len,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            seed=(args.seed if args.seed is None else args.seed + seg_i),
            tiled=args.tiled,
            tile_size=(args.tile_size_h, args.tile_size_w),
            tile_stride=(args.tile_stride_h, args.tile_stride_w),
            progress_bar_cmd=pbar,
        )
        total_nfe += int(args.num_inference_steps * cfg_mult)
        if subsample_stride == 1:
            seg_frames = sub_out
        elif subsample_stride > 1:
            seg_frames = sub_out[::subsample_stride]
        else:
            indices = np.round(np.linspace(0, len(sub_out) - 1, interp_factor + 1)).astype(int).tolist()
            seg_frames = [sub_out[k] for k in indices]

        if seg_i == 0:
            merged.extend(seg_frames)
        else:
            merged.extend(seg_frames[1:])
    return merged, total_nfe, {}


def execute_single_clip_method(
    pipe: Optional[WanVideoPipeline],
    eval_gt_frames: Optional[list[Image.Image]],
    task: BenchmarkClipTask,
    args,
    show_progress: bool,
    keyframes: Optional[list[Image.Image]] = None,
) -> tuple[list[Image.Image], int, dict]:
    eff_keyframes = (
        keyframes
        if keyframes is not None
        else (extract_input_keyframes(eval_gt_frames, task.keyframe_positions) if eval_gt_frames is not None else None)
    )
    if args.method in ("linear", "nearest"):
        if eff_keyframes is None:
            raise ValueError(f"`{args.method}` requires input keyframes.")
        preds = interpolate_naive_sequence(
            keyframes=eff_keyframes,
            keyframe_positions=task.keyframe_positions,
            num_frames=task.num_frames,
            mode=args.method,
        )
        return preds, 0, {}

    spatial_divisor = int(getattr(pipe, "height_division_factor", 16)) if pipe is not None else 16

    if args.method in ("wan_vae_oracle", "wan2.2_vae_oracle"):
        if eval_gt_frames is None:
            raise ValueError(f"`{args.method}` requires ground-truth frames (not available in `low_fps_input` mode).")
        padded_gt, pads = pad_frames_for_divisor(eval_gt_frames, divisor=spatial_divisor)
        pred_pad, nfe, stage = _run_wan_vae_oracle_on_padded(pipe, padded_gt, args)
        return unpad_frames(pred_pad, pads), nfe, stage

    if eff_keyframes is None:
        raise ValueError(f"`{args.method}` requires input keyframes.")
    padded_kf, pads = pad_frames_for_divisor(eff_keyframes, divisor=spatial_divisor)

    if args.method == "wan_vfi":
        pred_pad, nfe, stage = _run_wan_vfi_on_padded(
            pipe=pipe,
            padded_keyframes=padded_kf,
            interp_factor=task.interp_factor,
            args=args,
            show_progress=show_progress,
        )
    elif args.method == "wan_fun_inp":
        pred_pad, nfe, stage = _run_wan_fun_inp_on_padded(
            pipe=pipe,
            padded_keyframes=padded_kf,
            interp_factor=task.interp_factor,
            args=args,
            show_progress=show_progress,
        )
    else:
        raise ValueError(f"Unknown method `{args.method}`.")

    pred_frames = unpad_frames(pred_pad, pads)
    if args.replace_keyframes:
        for k_img, pos in zip(eff_keyframes, task.keyframe_positions):
            if pos < len(pred_frames):
                pred_frames[pos] = k_img
    return pred_frames, nfe, stage


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run native VFI methods & baselines on a standardized public benchmark manifest."
    )
    parser.add_argument("--manifest", type=str, required=True, help="Path to benchmark manifest JSON.")
    parser.add_argument("--output_dir", type=str, required=True, help="Canonical method output root directory.")
    parser.add_argument("--method", choices=NATIVE_METHODS, default="wan_vfi")
    parser.add_argument(
        "--method_tag",
        type=str,
        default=None,
        help="Human-readable tag recorded in `run_meta.json` (defaults to `--method` + checkpoint tag).",
    )
    parser.add_argument("--spatial_protocol", choices=SPATIAL_PROTOCOLS, default="resize_crop_480p")
    parser.add_argument("--height", type=int, default=480, help="Height for `resize_crop_480p` (e.g. 480 or 448).")
    parser.add_argument("--width", type=int, default=832, help="Width for `resize_crop_480p` (default: 832).")
    parser.add_argument("--offline", action="store_true", help="Enforce 100%% pure-offline mode (zero network access).")

    # Checkpoints & local model paths
    parser.add_argument("--base_model_id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B")
    parser.add_argument("--inp_model_id", type=str, default="PAI/Wan2.1-Fun-1.3B-InP")
    parser.add_argument("--dit_checkpoint", type=str, default=None)
    parser.add_argument("--lora_checkpoint", type=str, default=None)
    parser.add_argument("--lora_alpha", type=float, default=1.0)
    parser.add_argument("--base_dit_path", type=str, default=None)
    parser.add_argument("--t5_path", type=str, default=None)
    parser.add_argument("--vae_path", type=str, default=None)
    parser.add_argument("--clip_path", type=str, default=None)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--cached_prompt_emb_path", type=str, default=None)

    # Sampling & chunking options
    parser.add_argument("--vfi_channel_order", choices=["auto", "mask_first", "latent_first"], default="auto")
    parser.add_argument("--vfi_cond_mode", choices=["auto", *VFI_COND_MODES], default="auto")
    parser.add_argument("--vfi_pre_interp_mode", choices=["auto", *VFI_PRE_INTERP_MODES], default="auto")
    parser.add_argument(
        "--vfi_token_attn_mode",
        choices=["auto", *VFI_TOKEN_ATTN_MODES],
        default="auto",
        help="Attention topology for `framewise_token`: `auto` (default), `bidirectional`, or `asymmetric`.",
    )
    parser.add_argument(
        "--disable_vfi_kv_cache",
        action="store_true",
        default=False,
        help="Disable inference Condition KV-Cache when running `framewise_token` with `asymmetric` attention.",
    )
    mask_group = parser.add_mutually_exclusive_group()
    mask_group.add_argument("--vfi_use_mask", dest="vfi_use_mask", action="store_true", default=None)
    mask_group.add_argument("--no_vfi_mask", dest="vfi_use_mask", action="store_false")
    parser.add_argument("--vfi_rife_repo_dir", type=str, default=None)
    parser.add_argument("--vfi_rife_ckpt_path", type=str, default=None)
    parser.add_argument("--vfi_rife_scale", type=float, default=1.0)
    parser.add_argument(
        "--vfi_trained_stride",
        type=int,
        default=None,
        help="Optional override for checkpoint's native trained stride (default: auto from `vfi_model_config.json`, else 4).",
    )
    parser.add_argument(
        "--vfi_stride_policy",
        choices=list(VFI_STRIDE_POLICIES),
        default="auto",
        help="`auto` (default) executes `< trained_stride` divisor factors (e.g. `2x`) via native `4x -> [::2]` subsampling; `direct` passes `interp_factor` directly.",
    )
    parser.add_argument("--chunk_low_frames", type=int, default=17)
    parser.add_argument("--prompt", type=str, default=DEFAULT_VFI_FIXED_PROMPT)
    parser.add_argument("--inp_prompt", type=str, default="", help="Prompt for `wan_fun_inp` (RDVFI uses blank prompt '').")
    parser.add_argument("--negative_prompt", type=str, default=DEFAULT_VFI_NEGATIVE_PROMPT)
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--sigma_shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replace_keyframes", action="store_true")

    # Efficiency & VRAM options
    parser.add_argument("--warmup_runs", type=int, default=1, help="Untimed warmup runs on the first clip per GPU.")
    parser.add_argument("--profile_flops", action="store_true", help="Measure task-level TFLOPs on first clip (Rank 0).")
    parser.add_argument("--max_clips", type=int, default=None, help="Optional cap on number of clips for smoke testing.")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument(
        "--save_preview_videos",
        type=int,
        default=4,
        help="Save up to N side-by-side preview MP4s globally across all ranks (0=none, <0=all).",
    )
    parser.add_argument(
        "--preview_fps",
        type=float,
        default=None,
        help="Optional explicit FPS override for saved preview MP4s under `<output_dir>/previews/`.",
    )
    parser.add_argument(
        "--preview_fps_mode",
        choices=("auto", "input", "output"),
        default="auto",
        help=(
            "Default FPS for `<output_dir>/previews/` when `--preview_fps` is omitted (`auto`: input FPS for "
            "`low_fps_input`, output/GT FPS for `gt_subsample`; or force `input` / `output`)."
        ),
    )
    parser.add_argument(
        "--save_video",
        type=str,
        default="auto",
        help="Export standalone audio-free MP4 under `<output_dir>/videos/` (`auto`: True for `low_fps_input`, False for GT; or `true`/`false`/`1`/`0`).",
    )
    parser.add_argument(
        "--save_pngs",
        type=str,
        default="auto",
        help="Save lossless PNG frames under `<output_dir>/predictions/` (`auto`: True for GT & first-window low-FPS, False for full-video low-FPS; or `true`/`false`/`1`/`0`).",
    )
    parser.add_argument(
        "--output_fps",
        type=float,
        default=None,
        help="Optional explicit numeric FPS override for exported `videos/*.mp4` (overrides `--video_fps_mode`).",
    )
    parser.add_argument(
        "--video_fps_mode",
        choices=("auto", "input", "output"),
        default="auto",
        help=(
            "Default FPS for `<output_dir>/videos/*.mp4` when `--output_fps` is omitted (`auto`: input FPS for "
            "`low_fps_input` so FPS is NOT multiplied by interp_factor, GT/output FPS for `gt_subsample`; "
            "or force `input` / `output`)."
        ),
    )
    parser.add_argument("--video_quality", type=int, default=7, help="MP4 encoding quality (1-10, default: 7).")
    parser.add_argument(
        "--save_input_low_dir",
        type=str,
        default=None,
        help="Optional directory to write preprocessed low-FPS reference MP4s (audio discarded; defaults to `<output_dir>/input_low` in `low_fps_input` mode).",
    )
    parser.add_argument(
        "--no_save_input_low",
        action="store_true",
        help="Disable exporting preprocessed low-FPS reference MP4s in `low_fps_input` mode.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--low_vram", action="store_true")
    parser.add_argument("--fp8_offload", action="store_true")
    parser.add_argument("--vram_limit", type=float, default=None)
    parser.add_argument("--tiled", action="store_true", help="Enable spatial tiled VAE (recommended for >=1080p `native_pad`).")
    parser.add_argument("--tile_size_h", type=int, default=30)
    parser.add_argument("--tile_size_w", type=int, default=52)
    parser.add_argument("--tile_stride_h", type=int, default=15)
    parser.add_argument("--tile_stride_w", type=int, default=26)
    return parser.parse_args()


def build_benchmark_infer_config(args, manifest: BenchmarkManifest) -> dict:
    """
    Build the canonical inference configuration snapshot used both for `run_meta.json`
    and for fail-fast `--skip_existing` compatibility checks.
    """
    is_wan_vfi = args.method == "wan_vfi"
    is_oracle = args.method in ("wan_vae_oracle", "wan2.2_vae_oracle")
    is_inp = args.method == "wan_fun_inp"
    uses_diffusion = is_wan_vfi or is_inp
    uses_vae = is_wan_vfi or is_oracle or is_inp

    uses_rife_pre_interp = bool(
        is_wan_vfi
        and getattr(args, "vfi_cond_mode", None) == "pre_interp"
        and args.vfi_pre_interp_mode == "rife"
    )
    rife_paths = (
        resolve_vfi_rife_ckpt_paths(
            repo_dir=getattr(args, "vfi_rife_repo_dir", None),
            ckpt_path=getattr(args, "vfi_rife_ckpt_path", None),
        )
        if uses_rife_pre_interp
        else None
    )

    prompt_cache_path = resolve_vfi_prompt_cache_path(args) if is_wan_vfi else None

    cfg = {
        "method": args.method,
        "manifest_hash": manifest.manifest_hash,
        "spatial_protocol": args.spatial_protocol,
        "target_480p_size": format_spatial_target_size(args.spatial_protocol, args.width, args.height),
        "dit_checkpoint": os.path.abspath(args.dit_checkpoint) if (is_wan_vfi and args.dit_checkpoint) else None,
        "dit_checkpoint_fp": build_path_fingerprint(args.dit_checkpoint) if is_wan_vfi else None,
        "lora_checkpoint": os.path.abspath(args.lora_checkpoint) if (is_wan_vfi and args.lora_checkpoint) else None,
        "lora_checkpoint_fp": build_path_fingerprint(args.lora_checkpoint) if is_wan_vfi else None,
        "lora_alpha": float(args.lora_alpha) if (is_wan_vfi and args.lora_checkpoint) else None,
        "base_dit_path": os.path.abspath(args.base_dit_path) if (is_wan_vfi and args.base_dit_path) else None,
        "vae_path": os.path.abspath(args.vae_path) if (uses_vae and args.vae_path) else None,
        "vfi_base_in_dim": getattr(args, "vfi_base_in_dim", None) if is_wan_vfi else None,
        "vfi_in_dim": getattr(args, "vfi_in_dim", None) if is_wan_vfi else None,
        "vfi_cond_mode": getattr(args, "vfi_cond_mode", None) if is_wan_vfi else None,
        "vfi_pre_interp_mode": (
            args.vfi_pre_interp_mode
            if (is_wan_vfi and getattr(args, "vfi_cond_mode", None) == "pre_interp")
            else None
        ),
        "vfi_use_mask": getattr(args, "vfi_use_mask", None) if is_wan_vfi else None,
        "vfi_channel_order": (
            getattr(args, "vfi_channel_order", None)
            if (is_wan_vfi and not is_vfi_token_cond_mode(getattr(args, "vfi_cond_mode", None)))
            else None
        ),
        "vfi_rife_scale": float(args.vfi_rife_scale) if uses_rife_pre_interp else None,
        "vfi_rife_repo_dir": rife_paths["repo_dir"] if rife_paths else None,
        "vfi_rife_ckpt_dir": rife_paths["ckpt_dir"] if rife_paths else None,
        "vfi_rife_flownet_fp": build_path_fingerprint(rife_paths["flownet_path"]) if rife_paths else None,
        "vfi_rife_model_py_fp": build_path_fingerprint(rife_paths["model_py_path"]) if rife_paths else None,
        "chunk_low_frames": int(args.chunk_low_frames) if is_wan_vfi else None,
        "prompt": args.prompt if is_wan_vfi else (args.inp_prompt if is_inp else None),
        "prompt_cache_fp": build_path_fingerprint(prompt_cache_path) if prompt_cache_path else None,
        "negative_prompt": args.negative_prompt if (uses_diffusion and float(args.cfg_scale) != 1.0) else None,
        "cfg_scale": float(args.cfg_scale) if uses_diffusion else None,
        "num_inference_steps": int(args.num_inference_steps) if uses_diffusion else None,
        "sigma_shift": float(args.sigma_shift) if uses_diffusion else None,
        "seed": int(args.seed) if uses_diffusion else None,
        "tiled": bool(args.tiled) if uses_vae else False,
        "tile_size": [int(args.tile_size_h), int(args.tile_size_w)] if (uses_vae and args.tiled) else None,
        "tile_stride": [int(args.tile_stride_h), int(args.tile_stride_w)] if (uses_vae and args.tiled) else None,
        "replace_keyframes": bool(args.replace_keyframes) if uses_vae else False,
        "low_vram": bool(args.low_vram) if uses_vae else False,
        "fp8_offload": bool(args.fp8_offload) if uses_vae else False,
        "vram_limit": float(args.vram_limit) if (uses_vae and args.vram_limit is not None) else None,
    }
    if is_wan_vfi:
        stride_spec = resolve_wan_vfi_exec_stride(
            target_stride=manifest.interp_factor,
            trained_stride=int(getattr(args, "vfi_trained_stride", 4) or 4),
            trained_strides=getattr(args, "vfi_trained_strides", None),
            policy=str(getattr(args, "vfi_stride_policy", "auto") or "auto"),
        )
        # Only extend `infer_config` when stride adaptation is active (e.g. `2x` via `4x -> [::2]`)
        # so existing native `4x` directories preserve identical `infer_config_hash`, while stale
        # pre-fix `2x` directories are strictly rejected by `--skip_existing`.
        if stride_spec["adapted"]:
            cfg["vfi_exec_stride"] = int(stride_spec["exec_stride"])
            cfg["vfi_output_subsample"] = int(stride_spec["subsample"])
        # Only extend `infer_config` for non-default `framewise_token` + `asymmetric` runs so
        # `repeat` / `pre_interp` / `framewise` / `framewise_token(bidirectional)` preserve identical hashes.
        if is_vfi_asymmetric_token_mode(
            getattr(args, "vfi_cond_mode", None),
            getattr(args, "vfi_token_attn_mode", None),
        ):
            cfg["vfi_token_attn_mode"] = "asymmetric"
            cfg["vfi_use_kv_cache"] = bool(not getattr(args, "disable_vfi_kv_cache", False))
    return cfg


def _build_run_meta_payload(
    args,
    manifest: BenchmarkManifest,
    method_tag: str,
    resolved_vfi_cfg: Optional[dict],
    infer_config: dict,
    infer_config_hash: str,
    pipe: Optional[WanVideoPipeline],
    num_total_clips: int,
    all_fails: list[dict],
    status: str,
    clip_meta_version: Optional[int] = CLIP_META_VERSION,
) -> dict:
    stride_spec = (
        resolve_wan_vfi_exec_stride(
            target_stride=manifest.interp_factor,
            trained_stride=int(getattr(args, "vfi_trained_stride", 4) or 4),
            trained_strides=getattr(args, "vfi_trained_strides", None),
            policy=str(getattr(args, "vfi_stride_policy", "auto") or "auto"),
        )
        if args.method == "wan_vfi"
        else None
    )
    payload = {
        "status": status,
        "method": args.method,
        "method_tag": method_tag,
        "manifest_name": manifest.name,
        "manifest_hash": manifest.manifest_hash,
        "task_mode": manifest.task_mode,
        "dataset": manifest.dataset,
        "subset": manifest.subset,
        "interp_factor": manifest.interp_factor,
        "vfi_trained_stride": int(stride_spec["trained_stride"]) if stride_spec else None,
        "vfi_exec_stride": int(stride_spec["exec_stride"]) if stride_spec else None,
        "vfi_output_subsample": int(stride_spec["subsample"]) if stride_spec else None,
        "spatial_protocol": args.spatial_protocol,
        "target_480p_size": format_spatial_target_size(args.spatial_protocol, args.width, args.height),
        "offline": is_offline_mode(args.offline),
        "dit_checkpoint": args.dit_checkpoint,
        "lora_checkpoint": args.lora_checkpoint,
        "lora_alpha": args.lora_alpha if args.lora_checkpoint else None,
        "vfi_base_in_dim": getattr(args, "vfi_base_in_dim", None) if args.method == "wan_vfi" else None,
        "vfi_in_dim": getattr(args, "vfi_in_dim", None) if args.method == "wan_vfi" else None,
        "vae_z_dim": (
            int(getattr(pipe.vae, "z_dim", 16))
            if (pipe is not None and getattr(pipe, "vae", None) is not None)
            else (48 if args.method == "wan2.2_vae_oracle" else (16 if args.method == "wan_vae_oracle" else getattr(args, "vfi_base_in_dim", None)))
        ),
        "vfi_cond_mode": getattr(args, "vfi_cond_mode", None) if args.method == "wan_vfi" else None,
        "vfi_pre_interp_mode": (
            args.vfi_pre_interp_mode
            if (args.method == "wan_vfi" and getattr(args, "vfi_cond_mode", None) == "pre_interp")
            else None
        ),
        "vfi_use_mask": getattr(args, "vfi_use_mask", None) if args.method == "wan_vfi" else None,
        "vfi_channel_order": (
            getattr(args, "vfi_channel_order", None)
            if (args.method == "wan_vfi" and not is_vfi_token_cond_mode(getattr(args, "vfi_cond_mode", None)))
            else None
        ),
        "vfi_token_attn_mode": (
            getattr(args, "vfi_token_attn_mode", None)
            if (args.method == "wan_vfi" and is_vfi_token_cond_mode(getattr(args, "vfi_cond_mode", None)))
            else None
        ),
        "vfi_use_kv_cache": (
            bool(not getattr(args, "disable_vfi_kv_cache", False))
            if (
                args.method == "wan_vfi"
                and is_vfi_asymmetric_token_mode(
                    getattr(args, "vfi_cond_mode", None),
                    getattr(args, "vfi_token_attn_mode", None),
                )
            )
            else None
        ),
        "vfi_config_source": resolved_vfi_cfg.get("metadata_source") if resolved_vfi_cfg else None,
        "cfg_scale": args.cfg_scale,
        "num_inference_steps": args.num_inference_steps,
        "sigma_shift": args.sigma_shift,
        "seed": args.seed,
        "tiled": args.tiled,
        "replace_keyframes": args.replace_keyframes,
        "infer_config": infer_config,
        "infer_config_hash": infer_config_hash,
        "num_total_clips": num_total_clips,
        "num_failed_clips": len(all_fails),
        "failed_clips": all_fails,
        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if clip_meta_version is not None:
        payload["clip_meta_version"] = int(clip_meta_version)
    return payload


def main():
    args = parse_args()
    if args.offline:
        enable_offline_environment()

    resolved_vfi_cfg = apply_resolved_wan_vfi_config(args) if args.method == "wan_vfi" else None

    is_dist, rank, world_size, _ = init_distributed(args)
    manifest = BenchmarkManifest.load(args.manifest)
    if (not manifest.has_gt) and args.method in ("wan_vae_oracle", "wan2.2_vae_oracle"):
        raise ValueError(
            f"`--method {args.method}` requires ground-truth frames (`gt_subsample` manifest), "
            f"but manifest `{manifest.name}` has `task_mode='{manifest.task_mode}'` (no GT)."
        )

    save_video_flag = resolve_tri_state_bool(args.save_video, default_val=(not manifest.has_gt), arg_name="--save_video")
    save_pngs_flag = resolve_tri_state_bool(
        args.save_pngs,
        default_val=(manifest.has_gt or is_first_window_manifest(manifest)),
        arg_name="--save_pngs",
    )
    if not save_pngs_flag and not save_video_flag:
        raise ValueError("At least one of `--save_pngs` or `--save_video` must be enabled.")

    all_clips = manifest.clips[: args.max_clips] if args.max_clips is not None else manifest.clips
    my_clips = all_clips[rank::world_size]

    method_tag = args.method_tag or args.method
    abs_out = os.path.abspath(args.output_dir)
    if args.no_save_input_low:
        input_low_dir = None
    elif args.save_input_low_dir:
        input_low_dir = os.path.abspath(args.save_input_low_dir)
    elif not manifest.has_gt:
        input_low_dir = os.path.join(abs_out, "input_low")
    else:
        input_low_dir = None

    infer_config = build_benchmark_infer_config(args, manifest)
    infer_config_hash = compute_infer_config_hash(infer_config)

    # Fail-fast configuration compatibility check before skipping or mutating outputs
    existing_meta = validate_skip_existing_run_meta(abs_out, infer_config) if args.skip_existing else None
    allow_legacy_unmarked = should_allow_legacy_unmarked_clips(existing_meta) if args.skip_existing else False

    if rank == 0:
        os.makedirs(abs_out, exist_ok=True)
        if args.save_preview_videos != 0:
            os.makedirs(os.path.join(abs_out, "previews"), exist_ok=True)
        if input_low_dir is not None:
            os.makedirs(input_low_dir, exist_ok=True)
        run_meta_path = os.path.join(abs_out, "run_meta.json")
        if not args.skip_existing:
            prepare_fresh_overwrite_dir(abs_out)
        if (not args.skip_existing) or (not os.path.isfile(run_meta_path)):
            init_meta = _build_run_meta_payload(
                args=args,
                manifest=manifest,
                method_tag=method_tag,
                resolved_vfi_cfg=resolved_vfi_cfg,
                infer_config=infer_config,
                infer_config_hash=infer_config_hash,
                pipe=None,
                num_total_clips=len(all_clips),
                all_fails=[],
                status="running",
                clip_meta_version=CLIP_META_VERSION,
            )
            init_meta["save_pngs"] = save_pngs_flag
            init_meta["save_video"] = save_video_flag
            write_json_atomic(run_meta_path, init_meta)
        vfi_desc = ""
        if args.method == "wan_vfi":
            pre_desc = f"({args.vfi_pre_interp_mode})" if args.vfi_cond_mode == "pre_interp" else ""
            stride_spec = resolve_wan_vfi_exec_stride(
                target_stride=manifest.interp_factor,
                trained_stride=int(getattr(args, "vfi_trained_stride", 4) or 4),
                trained_strides=getattr(args, "vfi_trained_strides", None),
                policy=str(getattr(args, "vfi_stride_policy", "auto") or "auto"),
            )
            stride_desc = (
                f", stride={manifest.interp_factor}x via {stride_spec['exec_stride']}x[::"
                f"{stride_spec['subsample']}]"
                if stride_spec["adapted"]
                else ""
            )
            attn_desc = ""
            if is_vfi_token_cond_mode(args.vfi_cond_mode):
                attn_mode = getattr(args, "vfi_token_attn_mode", "bidirectional") or "bidirectional"
                if attn_mode == "asymmetric":
                    kv_flag = "kv=off" if getattr(args, "disable_vfi_kv_cache", False) else "kv=on"
                    attn_desc = f", attn={attn_mode}, {kv_flag}"
                else:
                    attn_desc = f", attn={attn_mode}"
            vfi_desc = (
                f" | VFI Cond: `{args.vfi_cond_mode}{pre_desc}` "
                f"({args.vfi_in_dim}ch, base={args.vfi_base_in_dim}ch, divisor={args.vfi_spatial_divisor}{attn_desc}{stride_desc})"
            )
            if manifest.interp_factor > int(stride_spec["trained_stride"]):
                print(
                    f"[BenchInfer] WARNING: Manifest interp_factor={manifest.interp_factor}x exceeds checkpoint "
                    f"trained_stride={stride_spec['trained_stride']}x; running single-pass `vfi_stride={manifest.interp_factor}` "
                    "directly (native single-pass >=4x requires a multi-stride trained checkpoint)."
                )
        out_modes = []
        if save_video_flag:
            out_modes.append("mp4")
        if save_pngs_flag:
            out_modes.append("png")
        print(
            f"[BenchInfer] Manifest: `{manifest.name}` ({len(all_clips)} clips, {manifest.interp_factor}x, mode={manifest.task_mode}) | "
            f"Protocol: `{args.spatial_protocol}` | Outputs: {'+'.join(out_modes)} | Method: `{method_tag}`{vfi_desc} | "
            f"GPUs: {world_size} | Offline: {is_offline_mode(args.offline)}"
        )
    if is_dist:
        dist.barrier()

    needs_infer = any(
        not (
            args.skip_existing
            and has_complete_clip_outputs(
                abs_out,
                task.clip_id,
                task.num_frames,
                require_pngs=save_pngs_flag,
                require_video=save_video_flag,
                expected_config_hash=infer_config_hash,
                allow_legacy_unmarked=allow_legacy_unmarked,
            )
        )
        for task in my_clips
    )
    pipe: Optional[WanVideoPipeline] = None
    if needs_infer:
        if args.method == "wan_vfi":
            pipe = build_wan_vfi_pipeline(args, rank=rank)
        elif args.method in ("wan_vae_oracle", "wan2.2_vae_oracle"):
            pipe = build_wan_vae_oracle_pipeline(args, rank=rank)
        elif args.method == "wan_fun_inp":
            pipe = build_wan_fun_inp_pipeline(args)

    profiler = TaskEfficiencyProfiler(device=args.device)
    local_failures: list[dict] = []
    exec_idx = 0

    for clip_i, task in enumerate(my_clips):
        global_idx = rank + clip_i * world_size
        rank_prefix = f"[GPU {rank}/{world_size} | {clip_i + 1}/{len(my_clips)}]"
        try:
            if args.skip_existing and has_complete_clip_outputs(
                abs_out,
                task.clip_id,
                task.num_frames,
                require_pngs=save_pngs_flag,
                require_video=save_video_flag,
                expected_config_hash=infer_config_hash,
                allow_legacy_unmarked=allow_legacy_unmarked,
            ):
                print(f"{rank_prefix} Skipping existing `{task.clip_id}`.")
                continue

            keyframes, eval_gt, clip_out_fps, clip_in_fps = load_task_input_and_gt_frames(
                task,
                spatial_protocol=args.spatial_protocol,
                target_height=args.height,
                target_width=args.width,
            )

            # Optional warmup & single-clip FLOPs probe before timed measurement
            if exec_idx == 0 and pipe is not None:
                for _ in range(max(0, args.warmup_runs)):
                    _ = execute_single_clip_method(
                        pipe, eval_gt, task, args, show_progress=False, keyframes=keyframes
                    )
                if args.profile_flops and rank == 0:
                    profiler.measured_task_tflops = measure_task_tflops_once(
                        lambda: execute_single_clip_method(
                            pipe, eval_gt, task, args, show_progress=False, keyframes=keyframes
                        )
                    )

            reset_device_peak_memory(args.device)
            t0 = sync_and_perf_counter(args.device)
            pred_frames, total_nfe, stage_stats = execute_single_clip_method(
                pipe=pipe,
                eval_gt_frames=eval_gt,
                task=task,
                args=args,
                show_progress=(rank == 0),
                keyframes=keyframes,
            )
            t1 = sync_and_perf_counter(args.device)
            mem_stats = query_device_memory_gib(args.device)

            if len(pred_frames) != task.num_frames:
                raise RuntimeError(
                    f"Clip `{task.clip_id}` produced {len(pred_frames)} frames, expected {task.num_frames}."
                )

            video_fps_mode = str(getattr(args, "video_fps_mode", "auto") or "auto").lower()
            if args.output_fps is not None:
                eff_video_fps = float(args.output_fps)
            elif video_fps_mode == "input" or (video_fps_mode == "auto" and not task.has_gt):
                eff_video_fps = float(clip_in_fps)
            else:
                eff_video_fps = float(clip_out_fps)
            eff_in_fps = float(clip_in_fps)

            is_steady = bool(args.warmup_runs > 0 or exec_idx > 0 or pipe is None)
            rec = profiler.record_clip(
                clip_id=task.clip_id,
                e2e_s=t1 - t0,
                num_input_frames=len(task.keyframe_positions),
                num_output_frames=task.num_frames,
                num_interpolated_frames=len(task.interp_positions),
                resolution=pred_frames[0].size,
                total_nfe=total_nfe,
                is_steady_state=is_steady,
                stage_stats=stage_stats,
                mem_stats=mem_stats,
            )
            save_clip_outputs(
                frames=pred_frames,
                method_out_dir=abs_out,
                clip_id=task.clip_id,
                fps=eff_video_fps,
                save_pngs=save_pngs_flag,
                save_video=save_video_flag,
                video_quality=args.video_quality,
                config_hash=infer_config_hash,
                efficiency_record=rec,
            )

            if input_low_dir is not None:
                save_input_low_video_if_needed(
                    keyframes=keyframes,
                    input_low_dir=input_low_dir,
                    clip_id=task.clip_id,
                    input_fps=eff_in_fps,
                    quality=args.video_quality,
                    overwrite=False,
                )

            save_preview = args.save_preview_videos < 0 or global_idx < args.save_preview_videos
            if save_preview:
                cmp_frames = build_side_by_side_frames(
                    keyframes, pred_frames, vfi_stride=task.interp_factor, gt_frames=eval_gt
                )
                safe_name = task.clip_id.replace("/", "__")
                preview_path = os.path.join(abs_out, "previews", f"{safe_name}_{method_tag}.mp4")
                preview_fps_mode = str(getattr(args, "preview_fps_mode", "auto") or "auto").lower()
                if getattr(args, "preview_fps", None) is not None:
                    prev_fps = float(args.preview_fps)
                elif preview_fps_mode == "input" or (preview_fps_mode == "auto" and not task.has_gt):
                    prev_fps = float(clip_in_fps)
                else:
                    prev_fps = float(clip_out_fps)
                write_video_frames_mp4_silent(cmp_frames, preview_path, fps=prev_fps, quality=args.video_quality)

            exec_idx += 1
            stage_desc = ""
            if rec.get("encoder_s") is not None and rec.get("dit_s") is not None and rec.get("decoder_s") is not None:
                stage_desc = (
                    f" | enc={rec['encoder_s']:.3f}s, dit={rec['dit_s']:.3f}s, dec={rec['decoder_s']:.3f}s"
                )
                if rec.get("pad_overhead_s") is not None:
                    stage_desc += f", pad={rec['pad_overhead_s']:.3f}s"
            print(
                f"{rank_prefix} Done `{task.clip_id}` ({rec['resolution']}) | "
                f"E2E={rec['e2e_s']:.3f}s ({rec['ms_per_output_frame']:.1f}ms/f, NFE={total_nfe}){stage_desc}"
            )
        except Exception as e:
            local_failures.append({"clip_id": task.clip_id, "rank": rank, "error": str(e)})
            print(f"{rank_prefix} FAILED `{task.clip_id}`: {e}\n{traceback.format_exc()}")

    if is_dist:
        gathered_recs = [None for _ in range(world_size)]
        gathered_fails = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_recs, profiler.records)
        dist.all_gather_object(gathered_fails, local_failures)
        all_recs = [item for sub in gathered_recs for item in sub]
        all_fails = [item for sub in gathered_fails for item in sub]
    else:
        all_recs = profiler.records
        all_fails = local_failures

    if rank == 0:
        eff_path = os.path.join(abs_out, "efficiency_summary.json")
        had_existing_eff = os.path.isfile(eff_path)
        persisted_eff = (
            load_persisted_clip_efficiency_records(
                abs_out,
                [t.clip_id for t in all_clips],
                expected_config_hash=infer_config_hash,
            )
            if args.skip_existing
            else None
        )
        save_efficiency_summary(
            path=eff_path,
            method_tag=method_tag,
            new_records=all_recs,
            measured_task_tflops=profiler.measured_task_tflops,
            merge_existing=args.skip_existing,
            persisted_records=persisted_eff,
            num_total_clips=len(all_clips),
        )
        all_have_clip_meta = all(
            os.path.isfile(os.path.join(clip_prediction_dir(abs_out, t.clip_id), CLIP_META_FILENAME))
            for t in all_clips
        )
        out_clip_meta_version = None if (allow_legacy_unmarked and not all_have_clip_meta) else CLIP_META_VERSION
        run_meta = _build_run_meta_payload(
            args=args,
            manifest=manifest,
            method_tag=method_tag,
            resolved_vfi_cfg=resolved_vfi_cfg,
            infer_config=infer_config,
            infer_config_hash=infer_config_hash,
            pipe=pipe,
            num_total_clips=len(all_clips),
            all_fails=all_fails,
            status="completed" if len(all_fails) == 0 else "completed_with_failures",
            clip_meta_version=out_clip_meta_version,
        )
        run_meta["save_pngs"] = save_pngs_flag
        run_meta["save_video"] = save_video_flag
        write_json_atomic(os.path.join(abs_out, "run_meta.json"), run_meta)
        if args.skip_existing and not all_recs and had_existing_eff:
            print(
                f"[BenchInfer] Preserved existing `efficiency_summary.json` (no new clips run) and updated `run_meta.json` under `{abs_out}`."
            )
        else:
            print(f"[BenchInfer] Wrote `run_meta.json` and `efficiency_summary.json` under `{abs_out}`.")

    if is_dist and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    if len(all_fails) > 0 and len(all_fails) == len(all_clips):
        sys.exit(1)


if __name__ == "__main__":
    main()
