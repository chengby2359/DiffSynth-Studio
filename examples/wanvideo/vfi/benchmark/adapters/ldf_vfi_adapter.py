from __future__ import annotations

import argparse
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.adapters.base_adapter import ExternalVFIAdapter
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    IMAGE_EXTENSIONS,
    BenchmarkClipTask,
    BenchmarkManifest,
    build_path_fingerprint,
    is_offline_mode,
)
from examples.wanvideo.vfi.video_io import read_video_indices_passthrough

LDF_VAE_TYPES = ("wan2_1_cond_v2", "wan2_1_cond", "wan2_1")
LDF_WEIGHT_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_TRANSFORMER_WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth")


def upsample_temporal(x: torch.Tensor, msk: torch.Tensor, mode: str = "nearest") -> torch.Tensor:
    """
    Pure-PyTorch implementation of `LDF-VFI/training/data/stsr_dataset.py:upsample_temporal`,
    avoiding importing `stsr_dataset.py` (which hard-imports `torchcodec.decoders.VideoDecoder`).

    Args:
        x: Keyframe tensor of shape `(K, C, H, W)`.
        msk: Boolean mask of shape `(T,)` with `K` True entries marking observed keyframe slots.
        mode: `'nearest'` (official default) or `'pad'` (zero-fill unobserved slots).
    """
    if msk.ndim != 1:
        raise ValueError(f"`msk` must be 1-D boolean mask, got shape {tuple(msk.shape)}.")
    msk_bool = msk.to(dtype=torch.bool)
    num_kept = int(msk_bool.sum().item())
    if num_kept == 0:
        raise ValueError("Cannot temporally upsample with an empty keyframe mask (0 True entries).")
    if x.shape[0] != num_kept:
        raise ValueError(
            f"Keyframe count mismatch in `upsample_temporal`: x.shape[0]={x.shape[0]} vs mask sum={num_kept}."
        )

    c, h, w = x.shape[-3:]
    total_t = int(msk_bool.shape[0])

    if mode == "pad":
        out = torch.zeros((total_t, c, h, w), device=x.device, dtype=x.dtype)
        out[msk_bool.to(device=x.device)] = x
        return out
    if mode == "nearest":
        kept_indices = torch.where(msk_bool.to(device=x.device))[0]
        positions = torch.arange(total_t, device=x.device)
        distances = (positions.view(-1, 1) - kept_indices.view(1, -1)).abs()
        nearest_kept = distances.argmin(dim=1)
        return x[nearest_kept]
    raise NotImplementedError(f"Unsupported temporal_upsample mode `{mode}`. Expected `'nearest'` or `'pad'`.")


def build_ldf_vfi_timesteps(num_steps: int, t_shift: float) -> list[float]:
    """
    Match `LDF-VFI/generate.py:sample_skip_concat` shifted flow-matching Euler schedule from `1.0 -> 0.0`.
    """
    if num_steps < 1:
        raise ValueError(f"`num_steps` must be >= 1, got {num_steps}.")
    if t_shift <= 0:
        raise ValueError(f"`t_shift` must be > 0, got {t_shift}.")
    ts = torch.linspace(1.0, 0.0, steps=int(num_steps) + 1, dtype=torch.float32)
    ts = (float(t_shift) * ts) / (1.0 + (float(t_shift) - 1.0) * ts)
    return [float(v) for v in ts.tolist()]


def _is_conditional_vae(vae, cond_vae_cls=None) -> bool:
    if cond_vae_cls is not None and isinstance(vae, cond_vae_cls):
        return True
    try:
        sig = inspect.signature(vae.decode)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        return len(params) >= 3
    except (TypeError, ValueError):
        return False


def ldf_vae_decode(
    vae,
    xt: torch.Tensor,
    lq: torch.Tensor,
    msk: torch.Tensor,
    cond_vae_cls=None,
) -> torch.Tensor:
    """
    Match `LDF-VFI/generate.py:vae_decode` for both unconditional `SpatialTiledEncoder3D`
    and conditional `SpatialTiledConditionEncoder3D` (`wan2_1_cond` / `wan2_1_cond_v2`).
    """
    if not _is_conditional_vae(vae, cond_vae_cls=cond_vae_cls):
        return vae.decode(xt)

    nt = int(xt.shape[1])
    spatial_ratio = int(getattr(vae, "spatial_compression_ratio", 8))
    decode_h = int(xt.shape[-2]) * spatial_ratio
    decode_w = int(xt.shape[-1]) * spatial_ratio

    pad_w = decode_w - int(lq.shape[-1])
    pad_h = decode_h - int(lq.shape[-2])
    if pad_w < 0 or pad_h < 0:
        raise RuntimeError(
            f"Decoded spatial size ({decode_h}, {decode_w}) is smaller than LQ size ({lq.shape[-2]}, {lq.shape[-1]})."
        )
    lq_pad = F.pad(lq, (0, pad_w, 0, pad_h))
    b, c, t_tot, h_dec, w_dec = lq_pad.shape
    if t_tot % nt != 0:
        raise RuntimeError(f"LQ temporal length {t_tot} is not divisible by nt={nt}.")
    t_chunk = t_tot // nt
    lq_chunks = lq_pad.reshape(b, c, nt, t_chunk, h_dec, w_dec).permute(0, 2, 1, 3, 4, 5).contiguous()

    msk_1d = msk[..., 0, 0]  # (b, c_m, t_tot)
    c_m = int(msk_1d.shape[1])
    msk_chunks = (
        msk_1d.unsqueeze(-1)
        .unsqueeze(-1)
        .expand(b, c_m, t_tot, decode_h, decode_w)
        .reshape(b, c_m, nt, t_chunk, decode_h, decode_w)
        .permute(0, 2, 1, 3, 4, 5)
        .contiguous()
    )
    return vae.decode(xt, lq_chunks, msk_chunks)


def _latents_tiles_to_spatial(xt: torch.Tensor) -> torch.Tensor:
    """Equivalent to `einops.rearrange(xt, 'b nt nh nw c t h w -> b nt c t (nh h) (nw w)')`."""
    b, nt, nh, nw, c, t_lat, h_lat, w_lat = xt.shape
    return xt.permute(0, 1, 4, 5, 2, 6, 3, 7).reshape(b, nt, c, t_lat, nh * h_lat, nw * w_lat).contiguous()


def _prepare_chunk_inputs(
    lq_slice: torch.Tensor,
    msk_slice: torch.Tensor,
    train_num_frames: int,
    temporal_upsample: str,
    device: torch.device | str,
    weight_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(msk_slice) > train_num_frames:
        raise ValueError(f"Chunk mask length {len(msk_slice)} exceeds train_num_frames={train_num_frames}.")
    msk_padded = F.pad(msk_slice.to(dtype=torch.bool), (0, train_num_frames - len(msk_slice)))
    lq_up = upsample_temporal(lq_slice, msk_padded, mode=temporal_upsample)
    # (T, C, H, W) uint8 -> (1, C, T, H, W) in [-1, 1]
    lq_5d = lq_up.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=weight_dtype).div(127.5).sub(1.0).contiguous()
    h, w = int(lq_5d.shape[-2]), int(lq_5d.shape[-1])
    msk_5d = (
        msk_padded.view(1, 1, train_num_frames, 1, 1)
        .expand(1, 1, train_num_frames, h, w)
        .to(device=device, dtype=weight_dtype)
        .contiguous()
    )
    return lq_5d, msk_5d


def _decode_chunk_to_uint8_cpu(
    vae,
    xt_tiles: torch.Tensor,
    lq_slice: torch.Tensor,
    msk_slice: torch.Tensor,
    orig_h: int,
    orig_w: int,
    cond_vae_cls=None,
) -> torch.Tensor:
    xt_spatial = _latents_tiles_to_spatial(xt_tiles)
    pred = ldf_vae_decode(vae, xt_spatial, lq=lq_slice, msk=msk_slice, cond_vae_cls=cond_vae_cls)[..., :orig_h, :orig_w]
    # (1, C, T, H, W) -> (T, C, H, W) uint8 on CPU
    return pred.squeeze(0).permute(1, 0, 2, 3).add(1.0).mul(127.5).clip(0, 255).byte().detach().cpu()


@torch.no_grad()
def run_ldf_vfi_skip_concat(
    lq_frames_tchw: torch.Tensor,
    model,
    target_num_frames: int,
    temporal_sf: int,
    keyframe_positions: Optional[list[int]] = None,
    train_num_frames: int = 60,
    tile_min_t: int = 20,
    nT_cond: int = 1,
    temporal_upsample: str = "nearest",
    num_steps: int = 16,
    t_cond: float = 0.1,
    t_shift: float = 8.0,
    device: torch.device | str = "cuda",
    weight_dtype: torch.dtype = torch.bfloat16,
    use_official_padded_length: bool = False,
    cond_vae_cls=None,
) -> tuple[torch.Tensor, int]:
    """
    In-process, zero-`torchcodec` implementation of LDF-VFI's `sample_skip_concat`
    (`D:/Code/vfi/LDF-VFI/generate.py`), returning `(pred_uint8_tchw[:target_num_frames], exact_nfe)`.

    When `use_official_padded_length=False` (default), `total_msk` has exact length `target_num_frames`
    instead of `len(lq) * temporal_sf`, which is bit-exact identical on all output frames `[0, target_num_frames)`
    while avoiding wasted trailing chunks on clips like X-Test 33f 16x (`3 * 16 = 48 > 40`).
    """
    if lq_frames_tchw.ndim != 4 or lq_frames_tchw.shape[0] < 2:
        raise ValueError(f"Expected `(K>=2, 3, H, W)` uint8 keyframes, got shape {tuple(lq_frames_tchw.shape)}.")
    if train_num_frames % tile_min_t != 0:
        raise ValueError(
            f"`num_frames` ({train_num_frames}) must be divisible by `chunk_len` / `tile_min_t` ({tile_min_t})."
        )
    n_t = train_num_frames // tile_min_t
    if n_t < 2 * nT_cond + 1:
        raise ValueError(
            f"`num_frames // chunk_len` must be >= {2 * nT_cond + 1} for skip-concat AR sampling, "
            f"got {train_num_frames} // {tile_min_t} = {n_t}."
        )

    orig_h, orig_w = int(lq_frames_tchw.shape[2]), int(lq_frames_tchw.shape[3])
    ts = build_ldf_vfi_timesteps(num_steps=num_steps, t_shift=t_shift)

    if use_official_padded_length:
        total_len = int(lq_frames_tchw.shape[0]) * int(temporal_sf)
        total_msk = torch.zeros(total_len, dtype=torch.bool)
        total_msk[:: int(temporal_sf)] = True
    else:
        total_len = int(target_num_frames)
        total_msk = torch.zeros(total_len, dtype=torch.bool)
        if keyframe_positions is not None:
            total_msk[keyframe_positions] = True
        else:
            total_msk[:: int(temporal_sf)] = True

    if int(total_msk.sum().item()) != int(lq_frames_tchw.shape[0]):
        raise ValueError(
            f"Keyframe count ({int(lq_frames_tchw.shape[0])}) does not match `total_msk` True count "
            f"({int(total_msk.sum().item())}) for target_num_frames={target_num_frames}, temporal_sf={temporal_sf}."
        )

    pred_chunks: list[torch.Tensor] = []
    total_nfe = 0

    # ------------------------------------------
    # 1. First chunk: covers output [0, (n_t - nT_cond) * tile_min_t)
    input_start = 0
    input_end = train_num_frames
    input_lq_end = int(total_msk[:input_end].sum().item())
    lq, msk_5d = _prepare_chunk_inputs(
        lq_frames_tchw[:input_lq_end],
        total_msk[input_start:input_end],
        train_num_frames=train_num_frames,
        temporal_upsample=temporal_upsample,
        device=device,
        weight_dtype=weight_dtype,
    )
    y = model.lq_encoder.encode(lq, for_train=True)
    m = model.msk_encoder.encode(msk_5d, for_train=True)
    xt = torch.randn_like(y)

    for i in range(num_steps):
        t = torch.tensor([ts[i]], device=device, dtype=weight_dtype).expand(xt.shape[:-4]).contiguous()
        vt = model.predict_v(xt, t, y, m)
        total_nfe += 1
        xt = xt + vt * (ts[i + 1] - ts[i])

    xt = xt[:, : n_t - nT_cond]
    x0_prev = xt[:, xt.shape[1] - nT_cond :]

    first_out_t = (n_t - nT_cond) * tile_min_t
    pred_chunks.append(
        _decode_chunk_to_uint8_cpu(
            model.vae,
            xt,
            lq[:, :, :first_out_t],
            msk_5d[:, :, :first_out_t],
            orig_h=orig_h,
            orig_w=orig_w,
            cond_vae_cls=cond_vae_cls,
        )
    )

    # ------------------------------------------
    # 2. Skip-concatenate chunks
    t0 = (n_t - nT_cond) * tile_min_t
    t0_stride = (n_t - 2 * nT_cond) * tile_min_t
    while t0 + t0_stride <= len(total_msk) - 1:
        # 2a. Skip chunk
        input_start = t0 + t0_stride - nT_cond * tile_min_t
        input_end = t0 + t0_stride * 2 + nT_cond * tile_min_t
        input_lq_start = int(total_msk[:input_start].sum().item())
        input_lq_end = int(total_msk[:input_end].sum().item())

        lq, msk_5d = _prepare_chunk_inputs(
            lq_frames_tchw[input_lq_start:input_lq_end],
            total_msk[input_start:input_end],
            train_num_frames=train_num_frames,
            temporal_upsample=temporal_upsample,
            device=device,
            weight_dtype=weight_dtype,
        )
        y = model.lq_encoder.encode(lq, for_train=True)
        m = model.msk_encoder.encode(msk_5d, for_train=True)
        xt = torch.randn_like(y)

        for i in range(num_steps):
            t = torch.tensor([ts[i]], device=device, dtype=weight_dtype).expand(xt.shape[:-4]).contiguous()
            vt = model.predict_v(xt, t, y, m)
            total_nfe += 1
            xt = xt + vt * (ts[i + 1] - ts[i])

        xt = xt[:, nT_cond : n_t - nT_cond]
        x0_skip = xt[:, :nT_cond]
        x0_prev_next = xt[:, xt.shape[1] - nT_cond :]

        dec_s = nT_cond * tile_min_t
        dec_e = (n_t - nT_cond) * tile_min_t
        pred_skip = _decode_chunk_to_uint8_cpu(
            model.vae,
            xt,
            lq[:, :, dec_s:dec_e],
            msk_5d[:, :, dec_s:dec_e],
            orig_h=orig_h,
            orig_w=orig_w,
            cond_vae_cls=cond_vae_cls,
        )

        # 2b. Concatenate chunk
        input_start = t0 - nT_cond * tile_min_t
        input_end = t0 + t0_stride + nT_cond * tile_min_t
        input_lq_start = int(total_msk[:input_start].sum().item())
        input_lq_end = int(total_msk[:input_end].sum().item())

        lq, msk_5d = _prepare_chunk_inputs(
            lq_frames_tchw[input_lq_start:input_lq_end],
            total_msk[input_start:input_end],
            train_num_frames=train_num_frames,
            temporal_upsample=temporal_upsample,
            device=device,
            weight_dtype=weight_dtype,
        )
        y = model.lq_encoder.encode(lq, for_train=True)
        m = model.msk_encoder.encode(msk_5d, for_train=True)

        xt_cat = torch.randn_like(y[:, nT_cond : n_t - nT_cond])
        xt_prev = x0_prev * (1.0 - t_cond) + torch.randn_like(x0_prev) * t_cond
        xt_skip = x0_skip * (1.0 - t_cond) + torch.randn_like(x0_skip) * t_cond
        t_prev = torch.tensor([t_cond], device=device, dtype=weight_dtype).expand(x0_prev.shape[:-4])
        t_skip = torch.tensor([t_cond], device=device, dtype=weight_dtype).expand(x0_skip.shape[:-4])

        for i in range(num_steps):
            xt_in = torch.cat([xt_prev, xt_cat, xt_skip], dim=1)
            t_cat = torch.tensor([ts[i]], device=device, dtype=weight_dtype).expand(xt_cat.shape[:-4]).contiguous()
            t = torch.cat([t_prev, t_cat, t_skip], dim=1)
            vt = model.predict_v(xt_in, t, y, m)[:, nT_cond : n_t - nT_cond]
            total_nfe += 1
            xt_cat = xt_cat + vt * (ts[i + 1] - ts[i])

        pred_cat = _decode_chunk_to_uint8_cpu(
            model.vae,
            xt_cat,
            lq[:, :, dec_s:dec_e],
            msk_5d[:, :, dec_s:dec_e],
            orig_h=orig_h,
            orig_w=orig_w,
            cond_vae_cls=cond_vae_cls,
        )

        pred_chunks.append(pred_cat)
        pred_chunks.append(pred_skip)

        x0_prev = x0_prev_next
        t0 += t0_stride * 2

    # ------------------------------------------
    # 3. Last chunk (if remaining tail frames exist)
    if t0 < len(total_msk):
        input_start = t0 - nT_cond * tile_min_t
        input_lq_start = int(total_msk[:input_start].sum().item())

        lq, msk_5d = _prepare_chunk_inputs(
            lq_frames_tchw[input_lq_start:],
            total_msk[input_start:],
            train_num_frames=train_num_frames,
            temporal_upsample=temporal_upsample,
            device=device,
            weight_dtype=weight_dtype,
        )
        y = model.lq_encoder.encode(lq, for_train=True)
        m = model.msk_encoder.encode(msk_5d, for_train=True)

        xt_prev = x0_prev * (1.0 - t_cond) + torch.randn_like(x0_prev) * t_cond
        xt_cat = torch.randn_like(y[:, nT_cond:])
        t_prev = torch.tensor([t_cond], device=device, dtype=weight_dtype).expand(xt_prev.shape[:-4])

        for i in range(num_steps):
            xt_in = torch.cat([xt_prev, xt_cat], dim=1)
            t_cat = torch.tensor([ts[i]], device=device, dtype=weight_dtype).expand(xt_cat.shape[:-4])
            t = torch.cat([t_prev, t_cat], dim=1)
            vt = model.predict_v(xt_in, t, y, m)[:, nT_cond:]
            total_nfe += 1
            xt_cat = xt_cat + vt * (ts[i + 1] - ts[i])

        dec_s = nT_cond * tile_min_t
        pred_tail = _decode_chunk_to_uint8_cpu(
            model.vae,
            xt_cat,
            lq[:, :, dec_s:],
            msk_5d[:, :, dec_s:],
            orig_h=orig_h,
            orig_w=orig_w,
            cond_vae_cls=cond_vae_cls,
        )
        pred_chunks.append(pred_tail)

    pred_all = torch.cat(pred_chunks, dim=0)
    if pred_all.shape[0] < target_num_frames:
        raise RuntimeError(
            f"LDF-VFI generated only {pred_all.shape[0]} frames, fewer than required target_num_frames={target_num_frames}."
        )
    return pred_all[:target_num_frames], total_nfe


def _resolve_ldf_transformer_source(ckpt_path: Optional[str]) -> tuple[str, Optional[str], str]:
    """
    Resolve a local LDF-VFI Diffusers transformer path. Accepts either:
      - `<root>/transformer` (direct directory containing `config.json`), OR
      - `<root>` (parent directory containing `transformer/config.json`).
    Returns `(pretrained_dir, subfolder, resolved_transformer_dir)`.
    """
    if not ckpt_path:
        raise ValueError(
            "LDF-VFI requires `--ckpt_path` pointing to the Diffusers `transformer/` directory "
            "(e.g. `/path/to/LDF-VFI/transformer`) or its parent folder containing `transformer/`."
        )
    abs_ckpt = os.path.abspath(ckpt_path)
    if not os.path.isdir(abs_ckpt):
        raise FileNotFoundError(
            f"LDF-VFI `--ckpt_path` must be a Diffusers model directory (not a single `.pth` file): `{abs_ckpt}`."
        )
    if os.path.isfile(os.path.join(abs_ckpt, "config.json")):
        return abs_ckpt, None, abs_ckpt
    nested = os.path.join(abs_ckpt, "transformer")
    if os.path.isfile(os.path.join(nested, "config.json")):
        return abs_ckpt, "transformer", nested
    raise FileNotFoundError(
        f"Could not find Diffusers `config.json` inside `{abs_ckpt}` or `{nested}`. "
        "Download `onecat-ai/LDF-VFI` and pass `--ckpt_path /path/to/LDF-VFI/transformer` (or `/path/to/LDF-VFI`)."
    )


def _resolve_ldf_vae_path(
    cond_vae_path: Optional[str],
    ckpt_path: Optional[str],
    vae_type: str,
) -> str:
    preferred_names = {
        "wan2_1_cond_v2": ("Wan2.1_VAE_cond_v2.pth", "Wan2.1_VAE_cond.pth", "Wan2.1_VAE.pth"),
        "wan2_1_cond": ("Wan2.1_VAE_cond.pth", "Wan2.1_VAE_cond_v2.pth", "Wan2.1_VAE.pth"),
        "wan2_1": ("Wan2.1_VAE.pth",),
    }.get(vae_type, ("Wan2.1_VAE_cond_v2.pth", "Wan2.1_VAE.pth"))

    if cond_vae_path:
        abs_vae = os.path.abspath(cond_vae_path)
        if os.path.isfile(abs_vae):
            return abs_vae
        if os.path.isdir(abs_vae):
            for fname in preferred_names:
                cand = os.path.join(abs_vae, fname)
                if os.path.isfile(cand):
                    return cand
        raise FileNotFoundError(
            f"LDF-VFI VAE checkpoint not found at `{abs_vae}` (expected a `.pth` file such as `{preferred_names[0]}`)."
        )

    search_dirs: list[str] = []
    if ckpt_path:
        abs_ckpt = os.path.abspath(ckpt_path)
        search_dirs.extend([abs_ckpt, os.path.dirname(abs_ckpt)])
    for sdir in search_dirs:
        if not sdir or not os.path.isdir(sdir):
            continue
        for fname in preferred_names:
            cand = os.path.join(sdir, fname)
            if os.path.isfile(cand):
                return cand
    raise FileNotFoundError(
        f"Could not auto-discover `{preferred_names[0]}` next to `--ckpt_path`. "
        "Please pass `--cond_vae_path /path/to/Wan2.1_VAE_cond_v2.pth`."
    )


def _build_transformer_dir_fingerprint(transformer_dir: Optional[str]) -> Optional[dict]:
    if not transformer_dir or not os.path.isdir(transformer_dir):
        return build_path_fingerprint(transformer_dir)
    abs_dir = os.path.abspath(transformer_dir)
    tracked_files: list[dict] = []
    for fn in sorted(os.listdir(abs_dir)):
        fpath = os.path.join(abs_dir, fn)
        if not os.path.isfile(fpath):
            continue
        low = fn.lower()
        if low == "config.json" or low.endswith(".index.json") or low.endswith(_TRANSFORMER_WEIGHT_EXTS):
            fp = build_path_fingerprint(fpath)
            if fp is not None:
                tracked_files.append(fp)
    return {"path": abs_dir, "files": tracked_files}


def _import_ldf_repo_modules(repo_dir: str):
    """
    Import `WanTransformer3DModel` and `Precond` / VAE classes from `<repo_dir>/training/models/`,
    clearing any stale `training` module loaded from outside `repo_dir`.
    """
    abs_repo = os.path.abspath(repo_dir)
    if abs_repo in sys.path:
        sys.path.remove(abs_repo)
    sys.path.insert(0, abs_repo)

    existing_pkg = sys.modules.get("training")
    if existing_pkg is not None:
        mod_file = getattr(existing_pkg, "__file__", None) or ""
        mod_paths = list(getattr(existing_pkg, "__path__", []) or [])
        in_repo = (mod_file and os.path.abspath(mod_file).startswith(abs_repo)) or any(
            os.path.abspath(p).startswith(abs_repo) for p in mod_paths
        )
        if not in_repo:
            for k in [k for k in sys.modules if k == "training" or k.startswith("training.")]:
                del sys.modules[k]

    models_pkg = importlib.import_module("training.models")
    precond_mod = importlib.import_module("training.models.precond")
    return models_pkg, precond_mod


def _seed_all(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


class LDFVFIAdapter(ExternalVFIAdapter):
    """
    Adapter for `xypeng9903/LDF-VFI` (CVPR 2026: "Towards Holistic Modeling for Video Frame Interpolation
    with Auto-regressive Diffusion Transformers").

    Loads `WanTransformer3DModel` + conditional tiled Wan2.1 VAE (`Wan2.1_VAE_cond_v2.pth`) directly
    from `--repo_dir` without importing `generate.py` (no `torchcodec` or `datasets` dependency),
    runs in-process `skip-concat` auto-regressive sampling with exact NFE accounting and official
    tiling/attention defaults, and supports single-GPU or `torchrun` multi-GPU execution.
    """

    method_name = "ldf_vfi"

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--cond_vae_path",
            type=str,
            default=None,
            help="Path to `Wan2.1_VAE_cond_v2.pth` (auto-discovered beside/above `--ckpt_path` if omitted).",
        )
        parser.add_argument(
            "--vae_type",
            type=str,
            choices=LDF_VAE_TYPES,
            default="wan2_1_cond_v2",
            help="LDF-VFI VAE wrapper type (default: `wan2_1_cond_v2`).",
        )
        parser.add_argument(
            "--attention_type",
            type=str,
            default="slide_chunk_all_block_2x1x1",
            help="LDF-VFI sparse local attention mode (official eval default: `slide_chunk_all_block_2x1x1`).",
        )
        parser.add_argument(
            "--sample_steps",
            type=int,
            default=16,
            help="Euler ODE steps per chunk (official default: 16).",
        )
        parser.add_argument(
            "--num_frames",
            type=int,
            default=60,
            help="LDF-VFI `train_num_frames` window length (official default: 60; must be >= 3 * chunk_len).",
        )
        parser.add_argument(
            "--chunk_len",
            type=int,
            default=20,
            help="LDF-VFI temporal tile length `tile_min_t` (official default: 20; divisible by 5).",
        )
        parser.add_argument(
            "--sigma_shift",
            type=float,
            default=8.0,
            help="Timestep shift `t_shift` (official default: 8.0).",
        )
        parser.add_argument(
            "--t_cond",
            type=float,
            default=0.1,
            help="Conditioning noise level `t_cond` for AR chunks (official default: 0.1).",
        )
        parser.add_argument(
            "--temporal_upsample",
            type=str,
            choices=("nearest", "pad"),
            default="nearest",
            help="Temporal upsampling mode for LQ keyframes (official default: `nearest`).",
        )
        parser.add_argument("--tile_min_h", type=int, default=256, help="VAE tile height (official default: 256).")
        parser.add_argument("--tile_min_w", type=int, default=256, help="VAE tile width (official default: 256).")
        parser.add_argument("--tile_stride_h", type=int, default=192, help="VAE tile vertical stride (official default: 192).")
        parser.add_argument("--tile_stride_w", type=int, default=192, help="VAE tile horizontal stride (official default: 192).")
        parser.add_argument("--vae_batch_size", type=int, default=16, help="Batch size inside tiled VAE encode/decode (official default: 16).")
        parser.add_argument("--spatial_compression_ratio", type=int, default=8)
        parser.add_argument("--temporal_compression_ratio", type=int, default=4)
        parser.add_argument(
            "--weight_dtype",
            type=str,
            choices=tuple(LDF_WEIGHT_DTYPES.keys()),
            default="bfloat16",
            help="Model compute dtype (official default: `bfloat16`).",
        )
        parser.add_argument("--seed", type=int, default=42, help="Per-clip deterministic seed (default: 42).")
        parser.add_argument(
            "--duplicate_lq_encoder",
            action="store_true",
            help="Instantiate a second separate VAE copy for `lq_encoder` (default: False, shares `vae` to halve VAE VRAM).",
        )
        parser.add_argument(
            "--use_official_padded_length",
            action="store_true",
            help="Match official `len(lq) * temporal_sf` mask length even when it triggers a discarded trailing chunk.",
        )

    def _build_infer_compat_config(self, manifest: BenchmarkManifest) -> dict:
        cfg = super()._build_infer_compat_config(manifest)
        cfg["resolved_transformer_dir"] = getattr(self, "_resolved_transformer_dir", None)
        cfg["transformer_dir_fp"] = _build_transformer_dir_fingerprint(getattr(self, "_resolved_transformer_dir", None))
        cfg["resolved_vae_path"] = getattr(self, "_resolved_vae_path", None)
        cfg["cond_vae_path_fp"] = build_path_fingerprint(getattr(self, "_resolved_vae_path", None))
        return cfg

    def setup_model(self) -> None:
        self._resolved_transformer_dir: Optional[str] = None
        self._resolved_vae_path: Optional[str] = None
        self._cond_vae_cls = None
        self.model = None
        self.weight_dtype = LDF_WEIGHT_DTYPES[self.args.weight_dtype]

        if self.args.chunk_len <= 0 or self.args.chunk_len % 5 != 0:
            raise ValueError(f"`--chunk_len` (tile_min_t) must be positive and divisible by 5, got {self.args.chunk_len}.")
        if self.args.num_frames % self.args.chunk_len != 0 or (self.args.num_frames // self.args.chunk_len) < 3:
            raise ValueError(
                f"`--num_frames` ({self.args.num_frames}) must be divisible by `--chunk_len` ({self.args.chunk_len}) "
                f"and at least 3 * chunk_len."
            )
        if self.args.tile_stride_h <= 0 or self.args.tile_stride_h > self.args.tile_min_h:
            raise ValueError(
                f"`--tile_stride_h` ({self.args.tile_stride_h}) must be in (0, tile_min_h={self.args.tile_min_h}]."
            )
        if self.args.tile_stride_w <= 0 or self.args.tile_stride_w > self.args.tile_min_w:
            raise ValueError(
                f"`--tile_stride_w` ({self.args.tile_stride_w}) must be in (0, tile_min_w={self.args.tile_min_w}]."
            )
        if self.args.sample_steps < 1:
            raise ValueError(f"`--sample_steps` must be >= 1, got {self.args.sample_steps}.")

        if self.args.cli_template is not None:
            if self.args.ckpt_path and os.path.isdir(self.args.ckpt_path):
                _, _, self._resolved_transformer_dir = _resolve_ldf_transformer_source(self.args.ckpt_path)
            if self.args.cond_vae_path:
                self._resolved_vae_path = os.path.abspath(self.args.cond_vae_path)
            return

        pretrained_dir, subfolder, resolved_transformer_dir = _resolve_ldf_transformer_source(self.args.ckpt_path)
        resolved_vae_path = _resolve_ldf_vae_path(self.args.cond_vae_path, self.args.ckpt_path, self.args.vae_type)
        self._resolved_transformer_dir = resolved_transformer_dir
        self._resolved_vae_path = resolved_vae_path

        models_pkg, precond_mod = _import_ldf_repo_modules(self.repo_dir)
        WanTransformer3DModel = models_pkg.WanTransformer3DModel
        Precond = precond_mod.Precond
        MaskSpatialTiledEncoder3D = precond_mod.MaskSpatialTiledEncoder3D
        self._cond_vae_cls = getattr(precond_mod, "SpatialTiledConditionEncoder3D", None)

        vae_map = {
            "wan2_1": precond_mod.Wan2_1SpatialTiledEncoder3D,
            "wan2_1_cond": precond_mod.Wan2_1SpatialTiledConditionEncoder3D,
            "wan2_1_cond_v2": precond_mod.Wan2_1SpatialTiledConditionEncoder3Dv2,
        }
        vae_cls = vae_map[self.args.vae_type]

        tiled_kwargs = dict(
            tile_sample_min_height=self.args.tile_min_h,
            tile_sample_min_width=self.args.tile_min_w,
            tile_sample_min_time=self.args.chunk_len,
            tile_sample_stride_height=self.args.tile_stride_h,
            tile_sample_stride_width=self.args.tile_stride_w,
            spatial_compression_ratio=self.args.spatial_compression_ratio,
            temporal_compression_ratio=self.args.temporal_compression_ratio,
        )

        target_device = torch.device(self.args.device)
        offline = is_offline_mode(self.args.offline)

        # Patch raw `torch.load` temporarily so PyTorch 2.6+ (`weights_only=True` default) loads `.pth` cleanly.
        orig_torch_load = torch.load

        def _compat_torch_load(f, *args, **kwargs):
            if "weights_only" not in kwargs:
                try:
                    return orig_torch_load(f, *args, weights_only=False, **kwargs)
                except TypeError:
                    return orig_torch_load(f, *args, **kwargs)
            return orig_torch_load(f, *args, **kwargs)

        torch.load = _compat_torch_load
        try:
            vae = vae_cls(resolved_vae_path, self.args.vae_batch_size, **tiled_kwargs)
            if hasattr(vae, "dtype"):
                vae.dtype = self.weight_dtype
            vae.init(target_device)

            if self.args.duplicate_lq_encoder:
                lq_encoder = vae_cls(resolved_vae_path, self.args.vae_batch_size, **tiled_kwargs)
                if hasattr(lq_encoder, "dtype"):
                    lq_encoder.dtype = self.weight_dtype
                lq_encoder.init(target_device)
            else:
                lq_encoder = vae

            from_pretrained_kwargs = {"local_files_only": offline}
            if subfolder is not None:
                from_pretrained_kwargs["subfolder"] = subfolder
            transformer = WanTransformer3DModel.from_pretrained(pretrained_dir, **from_pretrained_kwargs)
        finally:
            torch.load = orig_torch_load

        if self.args.attention_type is not None and hasattr(transformer, "set_attention_type"):
            transformer.set_attention_type(self.args.attention_type)

        msk_encoder = MaskSpatialTiledEncoder3D(**tiled_kwargs)
        self.model = Precond(
            transformer=transformer,
            vae=vae,
            lq_encoder=lq_encoder,
            msk_encoder=msk_encoder,
        )
        self.model.to(device=target_device, dtype=self.weight_dtype).eval()

        if self.rank == 0:
            print(
                f"[ldf_vfi] Loaded LDF-VFI (transformer=`{resolved_transformer_dir}`, "
                f"vae=`{resolved_vae_path}` [{self.args.vae_type}], attn=`{self.args.attention_type}`, "
                f"tile={self.args.tile_min_h}x{self.args.tile_min_w}/stride={self.args.tile_stride_h}x{self.args.tile_stride_w}, "
                f"steps={self.args.sample_steps}, shift={self.args.sigma_shift}, dtype={self.args.weight_dtype}, "
                f"shared_lq_vae={not self.args.duplicate_lq_encoder}, device={target_device}).",
                flush=True,
            )

    @staticmethod
    def _pil_list_to_tchw_uint8(frames: list[Image.Image]) -> torch.Tensor:
        arr = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in frames], axis=0)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _tchw_uint8_to_pil_list(frames_tchw: torch.Tensor) -> list[Image.Image]:
        arr = frames_tchw.permute(0, 2, 3, 1).contiguous().cpu().numpy()
        return [Image.fromarray(arr[idx]) for idx in range(arr.shape[0])]

    def _run_cli_fallback(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        n_t = self.args.num_frames // self.args.chunk_len
        first_out = (n_t - 1) * self.args.chunk_len
        stride_out = (n_t - 2) * self.args.chunk_len
        if task.num_frames <= first_out:
            est_chunks = 1
        else:
            rem = task.num_frames - first_out
            pairs = rem // (2 * stride_out)
            leftover = rem % (2 * stride_out)
            est_chunks = 1 + 2 * pairs + (2 if leftover > stride_out else (1 if leftover > 0 else 0))
        est_nfe = est_chunks * self.args.sample_steps

        with tempfile.TemporaryDirectory(prefix="vfi_ldf_seq_") as tmp_dir:
            in_dir = os.path.join(tmp_dir, "input_low")
            out_dir = os.path.join(tmp_dir, "output_high")
            os.makedirs(in_dir, exist_ok=True)
            os.makedirs(out_dir, exist_ok=True)
            for idx, im in enumerate(keyframes):
                im.convert("RGB").save(os.path.join(in_dir, f"{idx:04d}.png"))

            cmd = self.args.cli_template.format(
                repo_dir=self.repo_dir,
                ckpt=self.args.ckpt_path or "",
                vae=self.args.cond_vae_path or "",
                in_dir=in_dir,
                out_dir=out_dir,
                interp_factor=task.interp_factor,
                steps=self.args.sample_steps,
                t_shift=self.args.sigma_shift,
                attention_type=self.args.attention_type,
                vae_type=self.args.vae_type,
            )
            subprocess.run(cmd, shell=True, check=True)

            out_images: list[str] = []
            out_videos: list[str] = []
            for root, dirs, files in os.walk(out_dir):
                dirs.sort()
                for fn in sorted(files):
                    ext = os.path.splitext(fn)[1].lower()
                    full = os.path.join(root, fn)
                    if ext in IMAGE_EXTENSIONS:
                        out_images.append(full)
                    elif ext in (".mp4", ".mov", ".avi", ".mkv") and fn.lower() == "pred.mp4":
                        out_videos.append(full)

            if out_images:
                preds: list[Image.Image] = []
                for p in out_images[: task.num_frames]:
                    with Image.open(p) as im:
                        preds.append(im.convert("RGB"))
                return preds, est_nfe

            if out_videos:
                print(
                    f"[ldf_vfi] Warning: `--cli_template` produced `{out_videos[0]}` instead of lossless PNG frames; "
                    "decoding `pred.mp4` (in-process mode without `--cli_template` is strongly recommended).",
                    flush=True,
                )
                preds, _ = read_video_indices_passthrough(out_videos[0], list(range(task.num_frames)))
                return preds, est_nfe

            raise RuntimeError(f"LDF-VFI `--cli_template` produced neither images nor `pred.mp4` under `{out_dir}`.")

    @torch.no_grad()
    def interpolate_clip(self, keyframes: list[Image.Image], task: BenchmarkClipTask) -> tuple[list[Image.Image], int]:
        if self.args.cli_template is not None:
            return self._run_cli_fallback(keyframes, task)

        if self.model is None:
            raise RuntimeError("LDF-VFI model was not initialized.")

        _seed_all(self.args.seed)
        lq_tchw = self._pil_list_to_tchw_uint8(keyframes)
        pred_tchw, exact_nfe = run_ldf_vfi_skip_concat(
            lq_frames_tchw=lq_tchw,
            model=self.model,
            target_num_frames=task.num_frames,
            temporal_sf=task.interp_factor,
            keyframe_positions=task.keyframe_positions,
            train_num_frames=self.args.num_frames,
            tile_min_t=self.args.chunk_len,
            nT_cond=1,
            temporal_upsample=self.args.temporal_upsample,
            num_steps=self.args.sample_steps,
            t_cond=self.args.t_cond,
            t_shift=self.args.sigma_shift,
            device=self.args.device,
            weight_dtype=self.weight_dtype,
            use_official_padded_length=self.args.use_official_padded_length,
            cond_vae_cls=self._cond_vae_cls,
        )
        return self._tchw_uint8_to_pil_list(pred_tchw), exact_nfe


if __name__ == "__main__":
    parser = LDFVFIAdapter.build_arg_parser()
    LDFVFIAdapter(parser.parse_args()).run()
