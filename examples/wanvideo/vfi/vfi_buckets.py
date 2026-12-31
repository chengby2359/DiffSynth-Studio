"""
Token-Budget Joint Bucketing & 8-GPU Synchronized Bucket Sampler for Multi-Resolution,
Multi-Stride (4x/8x/16x), and Variable-Length VFI Training.

Design invariants:
  1. Zero upscaling: a clip with native `(orig_w, orig_h)` can enter resolution tier `(H, W)`
     ONLY if `orig_h >= H and orig_w >= W` (except fallback floor lowest tier when unknown/small).
  2. Strict algebraic validity: every bucket `(H, W, num_frames, vfi_stride)` enforces
     `H % spatial_divisor == 0`, `W % spatial_divisor == 0`, `(num_frames - 1) % 4 == 0`,
     `(num_frames - 1) % vfi_stride == 0`, and `num_frames >= vfi_stride + 1`.
  3. Unified `framewise` & `framewise_token` Token-Budget guard (`max_tokens`): automatically
     computes exact DiT sequence length (`T_tgt * tokens_per_slot` for channel-concat,
     `(T_tgt + N_kf) * tokens_per_slot` for `framewise_token`) and prunes buckets exceeding
     `max_tokens` so 1080p training stays OOM-free on 80GB A100 across both architectures.
  4. Zero-straggler distributed alignment: `SynchronizedVFIBucketSampler` emits contiguous
     `world_size`-wide blocks sharing identical `bucket_id` encoded as plain Python ints
     (`sample_idx * num_buckets + bucket_id`), matching Accelerate `BatchSamplerShard` strided
     dispatch and `skip_first_batches` deterministic `--auto_resume` with zero collective sync.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Optional, Sequence
import warnings

import numpy as np
import torch

from diffsynth.models.wan_video_vfi import is_vfi_token_cond_mode

VFI_RES_SAMPLING_MODES = ("allow_downscale", "native_tier")

DEFAULT_RES_BUCKETS: tuple[str, ...] = ("480p", "720p", "1080p")
DEFAULT_RES_BUCKET_WEIGHTS: dict[str, float] = {
    "480p": 0.20,
    "720p": 0.40,
    "1080p": 0.40,
}
DEFAULT_MULTI_STRIDES: tuple[int, ...] = (4, 8, 16)
DEFAULT_STRIDE_WEIGHTS: dict[int, float] = {
    4: 0.50,
    8: 0.30,
    16: 0.20,
}
DEFAULT_TOKEN_BUDGET_LENGTH_SCHEDULE: dict[str, dict[int, float]] = {
    "480p": {5: 0.05, 9: 0.05, 17: 0.15, 33: 0.25, 49: 0.15, 65: 0.35},
    "720p": {9: 0.05, 17: 0.20, 33: 0.30, 49: 0.20, 65: 0.25},
    "1080p": {17: 0.35, 33: 0.40, 49: 0.15, 65: 0.10},
}
DEFAULT_FALLBACK_LENGTH_WEIGHTS: dict[int, float] = {
    17: 0.25,
    33: 0.35,
    49: 0.20,
    65: 0.20,
}
DEFAULT_MAX_TOKENS: int = 40_000


@dataclass(frozen=True)
class VFIBucketSpec:
    bucket_id: int
    name: str
    res_tier: str
    height: int
    width: int
    num_frames: int
    vfi_stride: int
    weight: float
    est_tokens: int
    spatial_divisor: int

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_res_tier_dims(tier_name: str, spatial_divisor: int = 32) -> tuple[str, int, int]:
    """
    Resolve a resolution tier label (`480p`, `720p`, `1080p`, or explicit `HxW`) to
    `(canonical_name, height, width)` strictly divisible by `spatial_divisor`.
      - Wan2.2-TI2V-5B (`spatial_divisor=32`): `480p -> 480x832`, `720p -> 704x1280`, `1080p -> 1056x1920`
      - Wan2.1-1.3B (`spatial_divisor=16`): `480p -> 480x832`, `720p -> 720x1280`, `1080p -> 1072x1920`
    """
    div = max(1, int(spatial_divisor))
    raw = str(tier_name or "").strip().lower()
    if raw == "480p":
        h, w = (480 // div) * div, (832 // div) * div
        return "480p", h, w
    if raw == "720p":
        h, w = (720 // div) * div, (1280 // div) * div
        return "720p", h, w
    if raw == "1080p":
        h, w = (1080 // div) * div, (1920 // div) * div
        return "1080p", h, w
    if "x" in raw:
        parts = raw.split("x", 1)
        h, w = int(parts[0].strip()), int(parts[1].strip())
        if h <= 0 or w <= 0:
            raise ValueError(f"Invalid resolution bucket `{tier_name}`: dimensions must be positive.")
        if h % div != 0 or w % div != 0:
            raise ValueError(
                f"Custom resolution bucket `{tier_name}` ({h}x{w}) is not divisible by spatial_divisor={div}."
            )
        return f"{h}x{w}", h, w
    raise ValueError(
        f"Unsupported resolution bucket `{tier_name}`. Expected `480p`, `720p`, `1080p`, or `HxW`."
    )


def estimate_vfi_bucket_tokens(
    height: int,
    width: int,
    num_frames: int,
    vfi_stride: int,
    vfi_cond_mode: str = "framewise",
    spatial_divisor: int = 32,
) -> int:
    """Compute exact DiT sequence length `L` for a `(H, W, num_frames, vfi_stride, cond_mode)` cell."""
    tokens_per_slot = (int(height) // int(spatial_divisor)) * (int(width) // int(spatial_divisor))
    t_tgt = (int(num_frames) - 1) // 4 + 1
    if is_vfi_token_cond_mode(vfi_cond_mode):
        n_kf = (int(num_frames) - 1) // int(vfi_stride) + 1
        return (t_tgt + n_kf) * tokens_per_slot
    return t_tgt * tokens_per_slot


def parse_res_buckets_spec(
    res_buckets_str: Optional[str] = None,
    res_weights_str: Optional[str] = None,
    spatial_divisor: int = 32,
) -> tuple[list[tuple[str, int, int]], dict[str, float]]:
    if res_buckets_str and str(res_buckets_str).strip():
        raw_tiers = [tok.strip() for tok in str(res_buckets_str).split(",") if tok.strip()]
    else:
        raw_tiers = list(DEFAULT_RES_BUCKETS)

    seen: set[str] = set()
    tier_list: list[tuple[str, int, int]] = []
    for t in raw_tiers:
        cname, h, w = resolve_res_tier_dims(t, spatial_divisor=spatial_divisor)
        if cname not in seen:
            seen.add(cname)
            tier_list.append((cname, h, w))
    if not tier_list:
        raise ValueError("At least one resolution bucket must be specified.")
    # Sort ascending by pixel area so lowest tier is always index 0
    tier_list.sort(key=lambda item: (item[1] * item[2], item[1], item[2]))

    weights: dict[str, float] = {}
    if res_weights_str and str(res_weights_str).strip():
        for part in str(res_weights_str).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                k, v = part.split(":", 1)
            elif "=" in part:
                k, v = part.split("=", 1)
            else:
                raise ValueError(
                    f"Invalid `--vfi_res_bucket_weights` entry `{part}`; expected `tier:weight` (e.g. `480p:0.2,720p:0.4,1080p:0.4`)."
                )
            cname, _, _ = resolve_res_tier_dims(k.strip(), spatial_divisor=spatial_divisor)
            w_val = float(v.strip())
            if w_val < 0.0:
                raise ValueError(f"Resolution bucket weight must be >= 0, got `{part}`.")
            weights[cname] = w_val
        resolved_w = {name: weights.get(name, 0.0) for name, _, _ in tier_list}
    else:
        resolved_w = {}
        for name, _, _ in tier_list:
            resolved_w[name] = float(DEFAULT_RES_BUCKET_WEIGHTS.get(name, 1.0))

    tot_w = sum(resolved_w.values())
    if tot_w <= 0.0:
        raise ValueError(f"Sum of resolution bucket weights must be > 0, got {resolved_w}.")
    resolved_w = {k: v / tot_w for k, v in resolved_w.items() if v > 0.0}
    tier_list = [item for item in tier_list if item[0] in resolved_w]
    return tier_list, resolved_w


def parse_strides_spec(
    strides_str: Optional[str] = None,
    stride_weights_str: Optional[str] = None,
    vfi_cond_mode: str = "framewise",
) -> tuple[list[int], dict[int, float]]:
    if strides_str and str(strides_str).strip():
        strides = sorted({int(tok.strip()) for tok in str(strides_str).split(",") if tok.strip()})
    else:
        strides = list(DEFAULT_MULTI_STRIDES)

    if not strides:
        raise ValueError("At least one VFI stride must be specified.")
    for s in strides:
        if s < 1:
            raise ValueError(f"VFI stride must be >= 1, got {s}.")
        if vfi_cond_mode in ("framewise", "framewise_token") and (s < 4 or s % 4 != 0):
            raise ValueError(
                f"Multi-stride training under `{vfi_cond_mode}` requires slot-aligned strides (>= 4 and divisible by 4, "
                f"e.g. 4, 8, 16), got stride={s}."
            )

    if stride_weights_str and str(stride_weights_str).strip():
        raw_w: dict[int, float] = {}
        for part in str(stride_weights_str).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                k, v = part.split(":", 1)
            elif "=" in part:
                k, v = part.split("=", 1)
            else:
                raise ValueError(
                    f"Invalid `--vfi_stride_weights` entry `{part}`; expected `stride:weight` (e.g. `4:0.5,8:0.3,16:0.2`)."
                )
            sk = int(k.strip())
            wv = float(v.strip())
            if wv < 0.0:
                raise ValueError(f"Stride weight must be >= 0, got `{part}`.")
            raw_w[sk] = wv
        resolved_w = {s: raw_w.get(s, 0.0) for s in strides}
    else:
        resolved_w = {s: float(DEFAULT_STRIDE_WEIGHTS.get(s, 1.0)) for s in strides}

    tot_w = sum(resolved_w.values())
    if tot_w <= 0.0:
        raise ValueError(f"Sum of stride weights must be > 0, got {resolved_w}.")
    resolved_w = {k: v / tot_w for k, v in resolved_w.items() if v > 0.0}
    strides = [s for s in strides if s in resolved_w]
    return strides, resolved_w


def _parse_length_weight_list(spec: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            k, v = item.split(":", 1)
            n_f = int(k.strip())
            w_f = float(v.strip())
        else:
            n_f = int(item)
            w_f = 1.0
        if n_f < 5 or (n_f - 1) % 4 != 0:
            raise ValueError(
                f"Invalid VFI clip length `num_frames={n_f}` in `{spec}`: must satisfy `4m + 1` (>= 5)."
            )
        if w_f < 0.0:
            raise ValueError(f"Length weight must be >= 0, got `{item}`.")
        if w_f > 0.0:
            out[n_f] = out.get(n_f, 0.0) + w_f
    if not out:
        raise ValueError(f"No positive-weight clip lengths parsed from `{spec}`.")
    return out


def parse_length_schedule_spec(
    schedule_str: Optional[str],
    tier_names: Sequence[str],
    spatial_divisor: int = 32,
) -> dict[str, dict[int, float]]:
    """
    Parse `--vfi_length_schedule` supporting:
      1) `None` / empty: Token-Budget default schedule (`480p` up to 65f, `720p` up to 65f, `1080p` biased to 17f/33f).
      2) Per-tier syntax: `"480p=17:0.2,33:0.3,65:0.5;720p=17:0.3,33:0.4,65:0.3;1080p=17:0.5,33:0.5"`
      3) Global list applied to every tier: `"17,33,49,65"` or `"17:0.25,33:0.35,49:0.2,65:0.2"`
    """
    if not schedule_str or not str(schedule_str).strip():
        return {
            t: dict(DEFAULT_TOKEN_BUDGET_LENGTH_SCHEDULE.get(t, DEFAULT_FALLBACK_LENGTH_WEIGHTS))
            for t in tier_names
        }

    s = str(schedule_str).strip()
    if "=" not in s and ";" not in s:
        global_map = _parse_length_weight_list(s)
        return {t: dict(global_map) for t in tier_names}

    parsed_by_tier: dict[str, dict[int, float]] = {}
    for seg in s.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        if "=" not in seg:
            raise ValueError(
                f"Invalid per-tier `--vfi_length_schedule` segment `{seg}`; expected `tier=len[:w],...`."
            )
        t_raw, l_raw = seg.split("=", 1)
        cname, _, _ = resolve_res_tier_dims(t_raw.strip(), spatial_divisor=spatial_divisor)
        parsed_by_tier[cname] = _parse_length_weight_list(l_raw.strip())

    result: dict[str, dict[int, float]] = {}
    for t in tier_names:
        if t in parsed_by_tier:
            result[t] = dict(parsed_by_tier[t])
        else:
            result[t] = dict(DEFAULT_TOKEN_BUDGET_LENGTH_SCHEDULE.get(t, DEFAULT_FALLBACK_LENGTH_WEIGHTS))
    return result


def build_vfi_bucket_specs(
    res_buckets_str: Optional[str] = None,
    res_weights_str: Optional[str] = None,
    strides_str: Optional[str] = None,
    stride_weights_str: Optional[str] = None,
    length_schedule_str: Optional[str] = None,
    vfi_cond_mode: str = "framewise",
    spatial_divisor: int = 32,
    max_num_frames: int = 65,
    max_tokens: Optional[int] = DEFAULT_MAX_TOKENS,
) -> tuple[list[VFIBucketSpec], dict[str, tuple[int, int]], list[int], list[str]]:
    """
    Construct validated, normalized Token-Budget `(res_tier, num_frames, vfi_stride)` buckets.
    Returns `(buckets, tier_dims_map, active_strides, pruned_notes)`.
    """
    if vfi_cond_mode == "repeat":
        raise ValueError(
            "Multi-resolution / multi-stride / variable-length bucketing is designed for `framewise`, "
            "`framewise_token`, and `pre_interp` (where keyframes do not require `4k+1` 3D VAE keyframe counts); "
            "`repeat` mode is not supported."
        )

    tier_list, res_weights = parse_res_buckets_spec(
        res_buckets_str=res_buckets_str,
        res_weights_str=res_weights_str,
        spatial_divisor=spatial_divisor,
    )
    tier_names = [t[0] for t in tier_list]
    tier_dims = {name: (h, w) for name, h, w in tier_list}

    strides, stride_weights = parse_strides_spec(
        strides_str=strides_str,
        stride_weights_str=stride_weights_str,
        vfi_cond_mode=vfi_cond_mode,
    )
    length_schedule = parse_length_schedule_spec(
        schedule_str=length_schedule_str,
        tier_names=tier_names,
        spatial_divisor=spatial_divisor,
    )

    eff_max_tokens = DEFAULT_MAX_TOKENS if max_tokens is None else int(max_tokens)
    raw_entries: list[tuple[str, int, int, int, int, float, int]] = []
    pruned_notes: list[str] = []

    for tier_name, h, w in tier_list:
        rw = res_weights[tier_name]
        len_map = length_schedule[tier_name]
        for stride in strides:
            sw = stride_weights[stride]
            valid_lens: list[tuple[int, float, int]] = []
            for n_frames, lw in sorted(len_map.items()):
                if n_frames > int(max_num_frames):
                    continue
                if n_frames < stride + 1:
                    continue
                if (n_frames - 1) % 4 != 0 or (n_frames - 1) % stride != 0:
                    continue
                est_tok = estimate_vfi_bucket_tokens(
                    height=h,
                    width=w,
                    num_frames=n_frames,
                    vfi_stride=stride,
                    vfi_cond_mode=vfi_cond_mode,
                    spatial_divisor=spatial_divisor,
                )
                if eff_max_tokens > 0 and est_tok > eff_max_tokens:
                    pruned_notes.append(
                        f"{tier_name}_{n_frames}f_{stride}x ({est_tok:,} tok > max_tokens={eff_max_tokens:,})"
                    )
                    continue
                valid_lens.append((n_frames, float(lw), est_tok))

            if not valid_lens:
                pruned_notes.append(
                    f"{tier_name}_*_{stride}x (no valid lengths remaining after stride/token filter)"
                )
                continue

            lw_sum = sum(x[1] for x in valid_lens)
            for n_frames, lw, est_tok in valid_lens:
                cell_w = rw * sw * (lw / lw_sum)
                raw_entries.append((tier_name, h, w, n_frames, stride, cell_w, est_tok))

    if not raw_entries:
        raise ValueError(
            f"No valid VFI training buckets remained for cond_mode='{vfi_cond_mode}', "
            f"spatial_divisor={spatial_divisor}, max_tokens={eff_max_tokens}. Pruned: {pruned_notes}"
        )

    tot_w = sum(e[5] for e in raw_entries)
    buckets: list[VFIBucketSpec] = []
    for bid, (tier_name, h, w, n_frames, stride, cell_w, est_tok) in enumerate(raw_entries):
        buckets.append(
            VFIBucketSpec(
                bucket_id=bid,
                name=f"{tier_name}_{n_frames}f_{stride}x",
                res_tier=tier_name,
                height=h,
                width=w,
                num_frames=n_frames,
                vfi_stride=stride,
                weight=cell_w / tot_w,
                est_tokens=est_tok,
                spatial_divisor=int(spatial_divisor),
            )
        )

    active_strides = sorted({b.vfi_stride for b in buckets})
    return buckets, tier_dims, active_strides, pruned_notes


def assign_entries_to_bucket_pools(
    buckets: list[VFIBucketSpec],
    tier_dims: dict[str, tuple[int, int]],
    orig_widths: np.ndarray,
    orig_heights: np.ndarray,
    res_sampling_mode: str = "allow_downscale",
    world_size: int = 1,
    max_avail_frames: Optional[np.ndarray] = None,
) -> tuple[list[VFIBucketSpec], dict[int, np.ndarray], dict]:
    """
    Map dataset indices `0..N-1` into per-bucket eligible pools with **strict zero-upscaling**:
      - Each entry's native max tier is the highest tier `(th, tw)` with `orig_h >= th and orig_w >= tw`
        (unknown/small entries default to the lowest tier so they are never upscaled).
      - `res_sampling_mode == "allow_downscale"` (default):
          * Every tier `t` accepts all entries with `max_tier >= t` (zero upscaling; `1080p` clips can
            also supply `720p` and `480p` buckets so `720p` preserves full-corpus diversity while native
            `720p` clips never upscale to `1080p`).
      - `res_sampling_mode == "native_tier"`:
          * Lowest tier (e.g. `480p`): all entries (full-corpus anti-forgetting coverage).
          * Higher tiers (e.g. `720p`, `1080p`): entries whose `max_tier == tier`.
            If an intermediate tier (e.g. `720p`) has fewer than `world_size` native clips,
            automatically falls back to `max_tier >= tier` (downscaling higher-res clips, never upscaling).

    Drops any bucket whose eligible pool is empty, re-indexes remaining buckets `0..K-1`,
    and renormalizes weights.
    """
    mode = str(res_sampling_mode or "allow_downscale").strip().lower()
    if mode not in VFI_RES_SAMPLING_MODES:
        raise ValueError(
            f"Unsupported `res_sampling_mode='{res_sampling_mode}'`; expected one of {VFI_RES_SAMPLING_MODES}."
        )

    n_entries = int(len(orig_widths))
    if n_entries == 0:
        raise ValueError("Cannot assign buckets on an empty dataset.")

    # Tiers ordered ascending by area: index 0 is lowest (e.g. 480p), index -1 is highest (e.g. 1080p)
    ordered_tiers = sorted(tier_dims.items(), key=lambda kv: (kv[1][0] * kv[1][1], kv[1][0], kv[1][1]))
    tier_to_rank = {name: rank for rank, (name, _) in enumerate(ordered_tiers)}
    lowest_tier_name = ordered_tiers[0][0]

    entry_tier_rank = np.zeros((n_entries,), dtype=np.int16)
    w_arr = np.asarray(orig_widths, dtype=np.int32)
    h_arr = np.asarray(orig_heights, dtype=np.int32)
    for rank, (_, (th, tw)) in enumerate(ordered_tiers):
        if rank == 0:
            continue
        qual = (h_arr >= int(th)) & (w_arr >= int(tw))
        entry_tier_rank[qual] = int(rank)

    native_counts = {
        name: int(np.sum(entry_tier_rank == rank)) for rank, (name, _) in enumerate(ordered_tiers)
    }

    tier_pools: dict[str, np.ndarray] = {}
    fallback_notes: list[str] = []
    ws = max(1, int(world_size))
    for rank, (tname, _) in enumerate(ordered_tiers):
        if mode == "allow_downscale" or rank == 0:
            mask = entry_tier_rank >= rank if rank > 0 else np.ones((n_entries,), dtype=bool)
            tier_pools[tname] = np.flatnonzero(mask).astype(np.int64)
        else:
            native_idx = np.flatnonzero(entry_tier_rank == rank).astype(np.int64)
            is_highest = rank == (len(ordered_tiers) - 1)
            if (len(native_idx) < ws) and (not is_highest):
                downscale_idx = np.flatnonzero(entry_tier_rank >= rank).astype(np.int64)
                if len(downscale_idx) > len(native_idx):
                    fallback_notes.append(
                        f"Tier `{tname}` had only {len(native_idx)} native clip(s) (< world_size={ws}); "
                        f"falling back to >= `{tname}` pool ({len(downscale_idx)} clips, downscale-only)."
                    )
                    tier_pools[tname] = downscale_idx
                else:
                    tier_pools[tname] = native_idx
            else:
                tier_pools[tname] = native_idx

    avail_arr = np.asarray(max_avail_frames, dtype=np.int32) if max_avail_frames is not None else None
    kept_raw: list[tuple[VFIBucketSpec, np.ndarray]] = []
    dropped_empty: list[str] = []

    for b in buckets:
        base_pool = tier_pools.get(b.res_tier, np.empty((0,), dtype=np.int64))
        if avail_arr is not None and len(base_pool) > 0:
            pool = base_pool[avail_arr[base_pool] >= int(b.num_frames)]
        else:
            pool = base_pool
        if len(pool) == 0:
            dropped_empty.append(b.name)
            continue
        kept_raw.append((b, pool))

    if not kept_raw:
        raise ValueError(
            f"All VFI buckets have 0 eligible dataset entries! native_tier_counts={native_counts}, "
            f"tier_dims={tier_dims}."
        )

    if dropped_empty:
        warnings.warn(
            f"[VFI Buckets] Dropped {len(dropped_empty)} empty bucket(s) with 0 eligible clips "
            f"(zero-upscale enforced): {dropped_empty}. Renormalizing remaining bucket weights.",
            UserWarning,
            stacklevel=2,
        )

    tot_w = sum(b.weight for b, _ in kept_raw)
    final_buckets: list[VFIBucketSpec] = []
    final_pools: dict[int, np.ndarray] = {}
    for new_id, (b, pool) in enumerate(kept_raw):
        final_buckets.append(
            VFIBucketSpec(
                bucket_id=new_id,
                name=b.name,
                res_tier=b.res_tier,
                height=b.height,
                width=b.width,
                num_frames=b.num_frames,
                vfi_stride=b.vfi_stride,
                weight=b.weight / tot_w,
                est_tokens=b.est_tokens,
                spatial_divisor=b.spatial_divisor,
            )
        )
        final_pools[new_id] = pool

    audit = {
        "res_sampling_mode": mode,
        "lowest_tier": lowest_tier_name,
        "native_tier_counts": native_counts,
        "tier_pool_sizes": {k: int(len(v)) for k, v in tier_pools.items()},
        "fallback_notes": fallback_notes,
        "dropped_empty_buckets": dropped_empty,
    }
    return final_buckets, final_pools, audit


def encode_bucket_task_id(sample_idx: int, bucket_id: int, num_buckets: int) -> int:
    return int(sample_idx) * int(num_buckets) + int(bucket_id)


def decode_bucket_task_id(task_id: int, num_buckets: int) -> tuple[int, int]:
    nb = int(num_buckets)
    return int(task_id) // nb, int(task_id) % nb


def compute_bucket_config_fingerprint(
    buckets: Sequence[VFIBucketSpec],
    res_sampling_mode: str,
    max_tokens: Optional[int],
    use_manifest_weights: bool,
) -> str:
    payload = {
        "res_sampling_mode": str(res_sampling_mode),
        "max_tokens": int(max_tokens) if max_tokens is not None else None,
        "use_manifest_weights": bool(use_manifest_weights),
        "buckets": [
            (b.name, b.height, b.width, b.num_frames, b.vfi_stride, round(b.weight, 8))
            for b in buckets
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def format_bucket_schedule_summary(
    buckets: Sequence[VFIBucketSpec],
    bucket_pools: dict[int, np.ndarray],
    audit: dict,
    pruned_notes: Sequence[str] = (),
) -> str:
    res_prob: dict[str, float] = {}
    stride_prob: dict[int, float] = {}
    len_prob: dict[int, float] = {}
    exp_tokens = 0.0
    max_tok = 0
    for b in buckets:
        res_prob[b.res_tier] = res_prob.get(b.res_tier, 0.0) + b.weight
        stride_prob[b.vfi_stride] = stride_prob.get(b.vfi_stride, 0.0) + b.weight
        len_prob[b.num_frames] = len_prob.get(b.num_frames, 0.0) + b.weight
        exp_tokens += b.weight * b.est_tokens
        max_tok = max(max_tok, b.est_tokens)

    lines = [
        "=================== VFI Multi-Bucket Token-Budget Schedule ===================",
        f"  Mode         : res_sampling_mode={audit.get('res_sampling_mode')} | active_buckets={len(buckets)}",
        f"  Native Tiers : {audit.get('native_tier_counts')} | Pool sizes: {audit.get('tier_pool_sizes')}",
        "  Res Mix      : " + ", ".join(f"{k}={v*100:.1f}%" for k, v in res_prob.items()),
        "  Stride Mix   : " + ", ".join(f"{k}x={v*100:.1f}%" for k, v in sorted(stride_prob.items())),
        "  Length Mix   : " + ", ".join(f"{k}f={v*100:.1f}%" for k, v in sorted(len_prob.items())),
        f"  Token Stats  : expected={exp_tokens:,.0f} tok/step | max={max_tok:,} tok/step",
    ]
    for note in audit.get("fallback_notes", ()):
        lines.append(f"  [Fallback]   : {note}")
    if pruned_notes:
        lines.append(f"  [TokenCap]   : pruned {len(pruned_notes)} bucket(s): {', '.join(pruned_notes[:6])}" + (" ..." if len(pruned_notes) > 6 else ""))
    lines.append(f"  {'id':>2}  {'bucket':<18} {'HxW':<11} {'F':>3} {'S':>3} {'tokens':>8} {'pool':>7} {'prob':>7}")
    for b in buckets:
        psz = int(len(bucket_pools[b.bucket_id]))
        lines.append(
            f"  {b.bucket_id:>2}  {b.name:<18} {b.height}x{b.width:<6} {b.num_frames:>3} {b.vfi_stride:>2}x "
            f"{b.est_tokens:>8,} {psz:>7,} {b.weight*100:>6.2f}%"
        )
    lines.append("==============================================================================")
    return "\n".join(lines)


class SynchronizedVFIBucketSampler(torch.utils.data.Sampler[int]):
    """
    Deterministic, communication-free distributed bucket sampler aligned with Accelerate's
    `BatchSamplerShard._iter_with_no_split` (`idx % world_size == rank`).

    Yields `num_micro_steps_per_epoch * world_size` encoded integer task IDs grouped in
    contiguous `world_size`-sized blocks where every rank in block `m` shares the EXACT same
    `bucket_id` `(H, W, num_frames, vfi_stride)`. Call `set_epoch(epoch_id)` before each epoch
    (deterministic on all ranks given shared `base_seed`), enabling exact `--auto_resume` via
    `accelerator.skip_first_batches`.
    """

    def __init__(
        self,
        buckets: Sequence[VFIBucketSpec],
        bucket_pools: dict[int, np.ndarray],
        dataset_len: int,
        world_size: int = 1,
        base_seed: int = 42,
        sampling_weights: Optional[np.ndarray] = None,
        num_micro_steps_per_epoch: Optional[int] = None,
    ):
        if len(buckets) == 0:
            raise ValueError("`buckets` must be non-empty.")
        self.buckets = list(buckets)
        self.num_buckets = len(self.buckets)
        self.bucket_pools = {int(k): np.asarray(v, dtype=np.int64) for k, v in bucket_pools.items()}
        self.world_size = max(1, int(world_size))
        self.base_seed = int(base_seed)
        self.dataset_len = max(1, int(dataset_len))
        self.num_micro_steps_per_epoch = (
            max(1, int(num_micro_steps_per_epoch))
            if num_micro_steps_per_epoch is not None
            else max(1, int(math.ceil(self.dataset_len / self.world_size)))
        )
        self.epoch = 0

        probs = np.asarray([float(b.weight) for b in self.buckets], dtype=np.float64)
        probs = probs / probs.sum()
        self.bucket_probs = probs

        # Optional per-entry sampling probabilities inside each bucket pool
        self.bucket_entry_probs: Optional[dict[int, np.ndarray]] = None
        if sampling_weights is not None:
            w_all = np.asarray(sampling_weights, dtype=np.float64)
            self.bucket_entry_probs = {}
            for bid, pool in self.bucket_pools.items():
                pw = np.maximum(w_all[pool % len(w_all)], 0.0)
                s = float(pw.sum())
                if s > 0.0:
                    self.bucket_entry_probs[bid] = pw / s
                else:
                    self.bucket_entry_probs[bid] = np.full((len(pool),), 1.0 / len(pool), dtype=np.float64)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_micro_steps_per_epoch * self.world_size

    def _build_epoch_bucket_schedule(self, rng: np.random.Generator) -> np.ndarray:
        """Exact stratified count allocation per epoch followed by a deterministic permutation."""
        m = self.num_micro_steps_per_epoch
        exact = self.bucket_probs * float(m)
        counts = np.floor(exact).astype(np.int64)
        rem = int(m - int(counts.sum()))
        if rem > 0:
            frac = exact - counts
            # Deterministic tie-breaking by small RNG jitter
            order = np.argsort(-(frac + rng.uniform(0.0, 1e-12, size=self.num_buckets)))
            counts[order[:rem]] += 1
        sched = np.repeat(np.arange(self.num_buckets, dtype=np.int64), counts)
        rng.shuffle(sched)
        return sched

    def __iter__(self):
        rng = np.random.default_rng(self.base_seed + self.epoch * 1_000_003)
        bucket_sched = self._build_epoch_bucket_schedule(rng)
        ws = self.world_size
        nb = self.num_buckets

        if self.bucket_entry_probs is None:
            # Without-replacement cycling cursors per bucket (minimal repetition, high diversity)
            cursors: dict[int, tuple[np.ndarray, int]] = {}
            for bid, pool in self.bucket_pools.items():
                perm = pool.copy()
                rng.shuffle(perm)
                cursors[bid] = (perm, 0)

            for bid_raw in bucket_sched:
                bid = int(bid_raw)
                perm, pos = cursors[bid]
                pool_len = len(perm)
                picked: list[int] = []
                while len(picked) < ws:
                    need = ws - len(picked)
                    if pos + need <= pool_len:
                        picked.extend(int(x) for x in perm[pos : pos + need])
                        pos += need
                    else:
                        if pos < pool_len:
                            picked.extend(int(x) for x in perm[pos:])
                        perm = self.bucket_pools[bid].copy()
                        rng.shuffle(perm)
                        pos = 0
                cursors[bid] = (perm, pos)
                for s_idx in picked:
                    yield encode_bucket_task_id(s_idx, bid, nb)
        else:
            # Weighted sampling per bucket
            for bid_raw in bucket_sched:
                bid = int(bid_raw)
                pool = self.bucket_pools[bid]
                p = self.bucket_entry_probs[bid]
                replace = len(pool) < ws
                chosen = rng.choice(pool, size=ws, replace=replace, p=p)
                for s_idx in chosen:
                    yield encode_bucket_task_id(int(s_idx), bid, nb)
