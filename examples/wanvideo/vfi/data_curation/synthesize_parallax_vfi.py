"""
2.5D Multi-Layer Parallax & Thin-Structure Occlusion VFI Sequence Synthesizer.

Generates physically consistent 65-frame (480x832 default) VFI training clips with:
  - Real high-resolution background photo pool (e.g. extracted from Inter4K / BVI-HFR / BVI-VFI)
    and optional real RGBA foreground sprite pool (`--fg_rgba_dir`), with procedural fallback;
  - Zero-clamping continuous 2.5D affine background camera motion (pan + smooth zoom + micro-roll);
  - 2-4 depth-ordered foreground layers with non-linear crossing trajectories (quadratic arcs,
    Lissajous/pendulum swings, zoom-acceleration), subtle color harmonization, soft cast shadow,
    and premultiplied-alpha anti-aliased compositing (zero dark halo / bicubic ringing);
  - 4 types of infinite-span, sub-pixel anti-aliased thin foreground occluders (`bars_tilted`,
    `mesh_lattice`, `branches_wires`, `parallax_posts` with optional near-camera bokeh blur);
  - Configurable shutter-blur mix (zero-blur crisp GT + linear-light I^2.2 180-deg integration);
  - Short-GOP high-quality MP4 output (`libx264`, CRF 14, `g=16`, `-an`, atomic write) or
    lossless PNG frame folders (`--output_format {mp4,png}`);
  - 240x416 proxy-scale GPU scoring calibrated 1:1 with `OpenVidHD` / external `HFR` corpora;
  - Lock-free `torchrun` 8-GPU sharding + `--resume` crash recovery.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation._video_decode_worker import (
    fast_validate_video_container,
)
from examples.wanvideo.vfi.data_curation.quality_metrics import (
    FLOW_BACKENDS,
    VFIMotionComplexityScorer,
    compute_composite_vfi_score,
    compute_linear_interp_gain,
    compute_spatial_cleanliness_metrics,
    compute_temporal_integrity_metrics,
    passes_hard_quality_gates,
)
from examples.wanvideo.vfi.data_curation.schema import (
    MOTION_BUCKETS,
    CuratedWindowRecord,
    CurationGateConfig,
    assign_motion_bucket,
    load_window_records_jsonl,
    save_window_records_jsonl,
)
from examples.wanvideo.vfi.data_curation.score_synth_clips import (
    SYNTH_DEFAULT_AESTHETIC_SCORE,
    compute_score_config_fingerprint,
    score_single_synth_clip,
)
from examples.wanvideo.vfi.video_io import count_video_frames_passthrough

SYNTH_PARALLAX_VERSION = "v2_nyquist_articulated"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
SPRITE_SHAPE_FAMILIES: tuple[str, ...] = (
    "organic_multi_lobe",
    "rounded_poly",
    "perforated_ring",
    "curved_arc",
    "toothed_gear_asym",
    "propeller_asym",
    "jagged_canopy",
    "perforated_grid",
)
OCCLUDER_TYPES: tuple[str, ...] = (
    "bars_tilted",
    "mesh_lattice",
    "branches_wires",
    "parallax_posts",
)
DIFFICULTY_PROFILES: dict[str, tuple[tuple[str, float], ...]] = {
    # Focuses on complex non-linear medium/hard/extreme motion (ideal for VFI curation & annealing)
    "hard_extreme": (("medium", 0.15), ("hard", 0.45), ("extreme", 0.40)),
    # Covers all four motion buckets
    "balanced": (("easy", 0.10), ("medium", 0.25), ("hard", 0.40), ("extreme", 0.25)),
    # Stress-test preset dominated by large displacements
    "extreme_heavy": (("hard", 0.35), ("extreme", 0.65)),
}


def _list_images(images_dir: Optional[str], list_file: Optional[str] = None) -> list[str]:
    if list_file and os.path.isfile(list_file):
        base = os.path.abspath(images_dir) if images_dir else os.path.dirname(os.path.abspath(list_file))
        found: list[str] = []
        with open(list_file, "r", encoding="utf-8") as f:
            for ln in f:
                tok = ln.strip()
                if not tok or tok.startswith("#"):
                    continue
                cand = tok if os.path.isabs(tok) else os.path.join(base, tok)
                if os.path.isfile(cand) and os.path.splitext(cand)[1].lower() in IMAGE_EXTS:
                    found.append(cand)
        return sorted(found)

    if not images_dir or not os.path.isdir(images_dir):
        return []
    found = []
    for root, dirs, files in os.walk(images_dir):
        dirs.sort()
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                found.append(os.path.join(root, fn))
    return found


def compute_parallax_render_fingerprint(
    height: int,
    width: int,
    num_frames: int,
    vfi_stride: int,
    occluder_prob: float,
    shutter_subframes: int,
    shutter_blur_prob: Optional[float],
    difficulty_profile: str,
    output_format: str,
    crf: int,
    gop: int,
    fps: float,
    seed: int,
    bg_pool_count: int,
    bg_list_file: Optional[str],
    fg_rgba_count: int,
    articulation_prob: float,
) -> str:
    payload = {
        "generator_version": SYNTH_PARALLAX_VERSION,
        "height": int(height),
        "width": int(width),
        "num_frames": int(num_frames),
        "vfi_stride": int(vfi_stride),
        "occluder_prob": round(float(occluder_prob), 4),
        "shutter_subframes": int(shutter_subframes),
        "shutter_blur_prob": None if shutter_blur_prob is None else round(float(shutter_blur_prob), 4),
        "difficulty_profile": str(difficulty_profile),
        "output_format": str(output_format),
        "crf": int(crf),
        "gop": int(gop),
        "fps": round(float(fps), 3),
        "seed": int(seed),
        "bg_pool_count": int(bg_pool_count),
        "bg_list_file": os.path.basename(bg_list_file) if bg_list_file else "",
        "fg_rgba_count": int(fg_rgba_count),
        "articulation_prob": round(float(articulation_prob), 4),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:16]


class _ImagePoolCache:
    """Bounded per-process LRU cache of decoded RGB/RGBA NumPy uint8 arrays."""

    def __init__(self, max_items: int = 64):
        self.max_items = max(0, int(max_items))
        self._store: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()

    def get(self, path: str, mode: str = "RGB") -> np.ndarray:
        key = (path, mode)
        if self.max_items > 0 and key in self._store:
            self._store.move_to_end(key)
            return self._store[key]

        with Image.open(path) as im:
            arr = np.asarray(im.convert(mode), dtype=np.uint8)

        if self.max_items > 0:
            self._store[key] = arr
            if len(self._store) > self.max_items:
                self._store.popitem(last=False)
        return arr


def _generate_procedural_high_freq_canvas(h: int, w: int, rng: random.Random, device: torch.device) -> torch.Tensor:
    """
    Generate a rich multi-frequency textured `(3, H, W)` float32 canvas in `[0, 255]` when no external
    high-resolution photo directory is supplied (or during standalone unit tests).
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    canvas = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    base_colors = [rng.uniform(40.0, 200.0) for _ in range(3)]
    for c in range(3):
        canvas[c] = base_colors[c]

    for _ in range(6):
        fx = rng.uniform(3.0, 28.0)
        fy = rng.uniform(3.0, 28.0)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        amp = rng.uniform(12.0, 36.0)
        wave = torch.sin(fx * xx + fy * yy + phase)
        for c in range(3):
            canvas[c] += amp * rng.uniform(0.4, 1.0) * wave

    for _ in range(10):
        cx = rng.uniform(-0.85, 0.85)
        cy = rng.uniform(-0.85, 0.85)
        rw = rng.uniform(0.04, 0.22)
        rh = rng.uniform(0.04, 0.22)
        mask = ((xx - cx).abs() < rw) & ((yy - cy).abs() < rh)
        col = [rng.uniform(15.0, 240.0) for _ in range(3)]
        for c in range(3):
            canvas[c] = torch.where(mask, torch.full_like(canvas[c], col[c]), canvas[c])

    return torch.clamp(canvas, 0.0, 255.0)


def _load_or_make_canvas(
    img_pool: list[str],
    min_h: int,
    min_w: int,
    rng: random.Random,
    device: torch.device,
    img_cache: Optional[_ImagePoolCache] = None,
    avoid_paths: Optional[set[str]] = None,
    scale_jitter: tuple[float, float] = (1.02, 1.40),
) -> tuple[torch.Tensor, str]:
    """
    Load a real photo from `img_pool`, aspect-preservingly resize with random scale jitter so full
    scene context is retained, randomly crop exact `(3, min_h, min_w)`, and apply 50% horizontal flip.
    Falls back to procedural canvas if `img_pool` is empty.
    """
    if img_pool:
        chosen = rng.choice(img_pool)
        if avoid_paths and len(img_pool) > len(avoid_paths):
            for _ in range(6):
                cand = rng.choice(img_pool)
                if cand not in avoid_paths:
                    chosen = cand
                    break

        if img_cache is not None:
            rgb_np = img_cache.get(chosen, mode="RGB")
        else:
            with Image.open(chosen) as im:
                rgb_np = np.asarray(im.convert("RGB"), dtype=np.uint8)

        h0, w0 = int(rgb_np.shape[0]), int(rgb_np.shape[1])
        base_scale = max(float(min_h) / max(h0, 1), float(min_w) / max(w0, 1))
        jitter = rng.uniform(scale_jitter[0], scale_jitter[1])
        if base_scale >= 1.0:
            eff_scale = base_scale * min(jitter, 1.15)
        else:
            eff_scale = min(1.0, base_scale * jitter)

        new_w = max(min_w, int(math.ceil(w0 * eff_scale)))
        new_h = max(min_h, int(math.ceil(h0 * eff_scale)))
        if (new_w, new_h) != (w0, h0):
            pil_im = Image.fromarray(rgb_np, mode="RGB").resize((new_w, new_h), Image.Resampling.BICUBIC)
            rgb_np = np.asarray(pil_im, dtype=np.uint8)

        y0 = rng.randint(0, max(0, rgb_np.shape[0] - min_h))
        x0 = rng.randint(0, max(0, rgb_np.shape[1] - min_w))
        crop_np = rgb_np[y0 : y0 + min_h, x0 : x0 + min_w, :]
        if rng.random() < 0.5:
            crop_np = np.ascontiguousarray(crop_np[:, ::-1, :])

        arr = torch.from_numpy(np.ascontiguousarray(crop_np)).to(device=device, dtype=torch.float32).permute(2, 0, 1)
        return arr.contiguous(), os.path.basename(chosen)

    return _generate_procedural_high_freq_canvas(min_h, min_w, rng, device), "procedural"


def _load_rgba_sprite(
    rgba_pool: list[str],
    target_h: int,
    target_w: int,
    rng: random.Random,
    device: torch.device,
    img_cache: Optional[_ImagePoolCache] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor, str]]:
    """
    Load a real foreground RGBA cutout from `rgba_pool`, tight-crop around non-transparent pixels,
    and fit inside `(target_h, target_w)` with a 4px transparent safety border.
    Returns `(rgb_3hw, alpha_1hw, basename)` or `None` if image has degenerate alpha.
    """
    if not rgba_pool:
        return None
    chosen = rng.choice(rgba_pool)
    if img_cache is not None:
        rgba_np = img_cache.get(chosen, mode="RGBA")
    else:
        with Image.open(chosen) as im:
            rgba_np = np.asarray(im.convert("RGBA"), dtype=np.uint8)

    alpha_u8 = rgba_np[:, :, 3]
    ys, xs = np.nonzero(alpha_u8 > 8)
    if ys.size < 64:
        return None
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    crop = rgba_np[y_min:y_max, x_min:x_max, :]
    if rng.random() < 0.5:
        crop = np.ascontiguousarray(crop[:, ::-1, :])

    pad = 4
    inner_h = max(16, target_h - 2 * pad)
    inner_w = max(16, target_w - 2 * pad)
    ch, cw = crop.shape[0], crop.shape[1]
    scale = min(float(inner_h) / max(ch, 1), float(inner_w) / max(cw, 1))
    rw = max(8, int(round(cw * scale)))
    rh = max(8, int(round(ch * scale)))

    resized = np.asarray(Image.fromarray(crop, mode="RGBA").resize((rw, rh), Image.Resampling.BICUBIC), dtype=np.uint8)
    canvas = np.zeros((rh + 2 * pad, rw + 2 * pad, 4), dtype=np.uint8)
    canvas[pad : pad + rh, pad : pad + rw, :] = resized

    t = torch.from_numpy(canvas).to(device=device, dtype=torch.float32).permute(2, 0, 1)
    rgb = t[:3].contiguous()
    alpha = (t[3:4] / 255.0).clamp(0.0, 1.0).contiguous()
    return rgb, alpha, os.path.basename(chosen)


def _smooth_union_sdf(sdf_a: torch.Tensor, sdf_b: torch.Tensor, k: float = 0.14) -> torch.Tensor:
    h = torch.clamp(0.5 + 0.5 * (sdf_b - sdf_a) / max(k, 1e-4), 0.0, 1.0)
    return sdf_b * (1.0 - h) + sdf_a * h - k * h * (1.0 - h)


def _apply_asymmetry_marker(
    tex: torch.Tensor,
    alpha: torch.Tensor,
    rng: random.Random,
) -> torch.Tensor:
    """
    Paint a subtle, high-contrast asymmetric tracking sector / stripe onto rotational sprites
    (gears, propellers) so 4x keyframe rotation direction has effective symmetry order M=1.
    """
    _, sh, sw = tex.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, sh, device=tex.device),
        torch.linspace(-1.0, 1.0, sw, device=tex.device),
        indexing="ij",
    )
    theta = torch.atan2(yy, xx)
    r = torch.sqrt(xx * xx + yy * yy + 1e-6)
    mark_ang = rng.uniform(-math.pi, math.pi)
    ang_diff = torch.atan2(torch.sin(theta - mark_ang), torch.cos(theta - mark_ang)).abs()
    sector = (ang_diff < 0.28) & (r > 0.24) & (r < 0.88) & (alpha.squeeze(0) > 0.2)
    marker_col = rng.choice(
        (
            (230.0, 65.0, 45.0),
            (240.0, 200.0, 40.0),
            (45.0, 165.0, 235.0),
            (245.0, 245.0, 245.0),
        )
    )
    out = tex.clone()
    for c in range(3):
        out[c] = torch.where(sector, 0.25 * out[c] + 0.75 * marker_col[c], out[c])
    return torch.clamp(out, 0.0, 255.0)


def _make_soft_sprite_alpha(
    sh: int,
    sw: int,
    rng: random.Random,
    device: torch.device,
    family_override: Optional[str] = None,
    return_info: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict]:
    """
    Create an anti-aliased foreground alpha mask `(1, sh, sw)` in `[0, 1]` sampled across eight
    complex silhouette families (organic multi-lobe, rounded articulated polygon, perforated ring,
    curved arc, symmetry-broken toothed gear, symmetry-broken propeller, jagged foliage canopy,
    and perforated multi-window grid) with crisp ~2px feathering.
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, sh, device=device),
        torch.linspace(-1.0, 1.0, sw, device=device),
        indexing="ij",
    )
    family = family_override or rng.choices(
        SPRITE_SHAPE_FAMILIES,
        weights=(0.16, 0.12, 0.10, 0.08, 0.16, 0.14, 0.12, 0.12),
        k=1,
    )[0]
    needs_marker = False
    symmetry_order = 1

    if family == "toothed_gear_asym":
        # 8-14 tooth cog with central bore + explicit missing-tooth gap (M_eff = 1)
        r = torch.sqrt(xx * xx + yy * yy + 1e-6)
        theta = torch.atan2(yy, xx)
        n_teeth = rng.randint(8, 13)
        tooth_wave = torch.clamp(torch.cos(n_teeth * theta) * 2.4, -1.0, 1.0)
        # Carve out one missing tooth & add an asymmetric notch at `gap_ang`
        gap_ang = rng.uniform(-math.pi, math.pi)
        ang_diff = torch.atan2(torch.sin(theta - gap_ang), torch.cos(theta - gap_ang)).abs()
        missing_mask = (ang_diff < (math.pi / n_teeth) * 1.15).to(torch.float32)
        outer_r = 0.68 + 0.14 * tooth_wave * (1.0 - missing_mask)
        d_outer = r - outer_r
        d_bore = 0.24 - r
        sdf = torch.maximum(d_outer, d_bore)
        # Add 2 asymmetric lightening holes
        for k_h in range(2):
            ha = gap_ang + 1.1 + k_h * 2.1
            hx, hy = 0.44 * math.cos(ha), 0.44 * math.sin(ha)
            dh = torch.sqrt((xx - hx) ** 2 + (yy - hy) ** 2 + 1e-6) - 0.11
            sdf = torch.maximum(sdf, -dh)
        needs_marker = True
    elif family == "propeller_asym":
        # 3-5 asymmetric turbine/rotor blades + central hub
        r = torch.sqrt(xx * xx + yy * yy + 1e-6)
        theta = torch.atan2(yy, xx)
        n_blades = rng.randint(3, 5)
        twist = rng.uniform(-0.45, 0.45)
        blade_phase = torch.cos(n_blades * (theta + twist * r))
        blade_r = 0.24 + 0.62 * torch.clamp((blade_phase - 0.18) / 0.82, 0.0, 1.0)
        # Slightly shorten one blade + paint marker so M_eff = 1
        short_ang = rng.uniform(-math.pi, math.pi)
        ang_diff = torch.atan2(torch.sin(theta - short_ang), torch.cos(theta - short_ang)).abs()
        short_mask = (ang_diff < (math.pi / n_blades)).to(torch.float32)
        blade_r = blade_r * (1.0 - 0.16 * short_mask)
        d_blades = r - blade_r
        d_hub = r - 0.23
        sdf = torch.minimum(d_blades, d_hub)
        needs_marker = True
    elif family == "jagged_canopy":
        # Asymmetric jagged organic/botanical silhouette via multi-harmonic polar radius
        r = torch.sqrt(xx * xx + yy * yy + 1e-6)
        theta = torch.atan2(yy, xx)
        rad = torch.full_like(r, 0.64)
        for freq, amp_range in ((2, (0.06, 0.14)), (3, (0.05, 0.12)), (5, (0.04, 0.10)), (9, (0.03, 0.07))):
            rad = rad + rng.uniform(*amp_range) * torch.sin(freq * theta + rng.uniform(0.0, 2.0 * math.pi))
        sdf = r - torch.clamp(rad, 0.28, 0.88)
    elif family == "perforated_grid":
        # Rounded frame with 2x2 or 2x3 interior window cutouts (dense internal disocclusion)
        ang = rng.uniform(-0.45, 0.45)
        xr = xx * math.cos(ang) + yy * math.sin(ang)
        yr = -xx * math.sin(ang) + yy * math.cos(ang)
        sdf = (torch.pow((xr / 0.78).abs() + 1e-5, 5.0) + torch.pow((yr / 0.72).abs() + 1e-5, 5.0)).pow(0.2) - 1.0
        cols = rng.choice([2, 3])
        rows = 2
        for ci in range(cols):
            for ri in range(rows):
                cx = -0.45 + ci * (0.90 / max(cols - 1, 1))
                cy = -0.34 + ri * 0.68
                hw = 0.22 if cols == 2 else 0.14
                hh = 0.19
                d_win = torch.maximum((xr - cx).abs() - hw, (yr - cy).abs() - hh)
                sdf = torch.maximum(sdf, -d_win)
    elif family == "rounded_poly":
        # Rounded super-rectangle with optional secondary articulated attachment (vehicle/object-like)
        p_exp = rng.uniform(3.0, 6.0)
        rx = rng.uniform(0.55, 0.80)
        ry = rng.uniform(0.45, 0.72)
        ang = rng.uniform(-0.35, 0.35)
        xr = xx * math.cos(ang) + yy * math.sin(ang)
        yr = -xx * math.sin(ang) + yy * math.cos(ang)
        sdf = (torch.pow((xr / rx).abs() + 1e-5, p_exp) + torch.pow((yr / ry).abs() + 1e-5, p_exp)).pow(1.0 / p_exp) - 1.0
        if rng.random() < 0.65:
            cx2 = rng.uniform(-0.25, 0.25)
            cy2 = rng.uniform(-0.45, -0.15)
            rx2 = rng.uniform(0.25, 0.45)
            ry2 = rng.uniform(0.20, 0.36)
            d2 = (torch.pow(((xr - cx2) / rx2).abs() + 1e-5, 4.0) + torch.pow(((yr - cy2) / ry2).abs() + 1e-5, 4.0)).pow(0.25) - 1.0
            sdf = _smooth_union_sdf(sdf, d2, k=0.10)
    elif family == "perforated_ring":
        # Smooth multi-lobe silhouette with an interior cutout hole (creates internal disocclusion)
        sdf = torch.full((sh, sw), 10.0, device=device)
        for _ in range(rng.randint(2, 4)):
            cx = rng.uniform(-0.25, 0.25)
            cy = rng.uniform(-0.25, 0.25)
            rx = rng.uniform(0.42, 0.72)
            ry = rng.uniform(0.42, 0.72)
            ang = rng.uniform(-0.8, 0.8)
            xr = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
            yr = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
            d = torch.sqrt((xr / rx) ** 2 + (yr / ry) ** 2 + 1e-6) - 1.0
            sdf = _smooth_union_sdf(sdf, d, k=0.12)
        hx = rng.uniform(-0.18, 0.18)
        hy = rng.uniform(-0.18, 0.18)
        hrx = rng.uniform(0.18, 0.34)
        hry = rng.uniform(0.18, 0.34)
        hole = torch.sqrt(((xx - hx) / hrx) ** 2 + ((yy - hy) / hry) ** 2 + 1e-6) - 1.0
        sdf = torch.maximum(sdf, -hole)
    elif family == "curved_arc":
        # Thick curved crescent / sweeping arc
        ang = rng.uniform(-math.pi, math.pi)
        xr = xx * math.cos(ang) + yy * math.sin(ang)
        yr = -xx * math.sin(ang) + yy * math.cos(ang)
        d_outer = torch.sqrt((xr / 0.80) ** 2 + (yr / 0.80) ** 2 + 1e-6) - 1.0
        off_x = rng.uniform(0.22, 0.42)
        off_y = rng.uniform(-0.18, 0.18)
        d_cut = torch.sqrt(((xr - off_x) / 0.68) ** 2 + ((yr - off_y) / 0.68) ** 2 + 1e-6) - 1.0
        sdf = torch.maximum(d_outer, -d_cut)
    else:
        # Organic smooth-unioned multi-lobe silhouette
        num_lobes = rng.randint(3, 5)
        sdf = torch.full((sh, sw), 10.0, device=device)
        for _ in range(num_lobes):
            cx = rng.uniform(-0.34, 0.34)
            cy = rng.uniform(-0.34, 0.34)
            rx = rng.uniform(0.28, 0.54)
            ry = rng.uniform(0.28, 0.54)
            ang = rng.uniform(-1.0, 1.0)
            xr = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
            yr = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
            dist = torch.sqrt((xr / rx) ** 2 + (yr / ry) ** 2 + 1e-6) - 1.0
            sdf = _smooth_union_sdf(sdf, dist, k=0.14)

    # Keep a clean 4-pixel zero-alpha guard border so bilinear `padding_mode="zeros"` never clips
    border_x = torch.clamp((0.94 - xx.abs()) / 0.04, 0.0, 1.0)
    border_y = torch.clamp((0.94 - yy.abs()) / 0.04, 0.0, 1.0)
    feather = 3.2 / max(min(sh, sw), 24)
    alpha = torch.clamp(0.5 - sdf / feather, 0.0, 1.0) * border_x * border_y
    out_a = alpha.unsqueeze(0)
    if return_info:
        return out_a, {
            "shape_family": family,
            "symmetry_order": symmetry_order,
            "needs_marker": needs_marker,
        }
    return out_a


def _splat_premul_affine(
    canvas: torch.Tensor,
    sprite_premul_rgba: torch.Tensor,
    sprite_hw: tuple[int, int],
    grid_xx: torch.Tensor,
    grid_yy: torch.Tensor,
    center_xy_px: tuple[float, float],
    scale: float,
    angle_rad: float,
    shadow_alpha: Optional[torch.Tensor] = None,
    shadow_offset_px: tuple[float, float] = (0.0, 0.0),
    shadow_opacity: float = 0.0,
) -> torch.Tensor:
    """
    Composite premultiplied-alpha sprite `(1, 4, sh, sw)` onto `canvas` `(3, H, W)` at sub-pixel
    coordinates `center_xy_px` with bilinear anti-aliased Porter-Duff `over` blending (zero dark
    border fringing, zero bicubic ringing) and optional soft cast shadow.
    """
    sh, sw = sprite_hw
    inv_scale = 1.0 / max(scale, 1e-3)
    inv_half_w = 2.0 / max(sw - 1.0, 1.0)
    inv_half_h = 2.0 / max(sh - 1.0, 1.0)
    cos_a = math.cos(-angle_rad)
    sin_a = math.sin(-angle_rad)

    if shadow_alpha is not None and shadow_opacity > 1e-4:
        sdx = (grid_xx - (center_xy_px[0] + shadow_offset_px[0])) * inv_scale
        sdy = (grid_yy - (center_xy_px[1] + shadow_offset_px[1])) * inv_scale
        ssx = (sdx * cos_a - sdy * sin_a) * inv_half_w
        ssy = (sdx * sin_a + sdy * cos_a) * inv_half_h
        s_grid = torch.stack([ssx, ssy], dim=-1).unsqueeze(0)
        w_shad = F.grid_sample(shadow_alpha, s_grid, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(0)
        canvas = canvas * (1.0 - shadow_opacity * torch.clamp(w_shad, 0.0, 1.0))

    dx = (grid_xx - center_xy_px[0]) * inv_scale
    dy = (grid_yy - center_xy_px[1]) * inv_scale
    sx = (dx * cos_a - dy * sin_a) * inv_half_w
    sy = (dx * sin_a + dy * cos_a) * inv_half_h
    grid = torch.stack([sx, sy], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    warped = F.grid_sample(sprite_premul_rgba, grid, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(0)
    w_premul = torch.clamp(warped[:3], 0.0, 255.0)
    w_alpha = torch.clamp(warped[3:4], 0.0, 1.0)
    return torch.clamp(canvas * (1.0 - w_alpha) + w_premul, 0.0, 255.0)


def _sample_difficulty_tier(profile: str, rng: random.Random) -> str:
    spec = DIFFICULTY_PROFILES.get(profile, DIFFICULTY_PROFILES["hard_extreme"])
    names = [k for k, _ in spec]
    weights = [w for _, w in spec]
    return rng.choices(names, weights=weights, k=1)[0]


def compute_nyquist_safe_max_4f_rot_deg(symmetry_order: int = 1, cap_deg: float = 48.0) -> float:
    """
    Maximum unambiguous angular step per 4-frame VFI keyframe interval (degrees) avoiding
    stroboscopic wagon-wheel aliasing for an object of rotational symmetry order `M`.
    """
    m = max(1, int(symmetry_order))
    return min(float(cap_deg), 0.35 * (360.0 / float(m)))


def _build_fg_layer_trajectory(
    tier: str,
    depth: float,
    height: int,
    width: int,
    num_frames: int,
    vfi_stride: int,
    anchor_xy: Optional[tuple[float, float]],
    rng: random.Random,
    peak_tau: float = 0.5,
    symmetry_order: int = 1,
    rotational_emphasis: bool = False,
) -> dict:
    """
    Build a smooth, non-linear, visibility-preserving trajectory whose per-stride (`vfi_stride=4`)
    480p-normalized displacement matches `tier` (`easy` / `medium` / `hard` / `extreme`), with:
      - Randomized crossing time `peak_tau` (uniformly covering all 4x keyframe phases `t mod 4`);
      - 4x Nyquist-safe controllable angular velocity + angular acceleration (zero stroboscopic aliasing).
    """
    res_scale = float(height) / 480.0
    n_strides = max(1.0, float(num_frames - 1) / float(max(vfi_stride, 1)))

    if tier == "easy":
        stride_speed_480 = rng.uniform(5.0, 9.0)
    elif tier == "medium":
        stride_speed_480 = rng.uniform(12.0, 21.0)
    elif tier == "hard":
        stride_speed_480 = rng.uniform(25.0, 44.0)
    else:  # extreme
        stride_speed_480 = rng.uniform(48.0, 74.0)

    # Parallax scaling: deeper layers move slightly slower, nearer layers move faster
    target_total_travel = stride_speed_480 * res_scale * depth * n_strides
    archetype = rng.choices(("arc_sweep", "pendulum_curve", "zoom_accel"), weights=(0.45, 0.35, 0.20), k=1)[0]

    # Choose crossing anchor (randomized phase `peak_tau` instead of always frame 32!)
    if anchor_xy is not None:
        mid_x = min(max(anchor_xy[0] + rng.uniform(-0.08 * width, 0.08 * width), 0.18 * width), 0.82 * width)
        mid_y = min(max(anchor_xy[1] + rng.uniform(-0.08 * height, 0.08 * height), 0.20 * height), 0.80 * height)
    else:
        mid_x = rng.uniform(0.22 * width, 0.78 * width)
        mid_y = rng.uniform(0.22 * height, 0.78 * height)

    # 4x Nyquist-safe controllable rotation: rot(tau) = r0 + r_vel*tau + 0.5*r_acc*tau^2
    max_step_deg = compute_nyquist_safe_max_4f_rot_deg(symmetry_order=symmetry_order, cap_deg=48.0)
    if rotational_emphasis:
        base_step_deg = rng.uniform(0.35 * max_step_deg, 0.80 * max_step_deg)
    else:
        base_step_deg = rng.uniform(0.10 * max_step_deg, 0.55 * max_step_deg)
    rot_dir = rng.choice([-1.0, 1.0])
    # Allow gentle angular acceleration while bounding peak instantaneous 4f step <= max_step_deg
    acc_frac = rng.uniform(-0.35, 0.35)
    peak_factor = 1.0 + 0.5 * abs(acc_frac)
    if base_step_deg * peak_factor > max_step_deg:
        base_step_deg = max_step_deg / peak_factor

    rot0 = rng.uniform(-math.pi, math.pi)
    rot_vel = rot_dir * math.radians(base_step_deg) * n_strides
    rot_acc = rot_vel * acc_frac
    max_4f_rot_deg = round(base_step_deg * peak_factor, 2)

    scale0 = rng.uniform(0.82, 1.15)
    scale_vel = rng.uniform(-0.24, 0.24)

    if archetype == "pendulum_curve":
        w_x = rng.uniform(2.2, 4.4)
        w_y = rng.uniform(1.8, 3.8)
        phi_x = rng.uniform(0.0, 2.0 * math.pi)
        phi_y = rng.uniform(0.0, 2.0 * math.pi)
        ax_amp = min(0.36 * width, max(0.10 * width, target_total_travel / max(w_x * 1.15, 1.0)))
        ay_amp = min(0.30 * height, max(0.06 * height, 0.55 * target_total_travel / max(w_y * 1.4, 1.0)))
        drift_x = rng.uniform(-0.18 * width, 0.18 * width)
        drift_y = rng.uniform(-0.14 * height, 0.14 * height)
        cx = mid_x - ax_amp * math.sin(w_x * peak_tau + phi_x) - drift_x * (peak_tau - 0.5)
        cy = mid_y - ay_amp * math.sin(w_y * peak_tau + phi_y) - drift_y * (peak_tau - 0.5)
        return {
            "archetype": "pendulum_curve",
            "peak_tau": float(peak_tau),
            "cx": cx,
            "cy": cy,
            "ax_amp": ax_amp,
            "ay_amp": ay_amp,
            "w_x": w_x,
            "w_y": w_y,
            "phi_x": phi_x,
            "phi_y": phi_y,
            "drift_x": drift_x,
            "drift_y": drift_y,
            "rot": (rot0, rot_vel, rot_acc),
            "max_4f_rot_deg": max_4f_rot_deg,
            "scale": (scale0, scale_vel),
        }

    if archetype == "zoom_accel":
        zoom_in = rng.random() < 0.5
        scale0 = rng.uniform(0.62, 0.85) if zoom_in else rng.uniform(1.18, 1.45)
        scale_vel = rng.uniform(0.42, 0.72) if zoom_in else rng.uniform(-0.62, -0.35)

    angle_dir = rng.uniform(0.0, 2.0 * math.pi)
    chord_len = min(0.86 * width, max(0.22 * width, target_total_travel * 0.78))
    dx_total = chord_len * math.cos(angle_dir)
    dy_total = min(0.68 * height, max(-0.68 * height, chord_len * 0.65 * math.sin(angle_dir)))

    accel_mag = min(0.65 * width, target_total_travel * rng.uniform(0.28, 0.55))
    accel_ang = angle_dir + rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.35)
    ax = accel_mag * math.cos(accel_ang)
    ay = min(0.50 * height, max(-0.50 * height, accel_mag * 0.75 * math.sin(accel_ang)))

    osc_amp = rng.uniform(0.02 * height, 0.09 * height)
    osc_freq = rng.uniform(2.0 * math.pi, 4.0 * math.pi)
    osc_phase = rng.uniform(0.0, 2.0 * math.pi)
    return {
        "archetype": archetype,
        "peak_tau": float(peak_tau),
        "mid": (mid_x, mid_y),
        "v": (dx_total, dy_total),
        "a": (ax, ay),
        "osc": (osc_amp, osc_freq, osc_phase),
        "rot": (rot0, rot_vel, rot_acc),
        "max_4f_rot_deg": max_4f_rot_deg,
        "scale": (scale0, scale_vel),
    }


def _eval_fg_trajectory(traj: dict, tau: float) -> tuple[float, float, float, float]:
    u = tau - float(traj.get("peak_tau", 0.5))
    if traj["archetype"] == "pendulum_curve":
        u_d = tau - 0.5
        px = traj["cx"] + traj["ax_amp"] * math.sin(traj["w_x"] * tau + traj["phi_x"]) + traj["drift_x"] * u_d
        py = traj["cy"] + traj["ay_amp"] * math.sin(traj["w_y"] * tau + traj["phi_y"]) + traj["drift_y"] * u_d
    else:
        px = traj["mid"][0] + traj["v"][0] * u + 0.5 * traj["a"][0] * (u * u)
        py = (
            traj["mid"][1]
            + traj["v"][1] * u
            + 0.5 * traj["a"][1] * (u * u)
            + traj["osc"][0] * math.sin(traj["osc"][1] * tau + traj["osc"][2])
        )
    rot_t = traj["rot"]
    if len(rot_t) >= 3:
        ang = rot_t[0] + rot_t[1] * tau + 0.5 * rot_t[2] * (tau * tau - tau)
    else:
        ang = rot_t[0] + rot_t[1] * tau
    sc = max(0.38, traj["scale"][0] + traj["scale"][1] * tau)
    return px, py, sc, ang


def _build_thin_occluder_spec(
    img_pool: list[str],
    height: int,
    width: int,
    num_frames: int,
    vfi_stride: int,
    rng: random.Random,
    device: torch.device,
    img_cache: Optional[_ImagePoolCache] = None,
    avoid_paths: Optional[set[str]] = None,
    occluder_type_override: Optional[str] = None,
) -> dict:
    """
    Create a sub-pixel analytic thin foreground occluder specification with real texture locked to
    the structure's exact motion (infinite span -> zero boundary clamping, zero 1px jitter).
    """
    occ_type = occluder_type_override or rng.choice(OCCLUDER_TYPES)
    tex, _ = _load_or_make_canvas(
        img_pool, height, width, rng, device, img_cache=img_cache, avoid_paths=avoid_paths, scale_jitter=(1.02, 1.30)
    )
    # Realistic darkened foreground silhouette / structural material tint (not pure flat black)
    darken = rng.uniform(0.28, 0.72)
    tex = torch.clamp(tex * darken, 0.0, 255.0).unsqueeze(0)  # (1, 3, H, W)

    res_scale = float(height) / 480.0
    n_strides = max(1.0, float(num_frames - 1) / float(max(vfi_stride, 1)))
    direction = rng.choice([-1.0, 1.0])

    if occ_type == "parallax_posts":
        vx_total = direction * rng.uniform(22.0, 48.0) * res_scale * n_strides
        vy_total = rng.uniform(-3.0, 3.0) * res_scale * n_strides
        theta = rng.uniform(-0.20, 0.20)
        pitch = rng.uniform(240.0, 420.0) * res_scale
        half_w = rng.uniform(4.5, 13.0) * res_scale
        bokeh_passes = rng.choice([0, 0, 1, 2])
    elif occ_type == "mesh_lattice":
        vx_total = direction * rng.uniform(10.0, 28.0) * res_scale * n_strides
        vy_total = rng.uniform(-6.0, 6.0) * res_scale * n_strides
        theta = rng.uniform(0.45, 0.85)
        pitch = rng.uniform(55.0, 105.0) * res_scale
        half_w = rng.uniform(1.3, 2.7) * res_scale
        bokeh_passes = rng.choice([0, 0, 0, 1])
    elif occ_type == "branches_wires":
        vx_total = direction * rng.uniform(10.0, 30.0) * res_scale * n_strides
        vy_total = rng.uniform(-8.0, 8.0) * res_scale * n_strides
        theta = rng.uniform(-0.35, 0.35)
        pitch = 0.0
        half_w = rng.uniform(1.8, 5.2) * res_scale
        bokeh_passes = rng.choice([0, 0, 1])
    else:  # bars_tilted
        vx_total = direction * rng.uniform(12.0, 34.0) * res_scale * n_strides
        vy_total = rng.uniform(-5.0, 5.0) * res_scale * n_strides
        theta = rng.uniform(-0.45, 0.45)
        pitch = rng.uniform(115.0, 230.0) * res_scale
        half_w = rng.uniform(2.2, 6.2) * res_scale
        bokeh_passes = rng.choice([0, 0, 0, 1])

    spec: dict = {
        "type": occ_type,
        "tex": tex,
        "vx_total": vx_total,
        "vy_total": vy_total,
        "accel_x": rng.uniform(-0.18, 0.18) * vx_total,
        "theta": theta,
        "phase_u": rng.uniform(0.0, max(pitch, 100.0)),
        "pitch": pitch,
        "half_w": half_w,
        "feather": max(1.1, 1.35 * res_scale),
        "bokeh_passes": bokeh_passes,
        "opacity": rng.uniform(0.88, 1.0),
    }

    if occ_type == "bars_tilted":
        spec["has_cross_rail"] = rng.random() < 0.45
        spec["rail_y"] = rng.uniform(0.22 * height, 0.78 * height)
        spec["rail_hw"] = rng.uniform(2.2, 4.8) * res_scale
    elif occ_type == "mesh_lattice":
        spec["theta2"] = -theta + rng.uniform(-0.16, 0.16)
        spec["phase_u2"] = rng.uniform(0.0, pitch)
    elif occ_type == "branches_wires":
        num_curves = rng.randint(3, 5)
        curves = []
        for _ in range(num_curves):
            curves.append(
                {
                    "y0": rng.uniform(-0.42 * height, 0.42 * height),
                    "slope": rng.uniform(-0.22, 0.22),
                    "amp": rng.uniform(12.0, 55.0) * res_scale,
                    "freq": rng.uniform(0.004, 0.013) / max(res_scale, 0.25),
                    "phase": rng.uniform(0.0, 2.0 * math.pi),
                    "hw": rng.uniform(1.6, 5.2) * res_scale,
                }
            )
        spec["curves"] = curves

    return spec


def _composite_thin_occluder(
    frame: torch.Tensor,
    occ: dict,
    grid_xx: torch.Tensor,
    grid_yy: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """
    Render and composite the sub-pixel analytic thin occluder onto `frame` `(3, H, W)` at time `tau`.
    """
    _, h, w = frame.shape
    u_t = tau - 0.5
    ox = occ["vx_total"] * u_t + 0.5 * occ["accel_x"] * (u_t * u_t)
    oy = occ["vy_total"] * u_t

    cx = grid_xx - (w - 1.0) * 0.5 - ox
    cy = grid_yy - (h - 1.0) * 0.5 - oy

    cos_t = math.cos(occ["theta"])
    sin_t = math.sin(occ["theta"])
    u = cx * cos_t + cy * sin_t
    v = -cx * sin_t + cy * cos_t
    feather = float(occ["feather"])
    occ_type = occ["type"]

    if occ_type in ("bars_tilted", "parallax_posts"):
        pitch = float(occ["pitch"])
        dist = (torch.remainder(u + occ["phase_u"], pitch) - 0.5 * pitch).abs() - float(occ["half_w"])
        alpha = torch.clamp(0.5 - dist / feather, 0.0, 1.0)
        if occ_type == "bars_tilted" and occ.get("has_cross_rail"):
            rail_dist = (v - (occ["rail_y"] - 0.5 * h)).abs() - float(occ["rail_hw"])
            alpha = torch.maximum(alpha, torch.clamp(0.5 - rail_dist / feather, 0.0, 1.0))
    elif occ_type == "mesh_lattice":
        pitch = float(occ["pitch"])
        d1 = (torch.remainder(u + occ["phase_u"], pitch) - 0.5 * pitch).abs() - float(occ["half_w"])
        c2 = math.cos(occ["theta2"])
        s2 = math.sin(occ["theta2"])
        u2 = cx * c2 + cy * s2
        d2 = (torch.remainder(u2 + occ["phase_u2"], pitch) - 0.5 * pitch).abs() - float(occ["half_w"])
        alpha = torch.maximum(
            torch.clamp(0.5 - d1 / feather, 0.0, 1.0),
            torch.clamp(0.5 - d2 / feather, 0.0, 1.0),
        )
    else:  # branches_wires
        min_d = torch.full_like(u, 1e4)
        for cv in occ["curves"]:
            y_curve = cv["y0"] + cv["slope"] * u + cv["amp"] * torch.sin(cv["freq"] * u + cv["phase"])
            # Taper slightly along `u` for branch-like silhouette
            taper = 1.0 + 0.30 * torch.sin(0.003 * u + cv["phase"])
            d_c = (v - y_curve).abs() - float(cv["hw"]) * taper
            min_d = torch.minimum(min_d, d_c)
        alpha = torch.clamp(0.5 - min_d / feather, 0.0, 1.0)

    # Lock real occluder texture to `(ox, oy)` via reflection-padded sub-pixel sampling (infinite span!)
    tx_norm = ((grid_xx - ox) / max((w - 1.0) * 0.5, 1.0)) - 1.0
    ty_norm = ((grid_yy - oy) / max((h - 1.0) * 0.5, 1.0)) - 1.0
    t_grid = torch.stack([tx_norm, ty_norm], dim=-1).unsqueeze(0)
    o_rgb = F.grid_sample(occ["tex"], t_grid, mode="bilinear", padding_mode="reflection", align_corners=True).squeeze(0)

    o_alp = (alpha * float(occ["opacity"])).unsqueeze(0)  # (1, H, W)
    bokeh_passes = int(occ.get("bokeh_passes", 0))
    if bokeh_passes > 0:
        premul = torch.cat([o_rgb * o_alp, o_alp], dim=0).unsqueeze(0)
        for _ in range(bokeh_passes):
            premul = F.avg_pool2d(premul, kernel_size=5, stride=1, padding=2)
        premul = premul.squeeze(0)
        o_premul = torch.clamp(premul[:3], 0.0, 255.0)
        o_alp_blur = torch.clamp(premul[3:4], 0.0, 1.0)
        return torch.clamp(frame * (1.0 - o_alp_blur) + o_premul, 0.0, 255.0)

    return torch.clamp(frame * (1.0 - o_alp) + o_rgb * o_alp, 0.0, 255.0)


@torch.no_grad()
def render_single_parallax_clip(
    img_pool: list[str],
    height: int = 480,
    width: int = 832,
    num_frames: int = 65,
    num_fg_layers: int = 3,
    include_thin_occluder: bool = True,
    shutter_subframes: int = 1,
    seed: int = 0,
    device: str = "cpu",
    vfi_stride: int = 4,
    difficulty_profile: str = "hard_extreme",
    fg_rgba_pool: Optional[list[str]] = None,
    img_cache: Optional[_ImagePoolCache] = None,
    occluder_type: Optional[str] = None,
    articulation_prob: float = 0.40,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """
    Render a `(T, H, W, 3)` uint8 2.5D multi-layer parallax & thin-occlusion sequence featuring:
      - Zero-clamping continuous 2.5D affine background camera pan/zoom/micro-roll;
      - Depth-ordered foreground layers with 8 symmetry-broken silhouette families, 4x Nyquist-safe
        controllable rotation, optional 1-level articulated rotating sub-parts, subtle color
        harmonization, soft cast shadows, and premultiplied-alpha anti-aliased blending;
      - Randomized crossing phase across `t mod 4` keyframe offsets;
      - Optional sub-pixel analytic thin foreground occluder (tilted fences, wire mesh, branches,
        fast near-camera bokeh poles) with texture locked to motion;
      - Optional linear-light (`I^2.2`) 180-degree shutter integration when `shutter_subframes > 1`.
    """
    rng = random.Random(seed)
    dev = torch.device(device)
    res_scale = float(height) / 480.0
    n_strides = max(1.0, float(num_frames - 1) / float(max(vfi_stride, 1)))

    # 1. Zero-clamp background camera motion parameters -> exact required canvas dimensions
    bg_s0 = rng.uniform(0.93, 1.05)
    bg_s1 = min(1.08, max(0.92, bg_s0 + rng.uniform(-0.08, 0.08)))
    bg_r0 = rng.uniform(-0.028, 0.028)
    bg_r1 = bg_r0 + rng.uniform(-0.025, 0.025)
    bg_vx = rng.uniform(-6.5, 6.5) * res_scale * n_strides
    bg_vy = rng.uniform(-3.5, 3.5) * res_scale * n_strides
    bg_ax = rng.uniform(-0.25, 0.25) * bg_vx
    bg_ay = rng.uniform(-0.25, 0.25) * bg_vy

    inv_s_max = 1.0 / min(bg_s0, bg_s1)
    r_max = max(abs(bg_r0), abs(bg_r1))
    max_rx = inv_s_max * (0.5 * width * abs(math.cos(r_max)) + 0.5 * height * abs(math.sin(r_max)))
    max_ry = inv_s_max * (0.5 * width * abs(math.sin(r_max)) + 0.5 * height * abs(math.cos(r_max)))
    max_pan_x = 0.5 * abs(bg_vx) + 0.125 * abs(bg_ax)
    max_pan_y = 0.5 * abs(bg_vy) + 0.125 * abs(bg_ay)
    bg_w = int(math.ceil(2.0 * (max_rx + max_pan_x + 8.0)))
    bg_h = int(math.ceil(2.0 * (max_ry + max_pan_y + 8.0)))

    bg_canvas, bg_src_name = _load_or_make_canvas(
        img_pool, bg_h, bg_w, rng, dev, img_cache=img_cache, scale_jitter=(1.02, 1.32)
    )
    bg_mean = bg_canvas.mean(dim=(1, 2), keepdim=True)
    bg_canvas_b = bg_canvas.unsqueeze(0)  # (1, 3, bg_h, bg_w)

    used_bg_paths = {p for p in img_pool if os.path.basename(p) == bg_src_name} if img_pool else set()

    # 2. Depth-ordered foreground layers with randomized crossing frame & 4x keyframe phase
    tier = _sample_difficulty_tier(difficulty_profile, rng)
    depths = sorted([rng.uniform(0.65, 1.30) for _ in range(num_fg_layers)])
    cross_frame = rng.randint(max(2, int(0.18 * (num_frames - 1))), max(3, int(0.82 * (num_frames - 1))))
    peak_tau = float(cross_frame) / float(max(num_frames - 1, 1))
    cross_anchor = (rng.uniform(0.28 * width, 0.72 * width), rng.uniform(0.28 * height, 0.72 * height))

    light_dx = rng.uniform(-12.0, 12.0) * res_scale
    light_dy = rng.uniform(6.0, 15.0) * res_scale

    fg_layers = []
    rgba_used_count = 0
    shape_families_used: list[str] = []
    articulated_count = 0
    max_clip_4f_rot_deg = 0.0

    for l_idx, depth in enumerate(depths):
        sh = rng.randint(max(64, int(height * 0.24)), max(96, int(height * 0.52)))
        sw = rng.randint(max(64, int(width * 0.18)), max(96, int(width * 0.42)))

        loaded_rgba = None
        if fg_rgba_pool and rng.random() < 0.85:
            loaded_rgba = _load_rgba_sprite(fg_rgba_pool, sh, sw, rng, dev, img_cache=img_cache)

        shape_info = {"shape_family": "rgba_asset", "symmetry_order": 1, "needs_marker": False}
        if loaded_rgba is not None:
            tex, alpha, _ = loaded_rgba
            sh, sw = int(tex.shape[1]), int(tex.shape[2])
            rgba_used_count += 1
        else:
            tex, _ = _load_or_make_canvas(
                img_pool, sh, sw, rng, dev, img_cache=img_cache, avoid_paths=used_bg_paths, scale_jitter=(1.05, 1.50)
            )
            alpha, shape_info = _make_soft_sprite_alpha(sh, sw, rng, dev, return_info=True)
            if shape_info.get("needs_marker"):
                tex = _apply_asymmetry_marker(tex, alpha, rng)

        shape_families_used.append(str(shape_info["shape_family"]))

        alpha_sum = alpha.sum().clamp(min=1.0)
        fg_mean = (tex * alpha).sum(dim=(1, 2), keepdim=True) / alpha_sum
        harm_w = rng.uniform(0.12, 0.28)
        tex = torch.clamp(tex + harm_w * (bg_mean - fg_mean), 0.0, 255.0)
        premul_rgba = torch.cat([tex * alpha, alpha], dim=0).unsqueeze(0).contiguous()

        shad = alpha.unsqueeze(0)
        shad = F.avg_pool2d(shad, kernel_size=7, stride=1, padding=3)
        shad = F.avg_pool2d(shad, kernel_size=7, stride=1, padding=3)

        layer_anchor = cross_anchor if l_idx < 2 else None
        rot_emph = shape_info["shape_family"] in ("toothed_gear_asym", "propeller_asym", "perforated_grid")
        traj = _build_fg_layer_trajectory(
            tier=tier,
            depth=depth,
            height=height,
            width=width,
            num_frames=num_frames,
            vfi_stride=vfi_stride,
            anchor_xy=layer_anchor,
            rng=rng,
            peak_tau=peak_tau,
            symmetry_order=int(shape_info["symmetry_order"]),
            rotational_emphasis=rot_emph,
        )
        max_clip_4f_rot_deg = max(max_clip_4f_rot_deg, float(traj.get("max_4f_rot_deg", 0.0)))

        # Optional 1-level simple articulated rotating sub-part (gear/propeller/arm on parent joint)
        child_spec = None
        if rng.random() < float(articulation_prob):
            csh = max(36, int(sh * rng.uniform(0.42, 0.62)))
            csw = max(36, int(sw * rng.uniform(0.42, 0.62)))
            c_tex, _ = _load_or_make_canvas(
                img_pool, csh, csw, rng, dev, img_cache=img_cache, avoid_paths=used_bg_paths, scale_jitter=(1.05, 1.45)
            )
            c_fam = rng.choice(("propeller_asym", "toothed_gear_asym", "curved_arc", "rounded_poly"))
            c_alpha, c_info = _make_soft_sprite_alpha(csh, csw, rng, dev, family_override=c_fam, return_info=True)
            if c_info.get("needs_marker"):
                c_tex = _apply_asymmetry_marker(c_tex, c_alpha, rng)
            c_tex = torch.clamp(c_tex + harm_w * (bg_mean - c_tex.mean(dim=(1, 2), keepdim=True)), 0.0, 255.0)
            c_premul = torch.cat([c_tex * c_alpha, c_alpha], dim=0).unsqueeze(0).contiguous()

            # Bound child's net world 4f angular step inside Nyquist-safe budget too
            c_max_deg = compute_nyquist_safe_max_4f_rot_deg(symmetry_order=1, cap_deg=44.0)
            c_rel_deg = rng.uniform(12.0, min(32.0, c_max_deg))
            c_dir = rng.choice([-1.0, 1.0])
            child_spec = {
                "premul_rgba": c_premul,
                "hw": (csh, csw),
                "joint_xy": (rng.uniform(-0.32 * sw, 0.32 * sw), rng.uniform(-0.32 * sh, 0.32 * sh)),
                "rel_rot0": rng.uniform(-math.pi, math.pi),
                "rel_rot_vel": c_dir * math.radians(c_rel_deg) * n_strides,
                "rel_scale": rng.uniform(0.75, 1.0),
            }
            max_clip_4f_rot_deg = max(max_clip_4f_rot_deg, round(c_rel_deg + float(traj.get("max_4f_rot_deg", 0.0)) * 0.5, 2))
            articulated_count += 1

        fg_layers.append(
            {
                "premul_rgba": premul_rgba,
                "hw": (sh, sw),
                "shadow_alpha": shad,
                "shadow_offset": (light_dx * depth, light_dy * depth),
                "shadow_opacity": rng.uniform(0.08, 0.18),
                "traj": traj,
                "child": child_spec,
            }
        )

    # 3. Optional sub-pixel analytic thin foreground occluder
    occluder = None
    if include_thin_occluder:
        occluder = _build_thin_occluder_spec(
            img_pool=img_pool,
            height=height,
            width=width,
            num_frames=num_frames,
            vfi_stride=vfi_stride,
            rng=rng,
            device=dev,
            img_cache=img_cache,
            avoid_paths=used_bg_paths,
            occluder_type_override=occluder_type,
        )

    # Precompute viewport coordinate grids ONCE per clip
    grid_yy, grid_xx = torch.meshgrid(
        torch.arange(height, device=dev, dtype=torch.float32),
        torch.arange(width, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    out_dx_c = grid_xx - (width - 1.0) * 0.5
    out_dy_c = grid_yy - (height - 1.0) * 0.5
    bg_cx = (bg_w - 1.0) * 0.5
    bg_cy = (bg_h - 1.0) * 0.5
    bg_inv_half_w = 2.0 / max(bg_w - 1.0, 1.0)
    bg_inv_half_h = 2.0 / max(bg_h - 1.0, 1.0)

    sub_n = max(1, int(shutter_subframes))
    shutter_span = 0.5 / max(num_frames - 1, 1)  # 180-degree shutter fraction when sub_n > 1

    rendered_frames: list[np.ndarray] = []
    for f_idx in range(num_frames):
        tau_center = float(f_idx) / float(max(num_frames - 1, 1))
        if sub_n == 1:
            taus = [tau_center]
        else:
            taus = [
                min(1.0, max(0.0, tau_center + (s / (sub_n - 1) - 0.5) * shutter_span))
                for s in range(sub_n)
            ]

        accum_linear = None
        for tau in taus:
            # 1. Zero-clamp continuous affine background warp
            u = tau - 0.5
            s_cur = bg_s0 + (bg_s1 - bg_s0) * tau
            r_cur = bg_r0 + (bg_r1 - bg_r0) * tau
            pan_x = bg_vx * u + 0.5 * bg_ax * (u * u - 1.0 / 12.0)
            pan_y = bg_vy * u + 0.5 * bg_ay * (u * u - 1.0 / 12.0)

            inv_s = 1.0 / max(s_cur, 1e-3)
            cos_r = math.cos(r_cur)
            sin_r = math.sin(r_cur)
            bx = bg_cx + pan_x + inv_s * (out_dx_c * cos_r - out_dy_c * sin_r)
            by = bg_cy + pan_y + inv_s * (out_dx_c * sin_r + out_dy_c * cos_r)
            bg_grid = torch.stack(
                [bx * bg_inv_half_w - 1.0, by * bg_inv_half_h - 1.0],
                dim=-1,
            ).unsqueeze(0)
            frame = F.grid_sample(
                bg_canvas_b, bg_grid, mode="bilinear", padding_mode="border", align_corners=True
            ).squeeze(0)
            frame = torch.clamp(frame, 0.0, 255.0)

            # 2. Composite depth-ordered accelerating & crossing foreground layers back-to-front
            for lyr in fg_layers:
                px, py, sc, ang = _eval_fg_trajectory(lyr["traj"], tau)
                frame = _splat_premul_affine(
                    frame,
                    lyr["premul_rgba"],
                    lyr["hw"],
                    grid_xx=grid_xx,
                    grid_yy=grid_yy,
                    center_xy_px=(px, py),
                    scale=sc,
                    angle_rad=ang,
                    shadow_alpha=lyr["shadow_alpha"],
                    shadow_offset_px=lyr["shadow_offset"],
                    shadow_opacity=lyr["shadow_opacity"],
                )
                child = lyr.get("child")
                if child is not None:
                    jx, jy = child["joint_xy"]
                    cos_p = math.cos(ang)
                    sin_p = math.sin(ang)
                    cpx = px + (jx * cos_p - jy * sin_p) * sc
                    cpy = py + (jx * sin_p + jy * cos_p) * sc
                    c_ang = ang + child["rel_rot0"] + child["rel_rot_vel"] * tau
                    frame = _splat_premul_affine(
                        frame,
                        child["premul_rgba"],
                        child["hw"],
                        grid_xx=grid_xx,
                        grid_yy=grid_yy,
                        center_xy_px=(cpx, cpy),
                        scale=sc * child["rel_scale"],
                        angle_rad=c_ang,
                    )

            # 3. Sub-pixel thin foreground occluder
            if occluder is not None:
                frame = _composite_thin_occluder(frame, occluder, grid_xx=grid_xx, grid_yy=grid_yy, tau=tau)

            if sub_n == 1:
                accum_linear = frame
            else:
                lin = torch.pow(torch.clamp(frame / 255.0, 0.0, 1.0), 2.2)
                accum_linear = lin if accum_linear is None else (accum_linear + lin)

        if sub_n > 1 and accum_linear is not None:
            final_f = torch.pow(torch.clamp(accum_linear / float(sub_n), 0.0, 1.0), 1.0 / 2.2) * 255.0
        else:
            final_f = accum_linear  # type: ignore[assignment]

        arr_u8 = torch.clamp(final_f.round(), 0.0, 255.0).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        rendered_frames.append(arr_u8)

    seq_u8 = np.stack(rendered_frames, axis=0)
    if return_meta:
        bg_vid_id = re.sub(r"_f\d+$", "", os.path.splitext(bg_src_name)[0])
        meta = {
            "schema_version": 2,
            "template": "parallax_2d5_articulated" if articulated_count > 0 else "parallax_2d5_multi_layer",
            "bg_source": bg_src_name,
            "bg_video_id": bg_vid_id,
            "difficulty_target": tier,
            "num_fg_layers": int(num_fg_layers),
            "fg_rgba_layers": int(rgba_used_count),
            "shape_families": shape_families_used,
            "articulated_layers": int(articulated_count),
            "occluder_type": occluder["type"] if occluder is not None else "none",
            "shutter_subframes": int(sub_n),
            "ambiguity_tier": "identifiable",
            "geom_diag": {
                "max_4f_rotation_deg": round(max_clip_4f_rot_deg, 2),
                "peak_cross_frame": int(cross_frame),
                "peak_occ_phase_mod4": int(cross_frame % max(vfi_stride, 1)),
            },
        }
        return seq_u8, meta
    return seq_u8


def _resolve_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    raise FileNotFoundError("Could not locate an `ffmpeg` binary via `imageio_ffmpeg` or `PATH`.")


def _write_short_gop_mp4(
    seq_u8: np.ndarray,
    out_path: str,
    fps: float = 60.0,
    crf: int = 14,
    gop: int = 16,
    preset: str = "fast",
) -> str:
    """
    Atomically encode `(T, H, W, 3)` uint8 RGB frames into a silent short-GOP high-quality H.264 MP4
    (`-crf`, `-g`, `-pix_fmt yuv420p`, `-movflags +faststart`, `-an`) using a direct stdin pipe.
    """
    if seq_u8.ndim != 4 or seq_u8.shape[-1] != 3:
        raise ValueError(f"Expected `(T, H, W, 3)` RGB uint8 array, got shape={seq_u8.shape}.")
    _, h, w, _ = seq_u8.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"H.264 `yuv420p` requires even frame dimensions, got {(h, w)}.")

    abs_out = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    root, ext = os.path.splitext(abs_out)
    tmp_path = f"{root}.tmp.{os.getpid()}{ext or '.mp4'}"

    ffmpeg_exe = _resolve_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{float(fps):.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        str(preset),
        "-crf",
        str(int(crf)),
        "-g",
        str(max(1, int(gop))),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        tmp_path,
    ]
    raw_bytes = np.ascontiguousarray(seq_u8, dtype=np.uint8).tobytes()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _, stderr = proc.communicate(input=raw_bytes)
        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg MP4 encode failed (rc={proc.returncode}) for `{abs_out}`: {err_msg}")
        if not (os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 0):
            raise RuntimeError(f"FFmpeg produced an empty MP4 file at `{tmp_path}`.")
        os.replace(tmp_path, abs_out)
        return abs_out
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _write_png_frame_dir(seq_u8: np.ndarray, seq_dir: str) -> str:
    os.makedirs(seq_dir, exist_ok=True)
    for f_idx in range(seq_u8.shape[0]):
        out_p = os.path.join(seq_dir, f"{f_idx:05d}.png")
        tmp_p = f"{out_p}.tmp.{os.getpid()}.png"
        Image.fromarray(seq_u8[f_idx]).save(tmp_p, format="PNG", compress_level=3)
        os.replace(tmp_p, out_p)
    return seq_dir


@torch.no_grad()
def _score_synthetic_clip_proxy(
    seq_u8: np.ndarray,
    motion_scorer: VFIMotionComplexityScorer,
    vfi_stride: int = 4,
    aesthetic_score: float = 5.6,
    device: str = "cpu",
) -> dict[str, float | str]:
    """
    Evaluate all 6D VFI metrics on GPU at the exact `(240, 416)` proxy scale used by `score_openvidhd.py`
    and `ingest_external_datasets.py`, ensuring 1:1 metric calibration across all corpora.
    """
    dev = torch.device(device)
    tchw = torch.from_numpy(seq_u8).to(device=dev, dtype=torch.float32).permute(0, 3, 1, 2)
    proxy_h = int(getattr(motion_scorer, "proxy_h", 240))
    proxy_w = int(getattr(motion_scorer, "proxy_w", 416))
    if tchw.shape[-2:] != (proxy_h, proxy_w):
        proxy = F.interpolate(tchw, size=(proxy_h, proxy_w), mode="area")
    else:
        proxy = tchw

    m_temp = compute_temporal_integrity_metrics(proxy, device=str(dev))
    m_spat = compute_spatial_cleanliness_metrics(proxy, vfi_stride=vfi_stride, device=str(dev), assume_255=True)
    m_gain = compute_linear_interp_gain(proxy, vfi_stride=vfi_stride, device=str(dev), assume_255=True)
    m_flow = motion_scorer.score_window(proxy, vfi_stride=vfi_stride, assume_255=True)

    combined: dict[str, float | str] = {
        **m_temp,
        **m_spat,
        **m_gain,
        **m_flow,
        "aesthetic_score": float(aesthetic_score),
        "temporal_consistency": 1.0,
    }
    combined["vfi_quality_score"] = compute_composite_vfi_score(combined)  # type: ignore[arg-type]
    combined["motion_bucket"] = assign_motion_bucket(float(combined["flow_p95_480p"]))
    combined["flow_backend"] = motion_scorer.backend
    return combined


def _atomic_write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _wait_for_all_ranks_done(work_dir: str, world_size: int, run_id: str, timeout_sec: float = 86400.0):
    deadline = time.time() + max(60.0, float(timeout_sec))
    while True:
        ready = 0
        for r in range(world_size):
            done_p = os.path.join(work_dir, f".rank_done_{r:02d}.json")
            if not os.path.isfile(done_p):
                continue
            try:
                with open(done_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                continue
            if str(meta.get("run_id")) != str(run_id):
                continue
            if meta.get("status") == "error":
                raise RuntimeError(f"Synth rank {r} failed: {meta.get('error')}")
            if meta.get("status") == "ok":
                ready += 1
        if ready >= world_size:
            return
        if time.time() > deadline:
            raise TimeoutError(f"Timed out waiting for {world_size} synth ranks in `{work_dir}` (ready={ready}).")
        time.sleep(1.0)


def _clip_output_exists(output_dir: str, clip_name: str, output_format: str, num_frames: int) -> bool:
    if output_format == "mp4":
        p = os.path.join(output_dir, "clips", f"{clip_name}.mp4")
        if not (os.path.isfile(p) and os.path.getsize(p) > 1024):
            return False
        try:
            fast_validate_video_container(p)
            return count_video_frames_passthrough(p) == int(num_frames)
        except Exception:
            return False
    last_png = os.path.join(output_dir, "clips", clip_name, f"{num_frames - 1:05d}.png")
    return os.path.isfile(last_png) and os.path.getsize(last_png) > 0


def _load_existing_records_map(output_dir: str, work_dir: Optional[str]) -> dict[str, CuratedWindowRecord]:
    by_cid: dict[str, CuratedWindowRecord] = {}
    candidates: list[str] = []
    main_jsonl = os.path.join(output_dir, "synth_window_scores.jsonl")
    if os.path.isfile(main_jsonl):
        candidates.append(main_jsonl)
    if work_dir and os.path.isdir(work_dir):
        for fn in sorted(os.listdir(work_dir)):
            if fn.startswith("scores_rank") and fn.endswith(".jsonl"):
                candidates.append(os.path.join(work_dir, fn))
    for fp in candidates:
        try:
            for rec in load_window_records_jsonl(fp):
                by_cid[rec.clip_id] = rec
        except Exception:
            continue
    return by_cid


def _summarize_synth_records(records: list[CuratedWindowRecord], elapsed_sec: float, extra_info: dict) -> dict:
    bkt = Counter(r.motion_bucket for r in records)
    occ = Counter((r.extra or {}).get("occluder_type", "unknown") for r in records)
    shutter = Counter(int((r.extra or {}).get("shutter_subframes", 1)) for r in records)
    gate_pass = sum(1 for r in records if passes_hard_quality_gates(r.to_dict())[0])

    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    return {
        "num_clips": len(records),
        "gate_pass_count": gate_pass,
        "gate_pass_ratio": round(float(gate_pass) / max(len(records), 1), 4),
        "motion_bucket_counts": {b: int(bkt.get(b, 0)) for b in MOTION_BUCKETS},
        "occluder_type_counts": dict(sorted(occ.items())),
        "shutter_subframes_counts": {str(k): int(v) for k, v in sorted(shutter.items())},
        "metrics_mean": {
            "vfi_quality_score": _mean([r.vfi_quality_score for r in records]),
            "sharpness": _mean([r.sharpness for r in records]),
            "blur_ratio": _mean([r.blur_ratio for r in records]),
            "flow_p95_480p": _mean([r.flow_p95_480p for r in records]),
            "flow_residual_p95": _mean([r.flow_residual_p95 for r in records]),
            "flow_nonlinearity": _mean([r.flow_nonlinearity for r in records]),
            "occlusion_ratio": _mean([r.occlusion_ratio for r in records]),
            "vfi_info_gain": _mean([r.vfi_info_gain for r in records]),
            "linear_psnr": _mean([r.linear_psnr for r in records]),
        },
        "elapsed_sec": round(elapsed_sec, 2),
        **extra_info,
    }


def synthesize_parallax_dataset(
    output_dir: str,
    num_clips: int,
    images_dir: Optional[str] = None,
    bg_list_file: Optional[str] = None,
    fg_rgba_dir: Optional[str] = None,
    height: int = 480,
    width: int = 832,
    num_frames: int = 65,
    vfi_stride: int = 4,
    occluder_prob: float = 0.65,
    articulation_prob: float = 0.40,
    shutter_subframes: int = 1,
    shutter_blur_prob: Optional[float] = None,
    difficulty_profile: str = "hard_extreme",
    output_format: str = "mp4",
    crf: int = 14,
    gop: int = 16,
    mp4_preset: str = "fast",
    fps: float = 60.0,
    enforce_quality_gates: bool = True,
    max_regen_retries: int = 2,
    image_cache_size: int = 64,
    seed: int = 42,
    motion_scorer: Optional[VFIMotionComplexityScorer] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    rank: int = 0,
    world_size: int = 1,
    resume: bool = False,
    allow_mixed_resume: bool = False,
    run_id: Optional[str] = None,
    dist_timeout_hours: float = 24.0,
) -> tuple[str, list[CuratedWindowRecord]]:
    """
    Generate `num_clips` lightweight 2.5D multi-layer parallax & thin-occlusion sequences under
    `<output_dir>/clips/` (short-GOP MP4 by default, or lossless PNG frame folders), save per-clip
    `meta/<clip>.json`, and score the final encoded files via unified post-encode MP4 readback
    (`score_synth_clips.score_single_synth_clip`, 240x416 `cv2.INTER_AREA`, `aesthetic_score=5.5`).

    Supports lock-free `torchrun` multi-GPU sharding, strict `render_config_fingerprint` resume
    guarding, and container/frame-count corruption checks.
    """
    t0 = time.time()
    output_format = output_format.strip().lower()
    if output_format not in ("mp4", "png"):
        raise ValueError(f"Unsupported `output_format={output_format}`; expected `mp4` or `png`.")

    abs_out = os.path.abspath(output_dir)
    clips_root = os.path.join(abs_out, "clips")
    meta_root = os.path.join(abs_out, "meta")
    os.makedirs(clips_root, exist_ok=True)
    os.makedirs(meta_root, exist_ok=True)
    img_pool = _list_images(images_dir, list_file=bg_list_file)
    rgba_pool = _list_images(fg_rgba_dir)
    img_cache = _ImagePoolCache(max_items=image_cache_size)

    if motion_scorer is None:
        motion_scorer = VFIMotionComplexityScorer(backend="diff_proxy", device=device)

    render_fp = compute_parallax_render_fingerprint(
        height=height,
        width=width,
        num_frames=num_frames,
        vfi_stride=vfi_stride,
        occluder_prob=occluder_prob,
        shutter_subframes=shutter_subframes,
        shutter_blur_prob=shutter_blur_prob,
        difficulty_profile=difficulty_profile,
        output_format=output_format,
        crf=crf,
        gop=gop,
        fps=fps,
        seed=seed,
        bg_pool_count=len(img_pool),
        bg_list_file=bg_list_file,
        fg_rgba_count=len(rgba_pool),
        articulation_prob=articulation_prob,
    )
    score_fp = compute_score_config_fingerprint(
        source_dataset="synth_parallax",
        num_frames=num_frames,
        vfi_stride=vfi_stride,
        flow_backend=motion_scorer.backend,
        sea_raft_cfg=None,
        sea_raft_ckpt_path=None,
        sea_raft_iters=int(getattr(motion_scorer, "sea_raft_iters", 4)),
        proxy_size=(int(getattr(motion_scorer, "proxy_h", 240)), int(getattr(motion_scorer, "proxy_w", 416))),
        aesthetic_score=SYNTH_DEFAULT_AESTHETIC_SCORE,
    )

    run_manifest_path = os.path.join(abs_out, "run_manifest.json")
    if resume and os.path.isfile(run_manifest_path) and not allow_mixed_resume:
        try:
            with open(run_manifest_path, "r", encoding="utf-8") as rmf:
                prev_rm = json.load(rmf)
            prev_rfp = str(prev_rm.get("render_config_fingerprint") or "")
            if prev_rfp and prev_rfp != render_fp:
                raise ValueError(
                    f"Refusing `--resume` due to `render_config_fingerprint` mismatch: existing `{prev_rfp}` != "
                    f"current `{render_fp}` in `{run_manifest_path}`. Use a new versioned output dir or pass `--allow_mixed_resume`."
                )
        except ValueError:
            raise
        except Exception:
            pass

    if rank == 0:
        _atomic_write_json(
            run_manifest_path,
            {
                "generator_version": SYNTH_PARALLAX_VERSION,
                "source_dataset": "synth_parallax",
                "render_config_fingerprint": render_fp,
                "score_config_fingerprint": score_fp,
                "num_clips_target": int(num_clips),
                "height": int(height),
                "width": int(width),
                "num_frames": int(num_frames),
                "output_format": output_format,
                "crf": int(crf),
                "gop": int(gop),
                "bg_images_count": len(img_pool),
                "bg_list_file": bg_list_file,
                "fg_rgba_count": len(rgba_pool),
                "seed": int(seed),
            },
        )
        print(
            f"[Parallax Synth {SYNTH_PARALLAX_VERSION}] Target={num_clips} clips ({height}x{width}, {num_frames}f, "
            f"fmt={output_format}, crf={crf}, gop={gop}, fp={render_fp}) | bg={len(img_pool):,} | "
            f"fg_rgba={len(rgba_pool):,} | profile={difficulty_profile} | world_size={world_size} | resume={resume}",
            flush=True,
        )
        if images_dir and not img_pool:
            print(
                f"[Parallax Synth][Warn] `--images_dir={images_dir}` contained 0 images; falling back to procedural textures.",
                flush=True,
            )

    use_sharded = (world_size > 1) or bool(resume)
    work_dir = os.path.join(abs_out, ".synth_work") if use_sharded else None
    if work_dir is not None:
        os.makedirs(work_dir, exist_ok=True)

    te_run_id = os.environ.get("TORCHELASTIC_RUN_ID", "").strip()
    if te_run_id.lower() in ("", "none"):
        te_run_id = ""
    resolved_run_id = (
        run_id
        or os.environ.get("SYNTH_RUN_ID")
        or te_run_id
        or (f"ppid_{os.getppid()}_{os.environ.get('MASTER_PORT', '0')}" if world_size > 1 else f"{int(time.time())}_{os.getpid()}")
    )

    existing_map = _load_existing_records_map(abs_out, work_dir) if resume else {}

    eff_sub = max(1, int(shutter_subframes))
    expected_media_type = "video" if output_format == "mp4" else "frame_dir"

    my_indices = list(range(rank, num_clips, max(1, world_size)))
    rank_records: list[CuratedWindowRecord] = []

    rank_scores_path = os.path.join(work_dir, f"scores_rank{rank:02d}.jsonl") if work_dir else None
    rank_done_path = os.path.join(work_dir, f".rank_done_{rank:02d}.json") if work_dir else None
    if work_dir and not resume and rank_scores_path and os.path.isfile(rank_scores_path):
        os.remove(rank_scores_path)

    f_rank = open(rank_scores_path, "a" if resume else "w", encoding="utf-8") if rank_scores_path else None
    resumed_cnt = 0
    try:
        pbar = tqdm(
            my_indices,
            desc=f"Synthesizing 2.5D Parallax [R{rank}/{world_size}]",
            disable=(rank != 0),
        )
        for clip_idx in pbar:
            clip_name = f"synth_{clip_idx:05d}"
            clip_id = f"synth_parallax/{clip_name}_s00000_e{num_frames - 1:05d}_st1"

            if (
                resume
                and clip_id in existing_map
                and existing_map[clip_id].media_type == expected_media_type
                and _clip_output_exists(abs_out, clip_name, output_format, num_frames)
            ):
                rec_prev = existing_map[clip_id]
                prev_fp = str((rec_prev.extra or {}).get("render_config_fingerprint") or "")
                if allow_mixed_resume or (not prev_fp) or (prev_fp == render_fp):
                    rank_records.append(rec_prev)
                    resumed_cnt += 1
                    continue

            clip_rng = random.Random(seed * 100003 + clip_idx)
            use_occ = clip_rng.random() < occluder_prob
            n_fg = clip_rng.randint(2, 4)
            if shutter_blur_prob is None:
                cur_subframes = eff_sub
            elif eff_sub <= 1 or float(shutter_blur_prob) <= 0.0:
                cur_subframes = 1
            else:
                cur_subframes = eff_sub if (clip_rng.random() < float(shutter_blur_prob)) else 1

            rel_path = f"clips/{clip_name}.mp4" if output_format == "mp4" else f"clips/{clip_name}"
            media_type = "video" if output_format == "mp4" else "frame_dir"
            meta_abs = os.path.join(meta_root, f"{clip_name}.json")

            best_rec: Optional[CuratedWindowRecord] = None
            attempts = max(1, (1 + int(max_regen_retries)) if enforce_quality_gates else 1)
            for att in range(attempts):
                cur_seed = seed * 100003 + clip_idx + att * 9973
                seq_u8, gen_meta = render_single_parallax_clip(
                    img_pool=img_pool,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_fg_layers=n_fg,
                    include_thin_occluder=use_occ,
                    shutter_subframes=cur_subframes,
                    seed=cur_seed,
                    device=device,
                    vfi_stride=vfi_stride,
                    difficulty_profile=difficulty_profile,
                    fg_rgba_pool=rgba_pool if rgba_pool else None,
                    img_cache=img_cache,
                    articulation_prob=articulation_prob,
                    return_meta=True,
                )
                gen_meta.update(
                    {
                        "seed": int(cur_seed),
                        "render_config_fingerprint": render_fp,
                        "output_format": output_format,
                        "crf": int(crf),
                        "gop": int(gop),
                        "regen_attempt": int(att),
                    }
                )
                if output_format == "mp4":
                    _write_short_gop_mp4(
                        seq_u8,
                        out_path=os.path.join(abs_out, rel_path),
                        fps=fps,
                        crf=crf,
                        gop=gop,
                        preset=mp4_preset,
                    )
                else:
                    _write_png_frame_dir(seq_u8, os.path.join(abs_out, rel_path))
                _atomic_write_json(meta_abs, gen_meta)

                # Unified post-encode readback scoring (1:1 parity with `score_synth_clips.py` & `score_openvidhd.py`)
                rec, passed_gate, _ = score_single_synth_clip(
                    abs_root=abs_out,
                    rel_path=rel_path,
                    media_type=media_type,
                    clip_name=clip_name,
                    source_dataset="synth_parallax",
                    motion_scorer=motion_scorer,
                    num_frames=num_frames,
                    vfi_stride=vfi_stride,
                    aesthetic_score=SYNTH_DEFAULT_AESTHETIC_SCORE,
                    device=device,
                    score_config_fingerprint=score_fp,
                )
                best_rec = rec
                if passed_gate:
                    break

            assert best_rec is not None
            rank_records.append(best_rec)
            if f_rank is not None:
                f_rank.write(json.dumps(best_rec.to_dict(), ensure_ascii=False) + "\n")
                f_rank.flush()

        if f_rank is not None:
            f_rank.close()
            f_rank = None

        if rank_done_path is not None:
            _atomic_write_json(
                rank_done_path,
                {
                    "run_id": resolved_run_id,
                    "rank": rank,
                    "world_size": world_size,
                    "status": "ok",
                    "processed": len(rank_records),
                    "resumed": resumed_cnt,
                    "finished_at": time.time(),
                },
            )
    except Exception as e:
        if f_rank is not None:
            try:
                f_rank.close()
            except Exception:
                pass
        if rank_done_path is not None:
            _atomic_write_json(
                rank_done_path,
                {
                    "run_id": resolved_run_id,
                    "rank": rank,
                    "world_size": world_size,
                    "status": "error",
                    "error": str(e),
                },
            )
        raise

    out_jsonl = os.path.join(abs_out, "synth_window_scores.jsonl")
    if rank != 0:
        return out_jsonl, []

    if work_dir is not None:
        if world_size > 1:
            _wait_for_all_ranks_done(
                work_dir,
                world_size=world_size,
                run_id=resolved_run_id,
                timeout_sec=max(60.0, float(dist_timeout_hours) * 3600.0),
            )
        merged_map = _load_existing_records_map(abs_out, work_dir)
        # Keep only the target `[0, num_clips)` set in deterministic `clip_id` order
        target_ids = {f"synth_parallax/synth_{i:05d}_s00000_e{num_frames - 1:05d}_st1" for i in range(num_clips)}
        final_records = [merged_map[cid] for cid in sorted(target_ids) if cid in merged_map]
    else:
        final_records = sorted(rank_records, key=lambda r: r.clip_id)

    save_window_records_jsonl(final_records, out_jsonl)
    summary = _summarize_synth_records(
        final_records,
        elapsed_sec=time.time() - t0,
        extra_info={
            "output_dir": abs_out,
            "output_jsonl": out_jsonl,
            "output_format": output_format,
            "crf": int(crf),
            "gop": int(gop),
            "height": int(height),
            "width": int(width),
            "num_frames": int(num_frames),
            "vfi_stride": int(vfi_stride),
            "difficulty_profile": difficulty_profile,
            "occluder_prob": float(occluder_prob),
            "shutter_subframes": int(shutter_subframes),
            "shutter_blur_prob": shutter_blur_prob,
            "bg_images_count": len(img_pool),
            "fg_rgba_count": len(rgba_pool),
            "world_size": int(world_size),
            "flow_backend": motion_scorer.backend,
        },
    )
    summary_path = os.path.join(abs_out, "synth_summary.json")
    _atomic_write_json(summary_path, summary)
    print(
        f"[Parallax Synth] Saved {len(final_records):,} clips -> `{out_jsonl}` in {summary['elapsed_sec']:.1f}s | "
        f"Q={summary['metrics_mean']['vfi_quality_score']:.3f} | "
        f"sharp={summary['metrics_mean']['sharpness']:.1f} | "
        f"flow_p95={summary['metrics_mean']['flow_p95_480p']:.1f}px | "
        f"fg_res={summary['metrics_mean']['flow_residual_p95']:.1f}px | "
        f"nonlin={summary['metrics_mean']['flow_nonlinearity']:.3f} | "
        f"buckets={summary['motion_bucket_counts']} | occ={summary['occluder_type_counts']}",
        flush=True,
    )
    return out_jsonl, final_records


def _resolve_dist_rank_world() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def parse_args():
    p = argparse.ArgumentParser(
        description="Synthesize 2.5D multi-layer parallax & thin-structure occlusion 65-frame sequences for VFI training."
    )
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_clips", type=int, default=2500)
    p.add_argument("--images_dir", type=str, default=None, help="Folder of clean high-res background photos (falls back to procedural textures if omitted).")
    p.add_argument("--bg_list_file", type=str, default=None, help="Optional split list file (e.g. `bg_train_list.txt` or `bg_val_list.txt`) for zero-leakage train/val isolation.")
    p.add_argument("--fg_rgba_dir", type=str, default=None, help="Optional folder of real RGBA foreground cutout PNGs (e.g. DIS5K / BiRefNet).")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=65)
    p.add_argument("--vfi_stride", type=int, default=4)
    p.add_argument("--occluder_prob", type=float, default=0.65)
    p.add_argument("--articulation_prob", type=float, default=0.40, help="Probability each foreground layer carries a 1-level rotating articulated child.")
    p.add_argument("--difficulty_profile", choices=list(DIFFICULTY_PROFILES.keys()), default="hard_extreme")
    p.add_argument(
        "--shutter_subframes",
        type=int,
        default=5,
        help="Subframes for linear-light 180-deg shutter integration when motion blur is active (set 1 for 100%% zero-blur GT).",
    )
    p.add_argument(
        "--shutter_blur_prob",
        type=float,
        default=0.25,
        help="Probability a clip applies shutter integration (`0.0` = all crisp zero-blur GT; default: `0.25`).",
    )
    p.add_argument("--output_format", choices=["mp4", "png"], default="mp4", help="Output clip format: short-GOP MP4 (default) or lossless PNG frame folders.")
    p.add_argument("--crf", type=int, default=14, help="H.264 CRF when `--output_format mp4` (default: 14).")
    p.add_argument("--gop", type=int, default=16, help="Short GOP keyframe interval when `--output_format mp4` (default: 16).")
    p.add_argument("--mp4_preset", type=str, default="fast", help="x264 speed preset (default: fast).")
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--no_enforce_quality_gates", dest="enforce_quality_gates", action="store_false")
    p.set_defaults(enforce_quality_gates=True)
    p.add_argument("--max_regen_retries", type=int, default=2)
    p.add_argument("--image_cache_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)

    # Flow scorer options (aligned with `score_openvidhd.py` & `ingest_external_datasets.py`)
    p.add_argument("--flow_backend", choices=list(FLOW_BACKENDS), default="sea_raft")
    p.add_argument("--sea_raft_repo_dir", type=str, default=None)
    p.add_argument("--sea_raft_cfg", type=str, default=None)
    p.add_argument("--sea_raft_ckpt_path", type=str, default=None)
    p.add_argument("--sea_raft_iters", type=int, default=4)
    p.add_argument("--metric_weights_dir", type=str, default=None)
    p.add_argument("--device", type=str, default=None)

    # Multi-GPU sharding & resume
    p.add_argument("--resume", action="store_true", help="Resume from existing clips & rank score files.")
    p.add_argument("--allow_mixed_resume", action="store_true", help="Allow resuming across differing `render_config_fingerprint` values.")
    p.add_argument("--run_id", type=str, default=None)
    p.add_argument("--dist_timeout_hours", type=float, default=24.0)
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size = _resolve_dist_rank_world()

    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cpu"

    scorer = VFIMotionComplexityScorer(
        backend=args.flow_backend,
        device=device,
        sea_raft_repo_dir=args.sea_raft_repo_dir,
        sea_raft_cfg=args.sea_raft_cfg,
        sea_raft_ckpt_path=args.sea_raft_ckpt_path,
        sea_raft_iters=args.sea_raft_iters,
        metric_weights_dir=args.metric_weights_dir,
    )
    synthesize_parallax_dataset(
        output_dir=args.output_dir,
        num_clips=args.num_clips,
        images_dir=args.images_dir,
        bg_list_file=args.bg_list_file,
        fg_rgba_dir=args.fg_rgba_dir,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        occluder_prob=args.occluder_prob,
        articulation_prob=args.articulation_prob,
        shutter_subframes=args.shutter_subframes,
        shutter_blur_prob=args.shutter_blur_prob,
        difficulty_profile=args.difficulty_profile,
        output_format=args.output_format,
        crf=args.crf,
        gop=args.gop,
        mp4_preset=args.mp4_preset,
        fps=args.fps,
        enforce_quality_gates=args.enforce_quality_gates,
        max_regen_retries=args.max_regen_retries,
        image_cache_size=args.image_cache_size,
        seed=args.seed,
        motion_scorer=scorer,
        device=device,
        rank=rank,
        world_size=world_size,
        resume=args.resume,
        allow_mixed_resume=args.allow_mixed_resume,
        run_id=args.run_id,
        dist_timeout_hours=args.dist_timeout_hours,
    )


if __name__ == "__main__":
    main()
