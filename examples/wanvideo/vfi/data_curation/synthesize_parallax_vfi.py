import argparse
import math
import os
import random
import sys
from typing import Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.data_curation.quality_metrics import (
    FLOW_BACKENDS,
    VFIMotionComplexityScorer,
    evaluate_full_window_metrics,
)
from examples.wanvideo.vfi.data_curation.schema import (
    CuratedWindowRecord,
    save_window_records_jsonl,
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _list_images(images_dir: Optional[str]) -> list[str]:
    if not images_dir or not os.path.isdir(images_dir):
        return []
    found: list[str] = []
    for root, dirs, files in os.walk(images_dir):
        dirs.sort()
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                found.append(os.path.join(root, fn))
    return found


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

    # Add crisp geometric blocks/stripes so spatial edges have authentic high-frequency gradients
    for _ in range(8):
        cx = rng.uniform(-0.8, 0.8)
        cy = rng.uniform(-0.8, 0.8)
        rw = rng.uniform(0.05, 0.22)
        rh = rng.uniform(0.05, 0.22)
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
) -> torch.Tensor:
    if img_pool:
        chosen = rng.choice(img_pool)
        with Image.open(chosen) as im:
            rgb = im.convert("RGB")
            w0, h0 = rgb.size
            scale = max(float(min_h) / max(h0, 1), float(min_w) / max(w0, 1), 1.0)
            if scale > 1.001:
                rgb = rgb.resize((int(math.ceil(w0 * scale)), int(math.ceil(h0 * scale))), Image.Resampling.BICUBIC)
            arr = torch.from_numpy(np.asarray(rgb, dtype=np.float32)).permute(2, 0, 1).to(device)
            return arr[:min_h, :min_w].contiguous()
    return _generate_procedural_high_freq_canvas(min_h, min_w, rng, device)


def _make_soft_sprite_alpha(sh: int, sw: int, rng: random.Random, device: torch.device) -> torch.Tensor:
    """
    Create an anti-aliased articulated/organic foreground alpha mask `(1, sh, sw)` in `[0, 1]`
    by combining super-ellipses / multi-lobe silhouettes with smooth 2-pixel feathered borders.
    """
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, sh, device=device),
        torch.linspace(-1.0, 1.0, sw, device=device),
        indexing="ij",
    )
    num_lobes = rng.randint(2, 4)
    sdf = torch.full((sh, sw), 10.0, device=device)
    for _ in range(num_lobes):
        cx = rng.uniform(-0.35, 0.35)
        cy = rng.uniform(-0.35, 0.35)
        rx = rng.uniform(0.28, 0.58)
        ry = rng.uniform(0.28, 0.58)
        ang = rng.uniform(-0.8, 0.8)
        xr = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        yr = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        dist = torch.sqrt((xr / rx) ** 2 + (yr / ry) ** 2 + 1e-6) - 1.0
        sdf = torch.minimum(sdf, dist)

    feather = 3.0 / max(min(sh, sw), 16)
    alpha = torch.clamp(0.5 - sdf / feather, 0.0, 1.0)
    return alpha.unsqueeze(0)


def _splat_layer_affine(
    canvas: torch.Tensor,
    sprite_rgb: torch.Tensor,
    sprite_alpha: torch.Tensor,
    center_xy_px: tuple[float, float],
    scale: float,
    angle_rad: float,
) -> torch.Tensor:
    """
    Composite `sprite_rgb` `(3, sh, sw)` & `sprite_alpha` `(1, sh, sw)` onto `canvas` `(3, H, W)`
    at sub-pixel coordinates `center_xy_px` with bicubic anti-aliased warping.
    """
    _, out_h, out_w = canvas.shape
    _, sh, sw = sprite_rgb.shape
    yy, xx = torch.meshgrid(
        torch.arange(out_h, device=canvas.device, dtype=torch.float32),
        torch.arange(out_w, device=canvas.device, dtype=torch.float32),
        indexing="ij",
    )
    dx = (xx - center_xy_px[0]) / max(scale, 1e-3)
    dy = (yy - center_xy_px[1]) / max(scale, 1e-3)
    cos_a = math.cos(-angle_rad)
    sin_a = math.sin(-angle_rad)
    sx = dx * cos_a - dy * sin_a
    sy = dx * sin_a + dy * cos_a

    norm_x = sx / max((sw - 1.0) / 2.0, 1.0)
    norm_y = sy / max((sh - 1.0) / 2.0, 1.0)
    grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)

    rgba = torch.cat([sprite_rgb, sprite_alpha * 255.0], dim=0).unsqueeze(0)
    warped = F.grid_sample(rgba, grid, mode="bicubic", padding_mode="zeros", align_corners=True).squeeze(0)
    w_rgb = torch.clamp(warped[:3], 0.0, 255.0)
    w_alpha = torch.clamp(warped[3:4] / 255.0, 0.0, 1.0)
    return canvas * (1.0 - w_alpha) + w_rgb * w_alpha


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
) -> np.ndarray:
    """
    Render a 65-frame `(T, H, W, 3)` uint8 2.5D multi-layer parallax & occlusion sequence featuring:
      - Sub-pixel background camera pan/zoom;
      - Multiple independent foreground layers with 2nd-order acceleration `0.5 * a * t^2`,
        harmonic oscillation, rotation, scale change, and mutual depth occlusion;
      - Optional crisp thin foreground bars/branches (occluder layer) testing disocclusion sharpness;
      - Optional linear-light (`I^2.2`) physical shutter integration when `shutter_subframes > 1`.
    """
    rng = random.Random(seed)
    dev = torch.device(device)

    bg_margin = 160
    bg_canvas = _load_or_make_canvas(img_pool, height + bg_margin, width + bg_margin, rng, dev)
    bg_vx = rng.uniform(-1.6, 1.6)
    bg_vy = rng.uniform(-1.0, 1.0)

    fg_layers = []
    for _ in range(num_fg_layers):
        sh = rng.randint(max(64, height // 4), max(96, int(height * 0.55)))
        sw = rng.randint(max(64, width // 5), max(96, int(width * 0.45)))
        tex = _load_or_make_canvas(img_pool, sh, sw, rng, dev)
        alpha = _make_soft_sprite_alpha(sh, sw, rng, dev)

        # Sample non-linear trajectory parameters across normalized time tau in [0, 1]
        p0_x = rng.uniform(0.18 * width, 0.82 * width)
        p0_y = rng.uniform(0.20 * height, 0.80 * height)
        total_dx = rng.choice([-1.0, 1.0]) * rng.uniform(0.18 * width, 0.52 * width)
        total_dy = rng.uniform(-0.28 * height, 0.28 * height)
        accel_x = rng.uniform(-0.45 * width, 0.45 * width)
        accel_y = rng.uniform(-0.30 * height, 0.30 * height)
        osc_amp_y = rng.uniform(0.0, 0.08 * height)
        osc_freq = rng.uniform(1.5 * math.pi, 3.5 * math.pi)
        osc_phase = rng.uniform(0.0, 2.0 * math.pi)
        rot0 = rng.uniform(-0.25, 0.25)
        rot_vel = rng.uniform(-0.7, 0.7)
        scale0 = rng.uniform(0.85, 1.15)
        scale_vel = rng.uniform(-0.22, 0.22)

        fg_layers.append(
            {
                "rgb": tex,
                "alpha": alpha,
                "p0": (p0_x, p0_y),
                "v": (total_dx - 0.5 * accel_x, total_dy - 0.5 * accel_y),
                "a": (accel_x, accel_y),
                "osc": (osc_amp_y, osc_freq, osc_phase),
                "rot": (rot0, rot_vel),
                "scale": (scale0, scale_vel),
            }
        )

    # Optional crisp thin foreground fence/branch occluder moving with foreground parallax
    occluder = None
    if include_thin_occluder:
        occ_rgb = _load_or_make_canvas(img_pool, height, width + 200, rng, dev) * 0.45
        occ_alpha = torch.zeros((1, height, width + 200), device=dev, dtype=torch.float32)
        num_bars = rng.randint(3, 6)
        for _ in range(num_bars):
            bx = rng.randint(60, width + 140)
            bw = rng.randint(4, 11)
            occ_alpha[:, :, max(0, bx - bw) : min(width + 200, bx + bw)] = 1.0
        occ_alpha = F.avg_pool2d(occ_alpha.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
        occluder = {"rgb": occ_rgb, "alpha": occ_alpha, "vx": rng.uniform(-2.8, 2.8)}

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
            # 1. Sub-pixel background crop
            cx = bg_margin * 0.5 + bg_vx * tau * (num_frames - 1)
            cy = bg_margin * 0.5 + bg_vy * tau * (num_frames - 1)
            cx = min(max(cx, 0.0), float(bg_margin - 1))
            cy = min(max(cy, 0.0), float(bg_margin - 1))
            yy, xx = torch.meshgrid(
                torch.linspace(cy, cy + height - 1, height, device=dev),
                torch.linspace(cx, cx + width - 1, width, device=dev),
                indexing="ij",
            )
            bg_grid = torch.stack(
                [
                    xx / ((width + bg_margin - 1.0) / 2.0) - 1.0,
                    yy / ((height + bg_margin - 1.0) / 2.0) - 1.0,
                ],
                dim=-1,
            ).unsqueeze(0)
            frame = F.grid_sample(bg_canvas.unsqueeze(0), bg_grid, mode="bicubic", padding_mode="border", align_corners=True).squeeze(0)
            frame = torch.clamp(frame, 0.0, 255.0)

            # 2. Render accelerating & oscillating foreground layers back-to-front
            for lyr in fg_layers:
                px = lyr["p0"][0] + lyr["v"][0] * tau + 0.5 * lyr["a"][0] * (tau ** 2)
                py = (
                    lyr["p0"][1]
                    + lyr["v"][1] * tau
                    + 0.5 * lyr["a"][1] * (tau ** 2)
                    + lyr["osc"][0] * math.sin(lyr["osc"][1] * tau + lyr["osc"][2])
                )
                ang = lyr["rot"][0] + lyr["rot"][1] * tau
                sc = max(0.45, lyr["scale"][0] + lyr["scale"][1] * tau)
                frame = _splat_layer_affine(frame, lyr["rgb"], lyr["alpha"], (px, py), sc, ang)

            # 3. Thin foreground occluder
            if occluder is not None:
                ox = min(max(100.0 + occluder["vx"] * tau * (num_frames - 1), 0.0), 199.0)
                ix = int(round(ox))
                o_rgb = occluder["rgb"][:, :, ix : ix + width]
                o_alp = occluder["alpha"][:, :, ix : ix + width]
                frame = frame * (1.0 - o_alp) + o_rgb * o_alp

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

    return np.stack(rendered_frames, axis=0)


def synthesize_parallax_dataset(
    output_dir: str,
    num_clips: int,
    images_dir: Optional[str] = None,
    height: int = 480,
    width: int = 832,
    num_frames: int = 65,
    vfi_stride: int = 4,
    occluder_prob: float = 0.5,
    shutter_subframes: int = 1,
    seed: int = 42,
    motion_scorer: Optional[VFIMotionComplexityScorer] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> tuple[str, list[CuratedWindowRecord]]:
    """
    Generate `num_clips` synthetic 2.5D multi-layer occlusion sequences as lossless PNG frame folders
    under `<output_dir>/clips/synth_XXXXX/` and score/export `<output_dir>/synth_window_scores.jsonl`.
    """
    clips_root = os.path.join(output_dir, "clips")
    os.makedirs(clips_root, exist_ok=True)
    img_pool = _list_images(images_dir)

    if motion_scorer is None:
        motion_scorer = VFIMotionComplexityScorer(backend="diff_proxy", device=device)

    rng = random.Random(seed)
    records: list[CuratedWindowRecord] = []

    for i in tqdm(range(num_clips), desc="Synthesizing 2.5D Parallax VFI Clips"):
        clip_name = f"synth_{i:05d}"
        seq_dir = os.path.join(clips_root, clip_name)
        os.makedirs(seq_dir, exist_ok=True)

        use_occ = rng.random() < occluder_prob
        n_fg = rng.randint(2, 4)
        seq_u8 = render_single_parallax_clip(
            img_pool=img_pool,
            height=height,
            width=width,
            num_frames=num_frames,
            num_fg_layers=n_fg,
            include_thin_occluder=use_occ,
            shutter_subframes=shutter_subframes,
            seed=seed * 10000 + i,
            device=device,
        )
        for f_idx in range(num_frames):
            Image.fromarray(seq_u8[f_idx]).save(os.path.join(seq_dir, f"{f_idx:05d}.png"))

        metrics = evaluate_full_window_metrics(
            seq_u8,
            motion_scorer=motion_scorer,
            vfi_stride=vfi_stride,
            aesthetic_score=5.6,
        )
        rel_dir = os.path.join("clips", clip_name).replace("\\", "/")
        records.append(
            CuratedWindowRecord(
                clip_id=f"synth_parallax/{clip_name}_s00000_e{num_frames - 1:05d}_st1",
                source_dataset="synth_parallax",
                source_group="synthetic",
                path=rel_dir,
                start_frame=0,
                end_frame=num_frames - 1,
                sample_stride=1,
                num_frames=num_frames,
                media_type="frame_dir",
                fps=60.0,
                cut_peak_ratio=float(metrics["cut_peak_ratio"]),
                hist_cut_max=float(metrics["hist_cut_max"]),
                dup_ratio=float(metrics["dup_ratio"]),
                sharpness=float(metrics["sharpness"]),
                blur_ratio=float(metrics["blur_ratio"]),
                overlay_ratio=float(metrics["overlay_ratio"]),
                letterbox_ratio=float(metrics["letterbox_ratio"]),
                blockiness=float(metrics["blockiness"]),
                flow_mean_480p=float(metrics["flow_mean_480p"]),
                flow_p95_480p=float(metrics["flow_p95_480p"]),
                flow_residual_p95=float(metrics["flow_residual_p95"]),
                flow_nonlinearity=float(metrics["flow_nonlinearity"]),
                flow_uncertainty=float(metrics["flow_uncertainty"]),
                occlusion_ratio=float(metrics["occlusion_ratio"]),
                linear_psnr=float(metrics["linear_psnr"]),
                vfi_info_gain=float(metrics["vfi_info_gain"]),
                aesthetic_score=5.6,
                vfi_quality_score=float(metrics["vfi_quality_score"]),
                motion_bucket=str(metrics["motion_bucket"]),
                flow_backend=motion_scorer.backend,
            )
        )

    out_jsonl = os.path.join(output_dir, "synth_window_scores.jsonl")
    save_window_records_jsonl(records, out_jsonl)
    return out_jsonl, records


def parse_args():
    p = argparse.ArgumentParser(
        description="Synthesize 2.5D multi-layer parallax & thin-structure occlusion 65-frame sequences for VFI training."
    )
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_clips", type=int, default=2500)
    p.add_argument("--images_dir", type=str, default=None, help="Optional folder of 2K/4K clean photos (falls back to procedural textures if omitted).")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=65)
    p.add_argument("--vfi_stride", type=int, default=4)
    p.add_argument("--occluder_prob", type=float, default=0.5)
    p.add_argument("--shutter_subframes", type=int, default=1, help="1 for crisp zero-blur GT; >1 (e.g. 5) for linear-light shutter integration.")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--flow_backend", choices=list(FLOW_BACKENDS), default="sea_raft")
    p.add_argument("--sea_raft_repo_dir", type=str, default=None)
    p.add_argument("--sea_raft_cfg", type=str, default=None)
    p.add_argument("--sea_raft_ckpt_path", type=str, default=None)
    p.add_argument("--metric_weights_dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    scorer = VFIMotionComplexityScorer(
        backend=args.flow_backend,
        device=args.device,
        sea_raft_repo_dir=args.sea_raft_repo_dir,
        sea_raft_cfg=args.sea_raft_cfg,
        sea_raft_ckpt_path=args.sea_raft_ckpt_path,
        metric_weights_dir=args.metric_weights_dir,
    )
    out_jsonl, recs = synthesize_parallax_dataset(
        output_dir=args.output_dir,
        num_clips=args.num_clips,
        images_dir=args.images_dir,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        occluder_prob=args.occluder_prob,
        shutter_subframes=args.shutter_subframes,
        seed=args.seed,
        motion_scorer=scorer,
        device=args.device,
    )
    print(f"[Parallax Synth] Generated {len(recs)} clips -> `{out_jsonl}`.")


if __name__ == "__main__":
    main()
