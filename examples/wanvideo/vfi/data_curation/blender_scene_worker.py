"""
Blender 4.2 LTS Headless Cycles CUDA + GPU OIDN 3D VFI Scene Renderer.

Designed for 8x A100 Linux nodes (zero X11/OpenGL, zero PyTorch dependency inside Blender's
bundled Python 3.11) with strict root-partition protection (temporary frames written to `/dev/shm`
and cleaned immediately after each atomic short-GOP MP4 encode).

Features:
  1) Explicit `CUDA` + `OPENIMAGEDENOISE` + `denoising_use_gpu = True` setup with anti-CPU-fallback
     verification (`--mode check_env` and startup guard);
  2) Native support for `kevinzakka/mujoco_scanned_objects` (`model.obj + texture.png`, auto-wiring
     `Principled BSDF` when `.mtl` is absent) + `leodriesch/open-hdri-1k` CC0 `.exr` HDRIs +
     built-in Nishita physical sky + `AgX` transparent foreground & Shadow Catcher compositing over
     untouched sRGB HFR background plates;
  3) Six physically grounded motion templates with 4x Nyquist anti-aliasing control, symmetry-broken
     rotational markers (`M_eff = 1`), Bullet rigid-body / depth-corridor anti-interpenetration, and
     randomized 4x occlusion phase (`t_occ mod 4 in {0, 1, 2, 3}`):
       - `rigid_physics`            (Bullet gravity tumbling, ground bounce & oblique collision)
       - `rolling_coupled`          (no-slip `v = omega * R` spoked wheels / carts / cylinders)
       - `articulated_kinematic`    (RK4 double pendulum, 3-link arm, counter-rotating asymmetric gears)
       - `occlusion_disocclusion`   (3D tilted fence, wire mesh, Bezier branches/cables, near spokes)
       - `nonrigid_deform`          (constant-topology waving flag/ribbon & dynamic swinging rope)
       - `camera_parallax_compound` (6-DoF dolly/arc/track camera + grounded multi-depth parallax)
  4) First-class optional Pass 2 unblurred (`samples=1, motion_blur=False`) geometric auxiliary GT
     export: Instance Mask, Metric Depth, verified CV-convention Optical Flow (adjacent Vector Pass
     and optional BVH 3D-reprojected 4x / intermediate-to-keyframe flows), plus geometric
     Occlusion / Disocclusion / Visibility masks and a known-motion `--mode flow_calib` self-test;
  5) Modes: `check_env` | `flow_calib` | `preview64` | `paired_ablation` | `bench` | `train` | `val`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Optional
import zlib

BLENDER_WORKER_VERSION = "v1_cycles_cuda_6tpl"

TEMPLATE_NAMES: tuple[str, ...] = (
    "rigid_physics",
    "rolling_coupled",
    "articulated_kinematic",
    "occlusion_disocclusion",
    "nonrigid_deform",
    "camera_parallax_compound",
)

DEFAULT_TEMPLATE_WEIGHTS: dict[str, float] = {
    "rigid_physics": 0.20,
    "rolling_coupled": 0.18,
    "articulated_kinematic": 0.20,
    "occlusion_disocclusion": 0.22,
    "nonrigid_deform": 0.12,
    "camera_parallax_compound": 0.08,
}

THIN_OCCLUDER_3D_TYPES: tuple[str, ...] = (
    "3d_fence_rails",
    "3d_wire_mesh",
    "3d_branches_cables",
    "3d_spinning_spokes",
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
HDRI_EXTS = (".exr", ".hdr")


# ======================================================================================
# Pure-Python Helpers (Safe to import outside Blender for unit testing & orchestration)
# ======================================================================================
def parse_template_weights(spec: Optional[str]) -> dict[str, float]:
    if not spec:
        return dict(DEFAULT_TEMPLATE_WEIGHTS)
    out = {k: 0.0 for k in TEMPLATE_NAMES}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid `--template_weights` token `{part}`; expected `template=weight`.")
        k, v = part.split("=", 1)
        k = k.strip().lower()
        if k not in out:
            raise ValueError(f"Unknown template `{k}` in `--template_weights`; valid: {TEMPLATE_NAMES}")
        out[k] = max(0.0, float(v.strip()))
    total = sum(out.values())
    if total <= 1e-8:
        return dict(DEFAULT_TEMPLATE_WEIGHTS)
    return {k: v / total for k, v in out.items()}


def compute_nyquist_max_4f_rot_deg(symmetry_order: int = 1, cap_deg: float = 48.0) -> float:
    m = max(1, int(symmetry_order))
    return min(float(cap_deg), 0.35 * (360.0 / float(m)))


def preview64_template_schedule(clip_idx: int) -> tuple[str, dict]:
    """
    Deterministic 64-clip Stage-1 preview schedule matching the review protocol:
      - 0..15  : 16x `rigid_physics`
      - 16..23 :  8x `rolling_coupled`
      - 24..31 :  8x `articulated_kinematic`    (16x articulated & wheeled total)
      - 32..47 : 16x `occlusion_disocclusion`   (4 occluder types x 4 keyframe phases mod 4)
      - 48..57 : 10x `nonrigid_deform`
      - 58..63 :  6x `camera_parallax_compound` (16x non-rigid & compound total)
    """
    idx = int(clip_idx) % 64
    if idx < 16:
        return "rigid_physics", {"preview_group": "rigid_tumbling", "sub_idx": idx}
    if idx < 24:
        return "rolling_coupled", {"preview_group": "articulated_wheeled", "sub_idx": idx - 16}
    if idx < 32:
        return "articulated_kinematic", {"preview_group": "articulated_wheeled", "sub_idx": idx - 24}
    if idx < 48:
        sub = idx - 32
        return "occlusion_disocclusion", {
            "preview_group": "occlusion_disocclusion",
            "occluder_override": THIN_OCCLUDER_3D_TYPES[sub % len(THIN_OCCLUDER_3D_TYPES)],
            "forced_phase_mod4": (sub // len(THIN_OCCLUDER_3D_TYPES)) % 4,
            "sub_idx": sub,
        }
    if idx < 58:
        return "nonrigid_deform", {"preview_group": "nonrigid_compound", "sub_idx": idx - 48}
    return "camera_parallax_compound", {"preview_group": "nonrigid_compound", "sub_idx": idx - 58}


def paired_ablation_variants() -> list[dict]:
    """
    Controlled rendering variants evaluated on identical scenes (2 scenes per preview group = 8 scenes)
    to measure SPP/OIDN temporal stability, DoF, Motion Blur, and AgX vs Standard plate fidelity.
    """
    return [
        {"tag": "base_32spp_oidn_clean", "samples": 32, "use_denoising": True, "use_animated_seed": False, "use_dof": False, "use_motion_blur": False, "view_transform": "AgX"},
        {"tag": "spp16_oidn", "samples": 16, "use_denoising": True, "use_animated_seed": False, "use_dof": False, "use_motion_blur": False, "view_transform": "AgX"},
        {"tag": "spp64_oidn", "samples": 64, "use_denoising": True, "use_animated_seed": False, "use_dof": False, "use_motion_blur": False, "view_transform": "AgX"},
        {"tag": "spp64_no_oidn", "samples": 64, "use_denoising": False, "use_animated_seed": False, "use_dof": False, "use_motion_blur": False, "view_transform": "AgX"},
        {"tag": "spp32_oidn_animseed", "samples": 32, "use_denoising": True, "use_animated_seed": True, "use_dof": False, "use_motion_blur": False, "view_transform": "AgX"},
        {"tag": "spp32_dof_on", "samples": 32, "use_denoising": True, "use_animated_seed": False, "use_dof": True, "use_motion_blur": False, "view_transform": "AgX"},
        {"tag": "spp32_mblur_on", "samples": 32, "use_denoising": True, "use_animated_seed": False, "use_dof": False, "use_motion_blur": True, "view_transform": "AgX"},
        {"tag": "spp32_standard_cm", "samples": 32, "use_denoising": True, "use_animated_seed": False, "use_dof": False, "use_motion_blur": False, "view_transform": "Standard"},
    ]


def compute_blender_render_fingerprint(
    mode: str,
    height: int,
    width: int,
    num_frames: int,
    vfi_stride: int,
    samples: int,
    use_denoising: bool,
    use_animated_seed: bool,
    use_motion_blur: bool,
    motion_blur_prob: float,
    shutter: float,
    use_dof: bool,
    dof_prob: float,
    view_transform: str,
    template_weights: dict[str, float],
    asset_catalog_fp: str,
    bg_pool_count: int,
    hdri_count: int,
    crf: int,
    gop: int,
    seed: int,
    split: str,
) -> str:
    payload = {
        "worker_version": BLENDER_WORKER_VERSION,
        "mode": str(mode),
        "split": str(split),
        "height": int(height),
        "width": int(width),
        "num_frames": int(num_frames),
        "vfi_stride": int(vfi_stride),
        "samples": int(samples),
        "use_denoising": bool(use_denoising),
        "use_animated_seed": bool(use_animated_seed),
        "use_motion_blur": bool(use_motion_blur),
        "motion_blur_prob": round(float(motion_blur_prob), 4),
        "shutter": round(float(shutter), 4),
        "use_dof": bool(use_dof),
        "dof_prob": round(float(dof_prob), 4),
        "view_transform": str(view_transform),
        "template_weights": {k: round(float(v), 4) for k, v in sorted(template_weights.items())},
        "asset_catalog_fp": str(asset_catalog_fp),
        "bg_pool_count": int(bg_pool_count),
        "hdri_count": int(hdri_count),
        "crf": int(crf),
        "gop": int(gop),
        "seed": int(seed),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")).hexdigest()[:16]


def _atomic_write_json(path: str, payload: dict) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_p, abs_p)


def _resolve_tmp_root(tmp_root_arg: Optional[str]) -> str:
    if tmp_root_arg:
        os.makedirs(tmp_root_arg, exist_ok=True)
        return os.path.abspath(tmp_root_arg)
    if os.name == "posix" and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        d = "/dev/shm/vfi_blender_tmp"
        os.makedirs(d, exist_ok=True)
        return d
    d = os.path.join(tempfile.gettempdir(), "vfi_blender_tmp")
    os.makedirs(d, exist_ok=True)
    return d


def _load_bg_pool(bg_dir: Optional[str], bg_list_file: Optional[str]) -> list[str]:
    if bg_list_file and os.path.isfile(bg_list_file):
        base = os.path.abspath(bg_dir) if bg_dir else os.path.dirname(os.path.abspath(bg_list_file))
        out: list[str] = []
        with open(bg_list_file, "r", encoding="utf-8") as f:
            for ln in f:
                tok = ln.strip()
                if not tok or tok.startswith("#"):
                    continue
                cand = tok if os.path.isabs(tok) else os.path.join(base, tok)
                if os.path.isfile(cand) and os.path.splitext(cand)[1].lower() in IMAGE_EXTS:
                    out.append(cand)
        return sorted(out)
    if not bg_dir or not os.path.isdir(bg_dir):
        return []
    out = []
    for cur, dirs, files in os.walk(bg_dir):
        dirs.sort()
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                out.append(os.path.join(cur, fn))
    return out


def _load_asset_and_hdri_pools(
    assets_catalog_path: Optional[str],
    assets_dir: Optional[str],
    hdri_dir: Optional[str],
    split: str = "train",
) -> tuple[list[dict], list[str], str]:
    """
    Load audited 3D assets (preferring `gso_asset_catalog.json` with strict `train`/`val` isolation)
    and CC0 `.exr`/`.hdr` HDRI paths. Returns `(assets_list, hdri_paths, catalog_fingerprint)`.
    """
    assets: list[dict] = []
    hdris: list[str] = []
    cat_fp = "procedural_only"

    if assets_catalog_path and os.path.isfile(assets_catalog_path):
        with open(assets_catalog_path, "r", encoding="utf-8") as f:
            cat = json.load(f)
        root_a = cat.get("assets_dir") or assets_dir or os.path.dirname(os.path.abspath(assets_catalog_path))
        cat_fp = str(cat.get("catalog_fingerprint") or "catalog")
        key = "val_assets" if split == "val" else "train_assets"
        raw_list = cat.get(key) or cat.get("train_assets") or []
        for a in raw_list:
            mesh_abs = os.path.join(root_a, a["mesh_rel_path"])
            if not os.path.isfile(mesh_abs):
                continue
            tex_abs = os.path.join(root_a, a["texture_rel_path"]) if a.get("texture_rel_path") else None
            assets.append(
                {
                    "asset_id": a["asset_id"],
                    "mesh_abs_path": mesh_abs,
                    "mesh_ext": a.get("mesh_ext") or os.path.splitext(mesh_abs)[1].lower(),
                    "texture_abs_path": tex_abs if (tex_abs and os.path.isfile(tex_abs)) else None,
                    "unit_scale": float(a.get("unit_scale") or 1.0),
                }
            )
        hdri_block = cat.get("hdri") or {}
        h_root = hdri_block.get("hdri_dir") or hdri_dir
        h_key = "val" if split == "val" else "train"
        for h_item in hdri_block.get(h_key) or hdri_block.get("train") or []:
            if h_root:
                hp = os.path.join(h_root, h_item["rel_path"])
                if os.path.isfile(hp):
                    hdris.append(hp)

    # Fallback direct discovery if catalog not provided
    if not assets and assets_dir and os.path.isdir(assets_dir):
        cat_fp = "direct_dir"
        for cur, dirs, files in os.walk(assets_dir):
            dirs.sort()
            if "model.obj" in files:
                m_abs = os.path.join(cur, "model.obj")
                t_abs = os.path.join(cur, "texture.png")
                rel = os.path.relpath(cur, assets_dir).replace("\\", "/")
                assets.append(
                    {
                        "asset_id": rel.replace("/", "__"),
                        "mesh_abs_path": m_abs,
                        "mesh_ext": ".obj",
                        "texture_abs_path": t_abs if os.path.isfile(t_abs) else None,
                        "unit_scale": 1.0,
                    }
                )

    if not hdris and hdri_dir and os.path.isdir(hdri_dir):
        for cur, dirs, files in os.walk(hdri_dir):
            dirs.sort()
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in HDRI_EXTS:
                    hdris.append(os.path.join(cur, fn))

    return assets, sorted(hdris), cat_fp


def _rk4_double_pendulum(
    num_frames: int,
    theta1_0: float,
    theta2_0: float,
    omega1_0: float,
    omega2_0: float,
    l1: float = 1.0,
    l2: float = 0.85,
    m1: float = 1.2,
    m2: float = 1.0,
    dt: float = 1.0 / 30.0,
    g: float = 9.81,
) -> list[tuple[float, float]]:
    """Integrate physically authentic double-pendulum angles `(theta1, theta2)` over `num_frames`."""

    def deriv(state: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        t1, t2, w1, w2 = state
        d = t1 - t2
        denom = max(2.0 * m1 + m2 - m2 * math.cos(2.0 * d), 1e-4)
        a1 = (
            -g * (2.0 * m1 + m2) * math.sin(t1)
            - m2 * g * math.sin(t1 - 2.0 * t2)
            - 2.0 * math.sin(d) * m2 * (w2 * w2 * l2 + w1 * w1 * l1 * math.cos(d))
        ) / (l1 * denom)
        a2 = (
            2.0
            * math.sin(d)
            * (w1 * w1 * l1 * (m1 + m2) + g * (m1 + m2) * math.cos(t1) + w2 * w2 * l2 * m2 * math.cos(d))
        ) / (l2 * denom)
        return (w1, w2, a1, a2)

    st = (theta1_0, theta2_0, omega1_0, omega2_0)
    out = [(st[0], st[1])]
    sub = 4
    h = dt / float(sub)
    for _ in range(num_frames - 1):
        for _ in range(sub):
            k1 = deriv(st)
            s2 = tuple(st[i] + 0.5 * h * k1[i] for i in range(4))
            k2 = deriv(s2)  # type: ignore[arg-type]
            s3 = tuple(st[i] + 0.5 * h * k2[i] for i in range(4))
            k3 = deriv(s3)  # type: ignore[arg-type]
            s4 = tuple(st[i] + h * k3[i] for i in range(4))
            k4 = deriv(s4)  # type: ignore[arg-type]
            st = tuple(st[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(4))  # type: ignore[assignment]
        out.append((st[0], st[1]))
    return out


def _blender_vector_pass_to_cv_flow(vec_rgba: "np.ndarray") -> tuple["np.ndarray", "np.ndarray"]:
    """
    Convert Blender Cycles 4-channel Vector Pass `(H, W, 4)` (in top-down image row order, with
    raw Cycles channels `(X, Y, Z, W)` / `(R, G, B, A)`) into standard OpenCV top-left optical
    flow `(dx_right, dy_down)` in pixels.

    Verified empirically on Blender 4.2.23 LTS via `--mode flow_calib`:
      - Cycles writes `(X/R, Y/G) = P_prev_bl - P_cur_bl` and `(Z/B, W/A) = P_cur_bl - P_next_bl`
        in Blender's bottom-left pixel coordinates (`+X` right, `+Y` up):
        - `R = x_prev - x_cur = -dx_fwd`
        - `G = y_prev_bl - y_cur_bl = -(y_prev_cv - y_cur_cv) = +dy_fwd`
        - `B = x_cur - x_next = -dx_fwd`
        - `A = y_cur_bl - y_next_bl = +(y_next_cv - y_cur_cv) = +dy_fwd`
      - Converting to OpenCV top-down `(dx_right, dy_down)`:
        - `flow_fwd (t -> t+1) = (-B, +A)`
        - `flow_bwd (t -> t-1) = (+R, -G)`
    """
    import numpy as np

    r = vec_rgba[..., 0].astype(np.float32)
    g = vec_rgba[..., 1].astype(np.float32)
    b = vec_rgba[..., 2].astype(np.float32)
    a = vec_rgba[..., 3].astype(np.float32)
    flow_fwd = np.stack([-b, a], axis=-1)
    flow_bwd = np.stack([r, -g], axis=-1)
    return flow_fwd, flow_bwd


def _exr_undo_zip_predictor(raw_bytes: bytes) -> bytes:
    """Undo OpenEXR ZIP/ZIPS byte-interleaving + horizontal delta predictor."""
    import numpy as np

    src = np.frombuffer(raw_bytes, dtype=np.uint8)
    n = src.size
    if n == 0:
        return b""
    delta = src.astype(np.int32)
    if n > 1:
        delta[1:] -= 128
    pred = np.cumsum(delta, dtype=np.int32).astype(np.uint8)
    half = (n + 1) // 2
    out = np.empty(n, dtype=np.uint8)
    out[0::2] = pred[:half]
    out[1::2] = pred[half:]
    return out.tobytes()


def _read_multilayer_exr_channels(exr_path: str) -> dict[str, "np.ndarray"]:
    """
    Zero-dependency pure-Python + NumPy scanline OpenEXR reader for Blender `OPEN_EXR_MULTILAYER`
    outputs (`exr_codec='NONE'` uncompressed, plus `ZIPS`/`ZIP` fallback; single-part & multi-part).
    Avoids Blender 4.2 Compositor `Vector -> Color` 3-channel truncation (which clobbers the 4th
    Vector channel `W` to `1.0`) and is ~100x faster than `bpy.data.images.load().pixels[:]`.
    Returns `{channel_name: float32_array(H, W)}` in standard OpenEXR top-down row order.
    """
    import numpy as np

    with open(exr_path, "rb") as f:
        buf = f.read()

    if len(buf) < 8 or buf[:4] != b"\x76\x2f\x31\x01":
        raise ValueError(f"Not a valid OpenEXR file: `{exr_path}`")

    ver_flags = struct.unpack_from("<I", buf, 4)[0]
    if ver_flags & 0x200:
        raise ValueError(f"Tiled OpenEXR is not supported by fast scanline reader: `{exr_path}`")
    is_multipart = bool(ver_flags & 0x1000)

    def _read_cstr(pos: int) -> tuple[str, int]:
        end = buf.index(b"\x00", pos)
        return buf[pos:end].decode("latin1"), end + 1

    def _parse_header(pos: int) -> tuple[dict, int]:
        attrs: dict = {}
        while pos < len(buf) and buf[pos] != 0:
            name, pos = _read_cstr(pos)
            atype, pos = _read_cstr(pos)
            asize = struct.unpack_from("<i", buf, pos)[0]
            pos += 4
            aval = buf[pos : pos + asize]
            pos += asize
            attrs[name] = (atype, aval)
        pos += 1  # consume terminating null byte
        return attrs, pos

    pos = 8
    headers: list[dict] = []
    if is_multipart:
        while pos < len(buf) and buf[pos] != 0:
            h_attrs, pos = _parse_header(pos)
            headers.append(h_attrs)
        pos += 1  # consume end-of-headers null byte
    else:
        h_attrs, pos = _parse_header(pos)
        headers.append(h_attrs)

    part_infos: list[dict] = []
    for h_attrs in headers:
        if "channels" not in h_attrs or "dataWindow" not in h_attrs:
            continue
        ch_raw = h_attrs["channels"][1]
        channels_spec: list[tuple[str, int]] = []
        cp = 0
        while cp < len(ch_raw) and ch_raw[cp] != 0:
            cend = ch_raw.index(b"\x00", cp)
            cname = ch_raw[cp:cend].decode("latin1")
            cp = cend + 1
            ptype = struct.unpack_from("<i", ch_raw, cp)[0]
            cp += 16  # pixel_type(4) + pLinear(1) + reserved(3) + xSampling(4) + ySampling(4)
            channels_spec.append((cname, ptype))

        xmin, ymin, xmax, ymax = struct.unpack_from("<iiii", h_attrs["dataWindow"][1], 0)
        w = xmax - xmin + 1
        h = ymax - ymin + 1
        comp = h_attrs["compression"][1][0] if "compression" in h_attrs else 0
        if comp not in (0, 2, 3):
            raise ValueError(f"Unsupported OpenEXR compression={comp} in `{exr_path}` (set exr_codec='NONE').")
        lines_per_block = 16 if comp == 3 else 1
        n_chunks = (h + lines_per_block - 1) // lines_per_block
        offsets = struct.unpack_from(f"<{n_chunks}Q", buf, pos)
        pos += 8 * n_chunks
        part_infos.append(
            {
                "channels": channels_spec,
                "w": w,
                "h": h,
                "ymin": ymin,
                "comp": comp,
                "lines_per_block": lines_per_block,
                "offsets": offsets,
            }
        )

    dtype_map = {0: (np.uint32, 4), 1: (np.float16, 2), 2: (np.float32, 4)}
    out: dict[str, np.ndarray] = {}
    for pinfo in part_infos:
        w, h, ymin, comp = pinfo["w"], pinfo["h"], pinfo["ymin"], pinfo["comp"]
        ch_spec = pinfo["channels"]
        lpb = pinfo["lines_per_block"]
        for cname, _ in ch_spec:
            out[cname] = np.empty((h, w), dtype=np.float32)

        for off in pinfo["offsets"]:
            cpos = off + (4 if is_multipart else 0)
            y_coord, packed_sz = struct.unpack_from("<ii", buf, cpos)
            cpos += 8
            payload = buf[cpos : cpos + packed_sz]
            row0 = y_coord - ymin
            n_lines = min(lpb, h - row0)
            if comp == 0:
                raw_chunk = payload
            else:
                expected_sz = n_lines * w * sum(dtype_map[pt][1] for _, pt in ch_spec)
                if len(payload) == expected_sz:
                    raw_chunk = payload
                else:
                    raw_chunk = _exr_undo_zip_predictor(zlib.decompress(payload))

            rc = 0
            for dy in range(n_lines):
                r_idx = row0 + dy
                for cname, ptype in ch_spec:
                    dt, bpp = dtype_map[ptype]
                    nbytes = w * bpp
                    arr = np.frombuffer(raw_chunk, dtype=dt, count=w, offset=rc)
                    out[cname][r_idx] = arr.astype(np.float32, copy=False)
                    rc += nbytes
    return out


def _extract_aux_passes_from_exr_dict(
    ch_map: dict[str, "np.ndarray"],
    want_flow: bool,
) -> tuple["np.ndarray", "np.ndarray", Optional["np.ndarray"]]:
    """
    Locate `IndexOB`, `Depth`, and optional 4-channel `Vector` `(X, Y, Z, W)` passes from
    Blender `OPEN_EXR_MULTILAYER` channel dictionary regardless of ViewLayer name.
    """
    import numpy as np

    keys = sorted(ch_map.keys())

    def _find_scalar(pass_tokens: tuple[str, ...]) -> Optional[np.ndarray]:
        for tok in pass_tokens:
            for k in keys:
                if k == tok or k.endswith(f".{tok}") or f".{tok}." in k:
                    return ch_map[k]
        return None

    idx_arr = _find_scalar(("IndexOB.X", "IndexOB.V", "IndexOB.R", "IndexOB"))
    dep_arr = _find_scalar(("Depth.Z", "Depth.X", "Depth.V", "Depth.R", "Depth"))
    if idx_arr is None or dep_arr is None:
        raise RuntimeError(f"Missing IndexOB/Depth passes in MultiLayer EXR; available channels: {keys}")

    vec_rgba = None
    if want_flow:
        comp_aliases = (
            ("X", "R"),
            ("Y", "G"),
            ("Z", "B"),
            ("W", "A"),
        )
        comps: list[Optional[np.ndarray]] = [None, None, None, None]
        for ci, aliases in enumerate(comp_aliases):
            for k in keys:
                parts = k.split(".")
                if len(parts) >= 2 and parts[-2] == "Vector" and parts[-1] in aliases:
                    comps[ci] = ch_map[k]
                    break
        if any(c is None for c in comps):
            raise RuntimeError(f"Missing one or more Vector.(X,Y,Z,W) channels in MultiLayer EXR; available channels: {keys}")
        vec_rgba = np.stack(comps, axis=-1)  # type: ignore[arg-type]

    return idx_arr, dep_arr, vec_rgba


def _encode_rgb_frames_to_mp4(
    frames_u8: "np.ndarray",
    out_mp4: str,
    fps: float = 60.0,
    crf: int = 14,
    gop: int = 16,
    preset: str = "fast",
) -> str:
    import numpy as np

    _, h, w, _ = frames_u8.shape
    abs_out = os.path.abspath(out_mp4)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    root, ext = os.path.splitext(abs_out)
    tmp_mp4 = f"{root}.tmp.{os.getpid()}{ext or '.mp4'}"

    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise FileNotFoundError("`ffmpeg` not found in PATH; required for atomic short-GOP MP4 encoding.")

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
        tmp_mp4,
    ]
    raw = np.ascontiguousarray(frames_u8, dtype=np.uint8).tobytes()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _, stderr = proc.communicate(input=raw)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg encode failed (rc={proc.returncode}): {stderr.decode('utf-8', errors='replace')}")
        if not (os.path.isfile(tmp_mp4) and os.path.getsize(tmp_mp4) > 1024):
            raise RuntimeError(f"FFmpeg produced empty/tiny MP4 at `{tmp_mp4}`.")
        os.replace(tmp_mp4, abs_out)
        return abs_out
    except BaseException:
        if os.path.exists(tmp_mp4):
            try:
                os.remove(tmp_mp4)
            except OSError:
                pass
        raise


def _check_existing_mp4_valid(mp4_path: str, expected_frames: int) -> bool:
    if not (os.path.isfile(mp4_path) and os.path.getsize(mp4_path) > 1024):
        return False
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return True
    try:
        out = subprocess.check_output(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                mp4_path,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        ).strip()
        return int(out) == int(expected_frames)
    except Exception:
        return False


# ======================================================================================
# Blender 4.2 Scene Construction, Cycles CUDA Setup & Rendering (Requires `bpy`)
# ======================================================================================
def _set_bsdf_input(bsdf, name: str, value) -> None:
    if name in bsdf.inputs:
        bsdf.inputs[name].default_value = value


def setup_cycles_a100(
    scene,
    width: int,
    height: int,
    samples: int = 32,
    use_denoising: bool = True,
    use_animated_seed: bool = False,
    use_motion_blur: bool = False,
    shutter: float = 0.5,
    view_transform: str = "AgX",
    film_transparent: bool = False,
    use_persistent_data: bool = True,
    require_cuda: bool = True,
) -> dict:
    import bpy

    scene.render.engine = "CYCLES"
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = 60
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if film_transparent else "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = bool(film_transparent)
    # Keep Cycles CUDA session, compiled kernels, textures, HDRI importance map & static BVH
    # resident in VRAM across all frames of a clip (eliminates ~2.7s/frame re-init overhead!).
    scene.render.use_persistent_data = bool(use_persistent_data)

    scene.render.use_motion_blur = bool(use_motion_blur)
    scene.render.motion_blur_shutter = float(shutter)
    if hasattr(scene.cycles, "motion_blur_position"):
        scene.cycles.motion_blur_position = "CENTER"

    # Color management (`AgX` for 3D highlight fidelity, or `Standard` for paired test)
    scene.view_settings.view_transform = str(view_transform)
    try:
        scene.view_settings.look = "None"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0

    cyc = scene.cycles
    cyc.device = "GPU"
    cyc.samples = int(samples)
    cyc.use_adaptive_sampling = True
    cyc.adaptive_threshold = 0.02
    cyc.max_bounces = 4
    cyc.diffuse_bounces = 2
    cyc.glossy_bounces = 2
    cyc.transmission_bounces = 2
    cyc.transparent_max_bounces = 4
    cyc.volume_bounces = 0
    cyc.use_animated_seed = bool(use_animated_seed)
    cyc.use_denoising = bool(use_denoising)
    if use_denoising:
        cyc.denoiser = "OPENIMAGEDENOISE"
        if hasattr(cyc, "denoising_use_gpu"):
            cyc.denoising_use_gpu = True
        if hasattr(cyc, "denoising_input_passes"):
            cyc.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(cyc, "denoising_prefilter"):
            cyc.denoising_prefilter = "ACCURATE"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    cuda_devs: list[str] = []
    cpu_devs: list[str] = []
    for dev in prefs.devices:
        if dev.type == "CUDA":
            dev.use = True
            cuda_devs.append(str(dev.name))
        else:
            dev.use = False
            if dev.type == "CPU":
                cpu_devs.append(str(dev.name))

    if require_cuda and not cuda_devs:
        raise RuntimeError(
            "Blender Cycles found 0 CUDA GPU devices! Refusing silent CPU fallback. "
            "Verify NVIDIA driver, CUDA_VISIBLE_DEVICES, and Blender 4.2 CUDA support."
        )
    if not cuda_devs:
        cyc.device = "CPU"
        if hasattr(cyc, "denoising_use_gpu"):
            cyc.denoising_use_gpu = False

    return {
        "blender_version": ".".join(str(v) for v in bpy.app.version),
        "cycles_device": str(cyc.device),
        "compute_device_type": str(prefs.compute_device_type),
        "cuda_devices_enabled": cuda_devs,
        "cpu_disabled_count": len(cpu_devs),
        "denoiser": str(cyc.denoiser) if use_denoising else "NONE",
        "denoising_use_gpu": bool(getattr(cyc, "denoising_use_gpu", False)) if use_denoising else False,
        "use_persistent_data": bool(scene.render.use_persistent_data),
    }


def _make_pbr_material(
    name: str,
    base_color: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.45,
    image_path: Optional[str] = None,
    uv_scale: float = 1.0,
    bump_strength: float = 0.0,
):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    _set_bsdf_input(bsdf, "Base Color", base_color)
    _set_bsdf_input(bsdf, "Metallic", float(metallic))
    _set_bsdf_input(bsdf, "Roughness", float(roughness))
    _set_bsdf_input(bsdf, "Specular IOR Level", 0.5)

    if image_path and os.path.isfile(image_path):
        tex = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(image_path, check_existing=True)
        try:
            img.colorspace_settings.name = "sRGB"
        except Exception:
            pass
        tex.image = img
        if abs(uv_scale - 1.0) > 1e-3:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
            nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
            nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if bump_strength > 1e-4:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 18.0
        noise.inputs["Detail"].default_value = 6.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = float(bump_strength)
        bump.inputs["Distance"].default_value = 0.02
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _make_striped_marker_material(
    name: str,
    color_a: tuple[float, float, float, float],
    color_b: tuple[float, float, float, float],
    roughness: float = 0.4,
    metallic: float = 0.1,
):
    """High-contrast procedural checker/stripe material ensuring M_eff = 1 visual identifiability."""
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    _set_bsdf_input(bsdf, "Metallic", float(metallic))
    _set_bsdf_input(bsdf, "Roughness", float(roughness))

    tc = nt.nodes.new("ShaderNodeTexCoord")
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 6.0
    chk.inputs["Color1"].default_value = color_a
    chk.inputs["Color2"].default_value = color_b
    nt.links.new(tc.outputs["Object"], chk.inputs["Vector"])
    nt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _setup_world_lighting(scene, hdri_pool: list[str], rng: random.Random) -> str:
    import bpy

    world = bpy.data.worlds.new("VFIWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    hdri_src = "nishita_sky"
    if hdri_pool and rng.random() < 0.65:
        chosen_h = rng.choice(hdri_pool)
        try:
            env = nt.nodes.new("ShaderNodeTexEnvironment")
            img = bpy.data.images.load(chosen_h, check_existing=True)
            env.image = img
            tc = nt.nodes.new("ShaderNodeTexCoord")
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Rotation"].default_value = (0.0, 0.0, rng.uniform(0.0, 2.0 * math.pi))
            nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
            nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
            nt.links.new(env.outputs["Color"], bg.inputs["Color"])
            bg.inputs["Strength"].default_value = rng.uniform(0.85, 1.35)
            hdri_src = os.path.basename(chosen_h)
        except Exception:
            hdri_src = "nishita_sky"

    if hdri_src == "nishita_sky":
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = True
        sky.sun_elevation = math.radians(rng.uniform(20.0, 62.0))
        sky.sun_rotation = rng.uniform(0.0, 2.0 * math.pi)
        sky.air_density = rng.uniform(0.9, 1.5)
        sky.dust_density = rng.uniform(0.5, 1.6)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = rng.uniform(0.55, 0.90)

    # Add a soft directional key light for crisp contact shadows and 3D depth cues
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = rng.uniform(1.8, 3.6) if hdri_src != "nishita_sky" else rng.uniform(0.6, 1.4)
    sun_data.angle = math.radians(rng.uniform(1.5, 6.0))
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (
        math.radians(rng.uniform(25.0, 60.0)),
        math.radians(rng.uniform(-25.0, 25.0)),
        rng.uniform(0.0, 2.0 * math.pi),
    )
    return hdri_src


def _import_gso_asset(
    scene,
    asset: dict,
    target_diameter: float,
    pass_index: int,
    center_mode: str = "centroid",
    rng: Optional[random.Random] = None,
):
    """
    Import a scanned 3D object (`kevinzakka/mujoco_scanned_objects` `model.obj + texture.png`
    or `.glb`), join multi-part meshes, normalize to `target_diameter`, attach sibling `texture.png`
    to `Principled BSDF` when `.mtl` is absent, and return the normalized Blender mesh object.
    """
    import bpy
    import mathutils

    before = set(bpy.data.objects)
    ext = asset.get("mesh_ext", ".obj").lower()
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=asset["mesh_abs_path"])
    else:
        bpy.ops.import_scene.gltf(filepath=asset["mesh_abs_path"])
    after = [o for o in bpy.data.objects if o not in before]
    mesh_objs = [o for o in after if o.type == "MESH" and o.data is not None]
    for o in after:
        if o not in mesh_objs:
            bpy.data.objects.remove(o, do_unlink=True)
    if not mesh_objs:
        raise RuntimeError(f"Imported 0 mesh objects from `{asset['mesh_abs_path']}`.")

    # Join if multiple meshes
    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Normalize scale & origin cleanly
    verts = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    xs = [v.x for v in verts]
    ys = [v.y for v in verts]
    zs = [v.z for v in verts]
    dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    max_d = max(dx, dy, dz, 1e-4)
    sc = float(target_diameter) / max_d

    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    cz = min(zs) if center_mode == "bottom" else 0.5 * (min(zs) + max(zs))
    for v in obj.data.vertices:
        v.co.x = (v.co.x - cx) * sc
        v.co.y = (v.co.y - cy) * sc
        v.co.z = (v.co.z - cz) * sc
    obj.data.update()

    # Ensure `texture.png` is bound to `Principled BSDF` (critical for `mujoco_scanned_objects`!)
    has_tex = False
    for mat in obj.data.materials:
        if mat and mat.use_nodes and mat.node_tree:
            for nd in mat.node_tree.nodes:
                if nd.type == "TEX_IMAGE" and nd.image is not None and nd.image.size[0] > 0:
                    has_tex = True
                    break
        if has_tex:
            break

    tex_path = asset.get("texture_abs_path")
    if (not has_tex) and tex_path and os.path.isfile(tex_path):
        r_val = rng.uniform(0.35, 0.72) if rng else 0.5
        mat = _make_pbr_material(
            name=f"GSO_{asset['asset_id'][:24]}",
            roughness=r_val,
            metallic=0.04,
            image_path=tex_path,
        )
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    obj.pass_index = int(pass_index)
    return obj


def _create_ground_plane(
    scene,
    is_shadow_catcher: bool,
    bg_img_path: Optional[str],
    rng: random.Random,
):
    import bpy

    # Use a solid slab (top face strictly at z=0.0) so Bullet rigid-body collisions never tunnel
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.10))
    ground = bpy.context.active_object
    ground.scale = (26.0, 26.0, 0.20)
    bpy.ops.object.transform_apply(scale=True)
    ground.name = "GroundPlane"
    ground.pass_index = 0
    if is_shadow_catcher:
        ground.is_shadow_catcher = True
        mat = _make_pbr_material("GroundShadowCatcher", base_color=(0.38, 0.38, 0.38, 1.0), roughness=0.85)
    else:
        tex_p = bg_img_path if (bg_img_path and rng.random() < 0.75) else None
        mat = _make_pbr_material(
            "GroundPBR",
            base_color=(rng.uniform(0.18, 0.55), rng.uniform(0.18, 0.55), rng.uniform(0.18, 0.55), 1.0),
            roughness=rng.uniform(0.55, 0.90),
            image_path=tex_p,
            uv_scale=rng.uniform(3.0, 7.0),
            bump_strength=rng.uniform(0.05, 0.22),
        )
    ground.data.materials.append(mat)
    return ground


def _create_spoked_wheel(
    scene,
    radius: float,
    num_spokes: int,
    spoke_radius: float,
    pass_index: int,
    rng: random.Random,
):
    """
    Build a detailed 3D bicycle-like spoked wheel (tire torus + rim + hub + `num_spokes` thin
    spokes + high-contrast colored asymmetric marker spoke & rim patch so M_eff = 1).
    Axis of rotation: local Y axis (rolls along X on Z=0 plane when centered at z=radius).
    """
    import bpy

    root = bpy.data.objects.new(f"SpokedWheel_{pass_index}", None)
    scene.collection.objects.link(root)

    tire_mat = _make_pbr_material("WheelTire", base_color=(0.05, 0.05, 0.055, 1.0), roughness=0.78)
    rim_mat = _make_pbr_material("WheelRim", base_color=(0.75, 0.77, 0.80, 1.0), metallic=0.85, roughness=0.25)
    mark_col = rng.choice(
        (
            (0.92, 0.12, 0.08, 1.0),
            (0.95, 0.78, 0.08, 1.0),
            (0.08, 0.62, 0.95, 1.0),
        )
    )
    marker_mat = _make_pbr_material("WheelMarker", base_color=mark_col, roughness=0.30, metallic=0.15)

    # Outer tire (torus aligned in X-Z plane -> rotate 90 deg about X)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=radius * 0.90,
        minor_radius=radius * 0.10,
        major_segments=40,
        minor_segments=14,
        rotation=(math.pi * 0.5, 0.0, 0.0),
    )
    tire = bpy.context.active_object
    tire.data.materials.append(tire_mat)
    tire.pass_index = pass_index
    tire.parent = root

    # Inner metallic rim
    bpy.ops.mesh.primitive_torus_add(
        major_radius=radius * 0.79,
        minor_radius=radius * 0.045,
        major_segments=40,
        minor_segments=10,
        rotation=(math.pi * 0.5, 0.0, 0.0),
    )
    rim = bpy.context.active_object
    rim.data.materials.append(rim_mat)
    rim.pass_index = pass_index
    rim.parent = root

    # Hub cylinder along Y
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=20,
        radius=radius * 0.14,
        depth=radius * 0.24,
        rotation=(math.pi * 0.5, 0.0, 0.0),
    )
    hub = bpy.context.active_object
    hub.data.materials.append(rim_mat)
    hub.pass_index = pass_index
    hub.parent = root

    # Thin spokes radiating in X-Z plane (index 0 & 1 painted bright marker color for M_eff = 1!)
    for s_idx in range(num_spokes):
        ang = 2.0 * math.pi * float(s_idx) / float(num_spokes)
        is_mark = s_idx in (0, 1)
        s_rad = spoke_radius * (1.8 if is_mark else 1.0)
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=8,
            radius=s_rad,
            depth=radius * 0.76,
            location=(0.38 * radius * math.sin(ang), 0.0, 0.38 * radius * math.cos(ang)),
            rotation=(0.0, ang, 0.0),
        )
        sp = bpy.context.active_object
        sp.data.materials.append(marker_mat if is_mark else rim_mat)
        sp.pass_index = pass_index
        sp.parent = root

    # Explicit asymmetric reflector block on rim (guarantees M_eff = 1 even at 480p VAE!)
    bpy.ops.mesh.primitive_cube_add(
        size=radius * 0.22,
        location=(0.0, 0.0, radius * 0.68),
    )
    blk = bpy.context.active_object
    blk.scale = (0.55, 0.65, 1.1)
    blk.data.materials.append(marker_mat)
    blk.pass_index = pass_index
    blk.parent = root

    return root


def _create_asymmetric_gear(
    scene,
    outer_r: float,
    thickness: float,
    num_teeth: int,
    pass_index: int,
    mat_body,
    mat_marker,
):
    """Build a 3D toothed gear in the X-Z plane with 1 explicit missing tooth + colored index stud (M_eff = 1)."""
    import bpy

    root = bpy.data.objects.new(f"AsymGear_{pass_index}", None)
    scene.collection.objects.link(root)

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32,
        radius=outer_r * 0.80,
        depth=thickness,
        rotation=(math.pi * 0.5, 0.0, 0.0),
    )
    disc = bpy.context.active_object
    disc.data.materials.append(mat_body)
    disc.pass_index = pass_index
    disc.parent = root

    tooth_w = (2.0 * math.pi * outer_r * 0.80) / float(max(num_teeth, 6)) * 0.48
    tooth_h = outer_r * 0.24
    for t_i in range(num_teeth):
        if t_i == 0:
            # Explicit missing tooth breaks rotational symmetry completely (M_eff = 1)
            continue
        ang = 2.0 * math.pi * float(t_i) / float(num_teeth)
        tx = (outer_r * 0.86) * math.sin(ang)
        tz = (outer_r * 0.86) * math.cos(ang)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(tx, 0.0, tz), rotation=(0.0, ang, 0.0))
        tooth = bpy.context.active_object
        tooth.scale = (tooth_w, thickness * 0.92, tooth_h)
        tooth.data.materials.append(mat_marker if t_i == 1 else mat_body)
        tooth.pass_index = pass_index
        tooth.parent = root

    # Eccentric marker pin
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=16,
        radius=outer_r * 0.14,
        depth=thickness * 1.55,
        location=(0.0, 0.0, outer_r * 0.45),
        rotation=(math.pi * 0.5, 0.0, 0.0),
    )
    pin = bpy.context.active_object
    pin.data.materials.append(mat_marker)
    pin.pass_index = pass_index
    pin.parent = root
    return root


def _create_procedural_3d_subject(
    scene,
    target_diameter: float,
    pass_index: int,
    bg_pool: list[str],
    rng: random.Random,
):
    """Fallback complex textured 3D object when GSO assets are absent or mixed with procedural objects."""
    import bpy

    kind = rng.choice(("torus_knot_cage", "compound_sculpt", "photo_poly"))
    tex_p = rng.choice(bg_pool) if bg_pool else None
    col_a = (rng.uniform(0.15, 0.90), rng.uniform(0.15, 0.90), rng.uniform(0.15, 0.90), 1.0)
    col_b = (1.0 - col_a[0] * 0.7, 1.0 - col_a[1] * 0.7, 1.0 - col_a[2] * 0.7, 1.0)

    if kind == "torus_knot_cage":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=target_diameter * 0.5)
        obj = bpy.context.active_object
        wf = obj.modifiers.new("WireCage", type="WIREFRAME")
        wf.thickness = target_diameter * 0.09
        wf.use_replace = True
        bpy.ops.object.modifier_apply(modifier="WireCage")
        mat = _make_striped_marker_material(f"CageMat_{pass_index}", col_a, col_b, roughness=0.3, metallic=0.65)
        obj.data.materials.append(mat)
    elif kind == "compound_sculpt":
        bpy.ops.mesh.primitive_monkey_add(size=target_diameter * 0.95)
        obj = bpy.context.active_object
        sub = obj.modifiers.new("Sub", type="SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        bpy.ops.object.modifier_apply(modifier="Sub")
        mat = _make_pbr_material(
            f"SculptMat_{pass_index}",
            base_color=col_a,
            metallic=rng.uniform(0.05, 0.55),
            roughness=rng.uniform(0.22, 0.55),
            image_path=tex_p if rng.random() < 0.6 else None,
            bump_strength=0.10,
        )
        obj.data.materials.append(mat)
    else:
        bpy.ops.mesh.primitive_torus_add(
            major_radius=target_diameter * 0.42,
            minor_radius=target_diameter * 0.16,
            major_segments=32,
            minor_segments=16,
        )
        obj = bpy.context.active_object
        mat = _make_pbr_material(
            f"PolyMat_{pass_index}",
            base_color=col_a,
            metallic=rng.uniform(0.1, 0.4),
            roughness=rng.uniform(0.28, 0.60),
            image_path=tex_p,
            bump_strength=0.12,
        )
        obj.data.materials.append(mat)

    obj.pass_index = int(pass_index)
    return obj


def _merge_mesh_objects_bmesh(scene, objs: list, name: str, mat, pass_index: int, parent=None):
    """
    Merge multiple rigid primitive mesh objects sharing one material & pass_index into a single
    Mesh Object via `bmesh` (zero `bpy.ops` selection state dependency, minimizes per-frame
    depsgraph & Cycles object sync overhead).
    """
    import bmesh
    import bpy
    import mathutils

    bm = bmesh.new()
    try:
        for o in objs:
            if o is None or o.type != "MESH" or o.data is None:
                continue
            mat_local = mathutils.Matrix.LocRotScale(o.location, o.rotation_euler, o.scale)
            me_tmp = o.data.copy()
            try:
                me_tmp.transform(mat_local)
                bm.from_mesh(me_tmp)
            finally:
                bpy.data.meshes.remove(me_tmp)
            old_mesh = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if old_mesh.users == 0:
                bpy.data.meshes.remove(old_mesh)

        merged_me = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(merged_me)
        merged_me.update()
    finally:
        bm.free()

    merged_obj = bpy.data.objects.new(name, merged_me)
    scene.collection.objects.link(merged_obj)
    if mat is not None:
        merged_obj.data.materials.append(mat)
    merged_obj.pass_index = int(pass_index)
    if parent is not None:
        merged_obj.parent = parent
    return merged_obj


def _create_3d_thin_occluder(
    scene,
    occ_type: str,
    y_depth: float,
    pass_index: int,
    num_frames: int,
    rng: random.Random,
):
    """
    Create a true 3D thin foreground occluder at camera-front depth `y_depth` (Y-axis points from
    camera at Y=-7 toward origin at Y=0). Supports 4 real-world thin structures with realistic thickness.
    Multi-cylinder structures are merged into a single Mesh via `bmesh` for minimal Cycles sync cost.
    """
    import bpy

    root = bpy.data.objects.new(f"ThinOcc_{occ_type}", None)
    scene.collection.objects.link(root)

    dark_col = (rng.uniform(0.04, 0.22), rng.uniform(0.04, 0.20), rng.uniform(0.04, 0.18), 1.0)
    occ_mat = _make_pbr_material(
        f"OccMat_{occ_type}",
        base_color=dark_col,
        metallic=rng.uniform(0.2, 0.8) if "mesh" in occ_type or "fence" in occ_type else 0.05,
        roughness=rng.uniform(0.35, 0.78),
        bump_strength=0.08,
    )

    if occ_type == "3d_fence_rails":
        tilt = math.radians(rng.uniform(-16.0, 16.0))
        pitch = rng.uniform(0.42, 0.72)
        post_r = rng.uniform(0.022, 0.042)
        parts = []
        for i in range(-4, 5):
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=12,
                radius=post_r,
                depth=4.2,
                location=(i * pitch, 0.0, 1.2),
                rotation=(0.0, tilt, 0.0),
            )
            parts.append(bpy.context.active_object)
        for rz in (0.45, 1.55):
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=10,
                radius=post_r * 0.75,
                depth=6.5,
                location=(0.0, 0.04, rz),
                rotation=(0.0, math.pi * 0.5 + tilt * 0.3, 0.0),
            )
            parts.append(bpy.context.active_object)
        _merge_mesh_objects_bmesh(scene, parts, "ThinOccFenceMesh", occ_mat, pass_index, parent=root)
    elif occ_type == "3d_wire_mesh":
        wire_r = rng.uniform(0.011, 0.020)
        pitch = rng.uniform(0.26, 0.42)
        parts = []
        for sign in (-1.0, 1.0):
            ang = sign * math.radians(rng.uniform(32.0, 50.0))
            for i in range(-6, 7):
                bpy.ops.mesh.primitive_cylinder_add(
                    vertices=8,
                    radius=wire_r,
                    depth=5.5,
                    location=(i * pitch, 0.01 * sign, 1.2),
                    rotation=(0.0, ang, 0.0),
                )
                parts.append(bpy.context.active_object)
        _merge_mesh_objects_bmesh(scene, parts, "ThinOccWireMesh", occ_mat, pass_index, parent=root)
    elif occ_type == "3d_branches_cables":
        num_branches = rng.randint(3, 5)
        for b_i in range(num_branches):
            curve_data = bpy.data.curves.new(f"BranchCurve_{b_i}", type="CURVE")
            curve_data.dimensions = "3D"
            curve_data.bevel_depth = rng.uniform(0.014, 0.032)
            curve_data.bevel_resolution = 4
            sp = curve_data.splines.new("BEZIER")
            sp.bezier_points.add(3)
            z_base = rng.uniform(0.25, 2.2)
            slope = rng.uniform(-0.35, 0.35)
            for k, x_pt in enumerate((-3.2, -1.0, 1.0, 3.2)):
                pt = sp.bezier_points[k]
                z_pt = z_base + slope * x_pt + rng.uniform(-0.35, 0.35)
                pt.co = (x_pt, rng.uniform(-0.08, 0.08), z_pt)
                pt.handle_left_type = "AUTO"
                pt.handle_right_type = "AUTO"
            c_obj = bpy.data.objects.new(f"Branch_{b_i}", curve_data)
            scene.collection.objects.link(c_obj)
            c_obj.data.materials.append(occ_mat)
            c_obj.pass_index = pass_index
            c_obj.parent = root
    else:  # 3d_spinning_spokes
        num_blades = rng.randint(4, 6)
        blade_r = rng.uniform(0.018, 0.036)
        parts = []
        for k in range(num_blades):
            ang = 2.0 * math.pi * float(k) / float(num_blades)
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=10,
                radius=blade_r,
                depth=2.8,
                location=(1.35 * math.sin(ang), 0.0, 1.35 * math.cos(ang)),
                rotation=(0.0, ang, 0.0),
            )
            parts.append(bpy.context.active_object)
        _merge_mesh_objects_bmesh(scene, parts, "ThinOccSpokesMesh", occ_mat, pass_index, parent=root)

    # Animate smooth slow/moderate sweep across the camera foreground
    x_shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.65)
    root.location = (-0.5 * x_shift, y_depth, 1.15 if occ_type == "3d_spinning_spokes" else 0.0)
    root.keyframe_insert(data_path="location", frame=1)
    root.location = (0.5 * x_shift, y_depth, 1.15 if occ_type == "3d_spinning_spokes" else 0.0)
    root.keyframe_insert(data_path="location", frame=num_frames)
    if occ_type == "3d_spinning_spokes":
        # Nyquist-safe near-foreground spoke rotation (~18-32 deg per 4f interval)
        rot_tot = rng.choice([-1.0, 1.0]) * math.radians(rng.uniform(220.0, 420.0))
        root.rotation_euler = (0.0, 0.0, 0.0)
        root.keyframe_insert(data_path="rotation_euler", frame=1)
        root.rotation_euler = (0.0, rot_tot, 0.0)
        root.keyframe_insert(data_path="rotation_euler", frame=num_frames)

    if root.animation_data and root.animation_data.action:
        for fc in root.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    return root


def _setup_camera(
    scene,
    num_frames: int,
    cam_mode: str,
    use_dof: bool,
    rng: random.Random,
):
    import bpy
    import mathutils

    cam_data = bpy.data.cameras.new("VFICamera")
    cam_data.lens = rng.uniform(34.0, 48.0)
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    if use_dof:
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = 6.8
        cam_data.dof.aperture_fstop = rng.uniform(2.0, 3.6)

    cam_obj = bpy.data.objects.new("VFICamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    target = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(target)
    target.location = (0.0, 0.0, 0.95)
    cns = cam_obj.constraints.new(type="TRACK_TO")
    cns.target = target
    cns.track_axis = "TRACK_NEGATIVE_Z"
    cns.up_axis = "UP_Y"

    if cam_mode == "parallax_move":
        x0 = rng.uniform(-1.3, 1.3)
        x1 = x0 + rng.choice([-1.0, 1.0]) * rng.uniform(1.1, 2.2)
        y0 = rng.uniform(-7.2, -5.8)
        y1 = y0 + rng.uniform(-1.2, 1.2)
        z0 = rng.uniform(1.3, 2.1)
        z1 = z0 + rng.uniform(-0.35, 0.45)
        cam_obj.location = (x0, y0, z0)
        cam_obj.keyframe_insert(data_path="location", frame=1)
        cam_obj.location = (x1, y1, z1)
        cam_obj.keyframe_insert(data_path="location", frame=num_frames)
    else:
        # Gentle subtle camera drift (keeps focus on the primary physical motion template)
        dx = rng.uniform(-0.35, 0.35)
        dy = rng.uniform(-0.25, 0.25)
        z_cam = rng.uniform(1.35, 1.85)
        cam_obj.location = (-0.5 * dx, -6.8 - 0.5 * dy, z_cam)
        cam_obj.keyframe_insert(data_path="location", frame=1)
        cam_obj.location = (0.5 * dx, -6.8 + 0.5 * dy, z_cam)
        cam_obj.keyframe_insert(data_path="location", frame=num_frames)

    return cam_obj, target


def _set_linear_fcurves(obj) -> None:
    if obj.animation_data and obj.animation_data.action:
        for fc in obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"


def _build_scene_for_template(
    scene,
    template: str,
    num_frames: int,
    vfi_stride: int,
    gso_assets: list[dict],
    bg_pool: list[str],
    hdri_pool: list[str],
    use_dof: bool,
    rng: random.Random,
    overrides: Optional[dict] = None,
) -> tuple[list, dict]:
    """
    Construct a physically grounded 3D scene for one of the 6 templates.
    Returns `(tracked_objects, scene_meta_dict)`.
    """
    import bpy

    overrides = overrides or {}
    scene.frame_start = 1
    scene.frame_end = int(num_frames)
    n_strides = max(1.0, float(num_frames - 1) / float(max(vfi_stride, 1)))
    t_asset_start = time.perf_counter()

    hdri_src = _setup_world_lighting(scene, hdri_pool, rng)
    bg_img_path = rng.choice(bg_pool) if bg_pool else None
    use_shadow_catcher = bool(bg_img_path) and (template in ("rigid_physics", "rolling_coupled", "occlusion_disocclusion", "camera_parallax_compound") and rng.random() < 0.65)
    ground = _create_ground_plane(scene, is_shadow_catcher=use_shadow_catcher, bg_img_path=bg_img_path, rng=rng)

    cam_mode = "parallax_move" if template == "camera_parallax_compound" else "gentle"
    cam_obj, cam_target = _setup_camera(scene, num_frames=num_frames, cam_mode=cam_mode, use_dof=use_dof, rng=rng)

    tracked_objs = []
    used_asset_ids: list[str] = []
    occluder_type = "none"
    max_4f_rot_deg = 0.0
    peak_occ_frame = -1
    physics_bake_s = 0.0

    def _spawn_subject(diameter: float, pass_idx: int, center_mode: str = "centroid"):
        if gso_assets and rng.random() < 0.78:
            a = rng.choice(gso_assets)
            try:
                obj = _import_gso_asset(scene, a, target_diameter=diameter, pass_index=pass_idx, center_mode=center_mode, rng=rng)
                used_asset_ids.append(a["asset_id"])
                return obj
            except Exception:
                pass
        used_asset_ids.append("procedural_3d")
        return _create_procedural_3d_subject(scene, target_diameter=diameter, pass_index=pass_idx, bg_pool=bg_pool, rng=rng)

    if template == "rigid_physics":
        # Real Blender Bullet rigid-body tumbling, ground bounce & optional oblique 2-body collision
        bpy.ops.rigidbody.world_add()
        rbw = scene.rigidbody_world
        rbw.substeps_per_frame = 20
        rbw.solver_iterations = 15
        rbw.point_cache.frame_start = 1
        rbw.point_cache.frame_end = num_frames

        bpy.context.view_layer.objects.active = ground
        bpy.ops.rigidbody.object_add(type="PASSIVE")
        ground.rigid_body.collision_shape = "BOX"
        ground.rigid_body.friction = rng.uniform(0.45, 0.80)
        ground.rigid_body.restitution = rng.uniform(0.50, 0.78)

        n_bodies = rng.choice([1, 2, 2])
        do_collide = (n_bodies == 2) and (rng.random() < 0.55)
        for bi in range(n_bodies):
            diam = rng.uniform(0.65, 1.05)
            obj = _spawn_subject(diam, pass_idx=bi + 1, center_mode="centroid")
            bpy.context.view_layer.objects.active = obj
            bpy.ops.rigidbody.object_add(type="ACTIVE")
            obj.rigid_body.collision_shape = "CONVEX_HULL"
            obj.rigid_body.mass = rng.uniform(1.0, 3.0)
            obj.rigid_body.friction = rng.uniform(0.35, 0.75)
            obj.rigid_body.restitution = rng.uniform(0.55, 0.82)

            # Give controlled initial launch via animated->dynamic handoff over frames 1..3
            if do_collide:
                x0 = -1.75 if bi == 0 else 1.75
                vx = 3.2 if bi == 0 else -3.2
                y0 = rng.uniform(-0.15, 0.15)
                z0 = rng.uniform(1.15, 1.75)
            else:
                x0 = rng.uniform(-2.1, -1.1) if bi == 0 else rng.uniform(1.0, 2.0)
                vx = rng.uniform(2.2, 4.0) if x0 < 0 else rng.uniform(-4.0, -2.2)
                y0 = -0.65 + bi * 1.35  # Disjoint depth lanes
                z0 = rng.uniform(1.4, 2.2)

            vz = rng.uniform(1.0, 2.8)
            dt_step = 1.0 / 60.0
            # Bound initial angular velocity inside 4x Nyquist safe budget (<= 40 deg / 4f)
            step_deg = rng.uniform(14.0, 38.0)
            max_4f_rot_deg = max(max_4f_rot_deg, step_deg)
            w_rad_per_frame = math.radians(step_deg) / float(vfi_stride)
            ax_w = rng.choice([-1.0, 1.0]) * w_rad_per_frame * rng.uniform(0.5, 1.0)
            ay_w = rng.choice([-1.0, 1.0]) * w_rad_per_frame * rng.uniform(0.4, 0.9)
            az_w = rng.choice([-1.0, 1.0]) * w_rad_per_frame * rng.uniform(0.2, 0.6)

            obj.rigid_body.kinematic = True
            obj.keyframe_insert(data_path="rigid_body.kinematic", frame=1)
            obj.location = (x0, y0, z0)
            obj.rotation_euler = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))
            obj.keyframe_insert(data_path="location", frame=1)
            obj.keyframe_insert(data_path="rotation_euler", frame=1)

            obj.location = (x0 + vx * 2 * dt_step, y0, z0 + vz * 2 * dt_step)
            obj.rotation_euler = (
                obj.rotation_euler.x + ax_w * 2,
                obj.rotation_euler.y + ay_w * 2,
                obj.rotation_euler.z + az_w * 2,
            )
            obj.keyframe_insert(data_path="location", frame=3)
            obj.keyframe_insert(data_path="rotation_euler", frame=3)
            obj.rigid_body.kinematic = True
            obj.keyframe_insert(data_path="rigid_body.kinematic", frame=3)
            obj.rigid_body.kinematic = False
            obj.keyframe_insert(data_path="rigid_body.kinematic", frame=4)
            _set_linear_fcurves(obj)
            tracked_objs.append(obj)

        t_bake = time.perf_counter()
        bpy.ops.ptcache.bake_all(bake=True)
        physics_bake_s = time.perf_counter() - t_bake

    elif template == "rolling_coupled":
        # Exact no-slip rolling wheel / wheeled cart obeying `v(t) = omega(t) * R`
        radius = rng.uniform(0.52, 0.78)
        n_spokes = rng.randint(8, 12)
        spoke_r = rng.uniform(0.012, 0.022)
        wheel = _create_spoked_wheel(scene, radius=radius, num_spokes=n_spokes, spoke_radius=spoke_r, pass_index=1, rng=rng)
        used_asset_ids.append(f"proc_spoked_wheel_{n_spokes}sp")

        # Keep angular displacement per 4f interval strictly inside Nyquist-safe budget (16..42 deg)
        max_step_deg = compute_nyquist_max_4f_rot_deg(symmetry_order=1, cap_deg=44.0)
        mean_step_deg = rng.uniform(16.0, min(36.0, max_step_deg * 0.85))
        direction = rng.choice([-1.0, 1.0])
        total_theta = direction * math.radians(mean_step_deg) * n_strides
        total_dx = total_theta * radius
        # Clamp travel to stay cleanly inside camera frustum
        max_dx = 4.6
        if abs(total_dx) > max_dx:
            total_dx = math.copysign(max_dx, total_dx)
            total_theta = total_dx / radius
            mean_step_deg = math.degrees(abs(total_theta)) / n_strides

        accel_frac = rng.uniform(-0.35, 0.35)
        max_4f_rot_deg = round(mean_step_deg * (1.0 + 0.5 * abs(accel_frac)), 2)
        y_lane = rng.uniform(-0.3, 0.4)

        for f in range(1, num_frames + 1):
            tau = float(f - 1) / float(max(num_frames - 1, 1))
            u = tau - 0.5
            x_cur = total_dx * u + 0.5 * (total_dx * accel_frac) * (u * u - 1.0 / 12.0)
            # No-slip exact coupling: rolling toward +X rotates clockwise around +Y (positive angle in Blender Y-axis!)
            theta_cur = x_cur / radius
            wheel.location = (x_cur, y_lane, radius)
            wheel.rotation_euler = (0.0, theta_cur, 0.0)
            wheel.keyframe_insert(data_path="location", frame=f)
            wheel.keyframe_insert(data_path="rotation_euler", frame=f)
        tracked_objs.append(wheel)

        # Optionally add a second grounded object on a disjoint back lane for parallax reference
        if rng.random() < 0.65:
            bg_obj = _spawn_subject(rng.uniform(0.55, 0.85), pass_idx=2, center_mode="bottom")
            bg_obj.location = (rng.uniform(-1.8, 1.8), 1.85, 0.0)
            tracked_objs.append(bg_obj)

    elif template == "articulated_kinematic":
        sub_type = rng.choice(("double_pendulum", "robotic_arm", "meshed_gears"))
        mat_a = _make_pbr_material("ArticMatA", base_color=(0.22, 0.42, 0.72, 1.0), metallic=0.6, roughness=0.32)
        mat_b = _make_pbr_material("ArticMatB", base_color=(0.88, 0.32, 0.16, 1.0), metallic=0.35, roughness=0.38)
        mat_joint = _make_pbr_material("ArticJoint", base_color=(0.82, 0.84, 0.86, 1.0), metallic=0.88, roughness=0.22)

        if sub_type == "double_pendulum":
            used_asset_ids.append("proc_double_pendulum")
            l1, l2 = 0.95, 0.85
            pivot = bpy.data.objects.new("PendPivot", None)
            scene.collection.objects.link(pivot)
            pivot.location = (0.0, 0.0, 2.15)

            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.055, depth=l1, location=(0.0, 0.0, -0.5 * l1))
            arm1 = bpy.context.active_object
            arm1.data.materials.append(mat_a)
            arm1.pass_index = 1
            arm1.parent = pivot

            j2 = bpy.data.objects.new("PendJoint2", None)
            scene.collection.objects.link(j2)
            j2.location = (0.0, 0.0, -l1)
            j2.parent = pivot

            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.11, location=(0.0, 0.0, 0.0))
            jsph = bpy.context.active_object
            jsph.data.materials.append(mat_joint)
            jsph.pass_index = 1
            jsph.parent = j2

            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.048, depth=l2, location=(0.0, 0.0, -0.5 * l2))
            arm2 = bpy.context.active_object
            arm2.data.materials.append(mat_b)
            arm2.pass_index = 2
            arm2.parent = j2

            bob = _spawn_subject(0.42, pass_idx=3, center_mode="centroid")
            bob.location = (0.0, 0.0, -l2)
            bob.parent = j2

            angs = _rk4_double_pendulum(
                num_frames,
                theta1_0=rng.uniform(0.95, 1.65) * rng.choice([-1.0, 1.0]),
                theta2_0=rng.uniform(0.60, 1.90) * rng.choice([-1.0, 1.0]),
                omega1_0=rng.uniform(-1.2, 1.2),
                omega2_0=rng.uniform(-1.8, 1.8),
                l1=l1,
                l2=l2,
                dt=1.0 / 32.0,
            )
            for f_i, (t1, t2) in enumerate(angs, start=1):
                pivot.rotation_euler = (0.0, t1, 0.0)
                j2.rotation_euler = (0.0, t2 - t1, 0.0)
                pivot.keyframe_insert(data_path="rotation_euler", frame=f_i)
                j2.keyframe_insert(data_path="rotation_euler", frame=f_i)
                if f_i > vfi_stride:
                    d1 = abs(math.degrees(angs[f_i - 1][0] - angs[f_i - 1 - vfi_stride][0]))
                    d2 = abs(math.degrees(angs[f_i - 1][1] - angs[f_i - 1 - vfi_stride][1]))
                    max_4f_rot_deg = max(max_4f_rot_deg, round(max(d1, d2), 2))
            tracked_objs.extend([arm1, arm2, bob])

        elif sub_type == "robotic_arm":
            used_asset_ids.append("proc_3link_arm")
            base = bpy.data.objects.new("ArmBase", None)
            scene.collection.objects.link(base)
            base.location = (rng.uniform(-0.3, 0.3), 0.0, 0.15)
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.22, depth=0.30, location=(0.0, 0.0, 0.0))
            ped = bpy.context.active_object
            ped.data.materials.append(mat_joint)
            ped.pass_index = 1
            ped.parent = base

            links = []
            parent_node = base
            link_lens = (0.85, 0.72, 0.48)
            for li, llen in enumerate(link_lens):
                jt = bpy.data.objects.new(f"ArmJoint_{li}", None)
                scene.collection.objects.link(jt)
                jt.location = (0.0, 0.0, 0.15 if li == 0 else link_lens[li - 1])
                jt.parent = parent_node
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5 * llen))
                seg = bpy.context.active_object
                seg.scale = (0.14 - 0.02 * li, 0.14 - 0.02 * li, llen)
                seg.data.materials.append(mat_a if li % 2 == 0 else mat_b)
                seg.pass_index = li + 1
                seg.parent = jt
                links.append((jt, rng.uniform(0.7, 1.3), rng.uniform(2.2, 4.2), rng.uniform(0.0, 2.0 * math.pi)))
                tracked_objs.append(seg)
                parent_node = jt

            end_obj = _spawn_subject(0.38, pass_idx=4, center_mode="centroid")
            end_obj.location = (0.0, 0.0, link_lens[-1])
            end_obj.parent = parent_node
            tracked_objs.append(end_obj)

            for f in range(1, num_frames + 1):
                tau = float(f - 1) / float(max(num_frames - 1, 1))
                base.rotation_euler = (0.0, 0.0, 0.85 * math.sin(2.5 * tau))
                base.keyframe_insert(data_path="rotation_euler", frame=f)
                for jt, amp, freq, ph in links:
                    jt.rotation_euler = (0.0, amp * math.sin(freq * tau + ph), 0.0)
                    jt.keyframe_insert(data_path="rotation_euler", frame=f)
            max_4f_rot_deg = 28.0

        else:  # meshed_gears (counter-rotating exact ratio `omega2 = -z1/z2 * omega1`, both M_eff = 1)
            used_asset_ids.append("proc_meshed_gears")
            z1, z2 = 10, 14
            r1 = 0.62
            r2 = r1 * (float(z2) / float(z1))
            g1 = _create_asymmetric_gear(scene, r1, 0.22, z1, pass_index=1, mat_body=mat_a, mat_marker=mat_b)
            g2 = _create_asymmetric_gear(scene, r2, 0.22, z2, pass_index=2, mat_body=mat_joint, mat_marker=mat_b)
            sep = (r1 + r2) * 0.88
            g1.location = (-0.5 * sep, 0.0, 1.15)
            g2.location = (0.5 * sep, 0.0, 1.15)

            step_deg_1 = rng.uniform(16.0, 34.0)
            max_4f_rot_deg = round(step_deg_1, 2)
            tot_rot_1 = rng.choice([-1.0, 1.0]) * math.radians(step_deg_1) * n_strides
            tot_rot_2 = -tot_rot_1 * (float(z1) / float(z2))

            g1.rotation_euler = (0.0, 0.0, 0.0)
            g1.keyframe_insert(data_path="rotation_euler", frame=1)
            g1.rotation_euler = (0.0, tot_rot_1, 0.0)
            g1.keyframe_insert(data_path="rotation_euler", frame=num_frames)

            g2.rotation_euler = (0.0, math.pi / float(z2), 0.0)
            g2.keyframe_insert(data_path="rotation_euler", frame=1)
            g2.rotation_euler = (0.0, math.pi / float(z2) + tot_rot_2, 0.0)
            g2.keyframe_insert(data_path="rotation_euler", frame=num_frames)
            _set_linear_fcurves(g1)
            _set_linear_fcurves(g2)
            tracked_objs.extend([g1, g2])

    elif template == "occlusion_disocclusion":
        # Subject moves cleanly behind a near-camera 3D thin occluder on disjoint depth lanes,
        # crossing the central occluder at a uniformly randomized frame & 4x keyframe phase!
        occ_type = overrides.get("occluder_override") or rng.choice(THIN_OCCLUDER_3D_TYPES)
        occluder_type = str(occ_type)
        occ_root = _create_3d_thin_occluder(scene, occ_type=occluder_type, y_depth=-2.4, pass_index=10, num_frames=num_frames, rng=rng)
        used_asset_ids.append(occluder_type)

        # Pick randomized peak occlusion frame across [10, 54] matching optional forced `t mod 4` phase
        forced_phase = overrides.get("forced_phase_mod4")
        cand_frames = [f for f in range(10, max(12, num_frames - 10)) if (forced_phase is None or (f % vfi_stride) == int(forced_phase))]
        peak_occ_frame = int(rng.choice(cand_frames)) if cand_frames else (num_frames // 2)
        peak_tau = float(peak_occ_frame - 1) / float(max(num_frames - 1, 1))

        subj = _spawn_subject(rng.uniform(0.80, 1.15), pass_idx=1, center_mode="centroid")
        direction = rng.choice([-1.0, 1.0])
        travel_x = direction * rng.uniform(3.4, 5.0)
        z_base = rng.uniform(0.85, 1.35)
        z_arc = rng.uniform(0.15, 0.45)
        rot_step_deg = rng.uniform(12.0, 34.0)
        max_4f_rot_deg = round(rot_step_deg, 2)
        tot_rot = math.radians(rot_step_deg) * n_strides

        for f in range(1, num_frames + 1):
            tau = float(f - 1) / float(max(num_frames - 1, 1))
            u = tau - peak_tau
            x_cur = travel_x * u
            z_cur = z_base + z_arc * math.sin(2.5 * math.pi * tau)
            subj.location = (x_cur, 0.45, z_cur)
            subj.rotation_euler = (0.3 * tot_rot * tau, tot_rot * tau, 0.45 * tot_rot * tau)
            subj.keyframe_insert(data_path="location", frame=f)
            subj.keyframe_insert(data_path="rotation_euler", frame=f)
        tracked_objs.extend([subj, occ_root])

    elif template == "nonrigid_deform":
        # Constant-topology continuous non-rigid deformation (exact for Vector Pass & BVH correspondence)
        sub_nr = rng.choice(("waving_flag", "twisting_ribbon", "swinging_rope"))
        used_asset_ids.append(f"proc_{sub_nr}")
        tex_p = rng.choice(bg_pool) if bg_pool else None

        if sub_nr == "swinging_rope":
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.065, depth=2.6, location=(0.0, 0.0, 1.3))
            obj = bpy.context.active_object
            # Subdivide lengthwise cleanly (constant topology across all frames)
            sub_m = obj.modifiers.new("Sub", type="SUBSURF")
            sub_m.levels = 2
            sub_m.render_levels = 2
            bpy.ops.object.modifier_apply(modifier="Sub")
            mat = _make_striped_marker_material("RopeMat", (0.88, 0.25, 0.12, 1.0), (0.95, 0.90, 0.80, 1.0), roughness=0.65)
            obj.data.materials.append(mat)
        else:
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=36, y_subdivisions=20, size=2.4, location=(0.0, 0.0, 1.25), rotation=(math.pi * 0.5, 0.0, 0.0))
            obj = bpy.context.active_object
            obj.scale = (1.15, 1.0, 0.65)
            bpy.ops.object.transform_apply(scale=True)
            solid = obj.modifiers.new("Thick", type="SOLIDIFY")
            solid.thickness = 0.025
            bpy.ops.object.modifier_apply(modifier="Thick")
            if tex_p and rng.random() < 0.7:
                mat = _make_pbr_material("ClothPhoto", roughness=0.65, image_path=tex_p)
            else:
                mat = _make_striped_marker_material("ClothStripe", (0.15, 0.45, 0.82, 1.0), (0.95, 0.82, 0.20, 1.0), roughness=0.62)
            obj.data.materials.append(mat)

        obj.pass_index = 1
        # Wave + SimpleDeform (Twist/Bend) animated continuously with constant vertex topology!
        wave = obj.modifiers.new("Wave", type="WAVE")
        wave.height = rng.uniform(0.18, 0.38)
        wave.width = rng.uniform(0.55, 1.05)
        wave.speed = rng.uniform(0.16, 0.30)
        wave.use_x = True
        wave.use_y = False

        bend = obj.modifiers.new("Deform", type="SIMPLE_DEFORM")
        bend.deform_method = "TWIST" if sub_nr == "twisting_ribbon" else "BEND"
        bend.deform_axis = "X" if sub_nr != "swinging_rope" else "Z"
        a0 = math.radians(rng.uniform(-75.0, -35.0))
        a1 = math.radians(rng.uniform(45.0, 110.0))
        for f in range(1, num_frames + 1):
            tau = float(f - 1) / float(max(num_frames - 1, 1))
            bend.angle = a0 + (a1 - a0) * (0.5 - 0.5 * math.cos(2.0 * math.pi * tau))
            bend.keyframe_insert(data_path="angle", frame=f)
        max_4f_rot_deg = round(math.degrees(abs(a1 - a0)) * math.pi / n_strides * 0.5, 2)
        tracked_objs.append(obj)

    else:  # camera_parallax_compound
        # Grounded multi-depth scene + tracking camera + 2 disjoint-lane moving subjects + optional thin pass-by
        lanes = (-1.1, 0.55, 2.2)
        for li, y_lane in enumerate(lanes):
            subj = _spawn_subject(rng.uniform(0.65, 1.05), pass_idx=li + 1, center_mode="bottom" if li == 2 else "centroid")
            if li == 2:
                # Static grounded distant anchor object for true 3D camera parallax depth cue
                subj.location = (rng.uniform(-1.5, 1.5), y_lane, 0.0)
            else:
                dx = rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 3.8)
                z_h = rng.uniform(0.75, 1.45)
                step_deg = rng.uniform(10.0, 30.0)
                max_4f_rot_deg = max(max_4f_rot_deg, round(step_deg, 2))
                tot_r = math.radians(step_deg) * n_strides
                subj.location = (-0.5 * dx, y_lane, z_h)
                subj.rotation_euler = (0.0, 0.0, 0.0)
                subj.keyframe_insert(data_path="location", frame=1)
                subj.keyframe_insert(data_path="rotation_euler", frame=1)
                subj.location = (0.5 * dx, y_lane, z_h + rng.uniform(-0.35, 0.35))
                subj.rotation_euler = (0.3 * tot_r, tot_r, 0.4 * tot_r)
                subj.keyframe_insert(data_path="location", frame=num_frames)
                subj.keyframe_insert(data_path="rotation_euler", frame=num_frames)
                _set_linear_fcurves(subj)
            tracked_objs.append(subj)

        if rng.random() < 0.55:
            occluder_type = rng.choice(THIN_OCCLUDER_3D_TYPES)
            occ_r = _create_3d_thin_occluder(scene, occ_type=occluder_type, y_depth=-2.8, pass_index=10, num_frames=num_frames, rng=rng)
            tracked_objs.append(occ_r)

    asset_load_s = time.perf_counter() - t_asset_start

    # Collect per-frame lightweight camera & object pose metadata
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam_poses = []
    obj_poses = []
    for f in range(1, num_frames + 1):
        scene.frame_set(f)
        cam_eval = cam_obj.evaluated_get(depsgraph)
        mw = cam_eval.matrix_world
        cam_poses.append([[round(float(mw[r][c]), 5) for c in range(4)] for r in range(4)])
        frame_objs = []
        for o in tracked_objs:
            oe = o.evaluated_get(depsgraph)
            loc = oe.matrix_world.to_translation()
            quat = oe.matrix_world.to_quaternion()
            frame_objs.append(
                {
                    "name": o.name,
                    "pass_index": int(o.pass_index),
                    "loc": [round(float(loc.x), 4), round(float(loc.y), 4), round(float(loc.z), 4)],
                    "quat": [round(float(quat.w), 4), round(float(quat.x), 4), round(float(quat.y), 4), round(float(quat.z), 4)],
                }
            )
        obj_poses.append(frame_objs)

    scene.frame_set(1)
    bg_name = os.path.basename(bg_img_path) if bg_img_path else "none"
    bg_vid_id = re.sub(r"_f\d+$", "", os.path.splitext(bg_name)[0]) if bg_img_path else "none"

    meta = {
        "schema_version": 1,
        "template": template,
        "ambiguity_tier": "identifiable",
        "asset_ids": sorted(set(used_asset_ids)),
        "bg_source": bg_name,
        "bg_video_id": bg_vid_id,
        "bg_img_abs_path": bg_img_path,
        "use_shadow_catcher_plate": bool(use_shadow_catcher),
        "hdri_source": hdri_src,
        "occluder_type": occluder_type,
        "camera_intrinsics": {
            "lens_mm": round(float(cam_obj.data.lens), 3),
            "sensor_width_mm": round(float(cam_obj.data.sensor_width), 3),
            "width": int(scene.render.resolution_x),
            "height": int(scene.render.resolution_y),
        },
        "camera_extrinsics": cam_poses,
        "object_poses": obj_poses,
        "geom_diag": {
            "max_4f_rotation_deg": round(float(max_4f_rot_deg), 2),
            "peak_occ_frame": int(peak_occ_frame),
            "peak_occ_phase_mod4": int(peak_occ_frame % vfi_stride) if peak_occ_frame >= 0 else -1,
        },
        "timings_build": {
            "asset_load_s": round(asset_load_s, 4),
            "physics_bake_s": round(physics_bake_s, 4),
        },
    }
    return tracked_objs, meta


def _load_bpy_image_topdown_float32(img) -> "np.ndarray":
    """Read a Blender `Image` into a top-down `(H, W, C)` float32 NumPy array via C-level `foreach_get`."""
    import numpy as np

    bw, bh = int(img.size[0]), int(img.size[1])
    ch = int(getattr(img, "channels", 4)) or 4
    buf = np.empty(bw * bh * ch, dtype=np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(bh, bw, ch)[::-1]


def _read_png_sequence_fast(
    png_pattern: str,
    num_frames: int,
    h: int,
    w: int,
    ch: int = 4,
    cleanup: bool = True,
) -> "np.ndarray":
    """
    Decode a `beauty_%04d.png` sequence into `(num_frames, h, w, ch)` uint8 in one vectorized C/SIMD
    FFmpeg call (avoiding 65x `bpy.data.images.load` + `im.pixels[:]` Python tuple overhead), with a
    `foreach_get` fallback if FFmpeg is unavailable.
    """
    import numpy as np

    pix_fmt = "rgba" if int(ch) == 4 else "rgb24"
    ffmpeg_exe = shutil.which("ffmpeg")
    frames: Optional[np.ndarray] = None
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-start_number",
            "1",
            "-i",
            png_pattern,
            "-frames:v",
            str(int(num_frames)),
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        expected_bytes = int(num_frames) * int(h) * int(w) * int(ch)
        if proc.returncode == 0 and len(proc.stdout) == expected_bytes:
            frames = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(int(num_frames), int(h), int(w), int(ch)).copy()

    if frames is None:
        import bpy

        frames = np.empty((int(num_frames), int(h), int(w), int(ch)), dtype=np.uint8)
        for f in range(1, int(num_frames) + 1):
            p = png_pattern % f
            im = bpy.data.images.load(p, check_existing=False)
            try:
                arr = _load_bpy_image_topdown_float32(im)
                arr_u8 = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
                frames[f - 1] = arr_u8[:, :, : int(ch)]
            finally:
                bpy.data.images.remove(im)

    if cleanup:
        for f in range(1, int(num_frames) + 1):
            try:
                os.remove(png_pattern % f)
            except OSError:
                pass
    return frames


def _composite_rgba_over_bg_plate(
    rgba_frames_u8: "np.ndarray",
    bg_img_path: str,
    rng: random.Random,
) -> "np.ndarray":
    """
    Alpha-over Cycles `AgX` transparent foreground + Shadow Catcher RGBA frames onto an untouched
    sRGB HFR background plate with subtle smooth pan (avoiding AgX compression of the photo plate).
    """
    import bpy
    import numpy as np

    t_len, h, w, _ = rgba_frames_u8.shape
    img = bpy.data.images.load(bg_img_path, check_existing=False)
    try:
        bw, bh = int(img.size[0]), int(img.size[1])
        px = _load_bpy_image_topdown_float32(img)[:, :, :3]  # top-down RGB [0,1]
    finally:
        bpy.data.images.remove(img)

    # Crop/resize via simple nearest/bilinear NumPy sampling to `(h + 24, w + 40)`
    margin_x, margin_y = 32, 18
    th, tw = h + margin_y, w + margin_x
    scale = max(float(th) / max(bh, 1), float(tw) / max(bw, 1))
    cw = min(bw, max(1, int(round(float(tw) / scale))))
    ch = min(bh, max(1, int(round(float(th) / scale))))
    y0 = max(0, (bh - ch) // 2)
    x0 = max(0, (bw - cw) // 2)
    crop = px[y0 : y0 + ch, x0 : x0 + cw]

    yy = np.linspace(0, ch - 1, th).astype(np.int32)
    xx = np.linspace(0, cw - 1, tw).astype(np.int32)
    bg_big = (crop[np.ix_(yy, xx)] * 255.0).clip(0.0, 255.0)

    pan_x = rng.uniform(-12.0, 12.0)
    pan_y = rng.uniform(-6.0, 6.0)
    out = np.empty((t_len, h, w, 3), dtype=np.uint8)
    for f in range(t_len):
        tau = float(f) / float(max(t_len - 1, 1)) - 0.5
        ox = int(round(margin_x * 0.5 + pan_x * tau))
        oy = int(round(margin_y * 0.5 + pan_y * tau))
        ox = max(0, min(margin_x, ox))
        oy = max(0, min(margin_y, oy))
        bg_f = bg_big[oy : oy + h, ox : ox + w]
        fg_rgb = rgba_frames_u8[f, :, :, :3].astype(np.float32)
        fg_a = rgba_frames_u8[f, :, :, 3:4].astype(np.float32) / 255.0
        comp = bg_f * (1.0 - fg_a) + fg_rgb * fg_a
        out[f] = np.clip(np.rint(comp), 0.0, 255.0).astype(np.uint8)
    return out


def _encode_png_pattern_to_mp4(
    png_pattern: str,
    out_mp4: str,
    fps: float = 60.0,
    crf: int = 14,
    gop: int = 16,
    preset: str = "fast",
) -> str:
    abs_out = os.path.abspath(out_mp4)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    root, ext = os.path.splitext(abs_out)
    tmp_mp4 = f"{root}.tmp.{os.getpid()}{ext or '.mp4'}"

    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise FileNotFoundError("`ffmpeg` not found in PATH; required for atomic short-GOP MP4 encoding.")

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-framerate",
        f"{float(fps):.6f}",
        "-start_number",
        "1",
        "-i",
        png_pattern,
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
        tmp_mp4,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg PNG->MP4 encode failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')}")
        if not (os.path.isfile(tmp_mp4) and os.path.getsize(tmp_mp4) > 1024):
            raise RuntimeError(f"FFmpeg produced empty/tiny MP4 at `{tmp_mp4}`.")
        os.replace(tmp_mp4, abs_out)
        return abs_out
    except BaseException:
        if os.path.exists(tmp_mp4):
            try:
                os.remove(tmp_mp4)
            except OSError:
                pass
        raise


def _render_beauty_to_pngs(
    scene,
    num_frames: int,
    tmp_dir: str,
) -> str:
    """
    Render all `1..num_frames` Beauty frames in a SINGLE native `render(animation=True)` call so
    Cycles `use_persistent_data=True` keeps CUDA session, kernels, textures, HDRI importance map &
    static BVH resident across frames `2..num_frames`.
    """
    import bpy

    scene.frame_start = 1
    scene.frame_end = int(num_frames)
    scene.use_nodes = False
    scene.render.use_compositing = False
    scene.render.use_file_extension = True
    scene.render.filepath = os.path.join(tmp_dir, "beauty_####.png")
    bpy.ops.render.render(animation=True)
    return os.path.join(tmp_dir, "beauty_%04d.png")


def _compute_bvh_4x_vfi_flows(
    scene,
    num_frames: int,
    vfi_stride: int,
    proxy_scale: int = 2,
) -> dict:
    """
    Compute exact 3D mesh-surface barycentric correspondence optical flow across 4x VFI spans
    (`4k -> 4k+4`, `4k+4 -> 4k`, and midpoint `4k+2 -> 4k` / `4k+2 -> 4k+4`) by raycasting the
    evaluated scene depsgraph (`scene.ray_cast`) at `(H/proxy_scale, W/proxy_scale)` resolution
    and projecting identical surface barycentric coordinates into the target frame's camera.
    Works for both rigid bodies and constant-topology non-rigid deformations.
    """
    import bpy
    import bpy_extras.object_utils
    import mathutils
    import numpy as np

    cam = scene.camera
    full_h = int(scene.render.resolution_y)
    full_w = int(scene.render.resolution_x)
    sc = max(1, int(proxy_scale))
    h = max(16, full_h // sc)
    w = max(16, full_w // sc)

    def _trace_pair(src_f: int, dst_f: int) -> tuple[np.ndarray, np.ndarray]:
        scene.frame_set(src_f)
        deps_src = bpy.context.evaluated_depsgraph_get()
        cam_eval = cam.evaluated_get(deps_src)
        cam_mw = cam_eval.matrix_world
        cam_origin = cam_mw.to_translation()
        frame_corners = [cam_mw @ v for v in cam_eval.data.view_frame(scene=scene)]
        # view_frame corners: [0]=top-right, [1]=bottom-right, [2]=bottom-left, [3]=top-left
        tr, br, bl, tl = frame_corners[0], frame_corners[1], frame_corners[2], frame_corners[3]

        hits = []  # (py, px, obj_name, poly_idx, bary_weights)
        for py in range(h):
            v_frac = (py + 0.5) / float(h)
            left_p = tl.lerp(bl, v_frac)
            right_p = tr.lerp(br, v_frac)
            for px in range(w):
                u_frac = (px + 0.5) / float(w)
                ray_target = left_p.lerp(right_p, u_frac)
                ray_dir = (ray_target - cam_origin).normalized()
                hit, loc, _norm, poly_i, hit_obj, _mat = scene.ray_cast(deps_src, cam_origin, ray_dir)
                if not hit or hit_obj is None or hit_obj.type != "MESH" or hit_obj.pass_index <= 0:
                    continue
                oe = hit_obj.evaluated_get(deps_src)
                mesh = oe.data
                if poly_i < 0 or poly_i >= len(mesh.polygons):
                    continue
                poly = mesh.polygons[poly_i]
                v_ids = list(poly.vertices)
                if len(v_ids) < 3:
                    continue
                inv_mw = oe.matrix_world.inverted()
                loc_local = inv_mw @ loc
                p0 = mesh.vertices[v_ids[0]].co
                p1 = mesh.vertices[v_ids[1]].co
                p2 = mesh.vertices[v_ids[2]].co
                w_bary = mathutils.geometry.barycentric_transform(
                    loc_local, p0, p1, p2,
                    mathutils.Vector((1.0, 0.0, 0.0)),
                    mathutils.Vector((0.0, 1.0, 0.0)),
                    mathutils.Vector((0.0, 0.0, 1.0)),
                )
                hits.append((py, px, hit_obj.name, v_ids[0], v_ids[1], v_ids[2], float(w_bary.x), float(w_bary.y), float(w_bary.z)))

        scene.frame_set(dst_f)
        deps_dst = bpy.context.evaluated_depsgraph_get()
        flow = np.zeros((h, w, 2), dtype=np.float16)
        valid = np.zeros((h, w), dtype=np.uint8)
        eval_cache = {}
        for py, px, oname, i0, i1, i2, bx, by, bz in hits:
            if oname not in eval_cache:
                o_raw = bpy.data.objects.get(oname)
                eval_cache[oname] = o_raw.evaluated_get(deps_dst) if o_raw is not None else None
            oe_dst = eval_cache[oname]
            if oe_dst is None or oe_dst.data is None:
                continue
            verts = oe_dst.data.vertices
            if max(i0, i1, i2) >= len(verts):
                continue
            p_local = verts[i0].co * bx + verts[i1].co * by + verts[i2].co * bz
            p_world = oe_dst.matrix_world @ p_local
            ndc = bpy_extras.object_utils.world_to_camera_view(scene, cam, p_world)
            if ndc.z <= 0.0:
                continue
            dst_x = ndc.x * float(full_w)
            dst_y = (1.0 - ndc.y) * float(full_h)
            src_x = (px + 0.5) * float(sc)
            src_y = (py + 0.5) * float(sc)
            flow[py, px, 0] = np.float16(dst_x - src_x)
            flow[py, px, 1] = np.float16(dst_y - src_y)
            valid[py, px] = 1 if (0.0 <= dst_x < full_w and 0.0 <= dst_y < full_h) else 2
        return flow, valid

    num_int = (num_frames - 1) // max(1, vfi_stride)
    half_s = max(1, vfi_stride // 2)
    f4_fwd = np.zeros((num_int, h, w, 2), dtype=np.float16)
    f4_bwd = np.zeros((num_int, h, w, 2), dtype=np.float16)
    f_mid0 = np.zeros((num_int, h, w, 2), dtype=np.float16)
    f_mid1 = np.zeros((num_int, h, w, 2), dtype=np.float16)
    v4_fwd = np.zeros((num_int, h, w), dtype=np.uint8)
    for k in range(num_int):
        f0 = k * vfi_stride + 1
        f1 = (k + 1) * vfi_stride + 1
        fm = f0 + half_s
        f4_fwd[k], v4_fwd[k] = _trace_pair(f0, f1)
        f4_bwd[k], _ = _trace_pair(f1, f0)
        f_mid0[k], _ = _trace_pair(fm, f0)
        f_mid1[k], _ = _trace_pair(fm, f1)

    return {
        "flow_fwd_4f": f4_fwd,
        "flow_bwd_4f": f4_bwd,
        "flow_mid_to_k0": f_mid0,
        "flow_mid_to_k1": f_mid1,
        "flow_4f_valid_mask": v4_fwd,
        "flow_4f_proxy_scale": np.int32(sc),
    }


def _render_beauty_frames(
    scene,
    num_frames: int,
    tmp_dir: str,
    film_transparent: bool,
) -> "np.ndarray":
    h = int(scene.render.resolution_y)
    w = int(scene.render.resolution_x)
    ch = 4 if film_transparent else 3
    png_pat = _render_beauty_to_pngs(scene=scene, num_frames=num_frames, tmp_dir=tmp_dir)
    return _read_png_sequence_fast(png_pat, num_frames=num_frames, h=h, w=w, ch=ch, cleanup=True)


def _finalize_aux_payload_and_summary(
    scene,
    inst_masks: "np.ndarray",
    depths: "np.ndarray",
    flows_fwd: Optional["np.ndarray"],
    flows_bwd: Optional["np.ndarray"],
    num_frames: int,
    vfi_stride: int,
    want_flow: bool,
    export_flow_mode: str,
) -> tuple[dict, dict]:
    """
    Compute geometric visibility, forward/backward flow consistency occlusion & disocclusion masks,
    per-instance area drop verification, and optional BVH 4x VFI flows from parsed aux buffers.
    """
    import numpy as np

    h, w = int(inst_masks.shape[1]), int(inst_masks.shape[2])
    aux_payload: dict = {"instance_mask": inst_masks, "depth": depths}
    occ_masks = np.zeros((max(0, num_frames - 1), h, w), dtype=np.uint8)
    dis_masks = np.zeros((max(0, num_frames - 1), h, w), dtype=np.uint8)
    if want_flow and flows_fwd is not None and flows_bwd is not None:
        aux_payload["flow_fwd"] = flows_fwd
        aux_payload["flow_bwd"] = flows_bwd
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        for t in range(num_frames - 1):
            ff = flows_fwd[t].astype(np.float32)
            fb = flows_bwd[t].astype(np.float32)
            tx = np.rint(xx + ff[..., 0]).astype(np.int32)
            ty = np.rint(yy + ff[..., 1]).astype(np.int32)
            in_b = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
            tx_c = np.clip(tx, 0, w - 1)
            ty_c = np.clip(ty, 0, h - 1)
            fb_at = fb[ty_c, tx_c]
            fb_err = np.linalg.norm(ff + fb_at, axis=-1)
            mag = np.linalg.norm(ff, axis=-1)
            id_mismatch = inst_masks[t + 1, ty_c, tx_c] != inst_masks[t]
            occ = (~in_b) | (fb_err > (0.08 * mag + 1.5)) | id_mismatch
            occ_masks[t] = occ.astype(np.uint8)

            # Backward disocclusion (pixels in t+1 that had no valid source in t)
            bx = np.rint(xx + fb[..., 0]).astype(np.int32)
            by = np.rint(yy + fb[..., 1]).astype(np.int32)
            in_b2 = (bx >= 0) & (bx < w) & (by >= 0) & (by < h)
            bx_c = np.clip(bx, 0, w - 1)
            by_c = np.clip(by, 0, h - 1)
            ff_at = ff[by_c, bx_c]
            bf_err = np.linalg.norm(fb + ff_at, axis=-1)
            bmag = np.linalg.norm(fb, axis=-1)
            id_mis2 = inst_masks[t, by_c, bx_c] != inst_masks[t + 1]
            dis = (~in_b2) | (bf_err > (0.08 * bmag + 1.5)) | id_mis2
            dis_masks[t] = dis.astype(np.uint8)
        aux_payload["occlusion_mask"] = occ_masks
        aux_payload["disocclusion_mask"] = dis_masks

    # Summarize per-instance visible pixel area changes to verify genuine occlusion events
    subj_ids = [int(i) for i in np.unique(inst_masks) if 0 < int(i) < 10]
    min_vis_ratio = 1.0
    max_area_drop = 0.0
    est_peak_occ_f = -1
    for sid in subj_ids:
        areas = (inst_masks == sid).sum(axis=(1, 2)).astype(np.float64)
        a_max = float(areas.max())
        if a_max < 100.0:
            continue
        ratios = areas / a_max
        inner = ratios[4:-4] if num_frames > 10 else ratios
        r_min = float(inner.min())
        if r_min < min_vis_ratio:
            min_vis_ratio = r_min
            est_peak_occ_f = int(np.argmin(inner)) + (4 if num_frames > 10 else 0)
        max_area_drop = max(max_area_drop, 1.0 - r_min)

    geom_summary = {
        "fg_area_ratio_mean": round(float((inst_masks > 0).mean()), 5),
        "num_visible_instances": len([int(i) for i in np.unique(inst_masks) if int(i) > 0]),
        "min_instance_visibility": round(min_vis_ratio, 4),
        "max_visibility_drop": round(max_area_drop, 4),
        "effective_occlusion_verified": bool(max_area_drop >= 0.20),
        "observed_peak_occ_frame": int(est_peak_occ_f),
        "observed_peak_occ_phase_mod4": int(est_peak_occ_f % max(vfi_stride, 1)) if est_peak_occ_f >= 0 else -1,
    }
    if want_flow:
        geom_summary["true_occlusion_ratio"] = round(float(occ_masks.mean()), 5)
        geom_summary["true_disocclusion_ratio"] = round(float(dis_masks.mean()), 5)
    if export_flow_mode == "vfi_4x" and scene is not None:
        bvh_flows = _compute_bvh_4x_vfi_flows(scene, num_frames=num_frames, vfi_stride=vfi_stride, proxy_scale=2)
        aux_payload.update(bvh_flows)
        geom_summary["vfi_4x_bvh_flow_exported"] = True
    return aux_payload, geom_summary


def _run_streaming_multilayer_exr_anim(
    scene,
    num_frames: int,
    tmp_dir: str,
    want_flow: bool,
) -> tuple["np.ndarray", "np.ndarray", Optional["np.ndarray"], Optional["np.ndarray"]]:
    """
    Execute a single native `bpy.ops.render.render(animation=True)` outputting uncompressed 32-bit
    `OPEN_EXR_MULTILAYER` while streaming-parsing & immediately deleting each frame's EXR inside
    `bpy.app.handlers.render_write` (keeps `/dev/shm` peak at 1 frame even at 1080p x 129f!).
    """
    import bpy
    import numpy as np

    h = int(scene.render.resolution_y)
    w = int(scene.render.resolution_x)
    inst_masks = np.zeros((num_frames, h, w), dtype=np.uint8)
    depths = np.zeros((num_frames, h, w), dtype=np.float16)
    flows_fwd = np.zeros((max(0, num_frames - 1), h, w, 2), dtype=np.float16) if want_flow else None
    flows_bwd = np.zeros((max(0, num_frames - 1), h, w, 2), dtype=np.float16) if want_flow else None
    consumed: set[int] = set()
    cb_errors: list[Exception] = []

    def _consume_frame(f_idx: int, exr_path: str) -> None:
        if f_idx in consumed or not os.path.isfile(exr_path):
            return
        try:
            ch_map = _read_multilayer_exr_channels(exr_path)
            idx_arr, dep_arr, vec_rgba = _extract_aux_passes_from_exr_dict(ch_map, want_flow=want_flow)
            inst_masks[f_idx - 1] = np.clip(np.rint(idx_arr), 0.0, 255.0).astype(np.uint8)
            d = np.where(dep_arr > 1e5, 0.0, dep_arr)
            depths[f_idx - 1] = np.clip(d, 0.0, 65000.0).astype(np.float16)
            if want_flow and vec_rgba is not None:
                fl_f, fl_b = _blender_vector_pass_to_cv_flow(vec_rgba)
                if f_idx < num_frames and flows_fwd is not None:
                    flows_fwd[f_idx - 1] = fl_f.astype(np.float16)
                if f_idx > 1 and flows_bwd is not None:
                    flows_bwd[f_idx - 2] = fl_b.astype(np.float16)
            consumed.add(f_idx)
        finally:
            try:
                os.remove(exr_path)
            except OSError:
                pass

    def _on_frame_written(scn, *_args) -> None:
        f_cur = int(scn.frame_current)
        if not (1 <= f_cur <= num_frames):
            return
        cand_paths = []
        try:
            cand_paths.append(scn.render.frame_path(frame=f_cur))
        except Exception:
            pass
        cand_paths.append(os.path.join(tmp_dir, f"aux_ml_{f_cur:04d}.exr"))
        for p in cand_paths:
            if p and os.path.isfile(p):
                try:
                    _consume_frame(f_cur, p)
                except Exception as exc:
                    cb_errors.append(exc)
                break

    scene.frame_start = 1
    scene.frame_end = int(num_frames)
    scene.render.use_file_extension = True
    scene.render.filepath = os.path.join(tmp_dir, "aux_ml_####.exr")

    bpy.app.handlers.render_write.append(_on_frame_written)
    try:
        bpy.ops.render.render(animation=True)
    finally:
        if _on_frame_written in bpy.app.handlers.render_write:
            bpy.app.handlers.render_write.remove(_on_frame_written)

    if cb_errors:
        raise cb_errors[0]

    # Post-sweep fallback for any frame not already consumed in `render_write`
    for f in range(1, num_frames + 1):
        if f not in consumed:
            p_def = os.path.join(tmp_dir, f"aux_ml_{f:04d}.exr")
            p_fp = ""
            try:
                p_fp = scene.render.frame_path(frame=f)
            except Exception:
                pass
            for p in (p_fp, p_def):
                if p and os.path.isfile(p):
                    _consume_frame(f, p)
                    break

    if len(consumed) != num_frames:
        raise RuntimeError(
            f"Streaming MultiLayer EXR render parsed {len(consumed)}/{num_frames} frames in `{tmp_dir}`."
        )
    return inst_masks, depths, flows_fwd, flows_bwd


def _render_beauty_and_aux_single_pass(
    scene,
    num_frames: int,
    vfi_stride: int,
    tmp_dir: str,
    film_transparent: bool,
    export_flow_mode: str = "none",
) -> tuple[str, dict, dict]:
    """
    Single-Pass Beauty + Geometric Aux Renderer (valid when `use_motion_blur=False` and `use_dof=False`):
      - Main render output writes raw 32-bit uncompressed `OPEN_EXR_MULTILAYER` (`IndexOB`, `Depth`,
        and full 4-channel `Vector.{X,Y,Z,W}` without Compositor vector truncation) streamed frame-by-frame;
      - Minimal Compositor `File Output` node simultaneously saves the scene view-transformed (`AgX` /
        `Standard`) 8-bit `beauty_####.png` sequence in the EXACT same Cycles `animation=True` pass!
    Eliminates Pass 2 entirely (~2x fewer frames rendered + full `use_persistent_data=True` reuse).
    """
    import bpy

    vl = scene.view_layers[0]
    vl.use_pass_object_index = True
    vl.use_pass_z = True
    want_flow = export_flow_mode in ("adjacent", "vfi_4x")
    vl.use_pass_vector = bool(want_flow)

    prev_use_nodes = bool(scene.use_nodes)
    prev_use_comp = bool(scene.render.use_compositing)
    prev_fmt = str(scene.render.image_settings.file_format)
    prev_depth = str(scene.render.image_settings.color_depth)
    prev_codec = str(scene.render.image_settings.exr_codec)

    scene.use_nodes = True
    scene.render.use_compositing = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])

    out_node = nt.nodes.new("CompositorNodeOutputFile")
    out_node.base_path = tmp_dir
    out_node.format.file_format = "PNG"
    out_node.format.color_mode = "RGBA" if film_transparent else "RGB"
    out_node.format.color_depth = "8"
    out_node.format.compression = 15
    if hasattr(out_node.format, "color_management"):
        out_node.format.color_management = "FOLLOW_SCENE"
    out_node.file_slots.clear()
    slot = out_node.file_slots.new("beauty_")
    if hasattr(slot, "use_node_format"):
        slot.use_node_format = True
    nt.links.new(rl.outputs["Image"], out_node.inputs[0])

    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "NONE"

    try:
        inst_masks, depths, flows_fwd, flows_bwd = _run_streaming_multilayer_exr_anim(
            scene=scene, num_frames=num_frames, tmp_dir=tmp_dir, want_flow=want_flow
        )
    finally:
        scene.use_nodes = prev_use_nodes
        scene.render.use_compositing = prev_use_comp
        scene.render.image_settings.file_format = prev_fmt
        scene.render.image_settings.color_depth = prev_depth
        scene.render.image_settings.exr_codec = prev_codec

    aux_payload, geom_summary = _finalize_aux_payload_and_summary(
        scene=scene,
        inst_masks=inst_masks,
        depths=depths,
        flows_fwd=flows_fwd,
        flows_bwd=flows_bwd,
        num_frames=num_frames,
        vfi_stride=vfi_stride,
        want_flow=want_flow,
        export_flow_mode=export_flow_mode,
    )
    return os.path.join(tmp_dir, "beauty_%04d.png"), aux_payload, geom_summary


def _render_aux_geometry_passes(
    scene,
    num_frames: int,
    vfi_stride: int,
    tmp_dir: str,
    export_flow_mode: str = "none",
) -> tuple[dict, dict]:
    """
    Pass 2 (Clean, Unblurred Geometric Aux Render — used when Pass 1 enabled Motion Blur or DoF):
      Disables Motion Blur, DoF, and OIDN; sets `samples=1, max_bounces=0` and runs ONE native
      `animation=True` pass with `use_persistent_data=True` outputting streaming `OPEN_EXR_MULTILAYER`.
    """
    scene.render.use_motion_blur = False
    scene.cycles.samples = 1
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.render.film_transparent = False
    if scene.camera and scene.camera.data:
        scene.camera.data.dof.use_dof = False

    vl = scene.view_layers[0]
    vl.use_pass_object_index = True
    vl.use_pass_z = True
    want_flow = export_flow_mode in ("adjacent", "vfi_4x")
    vl.use_pass_vector = bool(want_flow)

    prev_use_nodes = bool(scene.use_nodes)
    prev_use_comp = bool(scene.render.use_compositing)
    prev_fmt = str(scene.render.image_settings.file_format)
    prev_depth = str(scene.render.image_settings.color_depth)
    prev_codec = str(scene.render.image_settings.exr_codec)

    scene.use_nodes = False
    scene.render.use_compositing = False
    scene.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "NONE"

    try:
        inst_masks, depths, flows_fwd, flows_bwd = _run_streaming_multilayer_exr_anim(
            scene=scene, num_frames=num_frames, tmp_dir=tmp_dir, want_flow=want_flow
        )
    finally:
        scene.use_nodes = prev_use_nodes
        scene.render.use_compositing = prev_use_comp
        scene.render.image_settings.file_format = prev_fmt
        scene.render.image_settings.color_depth = prev_depth
        scene.render.image_settings.exr_codec = prev_codec

    return _finalize_aux_payload_and_summary(
        scene=scene,
        inst_masks=inst_masks,
        depths=depths,
        flows_fwd=flows_fwd,
        flows_bwd=flows_bwd,
        num_frames=num_frames,
        vfi_stride=vfi_stride,
        want_flow=want_flow,
        export_flow_mode=export_flow_mode,
    )


def run_flow_calibration_test(output_dir: str, tmp_root: str) -> dict:
    """
    Known-motion calibration check: renders a textured sphere moving strictly horizontally rightward
    and downward in image coordinates, exports Cycles Vector Pass, converts via `_blender_vector_pass_to_cv_flow`,
    and numerically verifies `(dx > 0, dy > 0)` signs and photometric backward-warp consistency!
    """
    import bpy
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    dev_info = setup_cycles_a100(
        scene, width=256, height=160, samples=16, use_denoising=False, use_motion_blur=False, require_cuda=False
    )
    _setup_world_lighting(scene, [], random.Random(0))

    cam_data = bpy.data.cameras.new("CalibCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 4.0
    cam_obj = bpy.data.objects.new("CalibCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_obj.location = (0.0, -5.0, 0.0)
    cam_obj.rotation_euler = (math.pi * 0.5, 0.0, 0.0)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.55, location=(-0.3, 0.0, 0.15))
    sph = bpy.context.active_object
    sph.pass_index = 1
    sph.data.materials.append(_make_striped_marker_material("CalibMat", (0.9, 0.2, 0.2, 1.0), (0.2, 0.8, 0.9, 1.0)))
    # Move +0.3125 units in +X (rightward -> +20.0 px at 256px/4.0u) and -0.15625 in Z (downward -> +10.0 px)
    sph.keyframe_insert(data_path="location", frame=1)
    sph.location = (-0.3 + 0.3125, 0.0, 0.15 - 0.15625)
    sph.keyframe_insert(data_path="location", frame=2)
    sph.location = (-0.3 + 0.6250, 0.0, 0.15 - 0.31250)
    sph.keyframe_insert(data_path="location", frame=3)
    _set_linear_fcurves(sph)
    scene.frame_start = 1
    scene.frame_end = 3

    tmp_dir = os.path.join(tmp_root, f"flow_calib_{os.getpid()}")
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        # Exercise the exact Single-Pass (`use_persistent_data=True` + `animation=True` + Beauty PNG +
        # streaming MultiLayer EXR) code path so `STAGE=check_env` validates both speed & correctness!
        png_pat, aux, _ = _render_beauty_and_aux_single_pass(
            scene=scene,
            num_frames=3,
            vfi_stride=1,
            tmp_dir=tmp_dir,
            film_transparent=False,
            export_flow_mode="adjacent",
        )
        rgb = _read_png_sequence_fast(png_pat, num_frames=3, h=160, w=256, ch=3, cleanup=True)
        mask1 = aux["instance_mask"][1] == 1  # middle frame 2
        fwd = aux["flow_fwd"][1].astype(np.float32)  # frame 2 -> 3
        bwd = aux["flow_bwd"][0].astype(np.float32)  # frame 2 -> 1
        mean_fwd_dx = float(fwd[mask1, 0].mean())
        mean_fwd_dy = float(fwd[mask1, 1].mean())
        mean_bwd_dx = float(bwd[mask1, 0].mean())
        mean_bwd_dy = float(bwd[mask1, 1].mean())

        expected_dx, expected_dy = 20.0, 10.0
        err_fwd = math.hypot(mean_fwd_dx - expected_dx, mean_fwd_dy - expected_dy)
        err_bwd = math.hypot(mean_bwd_dx + expected_dx, mean_bwd_dy + expected_dy)

        # Photometric backward-warp consistency check (simultaneously verifies flow signs + top-down row alignment!)
        h_c, w_c = mask1.shape
        yy, xx = np.meshgrid(np.arange(h_c, dtype=np.float32), np.arange(w_c, dtype=np.float32), indexing="ij")
        tx = np.clip(np.rint(xx + fwd[..., 0]).astype(np.int32), 0, w_c - 1)
        ty = np.clip(np.rint(yy + fwd[..., 1]).astype(np.int32), 0, h_c - 1)
        warped_rgb = rgb[2][ty, tx].astype(np.float32)
        cur_rgb = rgb[1].astype(np.float32)
        nxt_rgb = rgb[2].astype(np.float32)
        warp_mae = float(np.abs(warped_rgb[mask1] - cur_rgb[mask1]).mean())
        unwarped_mae = float(np.abs(nxt_rgb[mask1] - cur_rgb[mask1]).mean())
        warp_ok = (warp_mae < 10.0) and (warp_mae < unwarped_mae * 0.35)

        passed = (err_fwd < 0.5) and (err_bwd < 0.5) and warp_ok
        report = {
            "passed": bool(passed),
            "expected_fwd_px": [expected_dx, expected_dy],
            "measured_fwd_px": [round(mean_fwd_dx, 4), round(mean_fwd_dy, 4)],
            "measured_bwd_px": [round(mean_bwd_dx, 4), round(mean_bwd_dy, 4)],
            "err_fwd_px": round(err_fwd, 4),
            "err_bwd_px": round(err_bwd, 4),
            "photometric_warp_mae_255": round(warp_mae, 3),
            "photometric_unwarped_mae_255": round(unwarped_mae, 3),
            "warp_ok": bool(warp_ok),
            "device_info": dev_info,
            "rgb_shape": list(rgb.shape),
        }
        _atomic_write_json(os.path.join(output_dir, "flow_calibration_report.json"), report)
        print(
            f"[Flow Calib] passed={passed} | expected=(+20,+10) | "
            f"fwd=({mean_fwd_dx:+.2f},{mean_fwd_dy:+.2f}) | bwd=({mean_bwd_dx:+.2f},{mean_bwd_dy:+.2f}) | "
            f"warp_mae={warp_mae:.2f} vs unwarped={unwarped_mae:.2f}",
            flush=True,
        )
        if not passed:
            raise RuntimeError(f"Flow sign/magnitude calibration failed! Report: {report}")
        return report
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_env_check(output_dir: str, tmp_root: str) -> dict:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    t0 = time.perf_counter()
    dev_info = setup_cycles_a100(
        scene, width=64, height=64, samples=8, use_denoising=True, use_motion_blur=False, require_cuda=True
    )
    bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0))
    cam_d = bpy.data.cameras.new("ProbeCam")
    cam_o = bpy.data.objects.new("ProbeCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    cam_o.location = (0, -4, 1.5)
    cam_o.rotation_euler = (math.radians(70), 0, 0)

    tmp_dir = os.path.join(tmp_root, f"env_check_{os.getpid()}")
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        scene.render.filepath = os.path.join(tmp_dir, "probe.png")
        t_ren = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        probe_s = time.perf_counter() - t_ren
        ok = os.path.isfile(scene.render.filepath) and os.path.getsize(scene.render.filepath) > 64
        rep = {
            "ok": bool(ok),
            "probe_render_s": round(probe_s, 3),
            "total_s": round(time.perf_counter() - t0, 3),
            "tmp_root": tmp_root,
            "cuda_cache_path": os.environ.get("CUDA_CACHE_PATH"),
            "xdg_cache_home": os.environ.get("XDG_CACHE_HOME"),
            **dev_info,
        }
        _atomic_write_json(os.path.join(output_dir, "env_check.json"), rep)
        print(f"[Blender Env Check] OK={ok} | {dev_info} | probe={probe_s:.3f}s", flush=True)
        return rep
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def render_clip_job(
    clip_idx: int,
    clip_name: str,
    template: str,
    overrides: dict,
    args: argparse.Namespace,
    gso_assets: list[dict],
    bg_pool: list[str],
    hdri_pool: list[str],
    render_fp: str,
    tmp_root: str,
) -> dict:
    import bpy
    import numpy as np

    t_start = time.perf_counter()
    abs_out = os.path.abspath(args.output_dir)
    mp4_path = os.path.join(abs_out, "clips", f"{clip_name}.mp4")
    meta_path = os.path.join(abs_out, "meta", f"{clip_name}.json")
    aux_path = os.path.join(abs_out, "aux", f"{clip_name}.npz")

    if args.resume and _check_existing_mp4_valid(mp4_path, args.num_frames) and os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                prev_m = json.load(mf)
            prev_fp = str(prev_m.get("render_config_fingerprint") or "")
            if args.allow_mixed_resume or (not prev_fp) or (prev_fp == render_fp):
                return {"clip_name": clip_name, "resumed": True, "ok": True}
        except Exception:
            pass

    clip_seed = int(args.seed) * 100003 + int(clip_idx)
    rng = random.Random(clip_seed)

    use_mblur = bool(overrides.get("use_motion_blur", args.use_motion_blur))
    if (not use_mblur) and float(args.motion_blur_prob) > 0.0 and ("use_motion_blur" not in overrides):
        use_mblur = rng.random() < float(args.motion_blur_prob)

    use_dof = bool(overrides.get("use_dof", args.use_dof))
    if (not use_dof) and float(args.dof_prob) > 0.0 and ("use_dof" not in overrides):
        use_dof = rng.random() < float(args.dof_prob)

    samples = int(overrides.get("samples", args.samples))
    use_denoising = bool(overrides.get("use_denoising", not args.no_denoising))
    use_anim_seed = bool(overrides.get("use_animated_seed", args.use_animated_seed))
    view_tf = str(overrides.get("view_transform", args.view_transform))

    t_init = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    tracked_objs, scene_meta = _build_scene_for_template(
        scene=scene,
        template=template,
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        gso_assets=gso_assets,
        bg_pool=bg_pool,
        hdri_pool=hdri_pool,
        use_dof=use_dof,
        rng=rng,
        overrides=overrides,
    )
    use_plate_comp = bool(scene_meta.get("use_shadow_catcher_plate") and scene_meta.get("bg_img_abs_path"))
    use_persistent = not bool(getattr(args, "no_persistent_data", False))
    dev_info = setup_cycles_a100(
        scene=scene,
        width=args.width,
        height=args.height,
        samples=samples,
        use_denoising=use_denoising,
        use_animated_seed=use_anim_seed,
        use_motion_blur=use_mblur,
        shutter=args.shutter,
        view_transform=view_tf,
        film_transparent=use_plate_comp,
        use_persistent_data=use_persistent,
        require_cuda=not args.allow_cpu_fallback,
    )
    scene_init_s = time.perf_counter() - t_init

    want_aux = bool(args.export_aux_passes) or (float(args.aux_save_prob) > 0.0 and rng.random() < float(args.aux_save_prob))
    can_single_pass_aux = want_aux and (not use_mblur) and (not use_dof)

    clip_tmp = os.path.join(tmp_root, f"p{os.getpid()}_{clip_name}")
    os.makedirs(clip_tmp, exist_ok=True)
    try:
        aux_payload: Optional[dict] = None
        aux_geom: Optional[dict] = None
        aux_pass_s = 0.0
        aux_render_mode = "none"

        t_ren = time.perf_counter()
        if can_single_pass_aux:
            aux_render_mode = "single_pass"
            png_pat, aux_payload, aux_geom = _render_beauty_and_aux_single_pass(
                scene=scene,
                num_frames=args.num_frames,
                vfi_stride=args.vfi_stride,
                tmp_dir=clip_tmp,
                film_transparent=use_plate_comp,
                export_flow_mode=args.export_flow_mode,
            )
            cycles_render_s = time.perf_counter() - t_ren
            t_enc = time.perf_counter()
            if use_plate_comp:
                raw_frames = _read_png_sequence_fast(
                    png_pat, num_frames=args.num_frames, h=args.height, w=args.width, ch=4, cleanup=True
                )
                rgb_u8 = _composite_rgba_over_bg_plate(raw_frames, scene_meta["bg_img_abs_path"], rng)
                _encode_rgb_frames_to_mp4(
                    rgb_u8, out_mp4=mp4_path, fps=args.fps, crf=args.crf, gop=args.gop, preset=args.mp4_preset
                )
            else:
                _encode_png_pattern_to_mp4(
                    png_pat, out_mp4=mp4_path, fps=args.fps, crf=args.crf, gop=args.gop, preset=args.mp4_preset
                )
            mp4_encode_s = time.perf_counter() - t_enc
        elif use_plate_comp:
            raw_frames = _render_beauty_frames(
                scene=scene, num_frames=args.num_frames, tmp_dir=clip_tmp, film_transparent=True
            )
            cycles_render_s = time.perf_counter() - t_ren
            t_enc = time.perf_counter()
            rgb_u8 = _composite_rgba_over_bg_plate(raw_frames, scene_meta["bg_img_abs_path"], rng)
            _encode_rgb_frames_to_mp4(
                rgb_u8, out_mp4=mp4_path, fps=args.fps, crf=args.crf, gop=args.gop, preset=args.mp4_preset
            )
            mp4_encode_s = time.perf_counter() - t_enc
        else:
            png_pat = _render_beauty_to_pngs(scene=scene, num_frames=args.num_frames, tmp_dir=clip_tmp)
            cycles_render_s = time.perf_counter() - t_ren
            t_enc = time.perf_counter()
            _encode_png_pattern_to_mp4(
                png_pat, out_mp4=mp4_path, fps=args.fps, crf=args.crf, gop=args.gop, preset=args.mp4_preset
            )
            mp4_encode_s = time.perf_counter() - t_enc

        if want_aux:
            t_aux = time.perf_counter()
            if aux_payload is None or aux_geom is None:
                aux_render_mode = "pass2_clean"
                aux_payload, aux_geom = _render_aux_geometry_passes(
                    scene=scene,
                    num_frames=args.num_frames,
                    vfi_stride=args.vfi_stride,
                    tmp_dir=clip_tmp,
                    export_flow_mode=args.export_flow_mode,
                )
            os.makedirs(os.path.dirname(aux_path), exist_ok=True)
            tmp_npz = f"{aux_path}.tmp.{os.getpid()}.npz"
            np.savez_compressed(tmp_npz, **aux_payload)
            os.replace(tmp_npz, aux_path)
            aux_pass_s = time.perf_counter() - t_aux

            scene_meta["aux_npz_rel_path"] = f"aux/{clip_name}.npz"
            scene_meta["flow_verification_status"] = (
                "convention_aligned_unverified" if args.export_flow_mode != "none" else "not_exported"
            )
            gd = dict(scene_meta.get("geom_diag") or {})
            gd.update(aux_geom)
            scene_meta["geom_diag"] = gd

        e2e_s = time.perf_counter() - t_start
        scene_meta.pop("bg_img_abs_path", None)
        scene_meta.update(
            {
                "clip_name": clip_name,
                "seed": clip_seed,
                "render_config_fingerprint": render_fp,
                "samples": samples,
                "denoiser": dev_info["denoiser"],
                "denoising_use_gpu": dev_info["denoising_use_gpu"],
                "use_persistent_data": dev_info["use_persistent_data"],
                "aux_render_mode": aux_render_mode,
                "use_animated_seed": use_anim_seed,
                "use_motion_blur": use_mblur,
                "shutter": float(args.shutter) if use_mblur else 0.0,
                "use_dof": use_dof,
                "view_transform": view_tf,
                "output_format": "mp4",
                "crf": int(args.crf),
                "gop": int(args.gop),
                "device_info": dev_info,
                "timings": {
                    "scene_init_s": round(scene_init_s, 3),
                    "asset_load_s": scene_meta["timings_build"]["asset_load_s"],
                    "physics_bake_s": scene_meta["timings_build"]["physics_bake_s"],
                    "cycles_render_s": round(cycles_render_s, 3),
                    "aux_pass_s": round(aux_pass_s, 3),
                    "mp4_encode_s": round(mp4_encode_s, 3),
                    "e2e_s": round(e2e_s, 3),
                },
            }
        )
        scene_meta.pop("timings_build", None)
        _atomic_write_json(meta_path, scene_meta)
        return {"clip_name": clip_name, "resumed": False, "ok": True, "aux_render_mode": aux_render_mode, "timings": scene_meta["timings"]}
    finally:
        try:
            scene.render.use_persistent_data = False
        except Exception:
            pass
        shutil.rmtree(clip_tmp, ignore_errors=True)


def parse_args(raw_argv: Optional[list[str]] = None) -> argparse.Namespace:
    if raw_argv is None:
        raw_argv = sys.argv[1:]
        if "--" in raw_argv:
            raw_argv = raw_argv[raw_argv.index("--") + 1 :]

    p = argparse.ArgumentParser(description="Blender 4.2 Cycles CUDA 3D VFI scene renderer.")
    p.add_argument(
        "--mode",
        choices=["check_env", "flow_calib", "preview64", "paired_ablation", "bench", "train", "val"],
        default="preview64",
    )
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--num_clips", type=int, default=64)
    p.add_argument("--start_idx", type=int, default=0, help="Static worker shard start offset.")
    p.add_argument("--stride", type=int, default=1, help="Static worker shard stride (total workers across GPUs).")

    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num_frames", type=int, default=65)
    p.add_argument("--vfi_stride", type=int, default=4)
    p.add_argument("--fps", type=float, default=60.0)
    p.add_argument("--crf", type=int, default=14)
    p.add_argument("--gop", type=int, default=16)
    p.add_argument("--mp4_preset", type=str, default="fast")

    # Render quality & ablation switches
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--no_denoising", action="store_true")
    p.add_argument("--use_animated_seed", action="store_true")
    p.add_argument("--use_motion_blur", action="store_true")
    p.add_argument("--motion_blur_prob", type=float, default=0.0, help="Per-clip prob of 180-deg motion blur when `--use_motion_blur` is off (0.0 for clean Stage-1 preview; 0.30 for full train).")
    p.add_argument("--shutter", type=float, default=0.5)
    p.add_argument("--use_dof", action="store_true")
    p.add_argument("--dof_prob", type=float, default=0.0, help="Per-clip prob of DoF when `--use_dof` is off (0.0 for clean Stage-1 preview; 0.35 for full train).")
    p.add_argument("--view_transform", choices=["AgX", "Standard"], default="AgX")
    p.add_argument("--no_persistent_data", action="store_true", help="Disable Cycles `use_persistent_data` (slower; debugging only).")
    p.add_argument("--allow_cpu_fallback", action="store_true", help="Allow CPU fallback ONLY for local unit tests without CUDA.")

    # Assets, backgrounds, HDRIs & template mix
    p.add_argument("--assets_catalog", type=str, default=None)
    p.add_argument("--assets_dir", type=str, default="/DATA/cby/data/vfi_3d_assets/mujoco_scanned_objects")
    p.add_argument("--hdri_dir", type=str, default="/DATA/cby/data/vfi_3d_assets/open_hdri_1k")
    p.add_argument("--bg_dir", type=str, default="/DATA/cby/data/vfi_hfr/synth_bg_pool")
    p.add_argument("--bg_list_file", type=str, default=None)
    p.add_argument("--template_weights", type=str, default=None)

    # Optional Pass 2 geometric aux GT
    p.add_argument("--export_aux_passes", action="store_true", help="Export Pass 2 unblurred Mask + Depth (+ optional Flow) for 100%% of clips.")
    p.add_argument("--aux_save_prob", type=float, default=0.0, help="Fraction of clips exporting Pass 2 aux passes when `--export_aux_passes` is off.")
    p.add_argument("--export_flow_mode", choices=["none", "adjacent", "vfi_4x"], default="none")

    # Scratch, resume & seed
    p.add_argument("--tmp_root", type=str, default=None, help="Temp directory for per-frame PNG/EXR (defaults to `/dev/shm/vfi_blender_tmp` on Linux).")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--allow_mixed_resume", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(raw_argv)


def main():
    # Ensure root `/` never receives CUDA/XDG caches
    os.environ.setdefault("CUDA_CACHE_PATH", "/DATA/cby/cache/nv")
    os.environ.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")
    os.environ.setdefault("XDG_CACHE_HOME", "/DATA/cby/cache/xdg")

    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    tmp_root = _resolve_tmp_root(args.tmp_root)

    if args.mode == "check_env":
        run_env_check(args.output_dir, tmp_root)
        return
    if args.mode == "flow_calib":
        run_flow_calibration_test(args.output_dir, tmp_root)
        return

    split = "val" if args.mode == "val" else "train"
    t_weights = parse_template_weights(args.template_weights)
    bg_pool = _load_bg_pool(args.bg_dir, args.bg_list_file)
    gso_assets, hdri_pool, cat_fp = _load_asset_and_hdri_pools(
        args.assets_catalog, args.assets_dir, args.hdri_dir, split=split
    )

    render_fp = compute_blender_render_fingerprint(
        mode=args.mode,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        vfi_stride=args.vfi_stride,
        samples=args.samples,
        use_denoising=not args.no_denoising,
        use_animated_seed=args.use_animated_seed,
        use_motion_blur=args.use_motion_blur,
        motion_blur_prob=args.motion_blur_prob,
        shutter=args.shutter,
        use_dof=args.use_dof,
        dof_prob=args.dof_prob,
        view_transform=args.view_transform,
        template_weights=t_weights,
        asset_catalog_fp=cat_fp,
        bg_pool_count=len(bg_pool),
        hdri_count=len(hdri_pool),
        crf=args.crf,
        gop=args.gop,
        seed=args.seed,
        split=split,
    )

    run_manifest_p = os.path.join(args.output_dir, "run_manifest.json")
    if args.resume and os.path.isfile(run_manifest_p) and not args.allow_mixed_resume:
        with open(run_manifest_p, "r", encoding="utf-8") as f:
            prev_rm = json.load(f)
        prev_fp = str(prev_rm.get("render_config_fingerprint") or "")
        if prev_fp and prev_fp != render_fp:
            raise ValueError(
                f"Refusing `--resume` due to `render_config_fingerprint` mismatch: existing `{prev_fp}` != "
                f"current `{render_fp}` in `{run_manifest_p}`. Use a new versioned output dir or `--allow_mixed_resume`."
            )

    if args.start_idx == 0:
        _atomic_write_json(
            run_manifest_p,
            {
                "worker_version": BLENDER_WORKER_VERSION,
                "mode": args.mode,
                "split": split,
                "render_config_fingerprint": render_fp,
                "num_clips": int(args.num_clips),
                "gso_assets_count": len(gso_assets),
                "bg_pool_count": len(bg_pool),
                "hdri_pool_count": len(hdri_pool),
                "template_weights": t_weights,
                "seed": int(args.seed),
            },
        )

    # Build job list for this worker shard
    jobs: list[tuple[int, str, str, dict]] = []
    if args.mode == "paired_ablation":
        # 8 representative scenes (2 from each of the 4 Stage-1 preview groups) x all paired variants
        rep_indices = (0, 1, 16, 24, 32, 37, 48, 58)
        variants = paired_ablation_variants()
        all_paired = []
        for s_i in rep_indices:
            tpl, ov_base = preview64_template_schedule(s_i)
            for v in variants:
                ov = {**ov_base, **v}
                cname = f"paired_s{s_i:02d}_{v['tag']}"
                all_paired.append((s_i, cname, tpl, ov))
        jobs = all_paired[args.start_idx :: max(1, args.stride)]
    elif args.mode in ("preview64", "bench"):
        n_total = 16 if args.mode == "bench" else int(args.num_clips)
        for idx in range(args.start_idx, n_total, max(1, args.stride)):
            mapped_idx = (idx * 4) % 64 if args.mode == "bench" else idx
            tpl, ov = preview64_template_schedule(mapped_idx)
            jobs.append((idx, f"blender_{idx:05d}", tpl, ov))
    else:
        tpl_names = list(t_weights.keys())
        tpl_probs = [t_weights[k] for k in tpl_names]
        for idx in range(args.start_idx, int(args.num_clips), max(1, args.stride)):
            r_sel = random.Random(int(args.seed) * 7919 + idx)
            tpl = r_sel.choices(tpl_names, weights=tpl_probs, k=1)[0]
            jobs.append((idx, f"blender_{idx:05d}", tpl, {}))

    results = []
    failures = []
    for clip_idx, clip_name, tpl, ov in jobs:
        try:
            res = render_clip_job(
                clip_idx=clip_idx,
                clip_name=clip_name,
                template=tpl,
                overrides=ov,
                args=args,
                gso_assets=gso_assets,
                bg_pool=bg_pool,
                hdri_pool=hdri_pool,
                render_fp=render_fp,
                tmp_root=tmp_root,
            )
            results.append(res)
            if not res.get("resumed"):
                tm = res.get("timings") or {}
                amode = res.get("aux_render_mode", "none")
                print(
                    f"[Blender W{args.start_idx}/{args.stride}] {clip_name} ({tpl}, aux={amode}) | "
                    f"e2e={tm.get('e2e_s', 0):.2f}s (ren={tm.get('cycles_render_s', 0):.2f}s, "
                    f"aux={tm.get('aux_pass_s', 0):.2f}s, enc={tm.get('mp4_encode_s', 0):.2f}s)",
                    flush=True,
                )
        except Exception as e:
            failures.append({"clip_name": clip_name, "template": tpl, "error": str(e)})
            print(f"[Blender W{args.start_idx}/{args.stride}][ERROR] {clip_name}: {e}", flush=True)

    worker_rep = os.path.join(args.output_dir, ".render_work", f"worker_{args.start_idx:03d}.json")
    _atomic_write_json(
        worker_rep,
        {
            "worker_idx": int(args.start_idx),
            "stride": int(args.stride),
            "mode": args.mode,
            "completed": len(results),
            "failed": len(failures),
            "failures": failures,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
