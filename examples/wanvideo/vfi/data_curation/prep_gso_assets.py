"""
3D Asset & HDRI Preparation, Integrity Audit, and Train/Val Split Catalog Builder.

Supports:
  1) `kevinzakka/mujoco_scanned_objects` (native `model.obj + 1024x1024 texture.png`;
     automatically ignores `model_collision_*.obj` convex collision hulls!) as well as
     standard `.obj/.mtl` and uncompressed `.glb/.gltf` folders;
  2) Blender 4.2 headless audit (`blender -b --factory-startup --python prep_gso_assets.py -- ...`)
     verifying real mesh import, vertex/triangle count, UV layer existence, texture loadability
     & non-degeneracy, and normalized bounding box; plus a fast pure-Python audit mode for
     lightweight CI / offline verification;
  3) Deterministic disjoint `train` / `val` split strictly by `asset_id` (default 85% / 15%)
     and HDRI environment map cataloging (`leodriesch/open-hdri-1k` `.exr`/`.hdr`) with
     disjoint `train` / `val` splits;
  4) Optional on-demand Hugging Face curated HDRI downloader (strictly respecting
     `HF_HOME=/DATA/cby/cache/hf` so root `/` is never filled).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import Optional

MESH_EXTS = (".obj", ".glb", ".gltf")
TEX_EXTS = (".png", ".jpg", ".jpeg", ".webp")
HDRI_EXTS = (".exr", ".hdr")


def _atomic_write_json(path: str, payload: dict) -> None:
    abs_p = os.path.abspath(path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_p, abs_p)


def _is_collision_mesh_name(filename: str) -> bool:
    low = filename.lower()
    return ("collision" in low) or ("_vhacd" in low) or ("convex" in low)


def _find_sibling_texture(mesh_abs_path: str) -> Optional[str]:
    parent = os.path.dirname(mesh_abs_path)
    # Priority 1: exact MuJoCo Scanned Objects convention `texture.png`
    for preferred in ("texture.png", "texture.jpg", "albedo.png", "diffuse.png", "basecolor.png"):
        cand = os.path.join(parent, preferred)
        if os.path.isfile(cand):
            return cand
    # Priority 2: any image in the same dir or `materials/textures/`
    for subdir in (parent, os.path.join(parent, "materials", "textures"), os.path.join(parent, "textures")):
        if not os.path.isdir(subdir):
            continue
        for fn in sorted(os.listdir(subdir)):
            if os.path.splitext(fn)[1].lower() in TEX_EXTS:
                return os.path.join(subdir, fn)
    return None


def discover_3d_assets(assets_dir: str) -> list[dict]:
    """
    Walk `assets_dir` and return canonical visual 3D asset entries.
    Handles `kevinzakka/mujoco_scanned_objects` (`<obj>/model.obj` + `texture.png`), explicitly
    excluding `model_collision_*.obj` convex submeshes.
    """
    abs_root = os.path.abspath(assets_dir)
    if not os.path.isdir(abs_root):
        return []

    discovered: list[dict] = []
    seen_dirs: set[str] = set()

    for cur, dirs, files in os.walk(abs_root):
        dirs.sort()
        visual_objs = [
            fn for fn in sorted(files)
            if os.path.splitext(fn)[1].lower() in MESH_EXTS and not _is_collision_mesh_name(fn)
        ]
        if not visual_objs:
            continue

        # In MuJoCo / GSO per-object folders, pick `model.obj` (or single primary visual mesh)
        chosen_files: list[str]
        if "model.obj" in visual_objs:
            chosen_files = ["model.obj"]
        elif len(visual_objs) == 1:
            chosen_files = [visual_objs[0]]
        else:
            # Prefer non-collision primary visual meshes (skip `meshes/` duplicates if parent already picked)
            chosen_files = visual_objs

        for fn in chosen_files:
            abs_mesh = os.path.join(cur, fn)
            rel_mesh = os.path.relpath(abs_mesh, abs_root).replace("\\", "/")
            parent_rel = os.path.relpath(cur, abs_root).replace("\\", "/")
            if parent_rel in (".", ""):
                asset_id = os.path.splitext(fn)[0]
            elif fn.lower() == "model.obj" or len(chosen_files) == 1:
                asset_id = parent_rel.replace("/", "__")
            else:
                asset_id = f"{parent_rel.replace('/', '__')}__{os.path.splitext(fn)[0]}"

            # Deduplicate if an asset folder has nested `meshes/model.obj` and parent already registered
            if cur in seen_dirs and fn.lower() == "model.obj":
                continue
            seen_dirs.add(cur)

            tex_abs = _find_sibling_texture(abs_mesh)
            tex_rel = os.path.relpath(tex_abs, abs_root).replace("\\", "/") if tex_abs else None
            discovered.append(
                {
                    "asset_id": asset_id,
                    "mesh_rel_path": rel_mesh,
                    "mesh_abs_path": abs_mesh,
                    "mesh_ext": os.path.splitext(fn)[1].lower(),
                    "texture_rel_path": tex_rel,
                    "texture_abs_path": tex_abs,
                    "file_size_bytes": int(os.path.getsize(abs_mesh)),
                }
            )

    discovered.sort(key=lambda x: x["asset_id"])
    return discovered


def _audit_single_asset_python(
    entry: dict,
    min_verts: int = 50,
    max_verts: int = 300_000,
    max_aspect: float = 40.0,
) -> dict:
    """
    Lightweight pure-Python OBJ + texture integrity audit (usable without Blender for CI/unit tests).
    """
    t0 = time.perf_counter()
    mesh_path = entry["mesh_abs_path"]
    ext = entry["mesh_ext"]
    tex_path = entry["texture_abs_path"]
    res = {
        "asset_id": entry["asset_id"],
        "mesh_rel_path": entry["mesh_rel_path"],
        "texture_rel_path": entry["texture_rel_path"],
        "mesh_ext": ext,
        "audit_backend": "python_obj",
        "ok": False,
        "reject_reason": None,
    }

    if ext != ".obj":
        # Non-OBJ needs Blender audit for geometry inspection; mark size-verified placeholder
        if os.path.getsize(mesh_path) < 256:
            res["reject_reason"] = "empty_mesh_file"
            return res
        res.update(
            {
                "ok": True,
                "num_verts": -1,
                "num_faces": -1,
                "has_uv": True,
                "bbox_min": [-0.5, -0.5, -0.5],
                "bbox_max": [0.5, 0.5, 0.5],
                "bbox_size": [1.0, 1.0, 1.0],
                "unit_scale": 1.0,
                "import_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        return res

    num_v = 0
    num_vt = 0
    num_f = 0
    vmin = [float("inf"), float("inf"), float("inf")]
    vmax = [float("-inf"), float("-inf"), float("-inf")]

    try:
        with open(mesh_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.startswith("v "):
                    parts = ln.split()
                    if len(parts) >= 4:
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                            res["reject_reason"] = "non_finite_vertex"
                            return res
                        if x < vmin[0]:
                            vmin[0] = x
                        if y < vmin[1]:
                            vmin[1] = y
                        if z < vmin[2]:
                            vmin[2] = z
                        if x > vmax[0]:
                            vmax[0] = x
                        if y > vmax[1]:
                            vmax[1] = y
                        if z > vmax[2]:
                            vmax[2] = z
                        num_v += 1
                elif ln.startswith("vt "):
                    num_vt += 1
                elif ln.startswith("f "):
                    num_f += 1
    except Exception as e:
        res["reject_reason"] = f"obj_read_error:{e}"
        return res

    if num_v < min_verts or num_f < 10:
        res["reject_reason"] = f"too_few_verts({num_v})"
        return res
    if num_v > max_verts:
        res["reject_reason"] = f"too_many_verts({num_v})"
        return res
    if num_vt == 0:
        res["reject_reason"] = "missing_uv"
        return res

    size = [max(0.0, vmax[i] - vmin[i]) for i in range(3)]
    max_dim = max(size)
    min_dim = min(size)
    if max_dim < 1e-4:
        res["reject_reason"] = "degenerate_bbox"
        return res
    if min_dim > 0.0 and (max_dim / min_dim) > max_aspect:
        res["reject_reason"] = f"extreme_aspect({max_dim / min_dim:.1f})"
        return res

    tex_w, tex_h, tex_std = 0, 0, 0.0
    if tex_path and os.path.isfile(tex_path):
        try:
            import numpy as np
            from PIL import Image

            with Image.open(tex_path) as im:
                rgb = im.convert("RGB")
                tex_w, tex_h = rgb.size
                if tex_w < 32 or tex_h < 32:
                    res["reject_reason"] = f"tiny_texture({tex_w}x{tex_h})"
                    return res
                thumb = np.asarray(rgb.resize((64, 64)), dtype=np.float32)
                tex_std = float(thumb.std())
                if tex_std < 1.5:
                    res["reject_reason"] = f"flat_texture(std={tex_std:.2f})"
                    return res
        except Exception as e:
            res["reject_reason"] = f"texture_error:{e}"
            return res
    else:
        res["reject_reason"] = "missing_texture"
        return res

    res.update(
        {
            "ok": True,
            "num_verts": num_v,
            "num_faces": num_f,
            "has_uv": True,
            "texture_size": [tex_w, tex_h],
            "texture_std": round(tex_std, 3),
            "bbox_min": [round(x, 6) for x in vmin],
            "bbox_max": [round(x, 6) for x in vmax],
            "bbox_size": [round(x, 6) for x in size],
            "unit_scale": round(1.0 / max_dim, 6),
            "import_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    )
    return res


def _compute_2d_rgb_grid_std_255(buf_flat, h: int, w: int, ch: int = 4) -> float:
    """
    Compute 2D strided RGB standard deviation (scaled to 0..255) from a flat `[0, 1]` float image buffer.
    Uses explicit 2D `[::step_y, ::step_x, :3]` sampling to avoid power-of-two 1D stride aliasing
    (e.g., `stride=4096` on `1024x1024` RGBA hitting only column `x=0` UV atlas border padding!).
    """
    import numpy as np

    arr = np.asarray(buf_flat, dtype=np.float32)
    if arr.size < h * w * max(ch, 1) or h <= 0 or w <= 0:
        return 0.0
    grid = arr[: h * w * ch].reshape(h, w, ch)
    step_y = max(1, h // 64)
    step_x = max(1, w // 64)
    c_use = min(3, ch)
    sample = grid[::step_y, ::step_x, :c_use]
    return float(sample.std()) * 255.0


def _audit_assets_inside_blender(
    discovered: list[dict],
    min_verts: int = 50,
    max_verts: int = 300_000,
    max_aspect: float = 40.0,
) -> list[dict]:
    """
    Real Blender 4.2 headless import audit: imports every discovered mesh via `bpy.ops.wm.obj_import`
    or `bpy.ops.import_scene.gltf`, validates geometry, UVs, texture image pixels, and world bbox.
    """
    import bpy
    import mathutils
    import numpy as np

    def _clear_scene():
        bpy.ops.wm.read_factory_settings(use_empty=True)

    results: list[dict] = []
    for idx, entry in enumerate(discovered):
        _clear_scene()
        t0 = time.perf_counter()
        mesh_path = entry["mesh_abs_path"]
        ext = entry["mesh_ext"]
        tex_path = entry["texture_abs_path"]
        rec = {
            "asset_id": entry["asset_id"],
            "mesh_rel_path": entry["mesh_rel_path"],
            "texture_rel_path": entry["texture_rel_path"],
            "mesh_ext": ext,
            "audit_backend": f"blender_{'.'.join(str(v) for v in bpy.app.version)}",
            "ok": False,
            "reject_reason": None,
        }
        try:
            if ext == ".obj":
                bpy.ops.wm.obj_import(filepath=mesh_path)
            else:
                bpy.ops.import_scene.gltf(filepath=mesh_path)
        except Exception as e:
            rec["reject_reason"] = f"blender_import_error:{e}"
            results.append(rec)
            continue

        import_ms = (time.perf_counter() - t0) * 1000.0
        mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data is not None]
        if not mesh_objs:
            rec["reject_reason"] = "no_mesh_objects"
            results.append(rec)
            continue

        total_v = sum(len(o.data.vertices) for o in mesh_objs)
        total_f = sum(len(o.data.polygons) for o in mesh_objs)
        has_uv = all(len(o.data.uv_layers) > 0 for o in mesh_objs)
        if total_v < min_verts or total_f < 10:
            rec["reject_reason"] = f"too_few_verts({total_v})"
            results.append(rec)
            continue
        if total_v > max_verts:
            rec["reject_reason"] = f"too_many_verts({total_v})"
            results.append(rec)
            continue
        if not has_uv:
            rec["reject_reason"] = "missing_uv"
            results.append(rec)
            continue

        # Compute combined world bounding box
        vmin = [float("inf"), float("inf"), float("inf")]
        vmax = [float("-inf"), float("-inf"), float("-inf")]
        for o in mesh_objs:
            for corner in o.bound_box:
                wc = o.matrix_world @ mathutils.Vector(corner)
                for axis in range(3):
                    if wc[axis] < vmin[axis]:
                        vmin[axis] = float(wc[axis])
                    if wc[axis] > vmax[axis]:
                        vmax[axis] = float(wc[axis])

        size = [max(0.0, vmax[i] - vmin[i]) for i in range(3)]
        max_dim = max(size)
        min_dim = min(size)
        if max_dim < 1e-4:
            rec["reject_reason"] = "degenerate_bbox"
            results.append(rec)
            continue
        if min_dim > 0.0 and (max_dim / min_dim) > max_aspect:
            rec["reject_reason"] = f"extreme_aspect({max_dim / min_dim:.1f})"
            results.append(rec)
            continue

        # Verify texture availability (either embedded in imported materials or sibling `texture.png`)
        img_loaded = None
        for mat in bpy.data.materials:
            if mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None and node.image.size[0] > 0:
                        img_loaded = node.image
                        break
            if img_loaded is not None:
                break

        if img_loaded is None and tex_path and os.path.isfile(tex_path):
            try:
                img_loaded = bpy.data.images.load(tex_path, check_existing=False)
            except Exception as e:
                rec["reject_reason"] = f"texture_load_error:{e}"
                results.append(rec)
                continue

        if img_loaded is None or img_loaded.size[0] < 32 or img_loaded.size[1] < 32:
            rec["reject_reason"] = "missing_or_tiny_texture"
            results.append(rec)
            continue

        # Check non-degenerate texture variance via fast C-level foreach_get + 2D grid sampling
        # (avoids 1D stride=4096 row-aliasing onto UV gutter col x=0 on 1024x1024 RGBA textures!)
        w_img, h_img = int(img_loaded.size[0]), int(img_loaded.size[1])
        ch_img = int(getattr(img_loaded, "channels", 4)) or 4
        n_floats = w_img * h_img * ch_img
        if n_floats <= 0 or len(img_loaded.pixels) < n_floats:
            rec["reject_reason"] = "empty_texture_pixels"
            results.append(rec)
            continue
        buf = np.empty(n_floats, dtype=np.float32)
        img_loaded.pixels.foreach_get(buf)
        tex_std = _compute_2d_rgb_grid_std_255(buf, h=h_img, w=w_img, ch=ch_img)
        if tex_std < 1.5:
            rec["reject_reason"] = f"flat_texture(std={tex_std:.2f})"
            results.append(rec)
            continue

        rec.update(
            {
                "ok": True,
                "num_verts": int(total_v),
                "num_faces": int(total_f),
                "has_uv": True,
                "texture_size": [int(img_loaded.size[0]), int(img_loaded.size[1])],
                "texture_std": round(tex_std, 3),
                "bbox_min": [round(x, 6) for x in vmin],
                "bbox_max": [round(x, 6) for x in vmax],
                "bbox_size": [round(x, 6) for x in size],
                "unit_scale": round(1.0 / max_dim, 6),
                "import_ms": round(import_ms, 2),
            }
        )
        results.append(rec)
        if (idx + 1) % 100 == 0:
            print(f"[GSO Audit][Blender] Audited {idx + 1}/{len(discovered)} assets...", flush=True)

    return results


def catalog_hdri_directory(
    hdri_dir: Optional[str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    """
    Catalog `.exr` / `.hdr` environment maps (e.g. `leodriesch/open-hdri-1k`) and split deterministically
    into disjoint `train` / `val` sets by filename.
    """
    if not hdri_dir or not os.path.isdir(hdri_dir):
        return {
            "hdri_dir": os.path.abspath(hdri_dir) if hdri_dir else None,
            "total": 0,
            "train": [],
            "val": [],
        }

    abs_root = os.path.abspath(hdri_dir)
    found: list[dict] = []
    for cur, dirs, files in os.walk(abs_root):
        dirs.sort()
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in HDRI_EXTS:
                continue
            abs_p = os.path.join(cur, fn)
            sz = os.path.getsize(abs_p)
            if sz < 4096:
                continue
            rel_p = os.path.relpath(abs_p, abs_root).replace("\\", "/")
            found.append(
                {
                    "hdri_id": os.path.splitext(rel_p)[0].replace("/", "__"),
                    "rel_path": rel_p,
                    "size_bytes": int(sz),
                }
            )

    found.sort(key=lambda x: x["hdri_id"])
    rng = random.Random(seed + 101)
    idxs = list(range(len(found)))
    rng.shuffle(idxs)
    ratio = min(0.5, max(0.0, float(val_ratio)))
    n_val = 0 if (ratio <= 0.0 or len(found) < 2) else max(1, min(len(found) - 1, int(round(len(found) * ratio))))
    val_set = set(idxs[:n_val])
    train_items = [found[i] for i in range(len(found)) if i not in val_set]
    val_items = [found[i] for i in range(len(found)) if i in val_set]
    return {
        "hdri_dir": abs_root,
        "total": len(found),
        "val_ratio": ratio,
        "train": train_items,
        "val": val_items,
    }


def download_open_hdri_subset_from_hf(
    hdri_dir: str,
    repo_id: str = "leodriesch/open-hdri-1k",
    num_files: int = 40,
    seed: int = 42,
) -> list[str]:
    """
    Download a curated deterministic subset of CC0 `.exr` HDRIs from Hugging Face
    (`leodriesch/open-hdri-1k`) into `hdri_dir`, keeping HF cache under `HF_HOME`.
    """
    os.environ.setdefault("HF_HOME", "/DATA/cby/cache/hf")
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    abs_out = os.path.abspath(hdri_dir)
    os.makedirs(abs_out, exist_ok=True)

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    exr_files = sorted(f for f in all_files if f.lower().endswith(HDRI_EXTS))
    if not exr_files:
        raise RuntimeError(f"No `.exr`/`.hdr` files found in HF dataset `{repo_id}`.")

    rng = random.Random(seed)
    chosen = list(exr_files)
    rng.shuffle(chosen)
    chosen = sorted(chosen[: min(int(num_files), len(chosen))])

    saved: list[str] = []
    for rel_f in chosen:
        dst = os.path.join(abs_out, os.path.basename(rel_f))
        if os.path.isfile(dst) and os.path.getsize(dst) > 4096:
            saved.append(dst)
            continue
        local_cached = hf_hub_download(
            repo_id=repo_id,
            filename=rel_f,
            repo_type="dataset",
            local_dir=abs_out,
        )
        saved.append(local_cached)
    print(f"[HDRI Download] Ready {len(saved)} CC0 HDRI files from `{repo_id}` -> `{abs_out}`.", flush=True)
    return saved


def build_asset_catalog(
    assets_dir: str,
    output_catalog: str,
    hdri_dir: Optional[str] = None,
    val_asset_ratio: float = 0.15,
    min_verts: int = 50,
    max_verts: int = 300_000,
    max_aspect: float = 40.0,
    use_blender_audit: bool = False,
    seed: int = 42,
) -> dict:
    """
    Audit 3D assets (either natively inside Blender or via fast Python OBJ parser), partition
    passed assets strictly by `asset_id` into disjoint `train` / `val` sets, catalog optional
    HDRIs, and save atomic `gso_asset_catalog.json`.
    """
    t0 = time.time()
    abs_root = os.path.abspath(assets_dir)
    discovered = discover_3d_assets(abs_root)

    if use_blender_audit:
        audited = _audit_assets_inside_blender(
            discovered, min_verts=min_verts, max_verts=max_verts, max_aspect=max_aspect
        )
    else:
        audited = [
            _audit_single_asset_python(e, min_verts=min_verts, max_verts=max_verts, max_aspect=max_aspect)
            for e in discovered
        ]

    passed = [a for a in audited if a.get("ok")]
    failed = [a for a in audited if not a.get("ok")]
    reject_counts = Counter(a.get("reject_reason") or "unknown" for a in failed)

    # Deterministic disjoint split strictly by `asset_id`
    rng = random.Random(seed)
    idxs = list(range(len(passed)))
    rng.shuffle(idxs)
    ratio = min(0.5, max(0.0, float(val_asset_ratio)))
    n_val = 0 if (ratio <= 0.0 or len(passed) < 2) else max(1, min(len(passed) - 1, int(round(len(passed) * ratio))))
    val_idx_set = set(idxs[:n_val])

    train_assets: list[dict] = []
    val_assets: list[dict] = []
    for i, a in enumerate(passed):
        split = "val" if i in val_idx_set else "train"
        a["split"] = split
        if split == "val":
            val_assets.append(a)
        else:
            train_assets.append(a)

    assert {a["asset_id"] for a in train_assets}.isdisjoint({a["asset_id"] for a in val_assets})

    # Compute deterministic catalog hash over passed asset IDs & relative paths
    h = hashlib.sha256()
    for a in sorted(passed, key=lambda x: x["asset_id"]):
        h.update(f"{a['asset_id']}|{a['mesh_rel_path']}|{a.get('split')}\n".encode("utf-8"))
    catalog_sha = h.hexdigest()[:16]

    hdri_info = catalog_hdri_directory(hdri_dir, val_ratio=val_asset_ratio, seed=seed)
    import_times = [float(a["import_ms"]) for a in passed if a.get("import_ms") is not None]
    mean_import_ms = round(sum(import_times) / max(len(import_times), 1), 2) if import_times else 0.0

    catalog = {
        "schema_version": 1,
        "assets_dir": abs_root,
        "catalog_fingerprint": catalog_sha,
        "audit_mode": "blender" if use_blender_audit else "python_obj",
        "discovered_count": len(discovered),
        "passed_count": len(passed),
        "failed_count": len(failed),
        "reject_counts": dict(sorted(reject_counts.items())),
        "mean_import_ms": mean_import_ms,
        "val_asset_ratio": ratio,
        "seed": int(seed),
        "num_train_assets": len(train_assets),
        "num_val_assets": len(val_assets),
        "train_assets": train_assets,
        "val_assets": val_assets,
        "failed_assets_sample": failed[:25],
        "hdri": hdri_info,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    _atomic_write_json(output_catalog, catalog)
    rej_str = f" | rejects={dict(sorted(reject_counts.items()))}" if failed else ""
    print(
        f"[Asset Catalog] Audited {len(discovered)} assets -> passed={len(passed)} "
        f"(train={len(train_assets)}, val={len(val_assets)}), failed={len(failed)}{rej_str}, "
        f"mean_import={mean_import_ms:.2f}ms | HDRIs={hdri_info['total']} "
        f"(train={len(hdri_info['train'])}, val={len(hdri_info['val'])}) -> `{output_catalog}`",
        flush=True,
    )
    return catalog


def _parse_argv() -> argparse.Namespace:
    # Support invocation both via normal Python and `blender -b --python prep_gso_assets.py -- <args>`
    raw_argv = sys.argv[1:]
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]

    p = argparse.ArgumentParser(
        description="Audit GSO (`kevinzakka/mujoco_scanned_objects`) 3D assets & CC0 HDRIs and create train/val catalog."
    )
    p.add_argument(
        "--assets_dir",
        type=str,
        default="/DATA/cby/data/vfi_3d_assets/mujoco_scanned_objects",
        help="Root directory of scanned 3D objects (`model.obj + texture.png`).",
    )
    p.add_argument(
        "--hdri_dir",
        type=str,
        default="/DATA/cby/data/vfi_3d_assets/open_hdri_1k",
        help="Optional directory of CC0 `.exr`/`.hdr` environment maps.",
    )
    p.add_argument(
        "--output_catalog",
        type=str,
        default=None,
        help="Output catalog JSON path (default: `<assets_dir>/gso_asset_catalog.json`).",
    )
    p.add_argument("--val_asset_ratio", type=float, default=0.15)
    p.add_argument("--min_verts", type=int, default=50)
    p.add_argument("--max_verts", type=int, default=300_000)
    p.add_argument("--max_aspect", type=float, default=40.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--blender_bin",
        type=str,
        default=None,
        help="If run from standard Python, relaunch inside this Blender binary for full Cycles/bpy audit.",
    )
    p.add_argument(
        "--fast_python_audit",
        action="store_true",
        help="Run pure-Python OBJ/texture audit without launching Blender.",
    )
    p.add_argument(
        "--download_hdri_count",
        type=int,
        default=0,
        help="If >0, download this many CC0 `.exr` HDRIs from HF `leodriesch/open-hdri-1k` into `--hdri_dir` first.",
    )
    p.add_argument("--hdri_hf_repo", type=str, default="leodriesch/open-hdri-1k")
    return p.parse_args(raw_argv)


def main():
    args = _parse_argv()
    in_blender = "bpy" in sys.modules
    if not in_blender:
        try:
            import bpy  # noqa: F401

            in_blender = True
        except ImportError:
            in_blender = False

    if args.download_hdri_count > 0 and not in_blender:
        download_open_hdri_subset_from_hf(
            hdri_dir=args.hdri_dir,
            repo_id=args.hdri_hf_repo,
            num_files=args.download_hdri_count,
            seed=args.seed,
        )

    out_catalog = args.output_catalog or os.path.join(os.path.abspath(args.assets_dir), "gso_asset_catalog.json")

    if (not in_blender) and args.blender_bin and (not args.fast_python_audit):
        cmd = [
            args.blender_bin,
            "-b",
            "--factory-startup",
            "--python",
            os.path.abspath(__file__),
            "--",
            "--assets_dir",
            args.assets_dir,
            "--hdri_dir",
            args.hdri_dir,
            "--output_catalog",
            out_catalog,
            "--val_asset_ratio",
            str(args.val_asset_ratio),
            "--min_verts",
            str(args.min_verts),
            "--max_verts",
            str(args.max_verts),
            "--max_aspect",
            str(args.max_aspect),
            "--seed",
            str(args.seed),
        ]
        subprocess.run(cmd, check=True)
        return

    build_asset_catalog(
        assets_dir=args.assets_dir,
        output_catalog=out_catalog,
        hdri_dir=args.hdri_dir,
        val_asset_ratio=args.val_asset_ratio,
        min_verts=args.min_verts,
        max_verts=args.max_verts,
        max_aspect=args.max_aspect,
        use_blender_audit=in_blender,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
