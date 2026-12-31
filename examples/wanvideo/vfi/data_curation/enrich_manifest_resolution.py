"""
Fast header-only native resolution prober & manifest enricher for multi-resolution VFI training.

Reads curated JSONL manifests (or raw CSV/JSON), deduplicates unique media files across
windows, probes `(orig_width, orig_height)` without decoding video pixels (using PIL headers
for `frame_dir`, and `cv2` / `ffprobe` / `decord` fallback for videos), persists a lightweight
sidecar resolution cache (`<manifest>.res_cache.json`) and/or writes `orig_width` / `orig_height`
back into the manifest, and prints a per-source resolution & tier audit table.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Callable, Optional

from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")
OPENVIDHD_SOURCE_NAMES = frozenset({"", "openvidhd", "openvid", "openvid_1m"})

_HAS_CV2: Optional[bool] = None
_FFPROBE_BIN: Optional[str] = None
_FFPROBE_CHECKED: bool = False


def _has_cv2() -> bool:
    global _HAS_CV2
    if _HAS_CV2 is None:
        try:
            import cv2  # noqa: F401
            _HAS_CV2 = True
        except Exception:
            _HAS_CV2 = False
    return _HAS_CV2


def _get_ffprobe_bin() -> Optional[str]:
    global _FFPROBE_BIN, _FFPROBE_CHECKED
    if not _FFPROBE_CHECKED:
        _FFPROBE_BIN = shutil.which("ffprobe")
        _FFPROBE_CHECKED = True
    return _FFPROBE_BIN


def parse_multi_base_paths(base_path_spec: str) -> tuple[str, dict[str, str]]:
    """Parse single root or `source=dir,source2=dir2` multi-source mapping."""
    if "=" not in base_path_spec:
        return base_path_spec, {}
    source_map: dict[str, str] = {}
    default_root: Optional[str] = None
    for part in base_path_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            k_clean = k.strip().lower()
            v_clean = v.strip()
            source_map[k_clean] = v_clean
            if default_root is None:
                default_root = v_clean
        elif default_root is None:
            default_root = part
    return (default_root or ""), source_map


def default_resolution_cache_path(metadata_path: str) -> str:
    abs_p = os.path.abspath(metadata_path)
    return f"{abs_p}.res_cache.json"


def _media_cache_key(source_dataset: str, rel_path: str) -> str:
    src = str(source_dataset or "").strip().lower()
    norm = str(rel_path or "").strip().replace("\\", "/")
    return f"{src}::{norm}"


def probe_media_resolution(media_path: str, is_frame_dir: bool = False) -> tuple[int, int]:
    """
    Probe native `(width, height)` of a video file or frame directory without full pixel decode.
    Returns `(0, 0)` if probing fails.
    """
    if is_frame_dir or os.path.isdir(media_path):
        try:
            for fn in sorted(os.listdir(media_path)):
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    with Image.open(os.path.join(media_path, fn)) as im:
                        w, h = im.size
                    if w > 0 and h > 0:
                        return int(w), int(h)
        except Exception:
            return 0, 0
        return 0, 0

    if not os.path.isfile(media_path):
        return 0, 0

    # 1) OpenCV header read (in-process, ~1-2ms, zero subprocess overhead)
    if _has_cv2():
        try:
            import cv2

            cap = cv2.VideoCapture(media_path)
            if cap.isOpened():
                w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                cap.release()
                if w > 0 and h > 0:
                    return w, h
            else:
                cap.release()
        except Exception:
            pass

    # 2) ffprobe stream header read
    ffprobe_bin = _get_ffprobe_bin()
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "csv=p=0:s=x",
                    media_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=15,
                check=False,
            )
            out = (proc.stdout or "").strip().splitlines()
            if out and "x" in out[0]:
                w_s, h_s = out[0].split("x", 1)
                w, h = int(w_s.strip()), int(h_s.strip())
                if w > 0 and h > 0:
                    return w, h
        except Exception:
            pass

    # 3) decord fallback
    try:
        import decord

        vr = decord.VideoReader(media_path, num_threads=1)
        if len(vr) > 0:
            fr0 = vr[0]
            h, w = int(fr0.shape[0]), int(fr0.shape[1])
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass

    # 4) imageio / ffmpeg single-frame fallback
    try:
        from examples.wanvideo.vfi.video_io import open_ffmpeg_passthrough_reader

        reader = open_ffmpeg_passthrough_reader(media_path)
        try:
            first = next(iter(reader), None)
            if first is not None and getattr(first, "ndim", 0) >= 2:
                h, w = int(first.shape[0]), int(first.shape[1])
                if w > 0 and h > 0:
                    return w, h
        finally:
            reader.close()
    except Exception:
        pass

    return 0, 0


def load_resolution_cache(cache_path: Optional[str]) -> dict[str, tuple[int, int]]:
    if not cache_path or not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}
    entries = raw.get("resolutions", raw) if isinstance(raw, dict) else {}
    if not isinstance(entries, dict):
        return {}
    out: dict[str, tuple[int, int]] = {}
    for k, v in entries.items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            w, h = int(v[0]), int(v[1])
            if w > 0 and h > 0:
                out[str(k)] = (w, h)
    return out


def save_resolution_cache(cache_path: str, resolutions: dict[str, tuple[int, int]]) -> str:
    abs_p = os.path.abspath(cache_path)
    os.makedirs(os.path.dirname(abs_p), exist_ok=True)
    tmp_p = f"{abs_p}.tmp.{os.getpid()}"
    payload = {
        "format_version": 1,
        "num_entries": len(resolutions),
        "resolutions": {k: [int(v[0]), int(v[1])] for k, v in sorted(resolutions.items())},
    }
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp_p, abs_p)
    return abs_p


def probe_entries_native_resolutions(
    video_paths: list[str],
    source_names_per_entry: list[str],
    is_frame_dir_per_entry: list[bool],
    resolve_path_fn: Callable[[int], str],
    existing_widths: Optional[list[int]] = None,
    existing_heights: Optional[list[int]] = None,
    cache_path: Optional[str] = None,
    num_workers: int = 16,
    verbose: bool = True,
) -> tuple[list[int], list[int], dict]:
    """
    Resolve native `(orig_width, orig_height)` for every dataset entry using:
      1) Embedded `orig_width` / `orig_height` (when > 0),
      2) Persistent sidecar `cache_path`,
      3) Parallel deduplicated header probe via `probe_media_resolution`.
    Returns `(widths, heights, stats_dict)`.
    """
    n = len(video_paths)
    widths = [int(existing_widths[i]) if existing_widths is not None else 0 for i in range(n)]
    heights = [int(existing_heights[i]) if existing_heights is not None else 0 for i in range(n)]

    cache = load_resolution_cache(cache_path)
    cache_dirty = False
    hits_embedded = 0
    hits_cache = 0

    unique_missing: dict[str, tuple[int, bool]] = {}
    key_to_indices: dict[str, list[int]] = defaultdict(list)

    for i in range(n):
        if widths[i] > 0 and heights[i] > 0:
            hits_embedded += 1
            continue
        key = _media_cache_key(source_names_per_entry[i], video_paths[i])
        if key in cache:
            widths[i], heights[i] = cache[key]
            hits_cache += 1
        else:
            key_to_indices[key].append(i)
            if key not in unique_missing:
                unique_missing[key] = (i, bool(is_frame_dir_per_entry[i]))

    probed_ok = 0
    probed_fail = 0
    t0 = time.monotonic()

    if unique_missing:
        if verbose:
            print(
                f"[VFI ResProbe] Probing native resolution for {len(unique_missing)} unique media file(s) "
                f"(covering {sum(len(v) for v in key_to_indices.values())} window(s), workers={num_workers})...",
                flush=True,
            )

        def _probe_one(item: tuple[str, tuple[int, bool]]) -> tuple[str, int, int]:
            key, (rep_idx, is_dir) = item
            try:
                resolved_path = resolve_path_fn(rep_idx)
            except Exception:
                return key, 0, 0
            w, h = probe_media_resolution(resolved_path, is_frame_dir=is_dir)
            return key, w, h

        items = list(unique_missing.items())
        workers = max(1, min(int(num_workers), len(items)))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for done_idx, (key, w, h) in enumerate(pool.map(_probe_one, items), start=1):
                    if w > 0 and h > 0:
                        cache[key] = (w, h)
                        cache_dirty = True
                        probed_ok += 1
                        for idx in key_to_indices[key]:
                            widths[idx] = w
                            heights[idx] = h
                    else:
                        probed_fail += 1
                    if verbose and done_idx % 5000 == 0:
                        print(
                            f"[VFI ResProbe] Progress: {done_idx}/{len(items)} unique files "
                            f"({time.monotonic() - t0:.1f}s)...",
                            flush=True,
                        )
        else:
            for key, w, h in (_probe_one(it) for it in items):
                if w > 0 and h > 0:
                    cache[key] = (w, h)
                    cache_dirty = True
                    probed_ok += 1
                    for idx in key_to_indices[key]:
                        widths[idx] = w
                        heights[idx] = h
                else:
                    probed_fail += 1

        if cache_path and cache_dirty:
            save_resolution_cache(cache_path, cache)
            if verbose:
                print(
                    f"[VFI ResProbe] Saved {len(cache)} entries to `{os.path.abspath(cache_path)}` "
                    f"in {time.monotonic() - t0:.1f}s (ok={probed_ok}, failed={probed_fail}).",
                    flush=True,
                )

    stats = {
        "total_entries": n,
        "hits_embedded": hits_embedded,
        "hits_cache": hits_cache,
        "probed_unique_ok": probed_ok,
        "probed_unique_fail": probed_fail,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "cache_path": os.path.abspath(cache_path) if cache_path else None,
    }
    return widths, heights, stats


def classify_native_tier(
    width: int,
    height: int,
    tier_dims: Optional[dict[str, tuple[int, int]]] = None,
) -> str:
    """
    Assign the highest zero-upscale training tier (`orig_h >= target_h and orig_w >= target_w`).
    Defaults match Wan2.2-TI2V-5B 32-aligned buckets:
      - `1080p`: `1056 x 1920`
      - `720p`:  `704 x 1280`
      - `480p`:  `480 x 832` (also fallback floor for smaller clips)
    """
    dims = tier_dims or {
        "1080p": (1056, 1920),
        "720p": (704, 1280),
        "480p": (480, 832),
    }
    ordered = sorted(dims.items(), key=lambda kv: kv[1][0] * kv[1][1], reverse=True)
    w, h = int(width), int(height)
    if w <= 0 or h <= 0:
        return "unknown"
    for name, (th, tw) in ordered:
        if h >= int(th) and w >= int(tw):
            return name
    return ordered[-1][0]


def format_resolution_audit_table(
    source_names: list[str],
    widths: list[int],
    heights: list[int],
    tier_dims: Optional[dict[str, tuple[int, int]]] = None,
) -> str:
    by_src_tier: dict[str, Counter] = defaultdict(Counter)
    by_src_wh: dict[str, Counter] = defaultdict(Counter)
    tot_tier: Counter = Counter()

    for src, w, h in zip(source_names, widths, heights):
        s_label = src or "default"
        tier = classify_native_tier(w, h, tier_dims=tier_dims)
        by_src_tier[s_label][tier] += 1
        tot_tier[tier] += 1
        if w > 0 and h > 0:
            by_src_wh[s_label][f"{w}x{h}"] += 1

    lines = [
        "================ Native Resolution & Zero-Upscale Tier Audit ================",
        f"{'source_dataset':<20} {'total':>8} {'1080p':>8} {'720p':>8} {'480p':>8} {'unk':>6}  top_resolutions",
    ]
    for src in sorted(by_src_tier.keys()):
        c = by_src_tier[src]
        tot = sum(c.values())
        top_wh = ", ".join(f"{k}({v})" for k, v in by_src_wh[src].most_common(3))
        lines.append(
            f"{src:<20} {tot:>8} {c['1080p']:>8} {c['720p']:>8} {c['480p']:>8} {c['unknown']:>6}  {top_wh}"
        )
    grand = sum(tot_tier.values())
    lines.append("-" * 77)
    lines.append(
        f"{'TOTAL':<20} {grand:>8} {tot_tier['1080p']:>8} {tot_tier['720p']:>8} "
        f"{tot_tier['480p']:>8} {tot_tier['unknown']:>6}"
    )
    lines.append("=============================================================================")
    return "\n".join(lines)


def _build_basename_index(root_dir: str) -> dict[str, str]:
    index: dict[str, str] = {}
    if not root_dir or not os.path.isdir(root_dir):
        return index
    for root, _, files in os.walk(root_dir):
        for fn in files:
            if fn.lower().endswith(VIDEO_EXTS):
                index.setdefault(fn, os.path.join(root, fn))
    return index


def enrich_manifest_file(
    metadata_path: str,
    base_path: str,
    output_jsonl: Optional[str] = None,
    in_place: bool = False,
    cache_path: Optional[str] = None,
    num_workers: int = 32,
    video_key: str = "video",
    spatial_divisor: int = 32,
) -> dict:
    abs_meta = os.path.abspath(metadata_path)
    if not os.path.isfile(abs_meta):
        raise FileNotFoundError(f"Manifest not found: `{abs_meta}`.")

    if abs_meta.endswith(".json"):
        with open(abs_meta, "r", encoding="utf-8") as f:
            records = json.load(f)
    elif abs_meta.endswith(".jsonl"):
        records = []
        with open(abs_meta, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    records.append(json.loads(ln))
    else:
        raise ValueError(f"Only `.jsonl` / `.json` manifests are supported, got `{abs_meta}`.")

    default_root, source_map = parse_multi_base_paths(base_path)
    basename_cache: dict[str, dict[str, str]] = {}
    v_cands = (video_key, "path", "video", "video_path", "file_name")

    vpaths: list[str] = []
    sources: list[str] = []
    is_dirs: list[bool] = []
    exist_w: list[int] = []
    exist_h: list[int] = []

    for rec in records:
        vp = ""
        for k in v_cands:
            val = rec.get(k)
            if isinstance(val, str) and val.strip():
                vp = val.strip()
                break
        vpaths.append(vp)
        sources.append(str(rec.get("source_dataset", "")).strip().lower())
        is_dirs.append(str(rec.get("media_type", "video")).strip().lower() == "frame_dir")
        exist_w.append(int(rec.get("orig_width") or 0))
        exist_h.append(int(rec.get("orig_height") or 0))

    def _resolve(idx: int) -> str:
        rel = vpaths[idx]
        if not rel:
            raise FileNotFoundError("Empty media path")
        if os.path.isabs(rel):
            return rel
        src = sources[idx]
        root = source_map.get(src, default_root) if src else default_root
        direct = os.path.join(root, rel)
        if os.path.exists(direct):
            return direct
        if not src and source_map:
            for alt_root in source_map.values():
                cand = os.path.join(alt_root, rel)
                if os.path.exists(cand):
                    return cand
        norm_rel = rel.replace("\\", "/")
        if (not is_dirs[idx]) and ("/" not in norm_rel) and (src in OPENVIDHD_SOURCE_NAMES):
            if root not in basename_cache:
                basename_cache[root] = _build_basename_index(root)
            hit = basename_cache[root].get(os.path.basename(norm_rel))
            if hit:
                return hit
        raise FileNotFoundError(direct)

    eff_cache = cache_path if cache_path is not None else default_resolution_cache_path(abs_meta)
    widths, heights, stats = probe_entries_native_resolutions(
        video_paths=vpaths,
        source_names_per_entry=sources,
        is_frame_dir_per_entry=is_dirs,
        resolve_path_fn=_resolve,
        existing_widths=exist_w,
        existing_heights=exist_h,
        cache_path=eff_cache,
        num_workers=num_workers,
        verbose=True,
    )

    h1080 = (1080 // spatial_divisor) * spatial_divisor
    h720 = (720 // spatial_divisor) * spatial_divisor
    tier_dims = {"1080p": (h1080, 1920), "720p": (h720, 1280), "480p": (480, 832)}
    print(format_resolution_audit_table(sources, widths, heights, tier_dims=tier_dims), flush=True)

    target_out = abs_meta if in_place else (os.path.abspath(output_jsonl) if output_jsonl else None)
    if target_out is not None:
        os.makedirs(os.path.dirname(target_out), exist_ok=True)
        tmp_out = f"{target_out}.tmp.{os.getpid()}"
        for rec, w, h in zip(records, widths, heights):
            rec["orig_width"] = int(w)
            rec["orig_height"] = int(h)
        if target_out.endswith(".json"):
            with open(tmp_out, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
        else:
            with open(tmp_out, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp_out, target_out)
        print(f"[VFI ResProbe] Wrote enriched manifest with `orig_width`/`orig_height` -> `{target_out}`.", flush=True)
        stats["output_manifest"] = target_out

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Header-only native resolution prober & manifest enricher for multi-resolution VFI training."
    )
    parser.add_argument("--metadata_path", type=str, required=True, help="Input curated `.jsonl` / `.json` manifest.")
    parser.add_argument("--dataset_base_path", type=str, required=True, help="Single root or comma-separated `source=dir` mapping.")
    parser.add_argument("--output_jsonl", type=str, default=None, help="Optional output path to write enriched manifest with `orig_width`/`orig_height`.")
    parser.add_argument("--in_place", action="store_true", default=False, help="Overwrite `--metadata_path` atomically with `orig_width`/`orig_height`.")
    parser.add_argument("--cache_path", type=str, default=None, help="Sidecar resolution cache JSON path (defaults to `<metadata_path>.res_cache.json`).")
    parser.add_argument("--num_workers", type=int, default=32, help="Parallel header probe worker threads (default: 32).")
    parser.add_argument("--spatial_divisor", type=int, default=32, help="Spatial divisor for tier audit (`32` for Wan2.2-5B, `16` for Wan2.1-1.3B).")
    args = parser.parse_args()

    enrich_manifest_file(
        metadata_path=args.metadata_path,
        base_path=args.dataset_base_path,
        output_jsonl=args.output_jsonl,
        in_place=args.in_place,
        cache_path=args.cache_path,
        num_workers=args.num_workers,
        spatial_divisor=args.spatial_divisor,
    )


if __name__ == "__main__":
    main()
