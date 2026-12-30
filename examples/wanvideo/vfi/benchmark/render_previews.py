from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.manifest_schema import (
    SPATIAL_PROTOCOLS,
    BenchmarkClipTask,
    BenchmarkManifest,
    enable_offline_environment,
    extract_input_keyframes,
    load_prediction_frames_auto,
    load_task_input_and_gt_frames,
)
from examples.wanvideo.vfi.video_io import write_video_frames_mp4_silent


def save_preview_video(
    frames: list[Image.Image],
    save_path: str,
    fps: float = 30.0,
    quality: int = 7,
) -> str:
    """
    Atomically save RGB PIL frames to an audio-free MP4 preview video without depending on `diffsynth` internals.
    Preserves exact even resolutions (`854x480`, `1920x1080`, etc.) via `macro_block_size=1`.
    """
    return write_video_frames_mp4_silent(frames, save_path, fps=fps, quality=quality)


def build_side_by_side_frames(
    low_fps_frames: list[Image.Image],
    pred_frames: list[Image.Image],
    vfi_stride: int = 4,
    gt_frames: Optional[list[Image.Image]] = None,
) -> list[Image.Image]:
    """
    Horizontally concatenate `[Low-FPS Input (sample-and-hold) | VFI Output | (Optional GT)]`
    matching `examples/wanvideo/vfi/infer_vfi.py:build_side_by_side_frames`.
    """
    n_total = len(pred_frames) if gt_frames is None else min(len(pred_frames), len(gt_frames))
    concat_frames: list[Image.Image] = []
    for t in range(n_total):
        low_idx = min(t // vfi_stride, len(low_fps_frames) - 1)
        panels = [np.asarray(low_fps_frames[low_idx].convert("RGB")), np.asarray(pred_frames[t].convert("RGB"))]
        if gt_frames is not None:
            panels.append(np.asarray(gt_frames[t].convert("RGB")))
        concat_frames.append(Image.fromarray(np.concatenate(panels, axis=1)))
    return concat_frames


def _load_label_font(font_size: int) -> ImageFont.ImageFont:
    candidates = (
        "DejaVuSans-Bold.ttf",
        "DejaVuSans.ttf",
        "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    )
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size=font_size)
        except Exception:
            continue
    return ImageFont.load_default()


def _measure_text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
) -> int:
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        return int(bbox[2] - bbox[0])
    except Exception:
        return len(text) * 8


def _truncate_label_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> str:
    """
    Middle-truncate overly long panel titles so they never overlap the right-aligned frame badge,
    preserving both the model family prefix and experiment/step suffix.
    """
    if max_width <= 0 or not text:
        return ""
    if _measure_text_width(draw, text, font) <= max_width:
        return text

    ellipsis = "..."
    if _measure_text_width(draw, ellipsis, font) > max_width:
        return text[:1]

    for keep in range(len(text) - 1, 1, -1):
        left_n = max(1, (keep * 2) // 5)
        right_n = max(1, keep - left_n)
        cand = f"{text[:left_n]}{ellipsis}{text[-right_n:]}"
        if _measure_text_width(draw, cand, font) <= max_width:
            return cand
    return ellipsis


def _sanitize_filename_token(token: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(token).strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned or "method"


def parse_target_480p_size(meta: dict) -> Optional[tuple[int, int]]:
    """
    Parse `(width, height)` from a `run_meta.json` payload's `target_480p_size` field
    (e.g. `"832x480"` -> `(832, 480)`, `"native"` -> `None`).
    """
    if not isinstance(meta, dict):
        return None
    raw = meta.get("target_480p_size")
    if not raw and isinstance(meta.get("infer_config"), dict):
        raw = meta["infer_config"].get("target_480p_size")
    if not isinstance(raw, str):
        return None
    val = raw.strip().lower()
    if not val or val == "native":
        return None
    m = re.fullmatch(r"(\d+)\s*x\s*(\d+)", val)
    if not m:
        return None
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        return None
    return (w, h)


def _annotate_panel(
    panel: Image.Image,
    title: str,
    badge: Optional[str] = None,
    header_height: int = 34,
    font: Optional[ImageFont.ImageFont] = None,
) -> Image.Image:
    rgb = panel.convert("RGB")
    w, h = rgb.size
    canvas = Image.new("RGB", (w, h + header_height), color=(18, 20, 26))
    canvas.paste(rgb, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    use_font = font or _load_label_font(max(14, int(round(header_height * 0.56))))

    # Subtle divider line between header and frame
    draw.line([(0, header_height - 1), (w, header_height - 1)], fill=(65, 72, 88), width=1)

    badge_w = _measure_text_width(draw, badge, use_font) if badge else 0
    avail_title_w = (w - badge_w - 28) if badge else (w - 20)
    display_title = _truncate_label_to_width(draw, title, use_font, avail_title_w)
    draw.text((10, max(4, (header_height - 18) // 2)), display_title, fill=(242, 245, 250), font=use_font)

    if badge:
        is_key = "KEY" in badge
        badge_color = (90, 210, 140) if is_key else (255, 196, 86)
        draw.text((max(10, w - badge_w - 10), max(4, (header_height - 18) // 2)), badge, fill=badge_color, font=use_font)
    return canvas


def build_comparison_frames(
    panel_specs: list[tuple[str, list[Image.Image]]],
    keyframe_positions: Optional[list[int]] = None,
    layout: str = "row",
    grid_cols: Optional[int] = None,
    add_labels: bool = False,
) -> list[Image.Image]:
    """
    Compose one or more labeled or raw frame streams into a synchronized comparison sequence.
    `panel_specs` is an ordered list of `(label, frames)` with matching frame counts.
    """
    if not panel_specs:
        raise ValueError("`panel_specs` cannot be empty.")
    n_total = min(len(frames) for _, frames in panel_specs)
    if n_total == 0:
        raise ValueError("Panel streams must contain at least 1 frame.")

    # Normalize every panel to the first panel's spatial resolution if needed
    base_w, base_h = panel_specs[0][1][0].size
    num_panels = len(panel_specs)
    key_set = set(keyframe_positions or [])

    if layout == "grid":
        cols = grid_cols if (grid_cols is not None and grid_cols > 0) else int(math.ceil(math.sqrt(num_panels)))
        cols = min(cols, num_panels)
        rows = int(math.ceil(num_panels / float(cols)))
    else:
        cols = num_panels
        rows = 1

    # Keep header height a multiple of 16 (32px at 480p, 64px at 1080p+) to avoid ffmpeg macro_block resizing
    header_h = (16 * max(2, int(round((base_h * 0.07) / 16.0)))) if add_labels else 0
    font = _load_label_font(max(14, int(round(header_h * 0.56)))) if add_labels else None
    tile_h = base_h + header_h
    blank_tile = np.full((tile_h, base_w, 3), 18, dtype=np.uint8)

    composed: list[Image.Image] = []
    for t in range(n_total):
        badge = None
        if add_labels and key_set:
            badge = f"F{t:04d} [{'KEY' if t in key_set else 'INTERP'}]"

        tiles: list[np.ndarray] = []
        for title, stream in panel_specs:
            im = stream[t].convert("RGB")
            if im.size != (base_w, base_h):
                im = im.resize((base_w, base_h), Image.BICUBIC)
            if add_labels:
                im = _annotate_panel(im, title=title, badge=badge, header_height=header_h, font=font)
            tiles.append(np.asarray(im))

        if rows == 1:
            composed.append(Image.fromarray(np.concatenate(tiles, axis=1)))
        else:
            row_arrays: list[np.ndarray] = []
            for r in range(rows):
                row_tiles = tiles[r * cols : (r + 1) * cols]
                while len(row_tiles) < cols:
                    row_tiles.append(blank_tile)
                row_arrays.append(np.concatenate(row_tiles, axis=1))
            composed.append(Image.fromarray(np.concatenate(row_arrays, axis=0)))
    return composed


def _build_low_fps_hold_from_keyframes(
    keyframes: list[Image.Image],
    keyframe_positions: list[int],
    num_frames: int,
) -> list[Image.Image]:
    """Sample-and-hold keyframes over [0..num_frames-1] for arbitrary keyframe positions."""
    out: list[Image.Image] = []
    k_ptr = 0
    for t in range(num_frames):
        while k_ptr + 1 < len(keyframe_positions) and keyframe_positions[k_ptr + 1] <= t:
            k_ptr += 1
        out.append(keyframes[k_ptr])
    return out


def _build_low_fps_hold_frames(
    eval_gt: list[Image.Image],
    keyframe_positions: list[int],
    num_frames: int,
) -> list[Image.Image]:
    """Sample-and-hold keyframes over [0..num_frames-1] for arbitrary keyframe positions."""
    keyframes = extract_input_keyframes(eval_gt, keyframe_positions)
    return _build_low_fps_hold_from_keyframes(keyframes, keyframe_positions, num_frames)


def normalize_method_dir(raw_path: str) -> tuple[str, Optional[str]]:
    """
    Normalize a user-supplied path into `(method_out_dir, inferred_clip_id)`:
      - `.../rife` -> `(.../rife, None)`
      - `.../rife/predictions` or `.../rife/videos` -> `(.../rife, None)`
      - `.../rife/predictions/<clip_id>` -> `(.../rife, <clip_id>)`
    """
    norm = os.path.abspath(raw_path).rstrip("/\\")
    if not os.path.isdir(norm):
        raise FileNotFoundError(f"Directory does not exist: `{norm}`")

    if os.path.isdir(os.path.join(norm, "predictions")) or os.path.isdir(os.path.join(norm, "videos")):
        return norm, None

    base = os.path.basename(norm)
    if base in ("predictions", "videos"):
        return os.path.dirname(norm), None

    # Check if path is inside `<method_dir>/predictions/<clip_id>`
    parts = norm.replace("\\", "/").split("/")
    if "predictions" in parts:
        pred_idx = len(parts) - 1 - parts[::-1].index("predictions")
        if pred_idx > 0 and pred_idx < len(parts) - 1:
            method_dir = os.path.sep.join(parts[:pred_idx])
            if norm.startswith("/") and not method_dir.startswith("/"):
                method_dir = "/" + method_dir
            clip_rel = "/".join(parts[pred_idx + 1 :])
            if os.path.isdir(method_dir):
                return method_dir, clip_rel

    return norm, None


def _read_run_meta(method_dir: str) -> dict:
    meta_path = os.path.join(method_dir, "run_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _resolve_selected_clips(
    all_clips: list[BenchmarkClipTask],
    requested_ids: Optional[list[str]],
    max_clips: Optional[int],
) -> list[BenchmarkClipTask]:
    if not requested_ids:
        return all_clips[:max_clips] if max_clips is not None else all_clips

    flat_reqs: list[str] = []
    for item in requested_ids:
        for tok in item.split(","):
            tok = tok.strip().replace("\\", "/").strip("/")
            if tok:
                flat_reqs.append(tok)

    selected: list[BenchmarkClipTask] = []
    seen: set[str] = set()
    by_exact = {c.clip_id: c for c in all_clips}
    for req in flat_reqs:
        matches: list[BenchmarkClipTask] = []
        if req in by_exact:
            matches = [by_exact[req]]
        else:
            matches = [
                c
                for c in all_clips
                if os.path.basename(c.clip_id) == req or c.clip_id.endswith("/" + req)
            ]
        if not matches:
            avail = [c.clip_id for c in all_clips[:10]]
            raise ValueError(
                f"Clip ID `{req}` not found in manifest (sample available IDs: {avail})."
            )
        for c in matches:
            if c.clip_id not in seen:
                selected.append(c)
                seen.add(c.clip_id)
    return selected[:max_clips] if max_clips is not None else selected


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render side-by-side or multi-method comparison MP4 previews from existing VFI benchmark "
            "`predictions/` folders without re-running model inference."
        )
    )
    parser.add_argument("--manifest", type=str, required=True, help="Path to benchmark manifest JSON.")
    parser.add_argument(
        "--method_dirs",
        type=str,
        nargs="+",
        required=True,
        help=(
            "One or more method output directories (also accepts `.../<method>/predictions` or "
            "`.../<method>/predictions/<clip_id>`)."
        ),
    )
    parser.add_argument(
        "--method_tags",
        type=str,
        nargs="*",
        default=None,
        help="Optional display/filename tags corresponding to `--method_dirs` (defaults to `run_meta.json` or folder name).",
    )
    parser.add_argument(
        "--clip_ids",
        type=str,
        nargs="*",
        default=None,
        help="Specific clip IDs to render (space- or comma-separated; defaults to all clips in manifest).",
    )
    parser.add_argument("--max_clips", type=int, default=None, help="Optional cap on number of clips to render.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help=(
            "Destination directory for MP4 previews. Defaults to `<method_dir>/previews` in single-method mode, "
            "or `<common_parent>/compare_previews` in multi-method mode."
        ),
    )
    parser.add_argument(
        "--spatial_protocol",
        choices=("auto",) + SPATIAL_PROTOCOLS,
        default="auto",
        help="Spatial protocol matching predictions (`auto` reads from `run_meta.json`, fallback `resize_crop_480p`).",
    )
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional explicit playback FPS override (e.g. 15 for slow-motion inspection; overrides `--fps_mode`).",
    )
    parser.add_argument(
        "--fps_mode",
        choices=("auto", "input", "output"),
        default="auto",
        help=(
            "Default preview FPS when `--fps` is omitted: `auto` uses input FPS for `low_fps_input` manifests "
            "(avoids 4x speedup in previews) and GT/output FPS for `gt_subsample` benchmarks; "
            "`input` always matches input FPS; `output` always uses interpolated output FPS."
        ),
    )
    parser.add_argument("--quality", type=int, default=7, help="MP4 encoding quality (1-10, default 7).")
    parser.add_argument("--layout", choices=("row", "grid"), default="row", help="Panel arrangement (`row` or `grid`).")
    parser.add_argument("--grid_cols", type=int, default=None, help="Columns when `--layout grid` (default: auto).")
    parser.add_argument("--no_low_fps", action="store_true", help="Exclude the Low-FPS sample-and-hold input panel.")
    parser.add_argument("--no_gt", action="store_true", help="Exclude the ground-truth (GT) panel.")
    label_grp = parser.add_mutually_exclusive_group()
    label_grp.add_argument(
        "--labels",
        dest="add_labels",
        action="store_true",
        default=None,
        help="Force drawing panel title bars and `[KEY]/[INTERP]` frame badges.",
    )
    label_grp.add_argument(
        "--no_labels",
        dest="add_labels",
        action="store_false",
        help="Disable panel title bars (raw frames only).",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip clips whose preview MP4 already exists.")
    parser.add_argument("--offline", action="store_true", help="Enforce pure-offline environment variables.")
    return parser.parse_args(argv)


def render_previews_from_args(args: argparse.Namespace) -> list[str]:
    if args.offline:
        enable_offline_environment()

    normalized_dirs: list[str] = []
    inferred_clips: list[str] = []
    for raw_d in args.method_dirs:
        m_dir, clip_rel = normalize_method_dir(raw_d)
        normalized_dirs.append(m_dir)
        if clip_rel:
            inferred_clips.append(clip_rel)

    if args.method_tags is not None and len(args.method_tags) != len(normalized_dirs):
        raise ValueError(
            f"`--method_tags` count ({len(args.method_tags)}) must match `--method_dirs` count ({len(normalized_dirs)})."
        )

    metas = [_read_run_meta(d) for d in normalized_dirs]
    method_tags: list[str] = []
    for idx, m_dir in enumerate(normalized_dirs):
        if args.method_tags is not None:
            method_tags.append(args.method_tags[idx])
        else:
            tag = metas[idx].get("method_tag") or os.path.basename(m_dir)
            method_tags.append(str(tag))

    spatial_protocol = args.spatial_protocol
    if spatial_protocol == "auto":
        detected = next((m.get("spatial_protocol") for m in metas if m.get("spatial_protocol") in SPATIAL_PROTOCOLS), None)
        spatial_protocol = detected or "resize_crop_480p"

    is_multi = len(normalized_dirs) > 1
    add_labels = is_multi if args.add_labels is None else bool(args.add_labels)

    if args.output_dir is not None:
        out_dir = os.path.abspath(args.output_dir)
    elif not is_multi:
        out_dir = os.path.join(normalized_dirs[0], "previews")
    else:
        common = os.path.commonpath(normalized_dirs)
        out_dir = os.path.join(common, "compare_previews")
    os.makedirs(out_dir, exist_ok=True)

    manifest = BenchmarkManifest.load(args.manifest)
    req_clips = list(args.clip_ids or []) + inferred_clips
    tasks = _resolve_selected_clips(manifest.clips, req_clips or None, args.max_clips)

    written: list[str] = []
    for idx, task in enumerate(tasks):
        safe_name = task.clip_id.replace("/", "__")
        safe_tag0 = _sanitize_filename_token(method_tags[0])
        fname = f"{safe_name}_{safe_tag0}.mp4" if not is_multi else f"{safe_name}_compare.mp4"
        out_mp4 = os.path.join(out_dir, fname)
        if args.skip_existing and os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 0:
            print(f"[RenderPreviews | {idx + 1}/{len(tasks)}] Skipping existing `{out_mp4}`.")
            written.append(out_mp4)
            continue

        keyframes, eval_gt, clip_out_fps, clip_in_fps = load_task_input_and_gt_frames(
            task,
            spatial_protocol=spatial_protocol,
            target_height=args.height,
            target_width=args.width,
        )

        panel_specs: list[tuple[str, list[Image.Image]]] = []
        if not args.no_low_fps:
            low_hold = _build_low_fps_hold_from_keyframes(keyframes, task.keyframe_positions, task.num_frames)
            panel_specs.append(("Low-FPS", low_hold))

        for m_dir, tag in zip(normalized_dirs, method_tags):
            preds = load_prediction_frames_auto(m_dir, task.clip_id, task.num_frames)
            panel_specs.append((tag, preds))

        if (not args.no_gt) and eval_gt is not None:
            panel_specs.append(("GT", eval_gt))

        cmp_frames = build_comparison_frames(
            panel_specs=panel_specs,
            keyframe_positions=task.keyframe_positions,
            layout=args.layout,
            grid_cols=args.grid_cols,
            add_labels=add_labels,
        )
        fps_mode = str(getattr(args, "fps_mode", "auto") or "auto").lower()
        if args.fps is not None:
            out_fps = float(args.fps)
        elif fps_mode == "input" or (fps_mode == "auto" and not task.has_gt):
            out_fps = float(clip_in_fps)
        else:
            out_fps = float(clip_out_fps)
        save_preview_video(cmp_frames, out_mp4, fps=out_fps, quality=args.quality)
        written.append(out_mp4)
        w, h = cmp_frames[0].size
        print(
            f"[RenderPreviews | {idx + 1}/{len(tasks)}] Saved `{out_mp4}` "
            f"({len(cmp_frames)}f, {w}x{h}, {out_fps:.1f}fps, panels={[p[0] for p in panel_specs]})."
        )

    return written


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    render_previews_from_args(args)


if __name__ == "__main__":
    main()
