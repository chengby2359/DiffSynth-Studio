"""
Unified, zero-PyTorch video frame reading utilities for VFI train / infer / eval / curation.

Why passthrough mode matters:
  `imageio.get_reader(video_path)` invokes `ffmpeg -i <path> -pix_fmt rgb24 -vcodec rawvideo -f image2pipe -`.
  Because FFmpeg's `image2pipe` muxer does not advertise `AVFMT_VARIABLE_FPS`, FFmpeg defaults to CFR
  (`-fps_mode cfr` / `-vsync cfr`) locked to the stream's `tbr` (`r_frame_rate`) and container start time `0.0`.
  On VFR videos, videos where `tbr > avg_frame_rate` (e.g. 6/15/24fps content inside a 25/30/60 tbr container),
  videos with dropped packets / PTS jitter, MKV/WebM with `1k tbn`, or MP4s whose video stream starts later
  than the audio track (`start > 0`), FFmpeg silently duplicates frames to pad CFR slots.

  Passing `-fps_mode passthrough` (FFmpeg >= 5.1, including 8.x/9.x where `-vsync` was removed) or
  `-vsync 0` (older FFmpeg < 5.1) disables CFR frame duplication/dropping and delivers exact 1:1 decoded
  bitstream frames—matching `decord.VideoReader` while preserving FFmpeg's codec coverage, auto-rotation,
  and process isolation.
"""

from __future__ import annotations

import functools
import math
import os
import re
import subprocess
from typing import Optional

import numpy as np
from PIL import Image

# Avoid `preexec_fn=os.setpgrp` inside imageio-ffmpeg (`fork()` inside multi-threaded CUDA/dist
# processes can deadlock on Linux; setting this env var lets Python 3.12 use safe `posix_spawn`).
os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")


def _probe_ffmpeg_help(ffmpeg_exe: str, help_level: str) -> str:
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-h", help_level],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.stdout or ""
    except Exception:
        return ""


@functools.lru_cache(maxsize=4)
def _detect_passthrough_params_for_exe(ffmpeg_exe: str) -> tuple[str, ...]:
    """
    Detect the exact FFmpeg CLI option to disable CFR frame duplication for `ffmpeg_exe`:
      - FFmpeg >= 5.1 (and 8.x/9.x where `-vsync` was removed): `("-fps_mode", "passthrough")`
      - Older FFmpeg (< 5.1, e.g. 4.2.2): `("-vsync", "0")`
    """
    for level in ("long", "full"):
        help_txt = _probe_ffmpeg_help(ffmpeg_exe, level)
        if not help_txt:
            continue
        if re.search(r"(?:^|\s)-fps_mode\b", help_txt):
            return ("-fps_mode", "passthrough")
        if re.search(r"(?:^|\s)-vsync\b", help_txt):
            return ("-vsync", "0")
    return ()


def get_ffmpeg_passthrough_output_params() -> tuple[str, ...]:
    """
    Return cached FFmpeg `output_params` that enforce 1:1 passthrough frame decoding
    (zero CFR frame duplication or dropping) for the active `imageio-ffmpeg` binary.
    """
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ()
    return _detect_passthrough_params_for_exe(ffmpeg_exe)


def open_ffmpeg_passthrough_reader(
    video_path: str,
    output_params: Optional[list[str]] = None,
):
    """
    Open an `imageio` FFMPEG reader configured with passthrough frame timing so FFmpeg never
    duplicates or drops frames to force CFR output.
    """
    import imageio

    eff_params = list(get_ffmpeg_passthrough_output_params())
    if output_params:
        eff_params.extend(output_params)

    kwargs = {}
    if eff_params:
        kwargs["output_params"] = eff_params
    return imageio.get_reader(video_path, format="FFMPEG", **kwargs)


def resolve_video_fps(
    meta: dict,
    default_fps: float = 16.0,
    num_frames: Optional[int] = None,
    reached_eof: bool = False,
) -> float:
    """
    Safely resolve a positive, finite FPS value from `imageio` metadata.
    Unlike `float(meta.get("fps", default_fps))`, this handles `meta["fps"] == 0` (common on
    pure-VFR / WebM / MKV containers) by falling back to `num_frames / duration` when EOF was
    reached, and finally `default_fps`.
    """
    raw_fps = meta.get("fps")
    try:
        fps_val = float(raw_fps)
    except (TypeError, ValueError):
        fps_val = 0.0
    if math.isfinite(fps_val) and fps_val > 0.0:
        return fps_val

    if reached_eof and num_frames is not None and num_frames > 0:
        try:
            dur = float(meta.get("duration", 0.0))
        except (TypeError, ValueError):
            dur = 0.0
        if math.isfinite(dur) and dur > 0.0:
            est_fps = float(num_frames) / dur
            if 0.1 <= est_fps <= 1000.0:
                return est_fps

    return float(default_fps)


def count_video_frames_passthrough(video_path: str) -> int:
    """
    Count exact decoded bitstream frames using `imageio_ffmpeg.count_frames_and_secs`
    (which pipes to FFmpeg's VFR-native `null` muxer and matches passthrough decode 1:1).
    """
    import imageio_ffmpeg

    nframes, _ = imageio_ffmpeg.count_frames_and_secs(video_path)
    return int(nframes)


def read_video_frames_passthrough(
    video_path: str,
    max_frames: Optional[int] = None,
    default_fps: float = 16.0,
) -> tuple[list[Image.Image], float]:
    """
    Sequentially decode RGB PIL frames from `video_path` in 1:1 passthrough mode (no CFR
    frame duplication/dropping), stopping after `max_frames` if specified.
    Returns `(frames, fps)`.
    """
    reader = open_ffmpeg_passthrough_reader(video_path)
    try:
        meta = reader.get_meta_data()
        if max_frames is not None and max_frames <= 0:
            return [], resolve_video_fps(meta, default_fps=default_fps)
        frames: list[Image.Image] = []
        reached_eof = True
        for raw in reader:
            frames.append(Image.fromarray(raw).convert("RGB"))
            if max_frames is not None and len(frames) >= max_frames:
                reached_eof = False
                break
        fps = resolve_video_fps(
            meta,
            default_fps=default_fps,
            num_frames=len(frames),
            reached_eof=reached_eof,
        )
        return frames, fps
    finally:
        reader.close()


def read_video_indices_passthrough(
    video_path: str,
    frame_indices: list[int],
    default_fps: float = 30.0,
) -> tuple[list[Image.Image], float]:
    """
    Decode exact 0-based bitstream frame indices from `video_path` via a single sequential
    passthrough scan (avoiding both FFmpeg CFR duplication and `imageio` timestamp-based
    `get_data(idx)` seeking errors on VFR/offset videos).
    Returns `(frames_aligned_to_frame_indices, fps)`.
    """
    if not frame_indices:
        return [], float(default_fps)
    if min(frame_indices) < 0:
        raise ValueError(f"Negative frame index requested: {min(frame_indices)}.")

    wanted = set(frame_indices)
    max_needed = max(wanted)
    loaded_by_idx: dict[int, Image.Image] = {}

    reader = open_ffmpeg_passthrough_reader(video_path)
    try:
        meta = reader.get_meta_data()
        reached_eof = True
        decoded_count = 0
        for idx, raw in enumerate(reader):
            decoded_count = idx + 1
            if idx in wanted:
                loaded_by_idx[idx] = Image.fromarray(raw).convert("RGB")
            if idx >= max_needed:
                reached_eof = False
                break
        fps = resolve_video_fps(
            meta,
            default_fps=default_fps,
            num_frames=decoded_count,
            reached_eof=reached_eof,
        )
    finally:
        reader.close()

    missing = [idx for idx in frame_indices if idx not in loaded_by_idx]
    if missing:
        raise ValueError(
            f"Video `{video_path}` ended early during passthrough decode; missing frame indices {missing[:5]}."
        )
    return [loaded_by_idx[idx] for idx in frame_indices], fps


def probe_video_min_frames_passthrough(
    video_path: str,
    required_frames: int,
    default_fps: float = 24.0,
) -> tuple[bool, float]:
    """
    Check whether `video_path` contains at least `required_frames` real decoded frames
    (without CFR frame duplication). Returns `(has_enough_frames, fps)`.
    """
    reader = None
    try:
        reader = open_ffmpeg_passthrough_reader(video_path)
        meta = reader.get_meta_data()
        count = 0
        reached_eof = True
        for _ in reader:
            count += 1
            if count >= required_frames:
                reached_eof = False
                break
        fps = resolve_video_fps(
            meta,
            default_fps=default_fps,
            num_frames=count,
            reached_eof=reached_eof,
        )
        return (count >= required_frames), fps
    except Exception:
        return False, 0.0
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


def probe_video_info_passthrough(
    video_path: str,
    max_probe_frames: Optional[int] = None,
    default_fps: float = 16.0,
) -> dict:
    """
    Probe bitstream frame count, FPS, and spatial dimensions `(width, height)` in 1:1 passthrough
    mode (ignoring audio tracks and disabling FFmpeg CFR frame duplication).

    - When `max_probe_frames` is a positive int (e.g. `17` for first-window manifests), decoding
      stops immediately once `max_probe_frames` frames are observed.
    - When `max_probe_frames` is `None` (full-video mode), decodes only the first frame for exact
      `(width, height)` and counts all bitstream frames via FFmpeg's fast `null` muxer.
    """
    reader = None
    try:
        reader = open_ffmpeg_passthrough_reader(video_path)
        meta = reader.get_meta_data()

        if max_probe_frames is not None and int(max_probe_frames) > 0:
            limit = int(max_probe_frames)
            count = 0
            width = 0
            height = 0
            reached_eof = True
            for raw in reader:
                if count == 0:
                    height, width = int(raw.shape[0]), int(raw.shape[1])
                count += 1
                if count >= limit:
                    reached_eof = False
                    break
            fps = resolve_video_fps(
                meta,
                default_fps=default_fps,
                num_frames=count,
                reached_eof=reached_eof,
            )
            return {
                "ok": count > 0,
                "num_frames": int(count),
                "reached_eof": bool(reached_eof),
                "fps": float(fps),
                "width": int(width),
                "height": int(height),
            }

        # Full-video probe: read 1 frame for exact decoded dimensions, then fast null-muxer count
        first_frame = None
        for raw in reader:
            first_frame = raw
            break
        if first_frame is None:
            return {
                "ok": False,
                "num_frames": 0,
                "reached_eof": True,
                "fps": 0.0,
                "width": 0,
                "height": 0,
            }
        height, width = int(first_frame.shape[0]), int(first_frame.shape[1])
        reader.close()
        reader = None

        try:
            total_frames = count_video_frames_passthrough(video_path)
        except Exception:
            # Fallback to sequential passthrough count if `count_frames_and_secs` fails
            reader = open_ffmpeg_passthrough_reader(video_path)
            total_frames = 0
            for _ in reader:
                total_frames += 1

        fps = resolve_video_fps(
            meta,
            default_fps=default_fps,
            num_frames=total_frames,
            reached_eof=True,
        )
        return {
            "ok": total_frames > 0,
            "num_frames": int(total_frames),
            "reached_eof": True,
            "fps": float(fps),
            "width": int(width),
            "height": int(height),
        }
    except Exception:
        return {
            "ok": False,
            "num_frames": 0,
            "reached_eof": False,
            "fps": 0.0,
            "width": 0,
            "height": 0,
        }
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


def write_video_frames_mp4_silent(
    frames: list[Image.Image],
    save_path: str,
    fps: float = 30.0,
    quality: int = 7,
) -> str:
    """
    Atomically write RGB PIL frames to a video-only MP4 file (strictly NO audio track).
    Uses `macro_block_size=1` for even dimensions so resolutions like `1920x1080` and `854x480`
    are preserved bit-exact instead of being silently resized to multiples of 16 by imageio-ffmpeg.
    Falls back to `cv2.VideoWriter` if `imageio` is unavailable in an isolated external env.
    """
    if not frames:
        raise ValueError("Cannot write MP4 video from an empty frame list.")
    abs_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    fps_val = float(fps) if (fps is not None and math.isfinite(float(fps))) else 30.0
    safe_fps = max(fps_val, 0.5)

    w, h = frames[0].size
    root, ext = os.path.splitext(abs_path)
    tmp_path = f"{root}.tmp.{os.getpid()}{ext or '.mp4'}"

    try:
        import imageio

        macro_block = 1 if (w % 2 == 0 and h % 2 == 0) else 2
        writer = None
        try:
            try:
                writer = imageio.get_writer(
                    tmp_path,
                    fps=safe_fps,
                    quality=int(quality),
                    macro_block_size=macro_block,
                    output_params=["-an"],
                )
            except TypeError:
                writer = imageio.get_writer(
                    tmp_path,
                    fps=safe_fps,
                    quality=int(quality),
                    macro_block_size=macro_block,
                )
            for frame in frames:
                writer.append_data(np.asarray(frame.convert("RGB")))
            writer.close()
            writer = None
            if not (os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 0):
                raise RuntimeError(f"FFmpeg produced an empty video file at `{tmp_path}`.")
            os.replace(tmp_path, abs_path)
            return abs_path
        except BaseException:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
    except ImportError as imageio_err:
        try:
            import cv2
        except ImportError:
            raise imageio_err

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(tmp_path, fourcc, safe_fps, (w, h))
        if not vw.isOpened():
            raise RuntimeError(f"Failed to open OpenCV VideoWriter for `{abs_path}`.") from imageio_err
        try:
            for frame in frames:
                rgb = np.asarray(frame.convert("RGB"))
                vw.write(rgb[:, :, ::-1])
            vw.release()
            vw = None
            if not (os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 0):
                raise RuntimeError(f"OpenCV produced an empty video file at `{tmp_path}`.")
            os.replace(tmp_path, abs_path)
            return abs_path
        except BaseException:
            if vw is not None:
                try:
                    vw.release()
                except Exception:
                    pass
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise


def count_consecutive_near_duplicate_frames(
    frames: list[Image.Image],
    mae_threshold: float = 0.5,
    spatial_subsample: int = 8,
) -> int:
    """
    Fast (<1 ms) diagnostic check counting adjacent frame pairs with mean absolute pixel
    difference <= `mae_threshold` (0..255 scale). Used to distinguish physically encoded
    source duplicates (e.g. 3:2 pulldown / CFR-upsampled source files) from reader bugs.
    """
    if len(frames) < 2:
        return 0
    step = max(1, int(spatial_subsample))
    dup_pairs = 0
    prev = np.asarray(frames[0])[::step, ::step].astype(np.int16)
    for idx in range(1, len(frames)):
        cur = np.asarray(frames[idx])[::step, ::step].astype(np.int16)
        if cur.shape == prev.shape and float(np.abs(cur - prev).mean()) <= mae_threshold:
            dup_pairs += 1
        prev = cur
    return dup_pairs
