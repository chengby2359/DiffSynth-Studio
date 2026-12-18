"""
Stream-prepare BVI-HFR (`Source_Sequences_120Hz.zip`, raw 8-bit 1080p 120fps `.yuv`)
and BVI-VFI (`bvi_vfi_1080p_120hz_gt.zip`, 1080p 120fps lossless `.mp4`) into fast-seeking,
near-lossless short-GOP `yuv420p` `.mp4` corpora ready for `ingest_external_datasets.py`.

Key features:
  - Streams raw `.yuv` entries directly from `.zip` -> `ffmpeg -f rawvideo -i pipe:0` without
    writing ~82 GB of uncompressed `.yuv` files to disk, safely handling spaces in zip paths
    (e.g. `Source Sequences - 120 Hz/bobblehead-120fps-360-1920x1080.yuv`).
  - Validates exact byte-size divisibility (`file_size % frame_bytes == 0`) before encoding
    to guard against resolution or bit-depth mismatches.
  - Deduplicates BVI-VFI against BVI-HFR by canonical scene name (default ON): BVI-VFI's 36
    120Hz sequences include 5-second clips of all 22 BVI-HFR sequences; keeping the full 10s
    (1,200-frame) BVI-HFR sequences and retaining only the ~14 unique non-BVI-HFR BVI-VFI
    sequences eliminates cross-corpus duplicate inflation in the HFR training pool.
  - Atomic temp-file writes + resume-safe skipping of existing non-empty `.mp4` outputs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Optional
import zipfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.video_io import _detect_passthrough_params_for_exe

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")
YUV_EXTS = (".yuv",)

# Cut trailing technical metadata tags (`-120fps-...`, `_1920x1080_...`, `_GT`, etc.)
_BVI_META_CUT_RE = re.compile(
    r"[-_](?:"
    r"\d{2,5}x\d{2,5}"
    r"|\d+(?:\.\d+)?(?:fps|hz)"
    r"|(?:2160|1080|720|540)p"
    r"|gt"
    r"|(?:8|10|12)bit"
    r"|yuv\d+p\w*"
    r"|420|422|444"
    r")(?=$|[-_])",
    flags=re.IGNORECASE,
)
_RES_RE = re.compile(r"(?<![0-9])(\d{2,5})x(\d{2,5})(?![0-9])", flags=re.IGNORECASE)
_FPS_RE = re.compile(r"(?<![0-9])(\d+(?:\.\d+)?)\s*(?:fps|hz)(?![a-z0-9])", flags=re.IGNORECASE)
_BIT10_RE = re.compile(r"(?:^|[-_])(?:10bit|yuv420p10le|p10le)(?=$|[-_])", flags=re.IGNORECASE)

# Frame byte multipliers (numerator, denominator) relative to `width * height`
_PIX_FMT_BPP_RATIO: dict[str, tuple[int, int]] = {
    "yuv420p": (3, 2),
    "yuv420p10le": (3, 1),
    "yuv422p": (2, 1),
    "yuv422p10le": (4, 1),
    "yuv444p": (3, 1),
    "yuv444p10le": (6, 1),
}


@dataclass(frozen=True)
class SourceMediaItem:
    """A single `.yuv` or video entry discovered inside either a `.zip` archive or directory."""

    kind: str  # "yuv" | "video"
    basename: str
    canonical_scene: str
    out_filename: str
    file_size: int
    zip_path: Optional[str] = None
    zip_member: Optional[str] = None
    abs_path: Optional[str] = None


def canonicalize_bvi_scene_name(path_or_name: str) -> str:
    """
    Extract a normalized cross-corpus scene key so BVI-HFR and BVI-VFI filenames match reliably:
      - `Source Sequences - 120 Hz/bobblehead-120fps-360-1920x1080.yuv` -> `bobblehead`
      - `bobblehead_1920x1080_120fps_GT.mp4` -> `bobblehead`
      - `catch_track-120fps-360-1920x1080.yuv` & `catch_track_1920x1080_120fps_GT.mp4` -> `catchtrack`
      - `1runner_1920x1080_120fps_GT.mp4` -> `1runner`
    """
    base = os.path.basename(path_or_name.replace("\\", "/"))
    stem = os.path.splitext(base)[0]
    m = _BVI_META_CUT_RE.search(stem)
    scene = stem[: m.start()] if m else stem
    norm = re.sub(r"[^a-z0-9]+", "", scene.lower())
    return norm or re.sub(r"[^a-z0-9]+", "", stem.lower())


def parse_yuv_spec_from_name(
    filename: str,
    default_width: int = 1920,
    default_height: int = 1080,
    default_fps: float = 120.0,
    default_pix_fmt: str = "yuv420p",
) -> tuple[int, int, float, str]:
    """
    Infer `(width, height, fps, pix_fmt)` from a raw `.yuv` filename such as
    `bobblehead-120fps-360-1920x1080.yuv`, falling back to defaults when omitted.
    """
    stem = os.path.splitext(os.path.basename(filename.replace("\\", "/")))[0]
    m_res = _RES_RE.search(stem)
    width = int(m_res.group(1)) if m_res else int(default_width)
    height = int(m_res.group(2)) if m_res else int(default_height)

    m_fps = _FPS_RE.search(stem)
    fps = float(m_fps.group(1)) if m_fps else float(default_fps)

    pix_fmt = default_pix_fmt
    if _BIT10_RE.search(stem):
        pix_fmt = "yuv420p10le"
    return width, height, fps, pix_fmt


def compute_yuv_frame_bytes(width: int, height: int, pix_fmt: str) -> int:
    pf = pix_fmt.strip().lower()
    if pf not in _PIX_FMT_BPP_RATIO:
        raise ValueError(
            f"Unsupported `--yuv_pix_fmt` `{pix_fmt}`. Supported: {sorted(_PIX_FMT_BPP_RATIO.keys())}."
        )
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid YUV dimensions: {width}x{height}.")
    if pf.startswith("yuv420") and (width % 2 != 0 or height % 2 != 0):
        raise ValueError(f"`{pf}` requires even width and height, got {width}x{height}.")
    if pf.startswith("yuv422") and (width % 2 != 0):
        raise ValueError(f"`{pf}` requires even width, got {width}x{height}.")
    num, den = _PIX_FMT_BPP_RATIO[pf]
    return (width * height * num) // den


def _is_ignored_entry(rel_or_member: str) -> bool:
    norm = rel_or_member.replace("\\", "/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return True
    if any(p == "__MACOSX" for p in parts):
        return True
    if parts[-1].startswith("._"):
        return True
    return False


def discover_bvi_source_items(raw_path: str) -> list[SourceMediaItem]:
    """
    Discover `.yuv` and video files from either a `.zip` archive or an extracted directory.
    Skips macOS metadata (`__MACOSX/`, `._*`) and fails fast on output filename collisions.
    """
    abs_raw = os.path.abspath(raw_path)
    items: list[SourceMediaItem] = []

    if os.path.isfile(abs_raw) and abs_raw.lower().endswith(".zip"):
        with zipfile.ZipFile(abs_raw, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir() or _is_ignored_entry(info.filename):
                    continue
                base = os.path.basename(info.filename.replace("\\", "/"))
                ext = os.path.splitext(base)[1].lower()
                if ext in YUV_EXTS:
                    kind = "yuv"
                    out_fn = os.path.splitext(base)[0] + ".mp4"
                elif ext in VIDEO_EXTS:
                    kind = "video"
                    out_fn = os.path.splitext(base)[0] + ".mp4"
                else:
                    continue
                items.append(
                    SourceMediaItem(
                        kind=kind,
                        basename=base,
                        canonical_scene=canonicalize_bvi_scene_name(base),
                        out_filename=out_fn,
                        file_size=int(info.file_size),
                        zip_path=abs_raw,
                        zip_member=info.filename,
                    )
                )
    elif os.path.isdir(abs_raw):
        for cur_root, dirs, files in os.walk(abs_raw):
            dirs[:] = sorted(d for d in dirs if d != "__MACOSX")
            for fn in sorted(files):
                if _is_ignored_entry(fn):
                    continue
                ext = os.path.splitext(fn)[1].lower()
                if ext in YUV_EXTS:
                    kind = "yuv"
                    out_fn = os.path.splitext(fn)[0] + ".mp4"
                elif ext in VIDEO_EXTS:
                    kind = "video"
                    out_fn = os.path.splitext(fn)[0] + ".mp4"
                else:
                    continue
                abs_f = os.path.join(cur_root, fn)
                items.append(
                    SourceMediaItem(
                        kind=kind,
                        basename=fn,
                        canonical_scene=canonicalize_bvi_scene_name(fn),
                        out_filename=out_fn,
                        file_size=int(os.path.getsize(abs_f)),
                        abs_path=abs_f,
                    )
                )
    else:
        raise FileNotFoundError(
            f"Raw BVI source must be an existing `.zip` archive or directory, got: `{abs_raw}`."
        )

    seen_out: dict[str, str] = {}
    for it in items:
        src_desc = it.zip_member or it.abs_path or it.basename
        if it.out_filename in seen_out:
            raise ValueError(
                f"Output filename collision `{it.out_filename}` inside `{abs_raw}`: "
                f"`{seen_out[it.out_filename]}` vs `{src_desc}`."
            )
        seen_out[it.out_filename] = src_desc
    return items


def resolve_ffmpeg_executable(ffmpeg_override: Optional[str] = None) -> str:
    if ffmpeg_override:
        if os.path.isfile(ffmpeg_override):
            return ffmpeg_override
        found = shutil.which(ffmpeg_override)
        if found:
            return found
        raise FileNotFoundError(f"Specified `--ffmpeg` executable not found: `{ffmpeg_override}`.")
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    raise FileNotFoundError("Could not locate `ffmpeg` in PATH or via `imageio-ffmpeg`.")


def _drain_stream(stream, sink: list[bytes]) -> None:
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            sink.append(chunk)
    except Exception:
        pass


def _transcode_yuv_item(
    item: SourceMediaItem,
    out_path: str,
    ffmpeg_exe: str,
    default_width: int,
    default_height: int,
    default_fps: float,
    default_pix_fmt: str,
    crf: int,
    gop: int,
    preset: str,
    ffmpeg_threads: int,
) -> dict:
    width, height, fps, pix_fmt = parse_yuv_spec_from_name(
        item.basename,
        default_width=default_width,
        default_height=default_height,
        default_fps=default_fps,
        default_pix_fmt=default_pix_fmt,
    )
    frame_bytes = compute_yuv_frame_bytes(width, height, pix_fmt)
    if item.file_size <= 0 or item.file_size % frame_bytes != 0:
        raise ValueError(
            f"Raw YUV size mismatch for `{item.basename}`: file_size={item.file_size} is not divisible by "
            f"frame_bytes={frame_bytes} ({width}x{height}, pix_fmt={pix_fmt}). "
            "Check `--yuv_pix_fmt` (e.g. `yuv420p` vs `yuv420p10le`) or filename dimensions."
        )
    expected_frames = item.file_size // frame_bytes

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fps_str = f"{fps:g}"
    tmp_out = f"{out_path}.tmp.{os.getpid()}.{threading.get_ident()}.mp4"
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-s",
        f"{width}x{height}",
        "-r",
        fps_str,
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(int(gop)),
        "-movflags",
        "+faststart",
        "-an",
    ]
    if ffmpeg_threads > 0:
        cmd.extend(["-threads", str(int(ffmpeg_threads))])
    cmd.append(tmp_out)

    stderr_chunks: list[bytes] = []
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    err_thread = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_chunks), daemon=True)
    err_thread.start()

    try:
        assert proc.stdin is not None
        if item.zip_path is not None and item.zip_member is not None:
            with zipfile.ZipFile(item.zip_path, "r") as zf:
                with zf.open(item.zip_member, "r") as src:
                    shutil.copyfileobj(src, proc.stdin, length=4 * 1024 * 1024)
        elif item.abs_path is not None:
            with open(item.abs_path, "rb") as src:
                shutil.copyfileobj(src, proc.stdin, length=4 * 1024 * 1024)
        else:
            raise ValueError(f"SourceMediaItem has neither zip_path nor abs_path: {item}")
        proc.stdin.close()
        rc = proc.wait()
        err_thread.join(timeout=5.0)
        if rc != 0:
            err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed (rc={rc}) encoding `{item.basename}`: {err_msg}")
        if not os.path.isfile(tmp_out) or os.path.getsize(tmp_out) == 0:
            raise RuntimeError(f"ffmpeg produced empty output for `{item.basename}`.")
        os.replace(tmp_out, out_path)
    except Exception:
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        err_thread.join(timeout=2.0)
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass
        raise

    return {
        "out_file": os.path.basename(out_path),
        "canonical_scene": item.canonical_scene,
        "kind": "yuv",
        "width": width,
        "height": height,
        "fps": fps,
        "pix_fmt": pix_fmt,
        "expected_frames": expected_frames,
        "output_bytes": int(os.path.getsize(out_path)),
    }


def _transcode_video_item(
    item: SourceMediaItem,
    out_path: str,
    ffmpeg_exe: str,
    passthrough_params: tuple[str, ...],
    crf: int,
    gop: int,
    preset: str,
    ffmpeg_threads: int,
    copy_mp4: bool = False,
) -> dict:
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_out = f"{out_path}.tmp.{os.getpid()}.{threading.get_ident()}.mp4"
    tmp_in: Optional[str] = None

    try:
        if item.zip_path is not None and item.zip_member is not None:
            if copy_mp4 and item.basename.lower().endswith(".mp4"):
                with zipfile.ZipFile(item.zip_path, "r") as zf:
                    with zf.open(item.zip_member, "r") as src, open(tmp_out, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                os.replace(tmp_out, out_path)
                return {
                    "out_file": os.path.basename(out_path),
                    "canonical_scene": item.canonical_scene,
                    "kind": "video_copied",
                    "output_bytes": int(os.path.getsize(out_path)),
                }

            ext = os.path.splitext(item.basename)[1] or ".mp4"
            fd, tmp_in = tempfile.mkstemp(prefix=".bvi_in_", suffix=ext, dir=out_dir)
            os.close(fd)
            with zipfile.ZipFile(item.zip_path, "r") as zf:
                with zf.open(item.zip_member, "r") as src, open(tmp_in, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            in_path = tmp_in
        elif item.abs_path is not None:
            if copy_mp4 and item.basename.lower().endswith(".mp4"):
                shutil.copyfile(item.abs_path, tmp_out)
                os.replace(tmp_out, out_path)
                return {
                    "out_file": os.path.basename(out_path),
                    "canonical_scene": item.canonical_scene,
                    "kind": "video_copied",
                    "output_bytes": int(os.path.getsize(out_path)),
                }
            in_path = item.abs_path
        else:
            raise ValueError(f"SourceMediaItem has neither zip_path nor abs_path: {item}")

        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            in_path,
            *passthrough_params,
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(int(gop)),
            "-movflags",
            "+faststart",
            "-an",
        ]
        if ffmpeg_threads > 0:
            cmd.extend(["-threads", str(int(ffmpeg_threads))])
        cmd.append(tmp_out)

        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed (rc={proc.returncode}) transcoding `{item.basename}`: {(proc.stderr or '').strip()}"
            )
        if not os.path.isfile(tmp_out) or os.path.getsize(tmp_out) == 0:
            raise RuntimeError(f"ffmpeg produced empty output for `{item.basename}`.")
        os.replace(tmp_out, out_path)
    except Exception:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass
        raise
    finally:
        if tmp_in and os.path.exists(tmp_in):
            try:
                os.remove(tmp_in)
            except OSError:
                pass

    return {
        "out_file": os.path.basename(out_path),
        "canonical_scene": item.canonical_scene,
        "kind": "video_transcoded",
        "output_bytes": int(os.path.getsize(out_path)),
    }


def _collect_existing_canonical_scenes(out_dir: Optional[str]) -> set[str]:
    scenes: set[str] = set()
    if not out_dir or not os.path.isdir(out_dir):
        return scenes
    for fn in os.listdir(out_dir):
        if _is_ignored_entry(fn):
            continue
        if os.path.splitext(fn)[1].lower() in VIDEO_EXTS:
            fp = os.path.join(out_dir, fn)
            if os.path.isfile(fp) and os.path.getsize(fp) > 0:
                scenes.add(canonicalize_bvi_scene_name(fn))
    return scenes


def _process_corpus(
    corpus_name: str,
    items: list[SourceMediaItem],
    out_dir: str,
    ffmpeg_exe: str,
    passthrough_params: tuple[str, ...],
    default_width: int,
    default_height: int,
    default_fps: float,
    default_pix_fmt: str,
    crf: int,
    gop: int,
    preset: str,
    jobs: int,
    ffmpeg_threads: int,
    copy_mp4: bool,
    exclude_canonical_scenes: Optional[set[str]] = None,
) -> dict:
    excluded_set = exclude_canonical_scenes or set()

    pending: list[tuple[SourceMediaItem, str]] = []
    skipped_existing: list[str] = []
    skipped_overlap: list[str] = []
    stale_overlap_on_disk: list[str] = []

    for it in items:
        out_path = os.path.join(out_dir, it.out_filename)
        if it.canonical_scene in excluded_set:
            skipped_overlap.append(f"{it.basename} (scene={it.canonical_scene})")
            if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
                stale_overlap_on_disk.append(out_path)
            continue
        if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            skipped_existing.append(it.out_filename)
            continue
        pending.append((it, out_path))

    if pending or skipped_existing:
        os.makedirs(out_dir, exist_ok=True)

    if stale_overlap_on_disk:
        print(
            f"[Prep {corpus_name}][WARN] Found {len(stale_overlap_on_disk)} pre-existing overlapping file(s) "
            f"already in `{out_dir}` (not deleted automatically; remove them if you want strict dedup): "
            f"{stale_overlap_on_disk[:5]}",
            flush=True,
        )

    print(
        f"[Prep {corpus_name}] Discovered={len(items)} | to_convert={len(pending)} | "
        f"skipped_existing={len(skipped_existing)} | skipped_overlap_with_hfr={len(skipped_overlap)} "
        f"-> `{out_dir}` (jobs={jobs}, crf={crf}, gop={gop})",
        flush=True,
    )

    converted: list[dict] = []
    if pending:
        def _run_one(pair: tuple[SourceMediaItem, str]) -> dict:
            it, dst = pair
            if it.kind == "yuv":
                return _transcode_yuv_item(
                    item=it,
                    out_path=dst,
                    ffmpeg_exe=ffmpeg_exe,
                    default_width=default_width,
                    default_height=default_height,
                    default_fps=default_fps,
                    default_pix_fmt=default_pix_fmt,
                    crf=crf,
                    gop=gop,
                    preset=preset,
                    ffmpeg_threads=ffmpeg_threads,
                )
            return _transcode_video_item(
                item=it,
                out_path=dst,
                ffmpeg_exe=ffmpeg_exe,
                passthrough_params=passthrough_params,
                crf=crf,
                gop=gop,
                preset=preset,
                ffmpeg_threads=ffmpeg_threads,
                copy_mp4=copy_mp4,
            )

        max_workers = max(1, min(int(jobs), len(pending)))
        if max_workers == 1:
            for idx, pair in enumerate(pending, start=1):
                res = _run_one(pair)
                converted.append(res)
                print(
                    f"  [{corpus_name} {idx}/{len(pending)}] {res['out_file']} "
                    f"({res['output_bytes'] / (1024 * 1024):.1f} MB)",
                    flush=True,
                )
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {pool.submit(_run_one, pair): pair[0] for pair in pending}
                done_cnt = 0
                for fut in as_completed(fut_map):
                    res = fut.result()
                    converted.append(res)
                    done_cnt += 1
                    print(
                        f"  [{corpus_name} {done_cnt}/{len(pending)}] {res['out_file']} "
                        f"({res['output_bytes'] / (1024 * 1024):.1f} MB)",
                        flush=True,
                    )

    converted.sort(key=lambda d: d["out_file"])
    ready_files = (
        sorted(
            fn
            for fn in os.listdir(out_dir)
            if not _is_ignored_entry(fn)
            and os.path.splitext(fn)[1].lower() in VIDEO_EXTS
            and os.path.isfile(os.path.join(out_dir, fn))
            and os.path.getsize(os.path.join(out_dir, fn)) > 0
        )
        if os.path.isdir(out_dir)
        else []
    )
    return {
        "out_dir": os.path.abspath(out_dir),
        "discovered": len(items),
        "converted": len(converted),
        "skipped_existing": len(skipped_existing),
        "skipped_overlap_with_hfr": skipped_overlap,
        "stale_overlap_on_disk": stale_overlap_on_disk,
        "ready_mp4_count": len(ready_files),
        "ready_mp4_files": ready_files,
        "converted_details": converted,
    }


def prepare_bvi_datasets(
    bvi_hfr_raw: Optional[str] = None,
    bvi_hfr_out_dir: Optional[str] = None,
    bvi_vfi_raw: Optional[str] = None,
    bvi_vfi_out_dir: Optional[str] = None,
    dedup_vfi_against_hfr: bool = True,
    default_width: int = 1920,
    default_height: int = 1080,
    default_fps: float = 120.0,
    yuv_pix_fmt: str = "yuv420p",
    crf: int = 15,
    gop: int = 16,
    preset: str = "fast",
    jobs: int = 8,
    ffmpeg_threads: int = 4,
    copy_mp4: bool = False,
    ffmpeg_override: Optional[str] = None,
    summary_json_path: Optional[str] = None,
) -> dict:
    has_hfr_raw = bool(bvi_hfr_raw and os.path.exists(bvi_hfr_raw))
    has_vfi_raw = bool(bvi_vfi_raw and os.path.exists(bvi_vfi_raw))
    if not has_hfr_raw and not has_vfi_raw:
        raise FileNotFoundError(
            "Neither `--bvi_hfr_raw` nor `--bvi_vfi_raw` exists on disk. "
            f"Checked: bvi_hfr_raw=`{bvi_hfr_raw}`, bvi_vfi_raw=`{bvi_vfi_raw}`."
        )

    ffmpeg_exe = resolve_ffmpeg_executable(ffmpeg_override)
    passthrough_params = _detect_passthrough_params_for_exe(ffmpeg_exe)

    summary: dict = {
        "ffmpeg_exe": ffmpeg_exe,
        "passthrough_params": list(passthrough_params),
        "dedup_vfi_against_hfr": bool(dedup_vfi_against_hfr),
        "crf": int(crf),
        "gop": int(gop),
        "yuv_pix_fmt": yuv_pix_fmt,
        "bvi_hfr": None,
        "bvi_vfi": None,
    }

    hfr_canonical_scenes: set[str] = set()
    if has_hfr_raw:
        if not bvi_hfr_out_dir:
            raise ValueError("`--bvi_hfr_out_dir` is required when `--bvi_hfr_raw` is provided.")
        assert bvi_hfr_raw is not None
        hfr_items = discover_bvi_source_items(bvi_hfr_raw)
        hfr_canonical_scenes.update(it.canonical_scene for it in hfr_items)
        summary["bvi_hfr"] = _process_corpus(
            corpus_name="BVI-HFR",
            items=hfr_items,
            out_dir=bvi_hfr_out_dir,
            ffmpeg_exe=ffmpeg_exe,
            passthrough_params=passthrough_params,
            default_width=default_width,
            default_height=default_height,
            default_fps=default_fps,
            default_pix_fmt=yuv_pix_fmt,
            crf=crf,
            gop=gop,
            preset=preset,
            jobs=jobs,
            ffmpeg_threads=ffmpeg_threads,
            copy_mp4=copy_mp4,
            exclude_canonical_scenes=None,
        )
    elif bvi_hfr_raw:
        print(f"[Prep BVI-HFR][Skip] Raw archive/dir not found: `{bvi_hfr_raw}`", flush=True)

    # Also include already-prepared `bvi_hfr_out_dir` MP4s when deduplicating BVI-VFI
    if dedup_vfi_against_hfr:
        hfr_canonical_scenes.update(_collect_existing_canonical_scenes(bvi_hfr_out_dir))

    if has_vfi_raw:
        if not bvi_vfi_out_dir:
            raise ValueError("`--bvi_vfi_out_dir` is required when `--bvi_vfi_raw` is provided.")
        assert bvi_vfi_raw is not None
        vfi_items = discover_bvi_source_items(bvi_vfi_raw)
        exclude_scenes = hfr_canonical_scenes if dedup_vfi_against_hfr else set()
        summary["bvi_vfi"] = _process_corpus(
            corpus_name="BVI-VFI",
            items=vfi_items,
            out_dir=bvi_vfi_out_dir,
            ffmpeg_exe=ffmpeg_exe,
            passthrough_params=passthrough_params,
            default_width=default_width,
            default_height=default_height,
            default_fps=default_fps,
            default_pix_fmt=yuv_pix_fmt,
            crf=crf,
            gop=gop,
            preset=preset,
            jobs=jobs,
            ffmpeg_threads=ffmpeg_threads,
            copy_mp4=copy_mp4,
            exclude_canonical_scenes=exclude_scenes,
        )
    elif bvi_vfi_raw:
        print(f"[Prep BVI-VFI][Skip] Raw archive/dir not found: `{bvi_vfi_raw}`", flush=True)

    if summary_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(summary_json_path)), exist_ok=True)
        tmp_s = f"{summary_json_path}.tmp.{os.getpid()}"
        with open(tmp_s, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        os.replace(tmp_s, summary_json_path)

    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Stream-prepare BVI-HFR (`.yuv` zip/dir) and BVI-VFI (1080p 120Hz GT `.mp4` zip/dir) "
            "into short-GOP `yuv420p` `.mp4` directories with automatic BVI-VFI vs BVI-HFR scene deduplication."
        )
    )
    p.add_argument("--bvi_hfr_raw", type=str, default=None, help="Path to `Source_Sequences_120Hz.zip` or extracted dir.")
    p.add_argument("--bvi_hfr_out_dir", type=str, default=None, help="Output dir for prepared BVI-HFR `.mp4` files.")
    p.add_argument("--bvi_vfi_raw", type=str, default=None, help="Path to `bvi_vfi_1080p_120hz_gt.zip` or extracted dir.")
    p.add_argument("--bvi_vfi_out_dir", type=str, default=None, help="Output dir for prepared BVI-VFI `.mp4` files.")
    p.add_argument(
        "--no_dedup_vfi_against_hfr",
        action="store_true",
        help="Disable deduplicating BVI-VFI scenes that already exist in BVI-HFR (default: dedup enabled).",
    )
    p.add_argument("--default_width", type=int, default=1920)
    p.add_argument("--default_height", type=int, default=1080)
    p.add_argument("--default_fps", type=float, default=120.0)
    p.add_argument("--yuv_pix_fmt", type=str, default="yuv420p", help="Raw YUV pixel format (default: `yuv420p`).")
    p.add_argument("--crf", type=int, default=15, help="libx264 CRF quality (default: 15, visually near-lossless).")
    p.add_argument("--gop", type=int, default=16, help="Short GOP keyframe interval for fast DataLoader seek (default: 16).")
    p.add_argument("--preset", type=str, default="fast", help="libx264 encoding preset (default: `fast`).")
    p.add_argument("--jobs", type=int, default=8, help="Parallel ffmpeg worker count (default: 8).")
    p.add_argument("--ffmpeg_threads", type=int, default=4, help="Threads per ffmpeg process (default: 4).")
    p.add_argument(
        "--copy_mp4",
        action="store_true",
        help="Copy `.mp4` files without re-encoding to short-GOP CRF 15 (not recommended for lossless crf=0 BVI-VFI).",
    )
    p.add_argument("--ffmpeg", type=str, default=None, help="Optional explicit path to ffmpeg binary.")
    p.add_argument("--summary_json", type=str, default=None, help="Optional JSON path to save prep summary.")
    return p.parse_args()


def main():
    args = parse_args()
    summary = prepare_bvi_datasets(
        bvi_hfr_raw=args.bvi_hfr_raw,
        bvi_hfr_out_dir=args.bvi_hfr_out_dir,
        bvi_vfi_raw=args.bvi_vfi_raw,
        bvi_vfi_out_dir=args.bvi_vfi_out_dir,
        dedup_vfi_against_hfr=not args.no_dedup_vfi_against_hfr,
        default_width=args.default_width,
        default_height=args.default_height,
        default_fps=args.default_fps,
        yuv_pix_fmt=args.yuv_pix_fmt,
        crf=args.crf,
        gop=args.gop,
        preset=args.preset,
        jobs=args.jobs,
        ffmpeg_threads=args.ffmpeg_threads,
        copy_mp4=args.copy_mp4,
        ffmpeg_override=args.ffmpeg,
        summary_json_path=args.summary_json,
    )
    print("\n================ BVI Prep Summary ================", flush=True)
    for k in ("bvi_hfr", "bvi_vfi"):
        info = summary.get(k)
        if info is None:
            print(f"  {k}: skipped (raw source not found)", flush=True)
        else:
            print(
                f"  {k}: ready={info['ready_mp4_count']} mp4s | converted={info['converted']} | "
                f"skipped_existing={info['skipped_existing']} | "
                f"deduped_overlap={len(info['skipped_overlap_with_hfr'])} -> `{info['out_dir']}`",
                flush=True,
            )


if __name__ == "__main__":
    main()
