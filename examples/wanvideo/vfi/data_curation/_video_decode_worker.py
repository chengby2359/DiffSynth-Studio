"""
Lightweight, zero-PyTorch isolated video decode worker & fault-tolerant process pool.

Key anti-hang & anti-corruption defenses:
  1) Zero-PyTorch worker processes: on Linux/Unix, workers are launched via `subprocess.Popen` running
     this standalone file directly (`pass_fds`), so workers NEVER import `__main__` (`score_openvidhd.py`)
     or `torch`/`libtorch_cuda.so` (~0.05s startup, zero CUDA context inheritance, saves ~40 GB host RAM).
  2) Sub-millisecond ISO-BMFF (`.mp4`/`.mov`) container integrity pre-check (`fast_validate_video_container`):
     detects truncated downloads (`offset + box_size > file_size`), missing `moov`/`mdat` atoms, non-MP4
     garbage headers, empty files, and oversized files in <0.2ms BEFORE C++ FFmpeg/decord touches them.
  3) Process-group isolation (`start_new_session=True` + `os.killpg` `SIGKILL`) with hard per-video timeout
     (`decode_timeout_sec`, default 60s) & `SIGSEGV` crash recovery over private per-worker sockets/pipes;
     Linux workers also set `PR_SET_PDEATHSIG=SIGKILL` so they can never outlive a killed scoring rank.
"""

from dataclasses import dataclass
import json
import multiprocessing as mp
from multiprocessing import connection
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from typing import Iterator, Optional

import numpy as np
from PIL import Image

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")
MP4_LIKE_EXTS = (".mp4", ".mov", ".m4v")


def build_basename_map(videos_dir: str) -> dict[str, str]:
    idx: dict[str, str] = {}
    if not os.path.isdir(videos_dir):
        return idx
    for root, _, files in os.walk(videos_dir):
        for fn in files:
            if fn.lower().endswith(VIDEO_EXTS):
                idx.setdefault(fn, os.path.join(root, fn))
    return idx


def fast_validate_video_container(abs_path: str, max_video_size_mb: float = 500.0) -> None:
    """
    Sub-millisecond pure-Python container integrity check executed BEFORE C++ `decord`/FFmpeg opens `abs_path`.
    Catches hidden corrupted files that commonly hang or segfault FFmpeg:
      - 0-byte / <1KB stub files;
      - Oversized multi-GB raw/broken files (`> max_video_size_mb`);
      - Corrupted/non-ASCII headers;
      - Truncated `.mp4`/`.mov` downloads (`offset + box_size > file_size`);
      - Unfinalized `.mp4`/`.mov` streams missing `moov` index or `mdat`/`moof` payload.
    """
    file_size = os.path.getsize(abs_path)
    if file_size < 1024:
        raise ValueError(f"Empty or truncated video file ({file_size}B < 1KB)")
    if max_video_size_mb > 0 and file_size > int(max_video_size_mb * 1024 * 1024):
        raise ValueError(f"Video file exceeds max_video_size_mb ({file_size / (1024 * 1024):.1f}MB > {max_video_size_mb:.0f}MB)")

    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in MP4_LIKE_EXTS:
        return

    seen_boxes: set[bytes] = set()
    offset = 0
    box_count = 0
    with open(abs_path, "rb") as f:
        while offset < file_size:
            rem = file_size - offset
            if rem < 8:
                f.seek(offset)
                tail = f.read(rem)
                if all(b == 0 for b in tail):
                    break
                raise ValueError(f"Truncated MP4 trailing bytes ({rem}B at offset {offset})")

            f.seek(offset)
            hdr = f.read(8)
            if len(hdr) < 8:
                raise ValueError("Unexpected EOF reading MP4 box header")
            size32, box_type = struct.unpack(">I4s", hdr)

            if size32 == 0 and box_type == b"\x00\x00\x00\x00":
                # Zero-padded tail at EOF
                break

            if not all(32 <= b <= 126 for b in box_type):
                raise ValueError(f"Corrupt MP4 box header at offset {offset}: non-ASCII type {box_type!r}")

            if size32 == 0:
                box_size = file_size - offset
            elif size32 == 1:
                ext_hdr = f.read(8)
                if len(ext_hdr) < 8:
                    raise ValueError(f"Truncated 64-bit MP4 box `{box_type.decode('ascii')}` at offset {offset}")
                (box_size,) = struct.unpack(">Q", ext_hdr)
                if box_size < 16:
                    raise ValueError(f"Invalid 64-bit MP4 box size ({box_size}) at offset {offset}")
            elif size32 < 8:
                raise ValueError(f"Invalid MP4 box size ({size32} < 8) for `{box_type.decode('ascii')}` at offset {offset}")
            else:
                box_size = size32

            if offset + box_size > file_size:
                raise ValueError(
                    f"Truncated MP4 box `{box_type.decode('ascii')}`: needs {offset + box_size}B, file is {file_size}B"
                )

            seen_boxes.add(box_type)
            offset += box_size
            box_count += 1
            if box_count > 256 and b"moov" in seen_boxes and (b"mdat" in seen_boxes or b"moof" in seen_boxes):
                break

    if b"moov" not in seen_boxes:
        raise ValueError("Corrupt/unfinalized MP4: missing `moov` atom")
    if b"mdat" not in seen_boxes and b"moof" not in seen_boxes:
        raise ValueError("Corrupt MP4: missing `mdat`/`moof` media payload")


def fast_crop_and_resize_frame(frame: np.ndarray, target_h: int, target_w: int, has_cv2: bool) -> np.ndarray:
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=-1)
    elif frame.shape[-1] == 4:
        frame = frame[..., :3]
    h0, w0 = int(frame.shape[0]), int(frame.shape[1])
    if h0 == target_h and w0 == target_w:
        return np.ascontiguousarray(frame, dtype=np.uint8)
    scale = max(float(target_w) / float(w0), float(target_h) / float(h0))
    crop_h = min(h0, max(1, int(round(float(target_h) / scale))))
    crop_w = min(w0, max(1, int(round(float(target_w) / scale))))
    y0 = (h0 - crop_h) // 2
    x0 = (w0 - crop_w) // 2
    cropped = frame[y0 : y0 + crop_h, x0 : x0 + crop_w]
    if has_cv2:
        import cv2

        interp = cv2.INTER_AREA if (crop_h > target_h or crop_w > target_w) else cv2.INTER_LINEAR
        return cv2.resize(cropped, (target_w, target_h), interpolation=interp)
    return np.asarray(Image.fromarray(cropped).resize((target_w, target_h), Image.BILINEAR), dtype=np.uint8)


class SingleProcessVideoDecoder:
    def __init__(
        self,
        videos_dir: str,
        basename_cache_path: Optional[str] = None,
        num_frames: int = 65,
        proxy_size: tuple[int, int] = (240, 416),
        decord_num_threads: int = 1,
        max_decode_frames: int = 600,
        max_video_size_mb: float = 500.0,
    ):
        self.videos_dir = videos_dir
        self.basename_cache_path = basename_cache_path
        self._basename_index: Optional[dict[str, str]] = None
        self.num_frames = int(num_frames)
        self.proxy_h, self.proxy_w = int(proxy_size[0]), int(proxy_size[1])
        self.decord_num_threads = max(1, int(decord_num_threads))
        self.max_decode_frames = max(self.num_frames, int(max_decode_frames))
        self.max_video_size_mb = float(max_video_size_mb)

        try:
            import decord  # noqa: F401
            self._has_decord = True
        except ImportError:
            self._has_decord = False
        try:
            import cv2  # noqa: F401
            cv2.setNumThreads(1)
            self._has_cv2 = True
        except ImportError:
            self._has_cv2 = False

    def _resolve_path(self, rel_path: str, abs_hint: Optional[str] = None) -> str:
        # Fast path: main process already resolved the absolute path (avoids loading a ~100MB basename
        # index JSON inside every freshly (re)spawned worker, which alone can blow the decode timeout).
        if abs_hint:
            return abs_hint
        if os.path.isabs(rel_path) and os.path.isfile(rel_path):
            return rel_path
        direct = os.path.join(self.videos_dir, rel_path)
        if os.path.isfile(direct):
            return direct
        if self._basename_index is None:
            if self.basename_cache_path and os.path.isfile(self.basename_cache_path):
                with open(self.basename_cache_path, "r", encoding="utf-8") as f:
                    self._basename_index = json.load(f)
            else:
                self._basename_index = build_basename_map(self.videos_dir)
        base = os.path.basename(rel_path)
        if base in self._basename_index:
            return self._basename_index[base]
        raise FileNotFoundError(f"Video file not found: `{direct}`")

    def _decode_with_decord_chunked(self, abs_path: str) -> tuple[np.ndarray, float]:
        import decord

        th, tw = self.proxy_h, self.proxy_w
        vr = decord.VideoReader(abs_path, num_threads=self.decord_num_threads)
        total = min(len(vr), self.max_decode_frames)
        fps = float(vr.get_avg_fps() or 24.0)
        if total < self.num_frames:
            del vr
            raise ValueError(f"Short video ({total} < {self.num_frames})")

        out = np.empty((total, th, tw, 3), dtype=np.uint8)
        chunk = 64
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            raw = vr.get_batch(list(range(start, end))).asnumpy()
            for j in range(raw.shape[0]):
                out[start + j] = fast_crop_and_resize_frame(raw[j], th, tw, self._has_cv2)
            del raw
        del vr
        return out, fps

    def _decode_with_imageio(self, abs_path: str) -> tuple[np.ndarray, float]:
        import imageio

        th, tw = self.proxy_h, self.proxy_w
        reader = imageio.get_reader(abs_path)
        try:
            meta = reader.get_meta_data()
            fps = float(meta.get("fps", 24.0) or 24.0)
            frames = []
            for idx, frame in enumerate(reader):
                if idx >= self.max_decode_frames:
                    break
                frames.append(fast_crop_and_resize_frame(np.asarray(frame), th, tw, self._has_cv2))
            if len(frames) < self.num_frames:
                raise ValueError(f"Short video ({len(frames)} < {self.num_frames})")
            return np.stack(frames, axis=0), fps
        finally:
            reader.close()

    def decode_item(self, item: dict) -> dict:
        rel_path = item["path"]
        t0 = time.time()
        try:
            abs_path = self._resolve_path(rel_path, item.get("abs_path"))
            fast_validate_video_container(abs_path, max_video_size_mb=self.max_video_size_mb)
            if self._has_decord:
                proxy_frames, detected_fps = self._decode_with_decord_chunked(abs_path)
            else:
                proxy_frames, detected_fps = self._decode_with_imageio(abs_path)
        except Exception as e:
            return {"path": rel_path, "ok": False, "error": str(e), "reject_counts": {"decode_error": 1}}

        fps = float(item.get("fps") or 0.0)
        if fps <= 0.0:
            fps = detected_fps
        return {
            "path": rel_path,
            "caption": item.get("caption", ""),
            "fps": fps,
            "aesthetic_score": float(item.get("aesthetic_score", 5.0)),
            "temporal_consistency": float(item.get("temporal_consistency", 1.0)),
            "ok": True,
            "decode_ms": round((time.time() - t0) * 1000.0, 1),
            "proxy_frames": proxy_frames,
        }


def _isolated_worker_loop(conn, decoder_cfg: dict):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    decoder = SingleProcessVideoDecoder(**decoder_cfg)
    try:
        while True:
            try:
                task = conn.recv()
            except EOFError:
                break
            if task is None:
                break
            test_mode = task.get("_test_fault_mode")
            if test_mode == "segfault":
                os._exit(139)
            elif test_mode == "hang":
                time.sleep(3600)
            res = decoder.decode_item(task)
            conn.send(res)
    finally:
        try:
            conn.close()
        except Exception:
            pass


@dataclass
class _WorkerSlot:
    slot_id: int
    proc: object  # subprocess.Popen on POSIX, mp.Process on Windows
    conn: connection.Connection
    is_popen: bool
    busy: bool = False
    current_item: Optional[dict] = None
    started_at: float = 0.0

    def is_alive(self) -> bool:
        if self.is_popen:
            return self.proc.poll() is None
        return self.proc.is_alive()

    def exit_code(self) -> Optional[int]:
        if self.is_popen:
            return self.proc.poll()
        return self.proc.exitcode

    def terminate_hard(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
        if self.is_popen:
            try:
                if self.proc.poll() is None:
                    if hasattr(os, "killpg"):
                        try:
                            os.killpg(self.proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        self.proc.kill()
                self.proc.wait(timeout=2.0)
            except Exception:
                pass
        else:
            try:
                if self.proc.is_alive():
                    self.proc.kill()
                self.proc.join(timeout=2.0)
            except Exception:
                pass


def iter_decoded_videos_fault_tolerant(
    items: list[dict],
    videos_dir: str,
    basename_cache_path: Optional[str] = None,
    num_frames: int = 65,
    proxy_size: tuple[int, int] = (240, 416),
    num_workers: int = 4,
    decord_num_threads: int = 1,
    max_decode_frames: int = 600,
    decode_timeout_sec: int = 60,
    max_video_size_mb: float = 500.0,
    stats: Optional[dict] = None,
) -> Iterator[dict]:
    """
    Yield decoded proxy videos (out-of-order across workers to avoid head-of-line blocking) with full
    process isolation:
      - On Linux/POSIX, launches standalone zero-PyTorch subprocesses via `subprocess.Popen(..., pass_fds=...)`
        so `__main__` (`score_openvidhd.py` / `torch`) is NEVER imported in decode workers;
      - Automatically recovers from C++ FFmpeg/decord hangs (`decode_timeout_sec`) or `SIGSEGV` crashes by
        `SIGKILL`ing the worker's process group and spawning a clean replacement.
    `stats` (optional, mutated in place) exposes live pool state (`phase`, busy workers, oldest in-flight
    item, kill/crash counters) to the caller's watchdog/heartbeat so any stall is attributable.
    """
    if not items:
        return
    if stats is None:
        stats = {}
    stats.update(
        {
            "phase": "init",
            "spawned": 0,
            "timeouts": 0,
            "crashes": 0,
            "completed": 0,
            "inflight": [],
        }
    )

    decoder_cfg = {
        "videos_dir": videos_dir,
        "basename_cache_path": basename_cache_path,
        "num_frames": num_frames,
        "proxy_size": list(proxy_size),
        "decord_num_threads": decord_num_threads,
        "max_decode_frames": max_decode_frames,
        "max_video_size_mb": max_video_size_mb,
    }

    if num_workers <= 0:
        decoder = SingleProcessVideoDecoder(**decoder_cfg)
        for it in items:
            stats["phase"] = "inproc_decode"
            stats["inflight"] = [(it["path"], time.time())]
            res = decoder.decode_item(it)
            stats["completed"] += 1
            stats["inflight"] = []
            stats["phase"] = "yielded"
            yield res
        return

    use_posix_popen = os.name != "nt" and hasattr(socket, "socketpair")
    ctx = None if use_posix_popen else mp.get_context("spawn")
    n_slots = min(int(num_workers), len(items))
    timeout_s = max(3.0, float(decode_timeout_sec)) if decode_timeout_sec > 0 else 3600.0
    worker_script = os.path.abspath(__file__)

    def _spawn_slot(slot_id: int) -> _WorkerSlot:
        stats["phase"] = f"spawning_worker_{slot_id}"
        if use_posix_popen:
            s_parent, s_child = socket.socketpair()
            s_parent.setblocking(True)
            s_child.setblocking(True)
            p_conn = connection.Connection(s_parent.detach())
            child_fd = s_child.detach()
            try:
                env = dict(os.environ)
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                # Workers must never touch the GPU (they do not import torch, but be explicit).
                env["CUDA_VISIBLE_DEVICES"] = ""
                proc = subprocess.Popen(
                    [sys.executable, "-u", worker_script, "--worker_fd", str(child_fd), "--cfg_json", json.dumps(decoder_cfg)],
                    pass_fds=(child_fd,),
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    env=env,
                )
            finally:
                os.close(child_fd)
            slot = _WorkerSlot(slot_id=slot_id, proc=proc, conn=p_conn, is_popen=True)
        else:
            p_conn, c_conn = ctx.Pipe(duplex=True)
            proc = ctx.Process(target=_isolated_worker_loop, args=(c_conn, decoder_cfg), daemon=True)
            proc.start()
            c_conn.close()
            slot = _WorkerSlot(slot_id=slot_id, proc=proc, conn=p_conn, is_popen=False)
        stats["spawned"] += 1
        return slot

    slots: list[Optional[_WorkerSlot]] = []
    next_idx = 0
    total_items = len(items)
    completed = 0
    scan_cursor = 0

    def _assign_next(slot: _WorkerSlot) -> None:
        nonlocal next_idx
        slot.current_item = items[next_idx]
        slot.started_at = time.time()
        slot.busy = True
        next_idx += 1
        stats["phase"] = f"send_task_worker_{slot.slot_id}"
        slot.conn.send(slot.current_item)

    def _replace_failed(idx_s: int, slot: _WorkerSlot, err_str: str) -> dict:
        """Kill a hung/crashed worker, spawn a replacement if work remains, and build the error record."""
        nonlocal completed
        item_ref = slot.current_item
        completed += 1
        stats["completed"] = completed
        stats["phase"] = f"killing_worker_{slot.slot_id}"
        slot.terminate_hard()
        slot.busy = False
        slot.current_item = None
        if next_idx < total_items:
            new_sl = _spawn_slot(slot.slot_id)
            _assign_next(new_sl)
            slots[idx_s] = new_sl
        return {
            "path": item_ref["path"] if item_ref else "<unknown>",
            "ok": False,
            "error": err_str,
            "reject_counts": {"decode_error": 1},
        }

    def _refresh_inflight() -> None:
        stats["inflight"] = [(s.current_item["path"], s.started_at) for s in slots if s is not None and s.busy and s.current_item]

    try:
        for sid in range(n_slots):
            sl = _spawn_slot(sid)
            slots.append(sl)
            _assign_next(sl)

        while completed < total_items:
            busy_slots = [s for s in slots if s is not None and s.busy]
            if not busy_slots:
                break

            _refresh_inflight()
            stats["phase"] = "waiting_for_workers"
            ready_set = set(connection.wait([s.conn for s in busy_slots], timeout=0.25))
            pending_yield: Optional[dict] = None

            for offset_s in range(len(slots)):
                idx_s = (scan_cursor + offset_s) % len(slots)
                sl = slots[idx_s]
                if sl is None or not sl.busy:
                    continue

                if sl.conn in ready_set:
                    item_ref = sl.current_item
                    try:
                        stats["phase"] = f"recv_result_worker_{sl.slot_id}"
                        res = sl.conn.recv()
                    except (EOFError, OSError) as crash_err:
                        stats["crashes"] += 1
                        pending_yield = _replace_failed(
                            idx_s, sl, f"Worker crashed on corrupted stream (exitcode={sl.exit_code()}, {crash_err})"
                        )
                        scan_cursor = (idx_s + 1) % len(slots)
                        break
                    completed += 1
                    stats["completed"] = completed
                    sl.busy = False
                    sl.current_item = None
                    if next_idx < total_items:
                        _assign_next(sl)
                    if isinstance(res, dict) and item_ref is not None:
                        res.setdefault("path", item_ref["path"])
                    pending_yield = res
                    scan_cursor = (idx_s + 1) % len(slots)
                    break

                if not sl.is_alive():
                    stats["crashes"] += 1
                    pending_yield = _replace_failed(idx_s, sl, f"Worker process died unexpectedly (exitcode={sl.exit_code()})")
                    scan_cursor = (idx_s + 1) % len(slots)
                    break

                # Fresh clock per slot (never reuse a timestamp captured before a long consumer step).
                if time.time() - sl.started_at > timeout_s:
                    stats["timeouts"] += 1
                    pending_yield = _replace_failed(
                        idx_s, sl, f"Video decode timed out after {timeout_s:.0f}s (killed hung C++ decoder)"
                    )
                    scan_cursor = (idx_s + 1) % len(slots)
                    break

            if pending_yield is not None:
                _refresh_inflight()
                stats["phase"] = "yielded_to_consumer"
                yield pending_yield
    finally:
        stats["phase"] = "shutdown"
        for sl in slots:
            if sl is not None:
                sl.terminate_hard()


def _set_parent_death_signal() -> None:
    """Linux: ask the kernel to SIGKILL this worker if its parent (scoring rank) dies for any reason,
    so `start_new_session=True` workers can never linger as orphans hammering storage/CPU."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        PR_SET_PDEATHSIG = 1
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        if os.getppid() == 1:
            os._exit(0)
    except Exception:
        pass


def _cli_worker_entry():
    import argparse

    _set_parent_death_signal()
    p = argparse.ArgumentParser()
    p.add_argument("--worker_fd", type=int, required=True)
    p.add_argument("--cfg_json", type=str, required=True)
    args = p.parse_args()
    cfg = json.loads(args.cfg_json)
    if "proxy_size" in cfg:
        cfg["proxy_size"] = tuple(cfg["proxy_size"])
    conn = connection.Connection(args.worker_fd)
    _isolated_worker_loop(conn, cfg)


if __name__ == "__main__":
    _cli_worker_entry()
