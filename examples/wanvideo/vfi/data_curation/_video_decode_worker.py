"""
Lightweight, zero-PyTorch isolated video decode worker & fault-tolerant process pool.

Key anti-hang & anti-corruption defenses:
  1) Pre-CUDA `posix_spawn` / `Popen` zero-PyTorch workers:
     - On POSIX, `FaultTolerantVideoDecodePool.start()` launches workers BEFORE CUDA initialization
       using `subprocess.Popen(..., close_fds=False, start_new_session=False)` + `AF_UNIX` domain
       sockets (satisfying CPython's `_use_posix_spawn` fast path: zero `fork()`, zero `close_fds` FD
       scan, zero `libcuda` lock inheritance, zero `__main__` or `torch` import).
     - On Windows, workers connect over `127.0.0.1` loopback TCP authenticated with a per-slot token.
  2) Zero-pickle, deadline-bounded binary socket framing:
     - JSON header (`!I` length prefix, strict `allow_nan=False`) followed by raw contiguous RGB uint8
       bytes directly into a preallocated NumPy buffer (`recv_into`), eliminating 180+ MB pickle copies
       and guaranteeing bounded socket reads (`TimeoutError` if a worker stalls mid-transfer).
  3) Sub-millisecond ISO-BMFF (`.mp4`/`.mov`) container integrity pre-check (`fast_validate_video_container`):
     - Detects truncated downloads, missing `moov`/`mdat` atoms, non-MP4 headers, empty/oversized files
       BEFORE C++ FFmpeg/decord touches them.
  4) Process-group isolation (`os.setsid()` + `os.killpg` `SIGKILL` + Linux `PR_SET_PDEATHSIG`):
     - Recovers from C++ FFmpeg/decord hangs (`decode_timeout_sec`) or `SIGSEGV` crashes by hard-killing
       only that worker slot and respawning a clean replacement.
"""

from dataclasses import dataclass
import json
import math
import os
import secrets
import selectors
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import Iterator, Optional

import numpy as np
from PIL import Image

_VFI_PARENT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _VFI_PARENT_DIR not in sys.path:
    sys.path.insert(0, _VFI_PARENT_DIR)

from video_io import open_ffmpeg_passthrough_reader, resolve_video_fps

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")
MP4_LIKE_EXTS = (".mp4", ".mov", ".m4v")

_HEADER_STRUCT = struct.Struct("!I")
_MAX_HEADER_BYTES = 16 * 1024 * 1024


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
        raise ValueError(
            f"Video file exceeds max_video_size_mb ({file_size / (1024 * 1024):.1f}MB > {max_video_size_mb:.0f}MB)"
        )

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
                raise ValueError(
                    f"Invalid MP4 box size ({size32} < 8) for `{box_type.decode('ascii')}` at offset {offset}"
                )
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
        allow_walk_fallback: bool = True,
    ):
        self.videos_dir = videos_dir
        self.basename_cache_path = basename_cache_path
        self._basename_index: Optional[dict[str, str]] = None
        self.num_frames = int(num_frames)
        self.proxy_h, self.proxy_w = int(proxy_size[0]), int(proxy_size[1])
        self.decord_num_threads = max(1, int(decord_num_threads))
        self.max_decode_frames = max(self.num_frames, int(max_decode_frames))
        self.max_video_size_mb = float(max_video_size_mb)
        self.allow_walk_fallback = bool(allow_walk_fallback)

        try:
            import decord  # noqa: F401

            self._has_decord = True
        except ImportError:
            self._has_decord = False
        try:
            import cv2

            cv2.setNumThreads(1)
            try:
                cv2.ocl.setUseOpenCL(False)
            except Exception:
                pass
            self._has_cv2 = True
        except ImportError:
            self._has_cv2 = False

    def _resolve_path(self, rel_path: str) -> str:
        if os.path.isabs(rel_path) and os.path.isfile(rel_path):
            return rel_path
        direct = os.path.join(self.videos_dir, rel_path)
        if os.path.isfile(direct):
            return direct
        if self._basename_index is None:
            if self.basename_cache_path and os.path.isfile(self.basename_cache_path):
                with open(self.basename_cache_path, "r", encoding="utf-8") as f:
                    self._basename_index = json.load(f)
            elif self.allow_walk_fallback:
                self._basename_index = build_basename_map(self.videos_dir)
            else:
                self._basename_index = {}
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
        count = 0
        if hasattr(vr, "next"):
            for i in range(total):
                try:
                    raw_f = vr.next().asnumpy()
                except StopIteration:
                    break
                out[i] = fast_crop_and_resize_frame(raw_f, th, tw, self._has_cv2)
                count = i + 1
        else:
            first = vr.get_batch([0]).asnumpy()[0]
            out[0] = fast_crop_and_resize_frame(first, th, tw, self._has_cv2)
            chunk = max(1, min(32, (32 * 1024 * 1024) // max(first.nbytes, 1)))
            del first
            count = 1
            for start in range(1, total, chunk):
                end = min(total, start + chunk)
                raw = vr.get_batch(list(range(start, end))).asnumpy()
                for j in range(raw.shape[0]):
                    out[start + j] = fast_crop_and_resize_frame(raw[j], th, tw, self._has_cv2)
                count = start + raw.shape[0]
                del raw
        del vr
        if count < self.num_frames:
            raise ValueError(f"Short video ({count} < {self.num_frames})")
        return (out if count == total else np.ascontiguousarray(out[:count])), fps

    def _decode_with_imageio(self, abs_path: str) -> tuple[np.ndarray, float]:
        th, tw = self.proxy_h, self.proxy_w
        reader = open_ffmpeg_passthrough_reader(abs_path)
        try:
            meta = reader.get_meta_data()
            out = np.empty((self.max_decode_frames, th, tw, 3), dtype=np.uint8)
            count = 0
            reached_eof = True
            for idx, frame in enumerate(reader):
                out[idx] = fast_crop_and_resize_frame(np.asarray(frame), th, tw, self._has_cv2)
                count = idx + 1
                if count >= self.max_decode_frames:
                    reached_eof = False
                    break
            if count < self.num_frames:
                raise ValueError(f"Short video ({count} < {self.num_frames})")
            fps = resolve_video_fps(meta, default_fps=24.0, num_frames=count, reached_eof=reached_eof)
            return np.ascontiguousarray(out[:count]), fps
        finally:
            reader.close()

    def decode_item(self, item: dict) -> dict:
        rel_path = item["path"]
        t0 = time.time()
        try:
            abs_path = self._resolve_path(rel_path)
            fast_validate_video_container(abs_path, max_video_size_mb=self.max_video_size_mb)
            if self._has_decord:
                proxy_frames, detected_fps = self._decode_with_decord_chunked(abs_path)
            else:
                proxy_frames, detected_fps = self._decode_with_imageio(abs_path)
        except Exception as e:
            return {"path": rel_path, "ok": False, "error": str(e), "reject_counts": {"decode_error": 1}}

        fps = float(item.get("fps") or 0.0)
        if fps <= 0.0 or not math.isfinite(fps):
            fps = detected_fps if math.isfinite(detected_fps) and detected_fps > 0.0 else 24.0
        aes = float(item.get("aesthetic_score", 5.0))
        if not math.isfinite(aes):
            aes = 5.0
        tc = float(item.get("temporal_consistency", 1.0))
        if not math.isfinite(tc):
            tc = 1.0

        return {
            "path": rel_path,
            "caption": str(item.get("caption") or ""),
            "fps": fps,
            "aesthetic_score": aes,
            "temporal_consistency": tc,
            "ok": True,
            "decode_ms": round((time.time() - t0) * 1000.0, 1),
            "proxy_frames": proxy_frames,
        }


# ======================================================================================
# Deadline-bounded, zero-pickle binary socket framing
# ======================================================================================
def _set_sock_deadline(sock: socket.socket, deadline: Optional[float]) -> None:
    if deadline is None:
        sock.settimeout(None)
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        raise TimeoutError("IPC deadline expired")
    sock.settimeout(remaining)


def _read_exactly(sock: socket.socket, buf, deadline: Optional[float] = None) -> None:
    view = memoryview(buf).cast("B")
    while view:
        _set_sock_deadline(sock, deadline)
        try:
            received = sock.recv_into(view)
        except socket.timeout as exc:
            raise TimeoutError("Socket read timed out") from exc
        if received == 0:
            raise EOFError("Worker socket closed before message completed")
        view = view[received:]


def _send_all(sock: socket.socket, data, deadline: Optional[float] = None) -> None:
    view = memoryview(data).cast("B")
    while view:
        _set_sock_deadline(sock, deadline)
        try:
            sent = sock.send(view)
        except socket.timeout as exc:
            raise TimeoutError("Socket write timed out") from exc
        if sent == 0:
            raise EOFError("Worker socket closed during send")
        view = view[sent:]


def _send_header(sock: socket.socket, payload: dict, deadline: Optional[float] = None) -> None:
    raw = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8")
    if len(raw) > _MAX_HEADER_BYTES:
        raise ValueError(f"IPC header exceeds {_MAX_HEADER_BYTES} bytes ({len(raw)})")
    _send_all(sock, _HEADER_STRUCT.pack(len(raw)) + raw, deadline=deadline)


def _read_header(sock: socket.socket, deadline: Optional[float] = None) -> dict:
    prefix = bytearray(_HEADER_STRUCT.size)
    _read_exactly(sock, prefix, deadline=deadline)
    (length,) = _HEADER_STRUCT.unpack(prefix)
    if not 0 < length <= _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid IPC header length {length}")
    body = bytearray(length)
    _read_exactly(sock, body, deadline=deadline)
    msg = json.loads(body.decode("utf-8"))
    if not isinstance(msg, dict):
        raise ValueError("Expected JSON object header")
    return msg


def _safe_finite_float(val, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _sanitize_task_item(item: dict) -> dict:
    out = {
        "path": str(item["path"]),
        "caption": str(item.get("caption") or ""),
        "fps": _safe_finite_float(item.get("fps"), 0.0),
        "aesthetic_score": _safe_finite_float(item.get("aesthetic_score"), 5.0),
        "temporal_consistency": _safe_finite_float(item.get("temporal_consistency"), 1.0),
    }
    if "_test_fault_mode" in item:
        out["_test_fault_mode"] = item["_test_fault_mode"]
    return out


def _isolated_worker_loop(sock: socket.socket, decoder_cfg: dict, auth_token: str = "") -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with sock:
        decoder = SingleProcessVideoDecoder(**decoder_cfg)
        _send_header(sock, {"ready": True, "pid": os.getpid(), "auth_token": auth_token})
        while True:
            try:
                task = _read_header(sock)
            except EOFError:
                return
            if task.get("_shutdown"):
                return
            test_mode = task.get("_test_fault_mode")
            if test_mode == "segfault":
                os._exit(139)
            if test_mode == "hang":
                time.sleep(3600)
            if test_mode == "partial_result":
                _send_header(sock, {"ok": True, "path": task["path"], "frame_count": decoder.num_frames})
                sock.sendall(b"\x00")
                time.sleep(60)
                return

            res = decoder.decode_item(task)
            frames = res.pop("proxy_frames", None)
            if frames is not None:
                res["frame_count"] = int(frames.shape[0])
            _send_header(sock, res)
            if frames is not None:
                _send_all(sock, np.ascontiguousarray(frames))
                del frames


@dataclass
class _WorkerSlot:
    slot_id: int
    proc: subprocess.Popen
    sock: Optional[socket.socket] = None
    listener: Optional[socket.socket] = None
    sock_path: Optional[str] = None
    auth_token: str = ""
    ready: bool = False
    busy: bool = False
    current_item: Optional[dict] = None
    started_at: float = 0.0
    deadline: float = 0.0

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def exit_code(self) -> Optional[int]:
        return self.proc.poll()

    def close_listener(self) -> None:
        if self.listener is not None:
            try:
                self.listener.close()
            except OSError:
                pass
            self.listener = None
        if self.sock_path:
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass
            self.sock_path = None

    def terminate_hard(self) -> None:
        self.close_listener()
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

        try:
            if self.proc.poll() is None:
                if os.name != "nt" and hasattr(os, "killpg"):
                    try:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    except PermissionError:
                        try:
                            self.proc.kill()
                        except OSError:
                            pass
                else:
                    try:
                        self.proc.kill()
                    except OSError:
                        pass
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                print(
                    f"[DecodePool][Warn] Decode worker pid={self.proc.pid} still alive 2s after SIGKILL (kernel I/O?)",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            pass
        self.busy = False
        self.ready = False


class FaultTolerantVideoDecodePool:
    """
    Fault-tolerant, pre-CUDA zero-PyTorch video decode worker pool.

    Call `.start()` BEFORE any CUDA initialization so POSIX `subprocess.Popen(..., close_fds=False,
    start_new_session=False)` executes cleanly via `posix_spawn` without touching `fork()` or `libcuda` locks.
    """

    def __init__(
        self,
        videos_dir: str,
        basename_cache_path: Optional[str] = None,
        num_frames: int = 65,
        proxy_size: tuple[int, int] = (240, 416),
        num_workers: int = 4,
        decord_num_threads: int = 1,
        max_decode_frames: int = 600,
        decode_timeout_sec: int = 30,
        max_video_size_mb: float = 500.0,
        allow_walk_fallback: bool = True,
        worker_start_timeout_sec: float = 30.0,
    ):
        self.decoder_cfg = {
            "videos_dir": videos_dir,
            "basename_cache_path": basename_cache_path,
            "num_frames": int(num_frames),
            "proxy_size": [int(proxy_size[0]), int(proxy_size[1])],
            "decord_num_threads": max(1, int(decord_num_threads)),
            "max_decode_frames": max(int(num_frames), int(max_decode_frames)),
            "max_video_size_mb": float(max_video_size_mb),
            "allow_walk_fallback": bool(allow_walk_fallback),
        }
        self.num_workers = int(num_workers)
        self.decode_timeout_sec = max(3.0, float(decode_timeout_sec)) if decode_timeout_sec > 0 else 3600.0
        self.worker_start_timeout_sec = max(5.0, float(worker_start_timeout_sec))
        self.proxy_h, self.proxy_w = self.decoder_cfg["proxy_size"]
        self.num_frames = self.decoder_cfg["num_frames"]
        self.max_decode_frames = self.decoder_cfg["max_decode_frames"]

        self._worker_script = os.path.abspath(__file__)
        self._cfg_json = json.dumps(self.decoder_cfg, ensure_ascii=True)
        self._sock_dir: Optional[str] = None
        self._spawn_gen = 0
        self._slots: list[_WorkerSlot] = []
        self._inline_decoder: Optional[SingleProcessVideoDecoder] = None
        self._started = False
        self._closed = False

    def __enter__(self) -> "FaultTolerantVideoDecodePool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _make_worker_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OPENCV_OPENCL_DEVICE"] = "disabled"
        return env

    def _launch_slot(self, slot_id: int) -> _WorkerSlot:
        self._spawn_gen += 1
        gen = self._spawn_gen
        env = self._make_worker_env()

        if os.name != "nt":
            if self._sock_dir is None:
                base_tmp = "/tmp" if os.path.isdir("/tmp") else None
                self._sock_dir = tempfile.mkdtemp(prefix=f"vfi_dec_{os.getpid()}_", dir=base_tmp)
            sock_path = os.path.join(self._sock_dir, f"w{slot_id}_{gen}.sock")
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            listener.bind(sock_path)
            listener.listen(1)
            listener.setblocking(False)
            cmd = [
                sys.executable,
                "-u",
                self._worker_script,
                "--sock_path",
                sock_path,
                "--parent_pid",
                str(os.getpid()),
                "--cfg_json",
                self._cfg_json,
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    close_fds=False,
                    start_new_session=False,
                    env=env,
                )
            except BaseException:
                listener.close()
                try:
                    os.unlink(sock_path)
                except OSError:
                    pass
                raise
            return _WorkerSlot(
                slot_id=slot_id,
                proc=proc,
                listener=listener,
                sock_path=sock_path,
            )
        else:
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.setblocking(False)
            port = int(listener.getsockname()[1])
            token = secrets.token_hex(16)
            cmd = [
                sys.executable,
                "-u",
                self._worker_script,
                "--tcp_port",
                str(port),
                "--auth_token",
                token,
                "--parent_pid",
                str(os.getpid()),
                "--cfg_json",
                self._cfg_json,
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                    env=env,
                )
            except BaseException:
                listener.close()
                raise
            return _WorkerSlot(
                slot_id=slot_id,
                proc=proc,
                listener=listener,
                auth_token=token,
            )

    def _await_slots_ready(self, pending_slots: list[_WorkerSlot]) -> None:
        deadline = time.monotonic() + self.worker_start_timeout_sec
        remaining = list(pending_slots)
        try:
            while remaining:
                now = time.monotonic()
                if now >= deadline:
                    details = ", ".join(f"slot={s.slot_id}(pid={s.proc.pid}, connected={s.sock is not None})" for s in remaining)
                    raise RuntimeError(
                        f"Decode worker startup timed out after {self.worker_start_timeout_sec:.0f}s ({details})"
                    )

                for sl in remaining:
                    code = sl.proc.poll()
                    if code is not None and sl.sock is None:
                        raise RuntimeError(f"Decode worker slot={sl.slot_id} (pid={sl.proc.pid}) exited on startup with code {code}")

                with selectors.DefaultSelector() as sel:
                    for sl in remaining:
                        fd_obj = sl.listener if sl.sock is None else sl.sock
                        sel.register(fd_obj, selectors.EVENT_READ, data=sl)
                    events = sel.select(timeout=min(0.1, max(0.01, deadline - now)))

                for key, _ in events:
                    sl: _WorkerSlot = key.data
                    if sl not in remaining:
                        continue
                    if sl.sock is None:
                        conn, _ = sl.listener.accept()
                        conn.settimeout(None)
                        sl.sock = conn
                        sl.close_listener()
                    else:
                        msg = _read_header(sl.sock, deadline=deadline)
                        if not msg.get("ready"):
                            raise RuntimeError(f"Unexpected decode worker greeting on slot={sl.slot_id}: {msg!r}")
                        if sl.auth_token and msg.get("auth_token") != sl.auth_token:
                            raise RuntimeError(f"Decode worker auth token mismatch on slot={sl.slot_id}")
                        sl.ready = True
                        remaining.remove(sl)
        except BaseException:
            for sl in pending_slots:
                sl.terminate_hard()
            raise

    def start(self, max_slots: Optional[int] = None) -> None:
        if self._closed:
            raise RuntimeError("FaultTolerantVideoDecodePool is closed")
        if self._started:
            return
        if self.num_workers <= 0:
            self._inline_decoder = SingleProcessVideoDecoder(**self.decoder_cfg)
            self._started = True
            return

        n_slots = self.num_workers if max_slots is None else min(self.num_workers, max(1, int(max_slots)))
        slots = [self._launch_slot(sid) for sid in range(n_slots)]
        self._await_slots_ready(slots)
        self._slots = slots
        self._started = True

    def _respawn_slot(self, idx_s: int, need_replacement: bool) -> Optional[_WorkerSlot]:
        old_sl = self._slots[idx_s]
        slot_id = old_sl.slot_id
        old_sl.terminate_hard()
        if not need_replacement:
            return None
        new_sl = self._launch_slot(slot_id)
        self._await_slots_ready([new_sl])
        self._slots[idx_s] = new_sl
        return new_sl

    def _dispatch(self, sl: _WorkerSlot, item: dict) -> None:
        sanitized = _sanitize_task_item(item)
        now = time.monotonic()
        sl.current_item = item
        sl.started_at = now
        sl.deadline = now + self.decode_timeout_sec
        sl.busy = True
        _send_header(sl.sock, sanitized, deadline=now + min(5.0, self.decode_timeout_sec))

    def _recv_slot_result(self, sl: _WorkerSlot) -> dict:
        read_deadline = max(sl.deadline, time.monotonic() + min(15.0, self.decode_timeout_sec))
        result = _read_header(sl.sock, deadline=read_deadline)
        expected_path = sl.current_item["path"] if sl.current_item else None
        if expected_path is not None and result.get("path") != expected_path:
            raise ValueError(f"Mismatched decoder response path {result.get('path')!r} != {expected_path!r}")
        if type(result.get("ok")) is not bool:
            raise ValueError(f"Invalid decoder response header: {result!r}")
        if result["ok"]:
            frame_count = result.pop("frame_count", None)
            if type(frame_count) is not int or not (self.num_frames <= frame_count <= self.max_decode_frames):
                raise ValueError(f"Invalid decoded frame_count={frame_count!r}")
            frames = np.empty((frame_count, self.proxy_h, self.proxy_w, 3), dtype=np.uint8)
            _read_exactly(sl.sock, frames, deadline=read_deadline)
            result["proxy_frames"] = frames
        return result

    def describe_state(self) -> str:
        if self._inline_decoder is not None:
            return "inline(num_workers=0)"
        if not self._slots:
            return "unstarted"
        now = time.monotonic()
        parts: list[str] = []
        for sl in self._slots:
            if sl.busy and sl.current_item is not None:
                parts.append(
                    f"s{sl.slot_id}(pid={sl.proc.pid}, age={now - sl.started_at:.1f}s, path={sl.current_item['path']})"
                )
            else:
                parts.append(f"s{sl.slot_id}(pid={sl.proc.pid}, idle)")
        return "[" + ", ".join(parts) + "]"

    def iter_results(self, items: list[dict]) -> Iterator[dict]:
        if not items:
            return
        if not self._started:
            self.start(max_slots=len(items))
        if self._inline_decoder is not None:
            for it in items:
                yield self._inline_decoder.decode_item(it)
            return

        total_items = len(items)
        next_idx = 0
        completed = 0

        for idx_s, sl in enumerate(self._slots):
            if next_idx >= total_items:
                break
            if not sl.is_alive() or sl.sock is None:
                sl = self._respawn_slot(idx_s, need_replacement=True)
            item = items[next_idx]
            next_idx += 1
            try:
                self._dispatch(sl, item)
            except (TimeoutError, EOFError, OSError, ValueError) as disp_err:
                completed += 1
                need_more = next_idx < total_items
                new_sl = self._respawn_slot(idx_s, need_replacement=need_more)
                if new_sl is not None:
                    nxt = items[next_idx]
                    next_idx += 1
                    self._dispatch(new_sl, nxt)
                yield {
                    "path": item["path"],
                    "ok": False,
                    "error": f"Failed to dispatch task to worker: {disp_err}",
                    "reject_counts": {"decode_error": 1},
                }

        while completed < total_items:
            busy_pairs = [(idx_s, sl) for idx_s, sl in enumerate(self._slots) if sl.busy]
            if not busy_pairs:
                break

            with selectors.DefaultSelector() as sel:
                for idx_s, sl in busy_pairs:
                    sel.register(sl.sock, selectors.EVENT_READ, data=(idx_s, sl))
                events = sel.select(timeout=0.25)

            if events:
                idx_s, sl = events[0][0].data
                item_ref = sl.current_item
                try:
                    res = self._recv_slot_result(sl)
                    sl.busy = False
                    sl.current_item = None
                    completed += 1
                    if next_idx < total_items:
                        nxt = items[next_idx]
                        next_idx += 1
                        self._dispatch(sl, nxt)
                    yield res
                    continue
                except (TimeoutError, EOFError, OSError, ValueError) as recv_err:
                    code = sl.exit_code()
                    if isinstance(recv_err, TimeoutError):
                        err_str = f"Video decode IPC timed out (pid={sl.proc.pid}, {recv_err})"
                    else:
                        err_str = f"Worker crashed/disconnected (exitcode={code}, {recv_err})"
                    completed += 1
                    need_more = next_idx < total_items
                    new_sl = self._respawn_slot(idx_s, need_replacement=need_more)
                    if new_sl is not None:
                        nxt = items[next_idx]
                        next_idx += 1
                        self._dispatch(new_sl, nxt)
                    yield {
                        "path": item_ref["path"] if item_ref else "<unknown>",
                        "ok": False,
                        "error": err_str,
                        "reject_counts": {"decode_error": 1},
                    }
                    continue

            now = time.monotonic()
            for idx_s, sl in busy_pairs:
                if not sl.is_alive():
                    item_ref = sl.current_item
                    err_str = f"Worker process died unexpectedly (exitcode={sl.exit_code()})"
                elif now > sl.deadline:
                    item_ref = sl.current_item
                    err_str = f"Video decode timed out after {self.decode_timeout_sec:.0f}s (killed hung C++ decoder)"
                else:
                    continue

                completed += 1
                need_more = next_idx < total_items
                new_sl = self._respawn_slot(idx_s, need_replacement=need_more)
                if new_sl is not None:
                    nxt = items[next_idx]
                    next_idx += 1
                    self._dispatch(new_sl, nxt)
                yield {
                    "path": item_ref["path"] if item_ref else "<unknown>",
                    "ok": False,
                    "error": err_str,
                    "reject_counts": {"decode_error": 1},
                }
                break

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for sl in self._slots:
            sl.terminate_hard()
        self._slots.clear()
        if self._sock_dir:
            shutil.rmtree(self._sock_dir, ignore_errors=True)
            self._sock_dir = None


def iter_decoded_videos_fault_tolerant(
    items: list[dict],
    videos_dir: str,
    basename_cache_path: Optional[str] = None,
    num_frames: int = 65,
    proxy_size: tuple[int, int] = (240, 416),
    num_workers: int = 4,
    decord_num_threads: int = 1,
    max_decode_frames: int = 600,
    decode_timeout_sec: int = 30,
    max_video_size_mb: float = 500.0,
    allow_walk_fallback: bool = True,
) -> Iterator[dict]:
    """
    Convenience generator wrapping `FaultTolerantVideoDecodePool` for fault-tolerant video decoding.
    """
    if not items:
        return
    with FaultTolerantVideoDecodePool(
        videos_dir=videos_dir,
        basename_cache_path=basename_cache_path,
        num_frames=num_frames,
        proxy_size=proxy_size,
        num_workers=num_workers,
        decord_num_threads=decord_num_threads,
        max_decode_frames=max_decode_frames,
        decode_timeout_sec=decode_timeout_sec,
        max_video_size_mb=max_video_size_mb,
        allow_walk_fallback=allow_walk_fallback,
    ) as pool:
        pool.start(max_slots=len(items))
        yield from pool.iter_results(items)


def _cli_worker_entry() -> None:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--sock_path", type=str, default=None)
    p.add_argument("--tcp_port", type=int, default=0)
    p.add_argument("--auth_token", type=str, default="")
    p.add_argument("--parent_pid", type=int, default=0)
    p.add_argument("--cfg_json", type=str, required=True)
    args = p.parse_args()

    if os.name != "nt":
        try:
            os.setsid()
        except OSError:
            pass
        if sys.platform.startswith("linux"):
            try:
                import ctypes

                libc = ctypes.CDLL(None, use_errno=True)
                libc.prctl(1, signal.SIGKILL, 0, 0, 0)
            except Exception:
                pass
            if args.parent_pid > 0 and os.getppid() != args.parent_pid:
                return

    cfg = json.loads(args.cfg_json)
    if "proxy_size" in cfg:
        cfg["proxy_size"] = tuple(cfg["proxy_size"])

    if args.sock_path:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(15.0)
        sock.connect(args.sock_path)
        sock.settimeout(None)
    elif args.tcp_port > 0:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(15.0)
        sock.connect(("127.0.0.1", int(args.tcp_port)))
        sock.settimeout(None)
    else:
        raise ValueError("Either `--sock_path` or `--tcp_port` must be provided.")

    _isolated_worker_loop(sock, cfg, auth_token=args.auth_token)


if __name__ == "__main__":
    _cli_worker_entry()
