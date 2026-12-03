"""Isolated OpenVidHD decoding with a deadline for each video's decode and RGB transfer."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
import json
import multiprocessing as mp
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
            import cv2

            cv2.setNumThreads(1)  # Resizes already run in parallel across decode workers.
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
        # A 64-frame RGB batch at 1080p consumes 380 MiB before asnumpy() copies it.
        # Measure the first frame to bound both allocations, including for 4K sources.
        first = vr.get_batch([0]).asnumpy()[0]
        out[0] = fast_crop_and_resize_frame(first, th, tw, self._has_cv2)
        chunk = max(1, min(64, (16 * 1024**2) // first.nbytes))
        del first
        for start in range(1, total, chunk):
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
            out = np.empty((self.max_decode_frames, th, tw, 3), dtype=np.uint8)
            count = 0
            for idx, frame in zip(range(self.max_decode_frames), reader):
                out[idx] = fast_crop_and_resize_frame(np.asarray(frame), th, tw, self._has_cv2)
                count = idx + 1
            if count < self.num_frames:
                raise ValueError(f"Short video ({count} < {self.num_frames})")
            return out[:count], fps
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


# Metadata is a length-prefixed JSON object. RGB bytes follow the successful response
# header directly, so neither process builds a second serialized copy of the video.
_HEADER_SIZE = struct.Struct("!I")
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_WORKER_START_TIMEOUT = 60.0


def _set_deadline(sock: socket.socket, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("IPC deadline expired")
    sock.settimeout(remaining)


def _read_exactly(sock: socket.socket, target, deadline: Optional[float]) -> None:
    view = memoryview(target).cast("B")
    while view:
        if deadline is not None:
            _set_deadline(sock, deadline)
        received = sock.recv_into(view)
        if received == 0:
            raise EOFError("worker socket closed before message was complete")
        view = view[received:]


def _send_header(sock: socket.socket, message: dict) -> None:
    data = json.dumps(message, ensure_ascii=True).encode("ascii")
    if len(data) > _MAX_HEADER_BYTES:
        raise ValueError(f"Decoder metadata exceeds {_MAX_HEADER_BYTES} bytes")
    sock.sendall(_HEADER_SIZE.pack(len(data)) + data)


def _read_header(sock: socket.socket, deadline: Optional[float] = None) -> dict:
    prefix = bytearray(_HEADER_SIZE.size)
    _read_exactly(sock, prefix, deadline)
    (length,) = _HEADER_SIZE.unpack(prefix)
    if not 0 < length <= _MAX_HEADER_BYTES:
        raise ValueError(f"Invalid decoder metadata length {length}")
    data = bytearray(length)
    _read_exactly(sock, data, deadline)
    message = json.loads(data)
    if not isinstance(message, dict):
        raise ValueError("Expected a decoder metadata object")
    return message


def _isolated_worker_loop(sock: socket.socket, decoder_cfg: dict):
    with sock:
        decoder = SingleProcessVideoDecoder(**decoder_cfg)
        _send_header(sock, {"ready": True})
        while True:
            try:
                task = _read_header(sock)
            except EOFError:
                return
            test_mode = task.get("_test_fault_mode")
            if test_mode == "segfault":
                os._exit(139)
            if test_mode == "hang":
                time.sleep(3600)
            if test_mode == "partial_result":
                _send_header(sock, {"ok": True, "path": task["path"], "frame_count": decoder.num_frames})
                sock.sendall(b"\x00")
                time.sleep(10)
                return

            result = decoder.decode_item(task)
            frames = result.pop("proxy_frames", None)
            if frames is not None:
                result["frame_count"] = len(frames)
            _send_header(sock, result)
            if frames is not None:
                sock.sendall(memoryview(frames).cast("B"))
                del frames


def _worker_socketpair():
    if os.name != "nt":
        return socket.socketpair()
    # Python emulates socketpair with a blocking loopback accept on Windows. Bound
    # setup too, so a blocked loopback connection fails before consuming any video.
    with socket.socket() as listener, ExitStack() as cleanup:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(_WORKER_START_TIMEOUT)
        parent = socket.create_connection(listener.getsockname(), timeout=_WORKER_START_TIMEOUT)
        cleanup.callback(parent.close)
        child, peer = listener.accept()
        cleanup.callback(child.close)
        if peer != parent.getsockname():
            raise ConnectionError("Unexpected peer connecting to Windows decode worker socket")
        parent.settimeout(None)
        child.settimeout(None)
        cleanup.pop_all()
        return parent, child


@dataclass
class _WorkerSlot:
    proc: object  # subprocess.Popen on POSIX, mp.Process on Windows
    sock: socket.socket
    ready: bool = False
    closed: bool = False

    @classmethod
    def start(cls, cfg: dict):
        parent, child = _worker_socketpair()
        try:
            if os.name == "nt":
                proc = mp.get_context("spawn").Process(target=_isolated_worker_loop, args=(child, cfg), daemon=True)
                proc.start()
            else:
                fd = child.fileno()
                proc = subprocess.Popen(
                    [sys.executable, "-u", os.path.abspath(__file__), "--worker_fd", str(fd),
                     "--parent_pid", str(os.getpid()), "--cfg_json", json.dumps(cfg)],
                    pass_fds=(fd,),
                    start_new_session=True,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
                )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        return cls(proc, parent)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.sock.close()
        if os.name == "nt":
            if self.proc.is_alive():
                self.proc.kill()
            self.proc.join(timeout=2)
            if self.proc.is_alive():
                raise RuntimeError(f"Decode worker {self.proc.pid} did not terminate")
            self.proc.close()
        else:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Decode worker {self.proc.pid} still alive 2s after SIGKILL") from exc

    def decode(self, item: dict, cfg: dict, timeout: float) -> dict:
        if not self.ready:
            try:
                message = _read_header(self.sock, time.monotonic() + _WORKER_START_TIMEOUT)
                if message != {"ready": True}:
                    raise ValueError(f"Unexpected decoder greeting {message!r}")
            except (OSError, EOFError, ValueError) as exc:
                pid = self.proc.pid
                self.close()
                raise RuntimeError(
                    f"Decode worker {pid} failed to start (ready timeout {_WORKER_START_TIMEOUT:g}s): {exc}"
                ) from exc
            self.ready = True

        deadline = time.monotonic() + timeout
        stage = "dispatch"
        try:
            _set_deadline(self.sock, deadline)
            _send_header(self.sock, item)
            stage = "decode / result header"
            result = _read_header(self.sock, deadline)
            if result.get("path") != item["path"] or type(result.get("ok")) is not bool:
                raise ValueError(f"Invalid decoder response for {item['path']!r}")
            if result["ok"]:
                stage = "RGB payload transfer"
                frame_count = result.pop("frame_count")
                if type(frame_count) is not int or not cfg["num_frames"] <= frame_count <= max(cfg["num_frames"], cfg["max_decode_frames"]):
                    raise ValueError(f"Invalid decoder frame count {frame_count}")
                frames = np.empty((frame_count, *cfg["proxy_size"], 3), dtype=np.uint8)
                _read_exactly(self.sock, frames, deadline)
                result["proxy_frames"] = frames
            return result
        except TimeoutError:
            error = f"Video decode timed out after {timeout:g}s during {stage} (worker pid={self.proc.pid})"
        except (EOFError, OSError) as exc:
            error = f"Decode worker {self.proc.pid} disconnected during {stage}: {exc}"
        try:
            self.close()
        except RuntimeError as exc:
            raise RuntimeError(f"Cannot recover worker for {item['path']!r}: {exc}") from exc
        return {"path": item["path"], "ok": False, "error": error, "reject_counts": {"decode_error": 1}}


def iter_decoded_videos_fault_tolerant(
    items: list[dict],
    videos_dir: str,
    basename_cache_path: Optional[str] = None,
    num_frames: int = 65,
    proxy_size: tuple[int, int] = (240, 416),
    num_workers: int = 4,
    decord_num_threads: int = 1,
    max_decode_frames: int = 600,
    decode_timeout_sec: int = 15,
    max_video_size_mb: float = 500.0,
) -> Iterator[dict]:
    """Decode in isolated workers and yield complete results as they become available."""
    if not items:
        return
    cfg = {
        "videos_dir": videos_dir,
        "basename_cache_path": basename_cache_path,
        "num_frames": num_frames,
        "proxy_size": list(proxy_size),
        "decord_num_threads": decord_num_threads,
        "max_decode_frames": max_decode_frames,
        "max_video_size_mb": max_video_size_mb,
    }
    if num_workers <= 0:
        decoder = SingleProcessVideoDecoder(**cfg)
        for item in items:
            yield decoder.decode_item(item)
        return

    n_slots = min(int(num_workers), len(items))
    timeout = float(decode_timeout_sec) if decode_timeout_sec > 0 else 3600.0
    remaining = iter(items)
    slots = []
    pending = {}
    # One parent I/O thread per slot continuously drains the socket while the caller
    # scores on the GPU. At most one result per slot can accumulate behind the caller.
    pool = ThreadPoolExecutor(max_workers=n_slots, thread_name_prefix="decode-ipc")
    try:
        for idx in range(n_slots):
            slot = _WorkerSlot.start(cfg)
            slots.append(slot)
            pending[pool.submit(slot.decode, next(remaining), cfg, timeout)] = idx
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            while completed:
                future = completed.pop()
                idx = pending.pop(future)
                result = future.result()
                del future
                item = next(remaining, None)
                if item is not None:
                    if slots[idx].closed:
                        slots[idx] = _WorkerSlot.start(cfg)
                    pending[pool.submit(slots[idx].decode, item, cfg, timeout)] = idx
                yield result
                del result
    finally:
        # Interrupt recv_into even on generator.close(), before joining I/O threads.
        with ExitStack() as cleanup:
            for slot in slots:
                cleanup.callback(slot.close)
                try:
                    slot.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            pool.shutdown(wait=True)


def _cli_worker_entry():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--worker_fd", type=int, required=True)
    p.add_argument("--parent_pid", type=int, required=True)
    p.add_argument("--cfg_json", type=str, required=True)
    args = p.parse_args()
    if sys.platform == "linux":
        import ctypes

        # A torchrun SIGTERM/SIGKILL can bypass the parent generator's finally block.
        # PR_SET_PDEATHSIG also stops a worker blocked in native code. Check the PID
        # after installing the signal in case the parent exited during Python startup.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            errno = ctypes.get_errno()
            raise OSError(errno, f"Setting decode worker parent-death signal: {os.strerror(errno)}")
        if os.getppid() != args.parent_pid:
            return
    cfg = json.loads(args.cfg_json)
    if "proxy_size" in cfg:
        cfg["proxy_size"] = tuple(cfg["proxy_size"])
    _isolated_worker_loop(socket.socket(fileno=args.worker_fd), cfg)


if __name__ == "__main__":
    _cli_worker_entry()
