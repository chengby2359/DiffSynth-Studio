"""
Lightweight, zero-PyTorch isolated video decode worker & fault-tolerant process pool.

Why this module MUST NOT import `torch`:
  1) Spawning 6 workers x 8 ranks (48 processes) finishes in ~0.1s instead of ~15s and saves ~40 GB host RAM;
  2) Zero CUDA / NCCL / OpenMP context inheritance or driver lock contention;
  3) Each worker communicates over its own private `Pipe` so if a corrupted MP4 triggers a C++ FFmpeg/decord
     infinite hang or `SIGSEGV` segfault, the parent process safely `SIGKILL`s ONLY that worker slot, records
     `decode_error`, and respawns a clean replacement worker without hanging or corrupting any shared Queue!
"""

from dataclasses import dataclass
import json
import multiprocessing as mp
from multiprocessing import connection
import os
import time
from typing import Iterator, Optional

import numpy as np
from PIL import Image

VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")


def build_basename_map(videos_dir: str) -> dict[str, str]:
    idx: dict[str, str] = {}
    if not os.path.isdir(videos_dir):
        return idx
    for root, _, files in os.walk(videos_dir):
        for fn in files:
            if fn.lower().endswith(VIDEO_EXTS):
                idx.setdefault(fn, os.path.join(root, fn))
    return idx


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
    ):
        self.videos_dir = videos_dir
        self.basename_cache_path = basename_cache_path
        self._basename_index: Optional[dict[str, str]] = None
        self.num_frames = int(num_frames)
        self.proxy_h, self.proxy_w = int(proxy_size[0]), int(proxy_size[1])
        self.decord_num_threads = max(1, int(decord_num_threads))
        self.max_decode_frames = max(self.num_frames, int(max_decode_frames))

        try:
            import decord  # noqa: F401
            self._has_decord = True
        except ImportError:
            self._has_decord = False
        try:
            import cv2  # noqa: F401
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
        """
        Use standard `decord.VideoReader(abs_path)` (avoiding `width=/height=` FFmpeg AVFilterGraph hangs)
        in 64-frame chunks (~380MB peak temp buffer instead of 3.7GB) + fast crop-before-resize.
        """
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
        try:
            abs_path = self._resolve_path(rel_path)
            if os.path.getsize(abs_path) < 1024:
                raise ValueError(f"Empty or truncated video file (<1KB): `{abs_path}`")
            if self._has_decord:
                try:
                    proxy_frames, detected_fps = self._decode_with_decord_chunked(abs_path)
                except ValueError as ve:
                    if "Short video" in str(ve):
                        raise
                    proxy_frames, detected_fps = self._decode_with_imageio(abs_path)
                except Exception as decord_err:
                    try:
                        proxy_frames, detected_fps = self._decode_with_imageio(abs_path)
                    except Exception as imgio_err:
                        raise RuntimeError(f"decord failed ({decord_err}); imageio failed ({imgio_err})") from imgio_err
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
            # Optional test hooks for unit testing segfault & C++ hang recovery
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
    proc: mp.Process
    conn: connection.Connection
    busy: bool = False
    current_item: Optional[dict] = None
    started_at: float = 0.0


def iter_decoded_videos_fault_tolerant(
    items: list[dict],
    videos_dir: str,
    basename_cache_path: Optional[str] = None,
    num_frames: int = 65,
    proxy_size: tuple[int, int] = (240, 416),
    num_workers: int = 4,
    decord_num_threads: int = 1,
    max_decode_frames: int = 600,
    decode_timeout_sec: int = 45,
) -> Iterator[dict]:
    """
    Yield decoded proxy videos (out-of-order across workers to avoid head-of-line blocking) with full
    process isolation:
      - If `num_workers <= 0`, decodes synchronously in-process;
      - If `num_workers > 0`, spawns lightweight non-PyTorch workers over private `Pipe`s;
      - Automatically recovers from C++ FFmpeg/decord infinite hangs (`decode_timeout_sec`) or `SIGSEGV`
        segfaults by killing/replacing only the affected worker slot and yielding `decode_error`.
    """
    if not items:
        return

    decoder_cfg = {
        "videos_dir": videos_dir,
        "basename_cache_path": basename_cache_path,
        "num_frames": num_frames,
        "proxy_size": proxy_size,
        "decord_num_threads": decord_num_threads,
        "max_decode_frames": max_decode_frames,
    }

    if num_workers <= 0:
        decoder = SingleProcessVideoDecoder(**decoder_cfg)
        for it in items:
            yield decoder.decode_item(it)
        return

    ctx = mp.get_context("spawn")
    n_slots = min(int(num_workers), len(items))
    timeout_s = max(5.0, float(decode_timeout_sec)) if decode_timeout_sec > 0 else 3600.0

    def _spawn_slot(slot_id: int) -> _WorkerSlot:
        p_conn, c_conn = ctx.Pipe(duplex=True)
        proc = ctx.Process(target=_isolated_worker_loop, args=(c_conn, decoder_cfg), daemon=True)
        proc.start()
        c_conn.close()
        return _WorkerSlot(slot_id=slot_id, proc=proc, conn=p_conn)

    def _kill_and_respawn(slot: _WorkerSlot, need_replacement: bool) -> Optional[_WorkerSlot]:
        try:
            slot.conn.close()
        except Exception:
            pass
        try:
            if slot.proc.is_alive():
                slot.proc.kill()
            slot.proc.join(timeout=2.0)
        except Exception:
            pass
        return _spawn_slot(slot.slot_id) if need_replacement else None

    slots: list[_WorkerSlot] = []
    next_idx = 0
    total_items = len(items)
    completed = 0

    try:
        for sid in range(n_slots):
            sl = _spawn_slot(sid)
            sl.current_item = items[next_idx]
            sl.started_at = time.time()
            sl.busy = True
            sl.conn.send(sl.current_item)
            next_idx += 1
            slots.append(sl)

        while completed < total_items:
            busy_slots = [s for s in slots if s.busy]
            if not busy_slots:
                break

            ready_conns = connection.wait([s.conn for s in busy_slots], timeout=0.25)
            ready_set = set(ready_conns)
            now = time.time()

            for idx_s, sl in enumerate(list(slots)):
                if not sl.busy:
                    continue

                # Case 1: Pipe has data ready (or closed on worker crash)
                if sl.conn in ready_set:
                    item_ref = sl.current_item
                    try:
                        res = sl.conn.recv()
                        sl.busy = False
                        sl.current_item = None
                        completed += 1
                        if next_idx < total_items:
                            sl.current_item = items[next_idx]
                            sl.started_at = time.time()
                            sl.busy = True
                            sl.conn.send(sl.current_item)
                            next_idx += 1
                        yield res
                        continue
                    except (EOFError, OSError) as crash_err:
                        exit_code = sl.proc.exitcode
                        err_str = f"Worker crashed (exitcode={exit_code}, {crash_err})"
                        completed += 1
                        need_more = next_idx < total_items
                        new_sl = _kill_and_respawn(sl, need_replacement=need_more)
                        if new_sl is not None:
                            new_sl.current_item = items[next_idx]
                            new_sl.started_at = time.time()
                            new_sl.busy = True
                            new_sl.conn.send(new_sl.current_item)
                            next_idx += 1
                            slots[idx_s] = new_sl
                        else:
                            sl.busy = False
                        yield {
                            "path": item_ref["path"] if item_ref else "<unknown>",
                            "ok": False,
                            "error": err_str,
                            "reject_counts": {"decode_error": 1},
                        }
                        continue

                # Case 2: Worker died silently before Pipe woke up
                if not sl.proc.is_alive():
                    item_ref = sl.current_item
                    err_str = f"Worker process terminated unexpectedly (exitcode={sl.proc.exitcode})"
                    completed += 1
                    need_more = next_idx < total_items
                    new_sl = _kill_and_respawn(sl, need_replacement=need_more)
                    if new_sl is not None:
                        new_sl.current_item = items[next_idx]
                        new_sl.started_at = time.time()
                        new_sl.busy = True
                        new_sl.conn.send(new_sl.current_item)
                        next_idx += 1
                        slots[idx_s] = new_sl
                    else:
                        sl.busy = False
                    yield {
                        "path": item_ref["path"] if item_ref else "<unknown>",
                        "ok": False,
                        "error": err_str,
                        "reject_counts": {"decode_error": 1},
                    }
                    continue

                # Case 3: Worker stuck inside C++ FFmpeg / decord beyond wall-clock timeout
                if now - sl.started_at > timeout_s:
                    item_ref = sl.current_item
                    err_str = f"Video decode timed out after {timeout_s:.0f}s (killed hung worker)"
                    completed += 1
                    need_more = next_idx < total_items
                    new_sl = _kill_and_respawn(sl, need_replacement=need_more)
                    if new_sl is not None:
                        new_sl.current_item = items[next_idx]
                        new_sl.started_at = time.time()
                        new_sl.busy = True
                        new_sl.conn.send(new_sl.current_item)
                        next_idx += 1
                        slots[idx_s] = new_sl
                    else:
                        sl.busy = False
                    yield {
                        "path": item_ref["path"] if item_ref else "<unknown>",
                        "ok": False,
                        "error": err_str,
                        "reject_counts": {"decode_error": 1},
                    }
    finally:
        for sl in slots:
            try:
                if sl.proc.is_alive():
                    try:
                        sl.conn.send(None)
                    except Exception:
                        pass
                    sl.proc.join(timeout=0.5)
                    if sl.proc.is_alive():
                        sl.proc.kill()
                        sl.proc.join(timeout=1.0)
            except Exception:
                pass
            try:
                sl.conn.close()
            except Exception:
                pass
