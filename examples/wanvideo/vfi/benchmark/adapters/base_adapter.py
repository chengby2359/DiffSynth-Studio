from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from abc import ABC, abstractmethod
from typing import Callable, Optional

os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")

import torch
import torch.distributed as dist
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from examples.wanvideo.vfi.benchmark.efficiency_profiler import (
    TaskEfficiencyProfiler,
    query_device_memory_gib,
    reset_device_peak_memory,
    save_efficiency_summary,
    sync_and_perf_counter,
)
from examples.wanvideo.vfi.benchmark.manifest_schema import (
    CLIP_META_FILENAME,
    CLIP_META_VERSION,
    SPATIAL_PROTOCOLS,
    BenchmarkClipTask,
    BenchmarkManifest,
    build_path_fingerprint,
    clip_prediction_dir,
    compute_infer_config_hash,
    enable_offline_environment,
    format_spatial_target_size,
    has_complete_clip_outputs,
    is_first_window_manifest,
    is_offline_mode,
    load_persisted_clip_efficiency_records,
    load_task_input_and_gt_frames,
    prepare_fresh_overwrite_dir,
    resolve_tri_state_bool,
    save_clip_outputs,
    save_input_low_video_if_needed,
    should_allow_legacy_unmarked_clips,
    validate_skip_existing_run_meta,
    write_json_atomic,
)
from examples.wanvideo.vfi.benchmark.render_previews import (
    build_side_by_side_frames,
    save_preview_video,
)


def torch_load_compat(path: str, map_location: str = "cpu"):
    """Load PyTorch checkpoints across PyTorch 1.x (no `weights_only` arg) and PyTorch 2.6+ (`weights_only=True` default)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def interpolate_sequence_via_pairwise_2x(
    keyframes: list[Image.Image],
    interp_factor: int,
    pair_2x_fn: Callable[[Image.Image, Image.Image], tuple[Image.Image, int]],
) -> tuple[list[Image.Image], int]:
    """
    Recursively lift a 2x pairwise interpolator (such as `EDEN` or `LDMVFI`) to power-of-two multi-frame
    factors (`2x`, `4x`, `8x`, `16x`, `32x`), following the standard recursive bisection protocol used in
    LDMVFI (Appendix I) and LDF-VFI (Sec. 4.2), while accumulating total NFE across all recursive calls.

    For `N` keyframes and factor `R = 2^k`:
      - Each of the `(N - 1)` intervals performs `R - 1` pairwise calls (`(N - 1) * (R - 1)` total calls).
    """
    if interp_factor < 2 or (interp_factor & (interp_factor - 1)) != 0:
        raise ValueError(
            f"`interpolate_sequence_via_pairwise_2x` requires power-of-2 interp_factor (2, 4, 8, 16, ...), got {interp_factor}."
        )
    levels = int(round(math.log2(interp_factor)))
    total_nfe = 0

    def _bisect_interval(img_left: Image.Image, img_right: Image.Image, depth: int) -> list[Image.Image]:
        nonlocal total_nfe
        mid_img, step_nfe = pair_2x_fn(img_left, img_right)
        total_nfe += int(step_nfe)
        if depth == 1:
            return [img_left, mid_img, img_right]
        left_seq = _bisect_interval(img_left, mid_img, depth - 1)
        right_seq = _bisect_interval(mid_img, img_right, depth - 1)
        return left_seq + right_seq[1:]

    full_seq: list[Image.Image] = []
    for seg_i in range(len(keyframes) - 1):
        seg_frames = _bisect_interval(keyframes[seg_i], keyframes[seg_i + 1], levels)
        if seg_i == 0:
            full_seq.extend(seg_frames)
        else:
            full_seq.extend(seg_frames[1:])
    return full_seq, total_nfe


def interpolate_sequence_via_arbitrary_pair(
    keyframes: list[Image.Image],
    interp_factor: int,
    interval_fn: Callable[[Image.Image, Image.Image, int], tuple[list[Image.Image], int]],
) -> tuple[list[Image.Image], int]:
    """
    Lift an arbitrary-timestep pairwise interpolator (`RIFE`, `GIMM-VFI`, `BiM-VFI`) over `N` keyframes.
    `interval_fn(img0, img1, interp_factor)` must return `(intermediate_frames_of_length_R_minus_1, nfe)`.
    """
    full_seq: list[Image.Image] = []
    total_nfe = 0
    for seg_i in range(len(keyframes) - 1):
        img0 = keyframes[seg_i]
        img1 = keyframes[seg_i + 1]
        mids, step_nfe = interval_fn(img0, img1, interp_factor)
        if len(mids) != interp_factor - 1:
            raise RuntimeError(
                f"Expected {interp_factor - 1} intermediate frames from interval_fn, got {len(mids)}."
            )
        total_nfe += int(step_nfe)
        if seg_i == 0:
            full_seq.append(img0)
        full_seq.extend(mids)
        full_seq.append(img1)
    return full_seq, total_nfe


def run_cli_pair_command(
    cli_template: str,
    img0: Image.Image,
    img1: Image.Image,
    extra_vars: Optional[dict] = None,
) -> list[Image.Image]:
    """
    Helper for running an external repository's CLI script in an isolated Conda environment via template placeholders:
      `{frame0}`, `{frame1}`, `{out_dir}` (plus any `extra_vars`, e.g. `{repo_dir}`, `{ckpt}`, `{interp_factor}`).
    """
    with tempfile.TemporaryDirectory(prefix="vfi_ext_pair_") as tmp_dir:
        f0 = os.path.join(tmp_dir, "frame_0.png")
        f1 = os.path.join(tmp_dir, "frame_1.png")
        out_dir = os.path.join(tmp_dir, "outputs")
        os.makedirs(out_dir, exist_ok=True)
        img0.convert("RGB").save(f0)
        img1.convert("RGB").save(f1)

        fmt_kwargs = {"frame0": f0, "frame1": f1, "out_dir": out_dir}
        if extra_vars:
            fmt_kwargs.update(extra_vars)
        cmd = cli_template.format(**fmt_kwargs)
        subprocess.run(cmd, shell=True, check=True)

        produced = []
        for root, dirs, files in os.walk(out_dir):
            dirs.sort()
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    produced.append(os.path.join(root, fn))
        if not produced:
            raise RuntimeError(f"External CLI `{cmd}` produced no image files in `{out_dir}`.")
        out_imgs = []
        for p in produced:
            with Image.open(p) as im:
                out_imgs.append(im.convert("RGB"))
        return out_imgs


class ExternalVFIAdapter(ABC):
    """
    Standardized base runner for external open-source VFI baselines (`RIFE`, `GIMM-VFI`, `BiM-VFI`,
    `EDEN`, `LDF-VFI`, `LDMVFI`). Ensures identical spatial preprocessing (`resize_crop_480p` vs `native_pad`),
    canonical lossless PNG output directory layout, and synchronized task-level efficiency accounting.
    """

    method_name: str = "external_vfi"

    @classmethod
    def build_arg_parser(cls) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=f"Benchmark adapter for `{cls.method_name}`.")
        parser.add_argument("--manifest", type=str, required=True, help="Path to benchmark manifest JSON.")
        parser.add_argument("--output_dir", type=str, required=True, help="Canonical method output directory.")
        parser.add_argument("--repo_dir", type=str, required=True, help=f"Local clone path of `{cls.method_name}` repo.")
        parser.add_argument("--ckpt_path", type=str, default=None, help="Path to pretrained checkpoint file or folder.")
        parser.add_argument("--method_tag", type=str, default=None)
        parser.add_argument("--spatial_protocol", choices=SPATIAL_PROTOCOLS, default="resize_crop_480p")
        parser.add_argument("--height", type=int, default=480)
        parser.add_argument("--width", type=int, default=832)
        parser.add_argument("--offline", action="store_true", help="Enforce pure-offline environment variables.")
        parser.add_argument("--warmup_runs", type=int, default=1)
        parser.add_argument("--max_clips", type=int, default=None)
        parser.add_argument("--skip_existing", action="store_true")
        parser.add_argument(
            "--save_preview_videos",
            type=int,
            default=4,
            help="Save up to N side-by-side preview MP4s under `<output_dir>/previews/` (0=none, <0=all).",
        )
        parser.add_argument(
            "--preview_fps",
            type=float,
            default=None,
            help="Optional explicit FPS override for saved preview MP4s under `<output_dir>/previews/`.",
        )
        parser.add_argument(
            "--preview_fps_mode",
            choices=("auto", "input", "output"),
            default="auto",
            help=(
                "Default FPS for `<output_dir>/previews/` when `--preview_fps` is omitted (`auto`: input FPS for "
                "`low_fps_input`, output/GT FPS for `gt_subsample`; or force `input` / `output`)."
            ),
        )
        parser.add_argument(
            "--save_video",
            type=str,
            default="auto",
            help="Export standalone audio-free MP4 under `<output_dir>/videos/` (`auto`: True for `low_fps_input`, False for GT; or `true`/`false`/`1`/`0`).",
        )
        parser.add_argument(
            "--save_pngs",
            type=str,
            default="auto",
            help="Save lossless PNG frames under `<output_dir>/predictions/` (`auto`: True for GT & first-window low-FPS, False for full-video low-FPS; or `true`/`false`/`1`/`0`).",
        )
        parser.add_argument(
            "--output_fps",
            type=float,
            default=None,
            help="Optional explicit numeric FPS override for exported `videos/*.mp4` (overrides `--video_fps_mode`).",
        )
        parser.add_argument(
            "--video_fps_mode",
            choices=("auto", "input", "output"),
            default="auto",
            help=(
                "Default FPS for `<output_dir>/videos/*.mp4` when `--output_fps` is omitted (`auto`: input FPS for "
                "`low_fps_input` so FPS is NOT multiplied by interp_factor, GT/output FPS for `gt_subsample`; "
                "or force `input` / `output`)."
            ),
        )
        parser.add_argument("--video_quality", type=int, default=7, help="MP4 encoding quality (1-10, default: 7).")
        parser.add_argument(
            "--save_input_low_dir",
            type=str,
            default=None,
            help="Optional directory to write preprocessed low-FPS reference MP4s (audio discarded; defaults to `<output_dir>/input_low` in `low_fps_input` mode).",
        )
        parser.add_argument(
            "--no_save_input_low",
            action="store_true",
            help="Disable exporting preprocessed low-FPS reference MP4s in `low_fps_input` mode.",
        )
        parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
        parser.add_argument(
            "--cli_template",
            type=str,
            default=None,
            help="Optional shell command override using `{repo_dir}`, `{ckpt}`, `{frame0}`, `{frame1}`, `{out_dir}`, `{interp_factor}`.",
        )
        cls.add_custom_args(parser)
        return parser

    @classmethod
    def add_custom_args(cls, parser: argparse.ArgumentParser) -> None:
        pass

    def __init__(self, args: argparse.Namespace):
        self.args = args
        if args.offline:
            enable_offline_environment()
        self.repo_dir = os.path.abspath(args.repo_dir)
        if not os.path.isdir(self.repo_dir):
            raise FileNotFoundError(f"`--repo_dir` does not exist: `{self.repo_dir}`")
        if self.repo_dir not in sys.path:
            sys.path.insert(0, self.repo_dir)
        self.is_dist = False
        self.rank = 0
        self.world_size = 1
        self.local_rank = 0
        self._owns_dist_group = False
        self._init_distributed()
        try:
            self.setup_model()
        except Exception:
            if self.is_dist and self._owns_dist_group and dist.is_initialized():
                dist.destroy_process_group()
            raise

    def _init_distributed(self) -> None:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size <= 1:
            return
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available() and str(self.args.device).startswith("cuda"):
            torch.cuda.set_device(local_rank)
            self.args.device = f"cuda:{local_rank}"
        # Pure CPU-side `barrier` / `all_gather_object` only: use `gloo` to avoid NCCL's 480s watchdog abort.
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="env://",
                timeout=datetime.timedelta(hours=12),
            )
            self._owns_dist_group = True
        self.is_dist = True
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank

    @abstractmethod
    def setup_model(self) -> None:
        """Load external model weights once into `self.args.device` (unless `--cli_template` is used)."""

    @abstractmethod
    def interpolate_clip(
        self,
        keyframes: list[Image.Image],
        task: BenchmarkClipTask,
    ) -> tuple[list[Image.Image], int]:
        """Return `(full_predicted_frames_of_length_task.num_frames, total_nfe)`."""

    def _build_infer_compat_config(self, manifest: BenchmarkManifest) -> dict:
        excluded = {
            "manifest",
            "output_dir",
            "method_tag",
            "offline",
            "warmup_runs",
            "max_clips",
            "skip_existing",
            "save_preview_videos",
            "preview_fps",
            "save_video",
            "save_pngs",
            "output_fps",
            "video_quality",
            "save_input_low_dir",
            "no_save_input_low",
            "device",
            "height",
            "width",
            "repo_dir",
            "ckpt_path",
            "spatial_protocol",
            "cli_template",
        }
        custom_args = {
            k: v
            for k, v in sorted(vars(self.args).items())
            if k not in excluded
        }
        return {
            "method": self.method_name,
            "manifest_hash": manifest.manifest_hash,
            "spatial_protocol": self.args.spatial_protocol,
            "target_480p_size": format_spatial_target_size(
                self.args.spatial_protocol, self.args.width, self.args.height
            ),
            "repo_dir": self.repo_dir,
            "ckpt_path": os.path.abspath(self.args.ckpt_path) if self.args.ckpt_path else None,
            "ckpt_path_fp": build_path_fingerprint(self.args.ckpt_path),
            "cli_template": self.args.cli_template,
            "custom_args": custom_args,
        }

    def run(self) -> None:
        try:
            self._run_impl()
            if self.is_dist and dist.is_initialized():
                dist.barrier()
        finally:
            if self.is_dist and self._owns_dist_group and dist.is_initialized():
                dist.destroy_process_group()

    def _run_impl(self) -> None:
        manifest = BenchmarkManifest.load(self.args.manifest)
        clips = manifest.clips[: self.args.max_clips] if self.args.max_clips is not None else manifest.clips
        abs_out = os.path.abspath(self.args.output_dir)
        method_tag = self.args.method_tag or self.method_name
        infer_config = self._build_infer_compat_config(manifest)
        infer_config_hash = compute_infer_config_hash(infer_config)

        save_video_flag = resolve_tri_state_bool(
            getattr(self.args, "save_video", "auto"),
            default_val=(not manifest.has_gt),
            arg_name="--save_video",
        )
        save_pngs_flag = resolve_tri_state_bool(
            getattr(self.args, "save_pngs", "auto"),
            default_val=(manifest.has_gt or is_first_window_manifest(manifest)),
            arg_name="--save_pngs",
        )
        if not save_pngs_flag and not save_video_flag:
            raise ValueError("At least one of `--save_pngs` or `--save_video` must be enabled.")

        if getattr(self.args, "no_save_input_low", False):
            input_low_dir = None
        elif getattr(self.args, "save_input_low_dir", None):
            input_low_dir = os.path.abspath(self.args.save_input_low_dir)
        elif not manifest.has_gt:
            input_low_dir = os.path.join(abs_out, "input_low")
        else:
            input_low_dir = None

        existing_meta = validate_skip_existing_run_meta(abs_out, infer_config) if self.args.skip_existing else None
        allow_legacy_unmarked = should_allow_legacy_unmarked_clips(existing_meta) if self.args.skip_existing else False

        save_preview_limit = int(getattr(self.args, "save_preview_videos", 0))
        preview_fps_override = getattr(self.args, "preview_fps", None)
        output_fps_override = getattr(self.args, "output_fps", None)
        video_quality = int(getattr(self.args, "video_quality", 7))

        if self.rank == 0:
            os.makedirs(abs_out, exist_ok=True)
            if save_preview_limit != 0:
                os.makedirs(os.path.join(abs_out, "previews"), exist_ok=True)
            if input_low_dir is not None:
                os.makedirs(input_low_dir, exist_ok=True)
            run_meta_path = os.path.join(abs_out, "run_meta.json")
            if not self.args.skip_existing:
                prepare_fresh_overwrite_dir(abs_out)
            if (not self.args.skip_existing) or (not os.path.isfile(run_meta_path)):
                write_json_atomic(
                    run_meta_path,
                    {
                        "status": "running",
                        "method": self.method_name,
                        "method_tag": method_tag,
                        "repo_dir": self.repo_dir,
                        "ckpt_path": self.args.ckpt_path,
                        "manifest_name": manifest.name,
                        "manifest_hash": manifest.manifest_hash,
                        "task_mode": manifest.task_mode,
                        "dataset": manifest.dataset,
                        "subset": manifest.subset,
                        "interp_factor": manifest.interp_factor,
                        "spatial_protocol": self.args.spatial_protocol,
                        "target_480p_size": infer_config["target_480p_size"],
                        "save_pngs": save_pngs_flag,
                        "save_video": save_video_flag,
                        "offline": is_offline_mode(self.args.offline),
                        "infer_config": infer_config,
                        "infer_config_hash": infer_config_hash,
                        "clip_meta_version": CLIP_META_VERSION,
                        "num_total_clips": len(clips),
                        "num_failed_clips": 0,
                        "failed_clips": [],
                        "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    },
                )
            if self.is_dist:
                out_modes = []
                if save_video_flag:
                    out_modes.append("mp4")
                if save_pngs_flag:
                    out_modes.append("png")
                print(
                    f"[{method_tag}] Manifest: `{manifest.name}` ({len(clips)} clips, {manifest.interp_factor}x, mode={manifest.task_mode}) | "
                    f"Protocol: `{self.args.spatial_protocol}` | Outputs: {'+'.join(out_modes)} | GPUs: {self.world_size} | "
                    f"Offline: {is_offline_mode(self.args.offline)}",
                    flush=True,
                )

        if self.is_dist:
            dist.barrier()

        pending_items: list[tuple[int, BenchmarkClipTask]] = []
        skipped_count = 0
        for idx, task in enumerate(clips):
            if self.args.skip_existing and has_complete_clip_outputs(
                abs_out,
                task.clip_id,
                task.num_frames,
                require_pngs=save_pngs_flag,
                require_video=save_video_flag,
                expected_config_hash=infer_config_hash,
                allow_legacy_unmarked=allow_legacy_unmarked,
            ):
                skipped_count += 1
                if not self.is_dist:
                    print(f"[{method_tag} | {idx + 1}/{len(clips)}] Skipping existing `{task.clip_id}`.", flush=True)
                continue
            pending_items.append((idx, task))

        if self.is_dist and self.rank == 0 and skipped_count > 0:
            print(
                f"[{method_tag}] Skipped {skipped_count}/{len(clips)} existing clips; "
                f"sharding {len(pending_items)} remaining clips across {self.world_size} ranks.",
                flush=True,
            )

        my_items = pending_items[self.rank :: self.world_size] if self.is_dist else pending_items

        profiler = TaskEfficiencyProfiler(device=self.args.device)
        local_failures: list[dict] = []
        exec_idx = 0

        for local_i, (global_idx, task) in enumerate(my_items):
            prefix = (
                f"[{method_tag} | GPU {self.rank}/{self.world_size} | {local_i + 1}/{len(my_items)}]"
                if self.is_dist
                else f"[{method_tag} | {global_idx + 1}/{len(clips)}]"
            )
            try:
                keyframes, eval_gt, clip_out_fps, clip_in_fps = load_task_input_and_gt_frames(
                    task,
                    spatial_protocol=self.args.spatial_protocol,
                    target_height=self.args.height,
                    target_width=self.args.width,
                )

                if exec_idx == 0 and self.args.warmup_runs > 0:
                    for _ in range(self.args.warmup_runs):
                        _ = self.interpolate_clip(keyframes, task)

                reset_device_peak_memory(self.args.device)
                t0 = sync_and_perf_counter(self.args.device)
                pred_frames, total_nfe = self.interpolate_clip(keyframes, task)
                t1 = sync_and_perf_counter(self.args.device)
                mem_stats = query_device_memory_gib(self.args.device)

                target_size = keyframes[0].size
                pred_frames = [
                    im.resize(target_size, Image.BICUBIC) if im.size != target_size else im
                    for im in pred_frames
                ]
                if len(pred_frames) != task.num_frames:
                    raise RuntimeError(
                        f"Adapter `{method_tag}` returned {len(pred_frames)} frames, expected {task.num_frames}."
                    )

                video_fps_mode = str(getattr(self.args, "video_fps_mode", "auto") or "auto").lower()
                if output_fps_override is not None:
                    eff_video_fps = float(output_fps_override)
                elif video_fps_mode == "input" or (video_fps_mode == "auto" and not task.has_gt):
                    eff_video_fps = float(clip_in_fps)
                else:
                    eff_video_fps = float(clip_out_fps)
                eff_in_fps = float(clip_in_fps)

                rec = profiler.record_clip(
                    clip_id=task.clip_id,
                    e2e_s=t1 - t0,
                    num_input_frames=len(keyframes),
                    num_output_frames=task.num_frames,
                    num_interpolated_frames=len(task.interp_positions),
                    resolution=target_size,
                    total_nfe=total_nfe,
                    is_steady_state=bool(self.args.warmup_runs > 0 or exec_idx > 0),
                    mem_stats=mem_stats,
                )
                save_clip_outputs(
                    frames=pred_frames,
                    method_out_dir=abs_out,
                    clip_id=task.clip_id,
                    fps=eff_video_fps,
                    save_pngs=save_pngs_flag,
                    save_video=save_video_flag,
                    video_quality=video_quality,
                    config_hash=infer_config_hash,
                    efficiency_record=rec,
                )

                if input_low_dir is not None:
                    save_input_low_video_if_needed(
                        keyframes=keyframes,
                        input_low_dir=input_low_dir,
                        clip_id=task.clip_id,
                        input_fps=eff_in_fps,
                        quality=video_quality,
                        overwrite=False,
                    )

                save_preview = save_preview_limit < 0 or global_idx < save_preview_limit
                if save_preview:
                    try:
                        cmp_frames = build_side_by_side_frames(
                            keyframes, pred_frames, vfi_stride=task.interp_factor, gt_frames=eval_gt
                        )
                        safe_name = task.clip_id.replace("/", "__")
                        preview_path = os.path.join(abs_out, "previews", f"{safe_name}_{method_tag}.mp4")
                        preview_fps_mode = str(getattr(self.args, "preview_fps_mode", "auto") or "auto").lower()
                        if preview_fps_override is not None:
                            prev_fps = float(preview_fps_override)
                        elif preview_fps_mode == "input" or (preview_fps_mode == "auto" and not task.has_gt):
                            prev_fps = float(clip_in_fps)
                        else:
                            prev_fps = float(clip_out_fps)
                        save_preview_video(cmp_frames, preview_path, fps=prev_fps, quality=video_quality)
                    except Exception as prev_err:
                        print(f"[{method_tag}] Warning: failed to write preview MP4 for `{task.clip_id}`: {prev_err}", flush=True)
                exec_idx += 1
                print(
                    f"{prefix} Done `{task.clip_id}` ({rec['resolution']}) | "
                    f"E2E={rec['e2e_s']:.3f}s (NFE={total_nfe})",
                    flush=True,
                )
            except Exception as e:
                fail_entry = {"clip_id": task.clip_id, "error": str(e)}
                if self.is_dist:
                    fail_entry["rank"] = self.rank
                local_failures.append(fail_entry)
                print(f"{prefix} FAILED `{task.clip_id}`: {e}\n{traceback.format_exc()}", flush=True)

        if self.is_dist:
            gathered_recs = [None for _ in range(self.world_size)]
            gathered_fails = [None for _ in range(self.world_size)]
            dist.all_gather_object(gathered_recs, profiler.records)
            dist.all_gather_object(gathered_fails, local_failures)
            all_recs = [item for sub in gathered_recs for item in sub]
            failures = [item for sub in gathered_fails for item in sub]
        else:
            all_recs = profiler.records
            failures = local_failures

        if self.rank == 0:
            eff_path = os.path.join(abs_out, "efficiency_summary.json")
            had_existing_eff = os.path.isfile(eff_path)
            persisted_eff = (
                load_persisted_clip_efficiency_records(
                    abs_out,
                    [t.clip_id for t in clips],
                    expected_config_hash=infer_config_hash,
                )
                if self.args.skip_existing
                else None
            )
            save_efficiency_summary(
                path=eff_path,
                method_tag=method_tag,
                new_records=all_recs,
                measured_task_tflops=profiler.measured_task_tflops,
                merge_existing=self.args.skip_existing,
                persisted_records=persisted_eff,
                num_total_clips=len(clips),
            )
            all_have_clip_meta = all(
                os.path.isfile(os.path.join(clip_prediction_dir(abs_out, t.clip_id), CLIP_META_FILENAME))
                for t in clips
            )
            run_meta = {
                "status": "completed" if len(failures) == 0 else "completed_with_failures",
                "method": self.method_name,
                "method_tag": method_tag,
                "repo_dir": self.repo_dir,
                "ckpt_path": self.args.ckpt_path,
                "manifest_name": manifest.name,
                "manifest_hash": manifest.manifest_hash,
                "task_mode": manifest.task_mode,
                "dataset": manifest.dataset,
                "subset": manifest.subset,
                "interp_factor": manifest.interp_factor,
                "spatial_protocol": self.args.spatial_protocol,
                "target_480p_size": infer_config["target_480p_size"],
                "save_pngs": save_pngs_flag,
                "save_video": save_video_flag,
                "offline": is_offline_mode(self.args.offline),
                "infer_config": infer_config,
                "infer_config_hash": infer_config_hash,
                "num_total_clips": len(clips),
                "num_failed_clips": len(failures),
                "failed_clips": failures,
                "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
            if not (allow_legacy_unmarked and not all_have_clip_meta):
                run_meta["clip_meta_version"] = CLIP_META_VERSION
            write_json_atomic(os.path.join(abs_out, "run_meta.json"), run_meta)
            if self.args.skip_existing and not all_recs and had_existing_eff:
                print(
                    f"[{method_tag}] Preserved existing `efficiency_summary.json` (no new clips run) and updated `run_meta.json` under `{abs_out}`.",
                    flush=True,
                )
            else:
                print(f"[{method_tag}] Saved predictions & `efficiency_summary.json` to `{abs_out}`.", flush=True)
