import os
import sys
from typing import Optional

import numpy as np
import torch
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core import ModelConfig
from diffsynth.metrics.fid import FIDMetric
from diffsynth.models.fid import FIDModel
from examples.wanvideo.vfi.benchmark.prepare_metric_weights import resolve_metric_weight_paths


class OfflineFIDEvaluator:
    """
    Incremental, offline-capable FID accumulator over interpolated video frames.
    Avoids storing thousands of PIL images in RAM simultaneously by extracting 2048-D InceptionV3
    features clip-by-clip and computing exact float64 Fréchet distance via `FIDModel.frechet_distance`
    (pure PyTorch `torch.linalg.eigh`, zero `scipy` dependency).
    """

    def __init__(
        self,
        metric_weights_dir: Optional[str] = None,
        offline: bool = False,
        device: str = "cpu",
        batch_size: int = 32,
    ):
        self.device = device
        self.batch_size = batch_size
        self.available = False
        self.status_reason = "uninitialized"
        self.fid_model: Optional[FIDModel] = None
        self._gt_acts: list[torch.Tensor] = []
        self._pred_acts: list[torch.Tensor] = []

        local_path: Optional[str] = None
        if metric_weights_dir is not None:
            cand = resolve_metric_weight_paths(metric_weights_dir).get("fid_inception")
            if cand and os.path.isfile(cand):
                local_path = cand

        if local_path is not None:
            metric = FIDMetric.from_pretrained(
                model_config=ModelConfig(path=local_path),
                device=device,
                batch_size=batch_size,
            )
            self.fid_model = metric.model
            self.available = True
            self.status_reason = f"loaded_local:{local_path}"
        elif offline:
            self.available = False
            self.status_reason = "skipped_missing_offline_weight:fid_inception"
        else:
            metric = FIDMetric.from_pretrained(device=device, batch_size=batch_size)
            self.fid_model = metric.model
            self.available = True
            self.status_reason = "loaded_pretrained"

    @torch.no_grad()
    def update(self, pred_frames: list[Image.Image], gt_frames: list[Image.Image], indices: list[int]) -> None:
        if not self.available or self.fid_model is None or not indices:
            return
        sel_pred = [pred_frames[i] for i in indices]
        sel_gt = [gt_frames[i] for i in indices]
        self._pred_acts.append(self.fid_model.get_activations(sel_pred, batch_size=self.batch_size))
        self._gt_acts.append(self.fid_model.get_activations(sel_gt, batch_size=self.batch_size))

    def merge_serialized_activations(self, gt_acts: torch.Tensor, pred_acts: torch.Tensor) -> None:
        if gt_acts.numel() > 0 and pred_acts.numel() > 0:
            self._gt_acts.append(gt_acts.to(torch.float64))
            self._pred_acts.append(pred_acts.to(torch.float64))

    def export_activations(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._gt_acts:
            return torch.empty((0, 2048), dtype=torch.float64), torch.empty((0, 2048), dtype=torch.float64)
        return torch.cat(self._gt_acts, dim=0), torch.cat(self._pred_acts, dim=0)

    def compute(self) -> dict:
        if not self.available:
            return {"fid": None, "num_frames": 0, "reliable": False, "note": self.status_reason}
        gt_all, pred_all = self.export_activations()
        n = int(gt_all.shape[0])
        if n < 2:
            return {"fid": None, "num_frames": n, "reliable": False, "note": "insufficient_samples(<2)"}
        m1, c1 = FIDModel.activation_statistics(gt_all)
        m2, c2 = FIDModel.activation_statistics(pred_all)
        score = float(FIDModel.frechet_distance(m1, c1, m2, c2).item())
        reliable = n >= 500
        note = "ok" if reliable else f"exploratory_low_sample_count({n}<500)"
        return {"fid": score, "num_frames": n, "reliable": reliable, "note": note}


class OfflineFVDEvaluator:
    """
    Offline-capable Fréchet Video Distance (FVD) evaluator using Kinetics-400 I3D TorchScript (`i3d_torchscript.pt`,
    StyleGAN-V / `universome/fvd-comparison` protocol, aligned with SpeedVFI / ArbInterp / RDVFI / LDF-VFI).

    Reports two complementary protocols when T >= 16:
      - `fvd_full`: one 400-D I3D feature per complete video clip (requires clip length >= 16).
      - `fvd_16f`: non-overlapping 16-frame sub-clips (`0:16, 16:32, ...`), providing 4x denser sample statistics
        on 65-frame benchmarks such as DAVIS-24.
    """

    def __init__(
        self,
        metric_weights_dir: Optional[str] = None,
        i3d_weight_path: Optional[str] = None,
        offline: bool = False,
        device: str = "cpu",
    ):
        self.device = device
        self.available = False
        self.status_reason = "uninitialized"
        self.i3d_model = None

        self._gt_full: list[torch.Tensor] = []
        self._pred_full: list[torch.Tensor] = []
        self._gt_16f: list[torch.Tensor] = []
        self._pred_16f: list[torch.Tensor] = []

        resolved_i3d = i3d_weight_path
        if resolved_i3d is None and metric_weights_dir is not None:
            cand = resolve_metric_weight_paths(metric_weights_dir).get("fvd_i3d")
            if cand and os.path.isfile(cand):
                resolved_i3d = cand

        if resolved_i3d is not None and os.path.isfile(resolved_i3d):
            self.i3d_model = torch.jit.load(resolved_i3d, map_location=device).eval()
            self.available = True
            self.status_reason = f"loaded_local:{resolved_i3d}"
        elif offline:
            self.available = False
            self.status_reason = (
                "skipped_missing_offline_weight:fvd_i3d "
                "(place `fvd/i3d_torchscript.pt` via `prepare_metric_weights.py --download`)"
            )
        else:
            try:
                from huggingface_hub import hf_hub_download

                cached = hf_hub_download(repo_id="flateon/FVD-I3D-torchscript", filename="i3d_torchscript.pt")
                self.i3d_model = torch.jit.load(cached, map_location=device).eval()
                self.available = True
                self.status_reason = f"loaded_hf_cache:{cached}"
            except Exception as e:
                self.available = False
                self.status_reason = f"skipped_unavailable_i3d:{e}"

    @torch.no_grad()
    def _extract_i3d_feature(self, vid_thwc_uint8: np.ndarray) -> torch.Tensor:
        # StyleGAN-V `i3d_torchscript.pt` expects `[B, C, T, H, W]` float32 in `[0, 255]` with `rescale=True`
        x = (
            torch.from_numpy(vid_thwc_uint8)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .contiguous()
            .to(device=self.device, dtype=torch.float32)
        )
        feat = self.i3d_model(x, rescale=True, resize=True, return_features=True)
        return feat.detach().cpu().to(torch.float64)

    @torch.no_grad()
    def update(self, pred_thwc: np.ndarray, gt_thwc: np.ndarray) -> None:
        if not self.available or self.i3d_model is None:
            return
        t_len = pred_thwc.shape[0]
        if t_len < 16:
            return

        self._pred_full.append(self._extract_i3d_feature(pred_thwc))
        self._gt_full.append(self._extract_i3d_feature(gt_thwc))

        num_win = t_len // 16
        for w_idx in range(num_win):
            s = w_idx * 16
            e = s + 16
            self._pred_16f.append(self._extract_i3d_feature(pred_thwc[s:e]))
            self._gt_16f.append(self._extract_i3d_feature(gt_thwc[s:e]))

    def export_features(self) -> dict[str, torch.Tensor]:
        empty = torch.empty((0, 400), dtype=torch.float64)
        return {
            "gt_full": torch.cat(self._gt_full, dim=0) if self._gt_full else empty,
            "pred_full": torch.cat(self._pred_full, dim=0) if self._pred_full else empty,
            "gt_16f": torch.cat(self._gt_16f, dim=0) if self._gt_16f else empty,
            "pred_16f": torch.cat(self._pred_16f, dim=0) if self._pred_16f else empty,
        }

    def merge_serialized_features(self, bundle: dict[str, torch.Tensor]) -> None:
        if bundle["gt_full"].numel() > 0:
            self._gt_full.append(bundle["gt_full"].to(torch.float64))
            self._pred_full.append(bundle["pred_full"].to(torch.float64))
        if bundle["gt_16f"].numel() > 0:
            self._gt_16f.append(bundle["gt_16f"].to(torch.float64))
            self._pred_16f.append(bundle["pred_16f"].to(torch.float64))

    @staticmethod
    def _compute_fd(gt_mat: torch.Tensor, pred_mat: torch.Tensor) -> Optional[float]:
        if gt_mat.shape[0] < 2 or pred_mat.shape[0] < 2:
            return None
        m1, c1 = FIDModel.activation_statistics(gt_mat)
        m2, c2 = FIDModel.activation_statistics(pred_mat)
        return float(FIDModel.frechet_distance(m1, c1, m2, c2).item())

    def compute(self) -> dict:
        if not self.available:
            return {
                "fvd_full": None,
                "fvd_16f": None,
                "num_full_clips": 0,
                "num_16f_windows": 0,
                "note": self.status_reason,
            }
        feats = self.export_features()
        n_full = int(feats["gt_full"].shape[0])
        n_16f = int(feats["gt_16f"].shape[0])
        return {
            "fvd_full": self._compute_fd(feats["gt_full"], feats["pred_full"]),
            "fvd_16f": self._compute_fd(feats["gt_16f"], feats["pred_16f"]),
            "num_full_clips": n_full,
            "num_16f_windows": n_16f,
            "note": "ok" if n_full >= 2 else "clips_shorter_than_16f_or_too_few_clips",
        }
