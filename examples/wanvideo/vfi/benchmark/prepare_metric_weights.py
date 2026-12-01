import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from diffsynth.core import ModelConfig
from examples.wanvideo.vfi.benchmark.manifest_schema import enable_offline_environment

DEFAULT_PWC_NET_URL = "http://content.sniklaus.com/github/pytorch-pwc/network-default.pytorch"
DEFAULT_I3D_HF_REPO = "flateon/FVD-I3D-torchscript"
DEFAULT_I3D_FILENAME = "i3d_torchscript.pt"
DEFAULT_I3D_DIRECT_URL = (
    "https://huggingface.co/flateon/FVD-I3D-torchscript/resolve/main/i3d_torchscript.pt"
)

METRIC_WEIGHT_REL_PATHS = {
    "lpips_alex": os.path.join("lpips", "alexnet.safetensors"),
    "lpips_vgg": os.path.join("lpips", "vgg.safetensors"),
    "fid_inception": os.path.join("fid", "model.safetensors"),
    "flolpips_pwc": os.path.join("flolpips", "pwc_net.pth"),
    "fvd_i3d": os.path.join("fvd", "i3d_torchscript.pt"),
}


def resolve_metric_weight_paths(metric_weights_dir: str) -> dict[str, str]:
    abs_root = os.path.abspath(metric_weights_dir)
    return {k: os.path.join(abs_root, rel) for k, rel in METRIC_WEIGHT_REL_PATHS.items()}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_url_to_file(url: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    tmp_path = dst_path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (DiffSynth-VFI-Benchmark)"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
        shutil.copyfileobj(resp, out_f)
    os.replace(tmp_path, dst_path)


def _download_diffsynth_metric_file(origin_pattern: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    cfg = ModelConfig(model_id="DiffSynth-Studio/ImageMetrics", origin_file_pattern=origin_pattern)
    cfg.download_if_necessary()
    src_path = cfg.path if isinstance(cfg.path, str) else cfg.path[0]
    shutil.copy2(src_path, dst_path)


def download_all_metric_weights(
    metric_weights_dir: str,
    pwc_url: str = DEFAULT_PWC_NET_URL,
    i3d_url: str = DEFAULT_I3D_DIRECT_URL,
    overwrite: bool = False,
) -> dict:
    """
    Download and bundle all perceptual/video VFI evaluation weights into `metric_weights_dir`
    so offline GPU compute nodes can run with `--offline --metric_weights_dir <dir>` and zero network calls.
    """
    paths = resolve_metric_weight_paths(metric_weights_dir)

    diffsynth_items = [
        ("lpips_alex", "LPIPS/alexnet.safetensors"),
        ("lpips_vgg", "LPIPS/vgg.safetensors"),
        ("fid_inception", "FID/model.safetensors"),
    ]
    for key, pattern in diffsynth_items:
        dst = paths[key]
        if overwrite or not os.path.isfile(dst):
            print(f"[Weights] Downloading `{key}` ({pattern}) -> `{dst}` ...")
            _download_diffsynth_metric_file(pattern, dst)
        else:
            print(f"[Weights] Exists `{key}`: `{dst}`")

    if overwrite or not os.path.isfile(paths["flolpips_pwc"]):
        print(f"[Weights] Downloading `flolpips_pwc` from `{pwc_url}` -> `{paths['flolpips_pwc']}` ...")
        _download_url_to_file(pwc_url, paths["flolpips_pwc"])
    else:
        print(f"[Weights] Exists `flolpips_pwc`: `{paths['flolpips_pwc']}`")

    if overwrite or not os.path.isfile(paths["fvd_i3d"]):
        dst_i3d = paths["fvd_i3d"]
        os.makedirs(os.path.dirname(dst_i3d), exist_ok=True)
        print(f"[Weights] Downloading `fvd_i3d` -> `{dst_i3d}` ...")
        downloaded = False
        try:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(repo_id=DEFAULT_I3D_HF_REPO, filename=DEFAULT_I3D_FILENAME)
            shutil.copy2(cached, dst_i3d)
            downloaded = True
        except Exception:
            downloaded = False
        if not downloaded:
            _download_url_to_file(i3d_url, dst_i3d)
    else:
        print(f"[Weights] Exists `fvd_i3d`: `{paths['fvd_i3d']}`")

    manifest_records = {}
    for key, p in paths.items():
        manifest_records[key] = {
            "rel_path": METRIC_WEIGHT_REL_PATHS[key].replace("\\", "/"),
            "size_bytes": os.path.getsize(p),
            "sha256": _sha256_file(p),
        }

    manifest_path = os.path.join(os.path.abspath(metric_weights_dir), "weights_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_records, f, indent=2, ensure_ascii=False)
    print(f"[Weights] Saved checksum manifest to `{manifest_path}`.")
    return manifest_records


def verify_offline_metric_weights(metric_weights_dir: str, device: str = "cpu") -> dict:
    """
    Strictly offline verification: forbids network calls, validates checksums (if present),
    and checks file loadability on `device`.
    """
    enable_offline_environment()
    paths = resolve_metric_weight_paths(metric_weights_dir)
    manifest_path = os.path.join(os.path.abspath(metric_weights_dir), "weights_manifest.json")
    expected_hashes = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            expected_hashes = json.load(f)

    report = {}
    for key, p in paths.items():
        exists = os.path.isfile(p) and os.path.getsize(p) > 0
        entry = {"path": p, "available": exists, "checksum_ok": None, "load_ok": False}
        if exists:
            if key in expected_hashes and "sha256" in expected_hashes[key]:
                entry["checksum_ok"] = (_sha256_file(p) == expected_hashes[key]["sha256"])
            try:
                if key == "fvd_i3d":
                    m = torch.jit.load(p, map_location=device).eval()
                    dummy = torch.zeros((1, 3, 16, 224, 224), dtype=torch.float32, device=device)
                    with torch.no_grad():
                        feat = m(dummy, rescale=False, resize=True, return_features=True)
                    entry["load_ok"] = tuple(feat.shape) == (1, 400)
                elif key.endswith(".safetensors") or p.endswith(".safetensors"):
                    from diffsynth.core import load_state_dict

                    sd = load_state_dict(p)
                    entry["load_ok"] = len(sd) > 0
                else:
                    sd = torch.load(p, map_location="cpu", weights_only=False)
                    entry["load_ok"] = isinstance(sd, dict) and len(sd) > 0
            except Exception as e:
                entry["error"] = str(e)
        report[key] = entry
    return report


def parse_args():
    parser = argparse.ArgumentParser(
        description="Bundle or offline-verify metric weights (LPIPS, FID, FloLPIPS PWC-Net, FVD I3D) for VFI evaluation."
    )
    parser.add_argument(
        "--metric_weights_dir",
        type=str,
        required=True,
        help="Target local directory storing `lpips/`, `fid/`, `flolpips/`, and `fvd/` weights.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="Download and bundle all metric weights (run on online node).")
    group.add_argument("--verify_offline", action="store_true", help="Verify local weights strictly offline (zero network access).")
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing files when `--download` is used.")
    parser.add_argument("--pwc_url", type=str, default=DEFAULT_PWC_NET_URL)
    parser.add_argument("--i3d_url", type=str, default=DEFAULT_I3D_DIRECT_URL)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.download:
        download_all_metric_weights(
            metric_weights_dir=args.metric_weights_dir,
            pwc_url=args.pwc_url,
            i3d_url=args.i3d_url,
            overwrite=args.overwrite,
        )
    else:
        rep = verify_offline_metric_weights(args.metric_weights_dir, device=args.device)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        missing = [k for k, v in rep.items() if not v["available"] or not v["load_ok"]]
        if missing:
            print(f"[Weights] Offline check found unavailable/unverified items: {missing}")
            sys.exit(1)
        print("[Weights] All metric weights verified offline successfully.")


if __name__ == "__main__":
    main()
