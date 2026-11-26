#!/usr/bin/env bash
set -euo pipefail

# Convenience wrapper for 8x A100 GT Benchmark Evaluation @ 480p (480x832).
# Subsamples each GT video by [::4], reconstructs 65f 480p video, saves `<stem>_input_low.mp4`,
# `<stem>_vfi.mp4`, `<stem>_gt.mp4` (plus optional `--save_side_by_side`), and aggregates PSNR/SSIM.

GT_PATH="${GT_PATH:?Please set GT_PATH to a GT video file or validation folder}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/eval_480p}"
NUM_GPUS="${NUM_GPUS:-8}"

MODE=gt INPUT_PATH="${GT_PATH}" OUTPUT_DIR="${OUTPUT_DIR}" NUM_GPUS="${NUM_GPUS}" \
  bash examples/wanvideo/vfi/scripts/infer_vfi_480p.sh "$@"
