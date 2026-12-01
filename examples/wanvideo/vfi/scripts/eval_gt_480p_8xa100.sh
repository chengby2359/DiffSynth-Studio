#!/usr/bin/env bash
set -euo pipefail

# Convenience wrapper for 8x A100 GT Benchmark Evaluation @ 480p (480x832).
# Set FIRST_CLIP_ONLY=1 (default enabled for standard 65-frame GT evaluation; set FIRST_CLIP_ONLY=0 for full video)
# to process only the first 65 frames per GT video.

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

GT_PATH="${GT_PATH:?Please set GT_PATH to a GT video file or validation folder}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/eval_480p}"
NUM_GPUS="${NUM_GPUS:-8}"
FIRST_CLIP_ONLY="${FIRST_CLIP_ONLY:-1}"

MODE=gt FIRST_CLIP_ONLY="${FIRST_CLIP_ONLY}" INPUT_PATH="${GT_PATH}" OUTPUT_DIR="${OUTPUT_DIR}" NUM_GPUS="${NUM_GPUS}" \
  bash examples/wanvideo/vfi/scripts/infer_vfi_480p.sh "$@"
