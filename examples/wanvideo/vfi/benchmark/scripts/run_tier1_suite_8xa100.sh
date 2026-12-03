#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pure-Offline 8x A100 Tier-1 VFI Benchmark Runner (Dual Protocol: 480p & Native)
# ==============================================================================
# Required environment variables:
#   MANIFEST_JSON       Path to benchmark manifest (e.g. ./outputs/vfi_manifests/davis_val_full_65f_4x.json)
#   METRIC_WEIGHTS_DIR  Path to local offline metric weights bundle (from `prepare_metric_weights.py`)
#
# Optional environment variables for `wan_vfi`:
#   VAE_PATH            Local path to `Wan2.1_VAE.pth` or `Wan2.1_VAE.safetensors`
#                       (default: `${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth`)
#   DIT_CKPT            Full 36-ch VFI DiT `.safetensors`
#   LORA_CKPT           LoRA + patch_embedding `.safetensors`
#   BASE_DIT_PATH       Base 16-ch `Wan2.1-T2V-1.3B` DiT (when using LORA_CKPT)
#   PROMPT_CACHE        Local `fixed_prompt_context.pt`

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

MANIFEST_JSON="${MANIFEST_JSON:?Please set MANIFEST_JSON to a manifest .json file}"
METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR:?Please set METRIC_WEIGHTS_DIR to the offline metric weights directory}"
if [[ -z "${VAE_PATH:-}" ]]; then
  if [[ -f "${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth" ]]; then
    VAE_PATH="${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
  else
    VAE_PATH="./models/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
  fi
fi

EVAL_ROOT="${EVAL_ROOT:-./outputs/vfi_benchmarks}"
NUM_GPUS="${NUM_GPUS:-8}"
PROTOCOLS="${PROTOCOLS:-resize_crop_480p,native_pad}"
METHOD_TAG="${METHOD_TAG:-wan_vfi_1.3b}"
NUM_STEPS="${NUM_STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-1.0}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
VFI_COND_MODE="${VFI_COND_MODE:-auto}"
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-auto}"
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-auto}"
VFI_USE_MASK="${VFI_USE_MASK:-auto}"
VFI_RIFE_REPO_DIR="${VFI_RIFE_REPO_DIR:-}"
VFI_RIFE_CKPT_PATH="${VFI_RIFE_CKPT_PATH:-}"

MANIFEST_STEM="$(basename "${MANIFEST_JSON}" .json)"

export DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MODELSCOPE_OFFLINE=1

IFS=',' read -r -a PROTO_ARRAY <<< "${PROTOCOLS}"

for PROTO in "${PROTO_ARRAY[@]}"; do
  PROTO="$(echo "${PROTO}" | xargs)"
  SUITE_DIR="${EVAL_ROOT}/${MANIFEST_STEM}/${PROTO}"
  TILED_ARGS=()
  if [[ "${PROTO}" == "native_pad" ]]; then
    TILED_ARGS+=(--tiled)
  fi

  echo "======================================================================"
  echo "[Suite] Running Manifest=${MANIFEST_STEM} | Protocol=${PROTO}"
  echo "======================================================================"

  # 1) Linear & Wan2.1-VAE Oracle anchors
  torchrun --standalone --nproc_per_node="${NUM_GPUS}" \
    examples/wanvideo/vfi/benchmark/run_benchmark_infer.py \
    --offline \
    --manifest "${MANIFEST_JSON}" \
    --output_dir "${SUITE_DIR}/linear" \
    --method linear \
    --method_tag linear \
    --spatial_protocol "${PROTO}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    --skip_existing

  torchrun --standalone --nproc_per_node="${NUM_GPUS}" \
    examples/wanvideo/vfi/benchmark/run_benchmark_infer.py \
    --offline \
    --manifest "${MANIFEST_JSON}" \
    --output_dir "${SUITE_DIR}/wan_vae_oracle" \
    --method wan_vae_oracle \
    --method_tag wan_vae_oracle \
    --vae_path "${VAE_PATH}" \
    --spatial_protocol "${PROTO}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    "${TILED_ARGS[@]}" \
    --skip_existing

  # 2) Active Wan-VFI Checkpoint (36/32ch Wan2.1 or 100/96ch Wan2.2-TI2V-5B, if provided)
  PRED_DIRS=("${SUITE_DIR}/linear" "${SUITE_DIR}/wan_vae_oracle")
  if [[ -n "${DIT_CKPT:-}" || -n "${LORA_CKPT:-}" ]]; then
    CKPT_ARGS=()
    [[ -n "${DIT_CKPT:-}" ]] && CKPT_ARGS+=(--dit_checkpoint "${DIT_CKPT}")
    [[ -n "${LORA_CKPT:-}" ]] && CKPT_ARGS+=(--lora_checkpoint "${LORA_CKPT}")
    [[ -n "${BASE_DIT_PATH:-}" ]] && CKPT_ARGS+=(--base_dit_path "${BASE_DIT_PATH}")
    [[ -n "${PROMPT_CACHE:-}" ]] && CKPT_ARGS+=(--cached_prompt_emb_path "${PROMPT_CACHE}")
    [[ -n "${VFI_VAE_PATH:-}" ]] && CKPT_ARGS+=(--vae_path "${VFI_VAE_PATH}")
    if [[ "${VFI_USE_MASK}" == "1" || "${VFI_USE_MASK,,}" == "true" ]]; then
      CKPT_ARGS+=(--vfi_use_mask)
    elif [[ "${VFI_USE_MASK}" == "0" || "${VFI_USE_MASK,,}" == "false" ]]; then
      CKPT_ARGS+=(--no_vfi_mask)
    fi
    [[ -n "${VFI_RIFE_REPO_DIR}" ]] && CKPT_ARGS+=(--vfi_rife_repo_dir "${VFI_RIFE_REPO_DIR}")
    [[ -n "${VFI_RIFE_CKPT_PATH}" ]] && CKPT_ARGS+=(--vfi_rife_ckpt_path "${VFI_RIFE_CKPT_PATH}")

    torchrun --standalone --nproc_per_node="${NUM_GPUS}" \
      examples/wanvideo/vfi/benchmark/run_benchmark_infer.py \
      --offline \
      --manifest "${MANIFEST_JSON}" \
      --output_dir "${SUITE_DIR}/${METHOD_TAG}" \
      --method wan_vfi \
      --method_tag "${METHOD_TAG}" \
      --spatial_protocol "${PROTO}" \
      --height "${HEIGHT}" --width "${WIDTH}" \
      --vfi_cond_mode "${VFI_COND_MODE}" \
      --vfi_pre_interp_mode "${VFI_PRE_INTERP_MODE}" \
      --vfi_channel_order "${VFI_CHANNEL_ORDER}" \
      --num_inference_steps "${NUM_STEPS}" \
      --cfg_scale "${CFG_SCALE}" \
      "${TILED_ARGS[@]}" \
      "${CKPT_ARGS[@]}" \
      --skip_existing

    PRED_DIRS+=("${SUITE_DIR}/${METHOD_TAG}")
  fi

  # 3) Unified Offline Multi-Metric Evaluation across all methods in this protocol
  torchrun --standalone --nproc_per_node="${NUM_GPUS}" \
    examples/wanvideo/vfi/benchmark/evaluate_benchmark.py \
    --offline \
    --manifest "${MANIFEST_JSON}" \
    --pred_dirs "${PRED_DIRS[@]}" \
    --spatial_protocol "${PROTO}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    --metric_weights_dir "${METRIC_WEIGHTS_DIR}"
done

# 4) Export Dual-Protocol Markdown / CSV / LaTeX Leaderboard
python examples/wanvideo/vfi/benchmark/export_leaderboard.py \
  --search_dirs "${EVAL_ROOT}/${MANIFEST_STEM}" \
  --output_dir "${EVAL_ROOT}/${MANIFEST_STEM}/leaderboards" \
  --reference_method linear
