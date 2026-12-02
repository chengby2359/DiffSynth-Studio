#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pure-Offline Single-Checkpoint VFI Benchmark Evaluator & Leaderboard Updater
# ==============================================================================
# Runs the 3-step incremental workflow for a single Wan2.1-VFI checkpoint:
#   1) Inference only on this checkpoint (`run_benchmark_infer.py`, fresh timing by default)
#   2) Multi-metric evaluation only on this checkpoint (`evaluate_benchmark.py`)
#   3) Re-export unified leaderboard merging all evaluated methods under `${EVAL_ROOT}/${MANIFEST_STEM}`
#
# Required:
#   DIT_CKPT or LORA_CKPT  Checkpoint `.safetensors` to evaluate
#
# Common overrides (with defaults matching standard 480p DAVIS setup):
#   METHOD_TAG          Unique tag & output subfolder (default: auto-derived `<ckpt_dir>_<ckpt_stem>`)
#   MANIFEST_JSON       Default: ./outputs/vfi_manifests/davis_val_480p_65f_4x.json
#   METRIC_WEIGHTS_DIR  Default: ./vfi_metric_weights
#   VAE_PATH            Default: `${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth` (fallback: `./models/...`)
#   EVAL_ROOT           Default: ./outputs/vfi_benchmarks
#   PROTOCOLS           Default: resize_crop_480p (or `resize_crop_480p,native_pad`)
#   NUM_GPUS            Default: 8 (set 1 for single-GPU python execution)
#   NUM_STEPS           Default: 50
#   CFG_SCALE           Default: 1.0
#   HEIGHT / WIDTH      Default: 480 / 832
#   VFI_CHANNEL_ORDER   Default: latent_first (`latent_first` or `mask_first`)
#   SKIP_EXISTING       Default: 0 (set 1 to resume & incrementally merge `efficiency_summary.json`)
#   PROFILE_FLOPS       Default: 0 (set 1 to measure task TFLOPs on Rank 0)
#   REPLACE_KEYFRAMES   Default: 0 (set 1 to pass `--replace_keyframes`)
#   REFERENCE_METHOD    Default: linear (passed to `export_leaderboard.py --reference_method`)
#   BASE_DIT_PATH       Optional base 16-ch DiT (required when using LORA_CKPT offline)
#   PROMPT_CACHE        Optional explicit path to `fixed_prompt_context.pt`
#   T5_PATH             Optional local UMT5 weights (when CFG_SCALE != 1.0 or no prompt cache)
#   TOKENIZER_PATH      Optional local UMT5 tokenizer dir
#   METRICS             Optional comma-separated metric list override for `evaluate_benchmark.py`
#
# Usage example:
#   DIT_CKPT=models/train/Wan2.1-VFI-1.3B_480p_full_112620/step-1000.safetensors \
#   METHOD_TAG=wan_vfi_112620_step1000 \
#   bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

DIT_CKPT="${DIT_CKPT:-}"
LORA_CKPT="${LORA_CKPT:-}"
if [[ -z "${DIT_CKPT}" && -z "${LORA_CKPT}" ]]; then
  echo "[Error] Please set DIT_CKPT or LORA_CKPT." >&2
  exit 1
fi

PRIMARY_CKPT="${DIT_CKPT:-${LORA_CKPT}}"
if [[ -z "${METHOD_TAG:-}" ]]; then
  CKPT_PARENT="$(basename "$(dirname "${PRIMARY_CKPT}")")"
  CKPT_STEM="$(basename "${PRIMARY_CKPT}" .safetensors)"
  METHOD_TAG="${CKPT_PARENT}_${CKPT_STEM}"
fi

MANIFEST_JSON="${MANIFEST_JSON:-./outputs/vfi_manifests/davis_val_480p_65f_4x.json}"
METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR:-./vfi_metric_weights}"
if [[ -z "${VAE_PATH:-}" ]]; then
  if [[ -f "${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth" ]]; then
    VAE_PATH="${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
  else
    VAE_PATH="./models/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
  fi
fi
EVAL_ROOT="${EVAL_ROOT:-./outputs/vfi_benchmarks}"
PROTOCOLS="${PROTOCOLS:-resize_crop_480p}"
NUM_GPUS="${NUM_GPUS:-8}"

HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_STEPS="${NUM_STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-1.0}"
SIGMA_SHIFT="${SIGMA_SHIFT:-5.0}"
SEED="${SEED:-0}"
VFI_COND_MODE="${VFI_COND_MODE:-auto}"
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-auto}"
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-auto}"
VFI_USE_MASK="${VFI_USE_MASK:-auto}"
VFI_RIFE_REPO_DIR="${VFI_RIFE_REPO_DIR:-}"
VFI_RIFE_CKPT_PATH="${VFI_RIFE_CKPT_PATH:-}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
PROFILE_FLOPS="${PROFILE_FLOPS:-0}"
REPLACE_KEYFRAMES="${REPLACE_KEYFRAMES:-0}"
REFERENCE_METHOD="${REFERENCE_METHOD:-linear}"
METRICS="${METRICS:-}"

MANIFEST_STEM="$(basename "${MANIFEST_JSON}" .json)"

export DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MODELSCOPE_OFFLINE=1

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  LAUNCHER=(torchrun --standalone --nproc_per_node="${NUM_GPUS}")
else
  LAUNCHER=(python)
fi

CKPT_ARGS=()
[[ -n "${DIT_CKPT}" ]] && CKPT_ARGS+=(--dit_checkpoint "${DIT_CKPT}")
[[ -n "${LORA_CKPT}" ]] && CKPT_ARGS+=(--lora_checkpoint "${LORA_CKPT}")
[[ -n "${BASE_DIT_PATH:-}" ]] && CKPT_ARGS+=(--base_dit_path "${BASE_DIT_PATH}")
[[ -n "${PROMPT_CACHE:-}" ]] && CKPT_ARGS+=(--cached_prompt_emb_path "${PROMPT_CACHE}")
[[ -n "${T5_PATH:-}" ]] && CKPT_ARGS+=(--t5_path "${T5_PATH}")
[[ -n "${TOKENIZER_PATH:-}" ]] && CKPT_ARGS+=(--tokenizer_path "${TOKENIZER_PATH}")

OPT_INFER_ARGS=()
if [[ "${SKIP_EXISTING}" == "1" || "${SKIP_EXISTING,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--skip_existing)
fi
if [[ "${PROFILE_FLOPS}" == "1" || "${PROFILE_FLOPS,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--profile_flops)
fi
if [[ "${REPLACE_KEYFRAMES}" == "1" || "${REPLACE_KEYFRAMES,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--replace_keyframes)
fi
if [[ "${VFI_USE_MASK}" == "1" || "${VFI_USE_MASK,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--vfi_use_mask)
elif [[ "${VFI_USE_MASK}" == "0" || "${VFI_USE_MASK,,}" == "false" ]]; then
  OPT_INFER_ARGS+=(--no_vfi_mask)
fi
if [[ -n "${VFI_RIFE_REPO_DIR}" ]]; then
  OPT_INFER_ARGS+=(--vfi_rife_repo_dir "${VFI_RIFE_REPO_DIR}")
fi
if [[ -n "${VFI_RIFE_CKPT_PATH}" ]]; then
  OPT_INFER_ARGS+=(--vfi_rife_ckpt_path "${VFI_RIFE_CKPT_PATH}")
fi

OPT_EVAL_ARGS=()
if [[ -n "${METRICS}" ]]; then
  OPT_EVAL_ARGS+=(--metrics "${METRICS}")
fi

IFS=',' read -r -a PROTO_ARRAY <<< "${PROTOCOLS}"

for PROTO in "${PROTO_ARRAY[@]}"; do
  PROTO="$(echo "${PROTO}" | xargs)"
  OUT_DIR="${EVAL_ROOT}/${MANIFEST_STEM}/${PROTO}/${METHOD_TAG}"
  TILED_ARGS=()
  if [[ "${PROTO}" == "native_pad" ]]; then
    TILED_ARGS+=(--tiled)
  fi

  echo "======================================================================"
  echo "[EvalCkpt] Manifest=${MANIFEST_STEM} | Protocol=${PROTO} | Tag=${METHOD_TAG}"
  echo "======================================================================"

  # 1) Inference for this checkpoint only
  "${LAUNCHER[@]}" examples/wanvideo/vfi/benchmark/run_benchmark_infer.py \
    --offline \
    --manifest "${MANIFEST_JSON}" \
    --output_dir "${OUT_DIR}" \
    --method wan_vfi \
    --method_tag "${METHOD_TAG}" \
    --vae_path "${VAE_PATH}" \
    --spatial_protocol "${PROTO}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    --vfi_cond_mode "${VFI_COND_MODE}" \
    --vfi_pre_interp_mode "${VFI_PRE_INTERP_MODE}" \
    --vfi_channel_order "${VFI_CHANNEL_ORDER}" \
    --num_inference_steps "${NUM_STEPS}" \
    --cfg_scale "${CFG_SCALE}" \
    --sigma_shift "${SIGMA_SHIFT}" \
    --seed "${SEED}" \
    "${TILED_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${OPT_INFER_ARGS[@]}" \
    "$@"

  # 2) Multi-metric evaluation for this checkpoint only
  "${LAUNCHER[@]}" examples/wanvideo/vfi/benchmark/evaluate_benchmark.py \
    --offline \
    --manifest "${MANIFEST_JSON}" \
    --pred_dirs "${OUT_DIR}" \
    --spatial_protocol "${PROTO}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    --metric_weights_dir "${METRIC_WEIGHTS_DIR}" \
    "${OPT_EVAL_ARGS[@]}"
done

# 3) Export unified leaderboard combining all evaluated methods under `${EVAL_ROOT}/${MANIFEST_STEM}`
python examples/wanvideo/vfi/benchmark/export_leaderboard.py \
  --search_dirs "${EVAL_ROOT}/${MANIFEST_STEM}" \
  --output_dir "${EVAL_ROOT}/${MANIFEST_STEM}/leaderboards" \
  --reference_method "${REFERENCE_METHOD}"
