#!/usr/bin/env bash
set -euo pipefail

# 8x A100 Full DiT Fine-Tuning for Wan2.1-T2V-1.3B (36/32ch) or Wan2.2-TI2V-5B (100/96ch) 4x VFI @ 480p
# Effective batch size = 8 GPUs * GRADIENT_ACCUMULATION_STEPS (default 4) = 32 clips per optimizer step.
# Rank 0 encodes the fixed VFI prompt once into `${OUTPUT_PATH}/fixed_prompt_context.pt` (or shared cache)
# and unloads UMT5, so all 8 GPUs train with only DiT + VAE in VRAM (~12-15 GB for 1.3B; ~38-42 GB for 5B).

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

OFFLINE="${OFFLINE:-0}"
if [[ "${OFFLINE}" == "1" || "${OFFLINE,,}" == "true" ]]; then
  export DIFFSYNTH_SKIP_DOWNLOAD=true
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export MODELSCOPE_OFFLINE=1
fi

BACKBONE="${BACKBONE:-1.3b}" # "1.3b" (Wan2.1-T2V-1.3B, default) or "5b" (Wan2.2-TI2V-5B)
case "${BACKBONE,,}" in
  5b|wan2.2|wan2.2-5b|ti2v-5b|wan2.2-ti2v-5b)
    DEFAULT_MODEL_SPEC="Wan-AI/Wan2.2-TI2V-5B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.2-TI2V-5B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.2-TI2V-5B:Wan2.2_VAE.pth"
    DEFAULT_OUTPUT_PATH="./models/train/Wan2.2-VFI-TI2V-5B_480p_full"
    ;;
  1.3b|wan2.1|wan2.1-1.3b|t2v-1.3b)
    DEFAULT_MODEL_SPEC="Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth"
    DEFAULT_OUTPUT_PATH="./models/train/Wan2.1-VFI-1.3B_480p_full"
    ;;
  *)
    echo "[Error] Unsupported BACKBONE='${BACKBONE}'. Expected '1.3b' or '5b'." >&2
    exit 1
    ;;
esac

MODEL_ID_WITH_ORIGIN_PATHS="${MODEL_ID_WITH_ORIGIN_PATHS:-${DEFAULT_MODEL_SPEC}}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-examples/wanvideo/vfi/scripts/accelerate_config_zero2.yaml}"

DATASET_BASE_PATH="${DATASET_BASE_PATH:-./data/OpenVidHD/videos}"
DATASET_METADATA_PATH="${DATASET_METADATA_PATH:-./data/OpenVidHD/OpenVidHD.csv}"
OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT_PATH}}"

VFI_COND_MODE="${VFI_COND_MODE:-repeat}"             # "repeat" (default), "pre_interp", "framewise", or "framewise_token"
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-linear}" # "linear" (default), "nearest", "zero", or "rife"
VFI_TOKEN_ATTN_MODE="${VFI_TOKEN_ATTN_MODE:-bidirectional}" # "bidirectional" (default) or "asymmetric" (for framewise_token)
VFI_USE_MASK="${VFI_USE_MASK:-1}"                    # 1/true -> 36ch/100ch with 4ch mask; 0/false -> 32ch/96ch (--no_vfi_mask); auto-disabled for framewise_token
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-latent_first}"
VFI_RIFE_REPO_DIR="${VFI_RIFE_REPO_DIR:-}"
VFI_RIFE_CKPT_PATH="${VFI_RIFE_CKPT_PATH:-}"

LEARNING_RATE="${LEARNING_RATE:-1e-5}"
WARM_UP_STEPS="${WARM_UP_STEPS:-200}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
SAVE_STEPS="${SAVE_STEPS:-2000}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-}"
TRAIN_SEED="${TRAIN_SEED:-}"                         # optional integer seed for reproducible DataLoader/RNG/timestep/noise
LOG_TRAIN_STATS="${LOG_TRAIN_STATS:-0}"              # 1/true -> log CUDA-synced update latency, peak VRAM & all-rank finiteness
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-4}"
EXCLUDE_VIDEOS_TXT="${EXCLUDE_VIDEOS_TXT:-}"
CACHED_PROMPT_EMB_PATH="${CACHED_PROMPT_EMB_PATH:-}"

# Guardrail: when MAX_TRAIN_STEPS is set and NUM_EPOCHS is not explicitly provided,
# default NUM_EPOCHS=20 so smaller curated manifests (e.g. ablation_50k) are never truncated at 1 epoch.
if [[ -z "${NUM_EPOCHS:-}" ]]; then
  if [[ -n "${MAX_TRAIN_STEPS}" ]]; then
    NUM_EPOCHS=20
  else
    NUM_EPOCHS=1
  fi
fi

VFI_EXTRA_ARGS=()
if [[ "${VFI_COND_MODE}" == "framewise_token" || "${VFI_USE_MASK}" == "0" || "${VFI_USE_MASK,,}" == "false" ]]; then
  VFI_EXTRA_ARGS+=(--no_vfi_mask)
fi
if [[ "${VFI_COND_MODE}" == "framewise_token" || "${VFI_TOKEN_ATTN_MODE}" != "bidirectional" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_token_attn_mode "${VFI_TOKEN_ATTN_MODE}")
fi
if [[ -n "${TRAIN_SEED}" ]]; then
  VFI_EXTRA_ARGS+=(--seed "${TRAIN_SEED}")
fi
if [[ "${LOG_TRAIN_STATS}" == "1" || "${LOG_TRAIN_STATS,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--log_train_stats)
fi
if [[ -n "${VFI_RIFE_REPO_DIR}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_rife_repo_dir "${VFI_RIFE_REPO_DIR}")
fi
if [[ -n "${VFI_RIFE_CKPT_PATH}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_rife_ckpt_path "${VFI_RIFE_CKPT_PATH}")
fi
if [[ -n "${MAX_TRAIN_STEPS}" ]]; then
  VFI_EXTRA_ARGS+=(--max_train_steps "${MAX_TRAIN_STEPS}")
fi
if [[ -n "${EXCLUDE_VIDEOS_TXT}" && -f "${EXCLUDE_VIDEOS_TXT}" ]]; then
  VFI_EXTRA_ARGS+=(--exclude_videos_txt "${EXCLUDE_VIDEOS_TXT}")
fi
if [[ -n "${CACHED_PROMPT_EMB_PATH}" ]]; then
  VFI_EXTRA_ARGS+=(--cached_prompt_emb_path "${CACHED_PROMPT_EMB_PATH}")
fi

accelerate launch --config_file "${ACCELERATE_CONFIG}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  examples/wanvideo/vfi/train_vfi.py \
  --dataset_base_path "${DATASET_BASE_PATH}" \
  --dataset_metadata_path "${DATASET_METADATA_PATH}" \
  --height 480 \
  --width 832 \
  --num_frames 65 \
  --vfi_stride 4 \
  --vfi_cond_mode "${VFI_COND_MODE}" \
  --vfi_pre_interp_mode "${VFI_PRE_INTERP_MODE}" \
  --vfi_channel_order "${VFI_CHANNEL_ORDER}" \
  --dataset_repeat 1 \
  --dataset_num_workers "${DATASET_NUM_WORKERS}" \
  --model_id_with_origin_paths "${MODEL_ID_WITH_ORIGIN_PATHS}" \
  --trainable_models "dit" \
  --learning_rate "${LEARNING_RATE}" \
  --warm_up_steps "${WARM_UP_STEPS}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --num_epochs "${NUM_EPOCHS}" \
  --save_steps "${SAVE_STEPS}" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --use_gradient_checkpointing \
  --enable_csv_log \
  --enable_tensorboard_log \
  --output_path "${OUTPUT_PATH}" \
  "${VFI_EXTRA_ARGS[@]}" \
  "$@"
