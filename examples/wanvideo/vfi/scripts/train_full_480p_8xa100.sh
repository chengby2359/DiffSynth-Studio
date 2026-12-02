#!/usr/bin/env bash
set -euo pipefail

# 8x A100 Full DiT Fine-Tuning for Wan2.1-T2V-1.3B 4x VFI on OpenVidHD @ 480p (480x832, 65f GT / 17f low-FPS)
# Effective batch size = 8 GPUs * 4 grad_accum = 32 clips per optimizer step.
# Rank 0 encodes the fixed VFI prompt once into `${OUTPUT_PATH}/fixed_prompt_context.pt` and unloads UMT5,
# so all 8 GPUs train with only DiT + VAE in VRAM (~12-15 GB/GPU).

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

DATASET_BASE_PATH="${DATASET_BASE_PATH:-./data/OpenVidHD/videos}"
DATASET_METADATA_PATH="${DATASET_METADATA_PATH:-./data/OpenVidHD/OpenVidHD.csv}"
OUTPUT_PATH="${OUTPUT_PATH:-./models/train/Wan2.1-VFI-1.3B_480p_full}"

VFI_COND_MODE="${VFI_COND_MODE:-repeat}"             # "repeat" (default), "pre_interp", or "framewise"
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-linear}" # "linear" (default), "nearest", "zero", or "rife"
VFI_USE_MASK="${VFI_USE_MASK:-1}"                    # 1/true -> 36ch with 4ch mask; 0/false -> 32ch (--no_vfi_mask)
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-latent_first}"
VFI_RIFE_REPO_DIR="${VFI_RIFE_REPO_DIR:-}"
VFI_RIFE_CKPT_PATH="${VFI_RIFE_CKPT_PATH:-}"

VFI_EXTRA_ARGS=()
if [[ "${VFI_USE_MASK}" == "0" || "${VFI_USE_MASK,,}" == "false" ]]; then
  VFI_EXTRA_ARGS+=(--no_vfi_mask)
fi
if [[ -n "${VFI_RIFE_REPO_DIR}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_rife_repo_dir "${VFI_RIFE_REPO_DIR}")
fi
if [[ -n "${VFI_RIFE_CKPT_PATH}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_rife_ckpt_path "${VFI_RIFE_CKPT_PATH}")
fi

accelerate launch --config_file examples/wanvideo/vfi/scripts/accelerate_config_zero2.yaml \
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
  --dataset_num_workers 4 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth" \
  --trainable_models "dit" \
  --learning_rate 1e-5 \
  --warm_up_steps 200 \
  --gradient_accumulation_steps 4 \
  --num_epochs 1 \
  --save_steps 2000 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --use_gradient_checkpointing \
  --enable_csv_log \
  --enable_tensorboard_log \
  --output_path "${OUTPUT_PATH}" \
  "${VFI_EXTRA_ARGS[@]}" \
  "$@"
