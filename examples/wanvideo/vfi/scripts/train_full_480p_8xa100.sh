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

accelerate launch --config_file examples/wanvideo/vfi/scripts/accelerate_config_zero2.yaml \
  examples/wanvideo/vfi/train_vfi.py \
  --dataset_base_path "${DATASET_BASE_PATH}" \
  --dataset_metadata_path "${DATASET_METADATA_PATH}" \
  --height 480 \
  --width 832 \
  --num_frames 65 \
  --vfi_stride 4 \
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
  --output_path "${OUTPUT_PATH}"
