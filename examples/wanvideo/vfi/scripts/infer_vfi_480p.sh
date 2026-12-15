#!/usr/bin/env bash
set -euo pipefail

# Wan2.1-T2V-1.3B 4x VFI 480p Inference Launch Script (Single Video or Multi-GPU Folder)
#
# Usage examples:
#   1) Interpolate a folder of low-FPS videos across 8 A100 GPUs (full video, or set FIRST_CLIP_ONLY=1 for first 17 frames):
#      INPUT_PATH=/path/to/low_fps_folder DIT_CKPT=./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
#      FIRST_CLIP_ONLY=1 bash examples/wanvideo/vfi/scripts/infer_vfi_480p.sh
#
#   2) Interpolate a single low-FPS video (automatically runs on 1 GPU):
#      INPUT_PATH=/path/to/demo_low.mp4 DIT_CKPT=./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
#      bash examples/wanvideo/vfi/scripts/infer_vfi_480p.sh
#
#   3) Evaluate on a folder (or single file) of high-FPS GT videos across 8 A100 GPUs
#      (set FIRST_CLIP_ONLY=1 to evaluate only the first 65 frames per GT video):
#      MODE=gt FIRST_CLIP_ONLY=1 INPUT_PATH=/path/to/gt_val_folder \
#      DIT_CKPT=./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
#      bash examples/wanvideo/vfi/scripts/infer_vfi_480p.sh

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

MODE="${MODE:-low_fps}"                       # "low_fps" (default) or "gt"
INPUT_PATH="${INPUT_PATH:?Please set INPUT_PATH to a video file or folder path}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/vfi_480p}"
NUM_GPUS="${NUM_GPUS:-8}"
FIRST_CLIP_ONLY="${FIRST_CLIP_ONLY:-0}"       # Set to 1/true to process only first 17f (low_fps) or first 65f (gt) + profile latency
WARMUP_RUNS="${WARMUP_RUNS:-0}"               # Optional untimed warmup runs per GPU when FIRST_CLIP_ONLY=1
NUM_LOW_FRAMES="${NUM_LOW_FRAMES:-}"          # Optional explicit max frames in low_fps mode
NUM_GT_FRAMES="${NUM_GT_FRAMES:-}"            # Optional explicit max frames in gt mode

DIT_CKPT="${DIT_CKPT:-}"                      # Path to full-finetuned 36-ch DiT .safetensors
LORA_CKPT="${LORA_CKPT:-}"                    # Or path to LoRA + patch_embedding .safetensors
CKPT_TAG="${CKPT_TAG:-}"                      # Optional explicit output tag override (default: <exp_dir>_<step>)
PROMPT_CACHE="${PROMPT_CACHE:-}"              # Optional explicit path to fixed_prompt_context.pt

HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
VFI_STRIDE="${VFI_STRIDE:-4}"
VFI_COND_MODE="${VFI_COND_MODE:-auto}"               # "auto" (default), "repeat", "pre_interp", "framewise", or "framewise_token"
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-auto}"   # "auto" (default), "linear", "nearest", "zero", or "rife"
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-auto}"       # "auto" (default), "latent_first", or "mask_first"
VFI_USE_MASK="${VFI_USE_MASK:-auto}"                 # "auto" (default), 1/true (--vfi_use_mask), or 0/false (--no_vfi_mask)
VFI_RIFE_REPO_DIR="${VFI_RIFE_REPO_DIR:-}"
VFI_RIFE_CKPT_PATH="${VFI_RIFE_CKPT_PATH:-}"
NUM_STEPS="${NUM_STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-1.0}"
SEED="${SEED:-0}"

EXTRA_ARGS=()
if [[ "${MODE}" == "gt" ]]; then
  EXTRA_ARGS+=(--gt_video "${INPUT_PATH}")
  if [[ -n "${NUM_GT_FRAMES}" ]]; then
    EXTRA_ARGS+=(--num_gt_frames "${NUM_GT_FRAMES}")
  fi
else
  EXTRA_ARGS+=(--input_video "${INPUT_PATH}")
  if [[ -n "${NUM_LOW_FRAMES}" ]]; then
    EXTRA_ARGS+=(--num_low_frames "${NUM_LOW_FRAMES}")
  fi
fi

if [[ "${FIRST_CLIP_ONLY}" == "1" || "${FIRST_CLIP_ONLY,,}" == "true" ]]; then
  EXTRA_ARGS+=(--first_clip_only --warmup_runs "${WARMUP_RUNS}")
fi

if [[ -n "${DIT_CKPT}" ]]; then
  EXTRA_ARGS+=(--dit_checkpoint "${DIT_CKPT}")
fi
if [[ -n "${LORA_CKPT}" ]]; then
  EXTRA_ARGS+=(--lora_checkpoint "${LORA_CKPT}")
fi
if [[ -n "${CKPT_TAG}" ]]; then
  EXTRA_ARGS+=(--ckpt_tag "${CKPT_TAG}")
fi
if [[ -n "${PROMPT_CACHE}" ]]; then
  EXTRA_ARGS+=(--cached_prompt_emb_path "${PROMPT_CACHE}")
fi
if [[ "${VFI_USE_MASK}" == "1" || "${VFI_USE_MASK,,}" == "true" ]]; then
  EXTRA_ARGS+=(--vfi_use_mask)
elif [[ "${VFI_USE_MASK}" == "0" || "${VFI_USE_MASK,,}" == "false" ]]; then
  EXTRA_ARGS+=(--no_vfi_mask)
fi
if [[ -n "${VFI_RIFE_REPO_DIR}" ]]; then
  EXTRA_ARGS+=(--vfi_rife_repo_dir "${VFI_RIFE_REPO_DIR}")
fi
if [[ -n "${VFI_RIFE_CKPT_PATH}" ]]; then
  EXTRA_ARGS+=(--vfi_rife_ckpt_path "${VFI_RIFE_CKPT_PATH}")
fi

# Automatically use multi-GPU `torchrun` when INPUT_PATH is a directory and NUM_GPUS > 1;
# use single-process `python` when INPUT_PATH is a single video file.
if [[ -d "${INPUT_PATH}" && "${NUM_GPUS}" -gt 1 ]]; then
  LAUNCHER=(torchrun --standalone --nproc_per_node="${NUM_GPUS}")
else
  LAUNCHER=(python)
fi

"${LAUNCHER[@]}" examples/wanvideo/vfi/infer_vfi.py \
  "${EXTRA_ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  --spatial_mode resize_crop \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  --vfi_stride "${VFI_STRIDE}" \
  --vfi_cond_mode "${VFI_COND_MODE}" \
  --vfi_pre_interp_mode "${VFI_PRE_INTERP_MODE}" \
  --vfi_channel_order "${VFI_CHANNEL_ORDER}" \
  --num_inference_steps "${NUM_STEPS}" \
  --cfg_scale "${CFG_SCALE}" \
  --seed "${SEED}" \
  "$@"
