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
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-65}"
VFI_STRIDE="${VFI_STRIDE:-4}"
TILED="${TILED:-0}"
VFI_TILED_MIN_PIXELS="${VFI_TILED_MIN_PIXELS:-0}"
TRAIN_SEED="${TRAIN_SEED:-}"                         # optional integer seed for reproducible DataLoader/RNG/timestep/noise
LOG_TRAIN_STATS="${LOG_TRAIN_STATS:-0}"              # 1/true -> log CUDA-synced update latency, peak VRAM & all-rank finiteness
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-4}"
EXCLUDE_VIDEOS_TXT="${EXCLUDE_VIDEOS_TXT:-}"
CACHED_PROMPT_EMB_PATH="${CACHED_PROMPT_EMB_PATH:-}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
USE_MANIFEST_WEIGHTS="${USE_MANIFEST_WEIGHTS:-0}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-}"

# Synchronized Multi-Resolution / Multi-Stride / Variable-Length Token-Budget Bucketing (default 0 -> 100% legacy 480p/65f/4x)
VFI_MULTI_BUCKET="${VFI_MULTI_BUCKET:-0}"
VFI_RES_BUCKETS="${VFI_RES_BUCKETS:-}"               # e.g. "480p,720p,1080p"
VFI_RES_BUCKET_WEIGHTS="${VFI_RES_BUCKET_WEIGHTS:-}" # e.g. "480p:0.2,720p:0.4,1080p:0.4"
VFI_STRIDES="${VFI_STRIDES:-}"                       # e.g. "4,8,16"
VFI_STRIDE_WEIGHTS="${VFI_STRIDE_WEIGHTS:-}"         # e.g. "4:0.5,8:0.3,16:0.2"
VFI_LENGTH_SCHEDULE="${VFI_LENGTH_SCHEDULE:-}"       # optional per-tier or global length schedule
VFI_RES_SAMPLING_MODE="${VFI_RES_SAMPLING_MODE:-}"   # "allow_downscale" (default) or "native_tier"
VFI_MAX_TOKENS="${VFI_MAX_TOKENS:-}"                 # default 40000 (0 disables token cap)
VFI_RES_CACHE_PATH="${VFI_RES_CACHE_PATH:-}"
VFI_RES_PROBE_WORKERS="${VFI_RES_PROBE_WORKERS:-}"

# Stateful Pause/Resume (full DeepSpeed ZeRO-2 optimizer + scheduler + RNG + dataloader cursor) & Graceful Stop
AUTO_RESUME="${AUTO_RESUME:-0}"
RESUME_STATE_DIR="${RESUME_STATE_DIR:-}"
SAVE_STATE_EVERY_UPDATES="${SAVE_STATE_EVERY_UPDATES:-}"
STOP_FILE="${STOP_FILE:-}"
ENABLE_GRACEFUL_STOP="${ENABLE_GRACEFUL_STOP:-0}"
SAVE_WEIGHTS_ON_STOP="${SAVE_WEIGHTS_ON_STOP:-0}"

# Stage-1 VFI Motion-Focused Loss & Optional Latent Temporal-Difference (all default off -> 100% native FlowMatchSFTLoss)
VFI_LOSS_MODE="${VFI_LOSS_MODE:-standard}"                    # "standard" (default) or "vfi_motion"
VFI_MOTION_WEIGHT_SOURCE="${VFI_MOTION_WEIGHT_SOURCE:-flow_pwc}" # "flow_pwc", "flow_sea_raft", "struct_residual", "ltd", "none"
VFI_MOTION_ALPHA="${VFI_MOTION_ALPHA:-1.5}"
VFI_MOTION_FLOW_FG_RATIO="${VFI_MOTION_FLOW_FG_RATIO:-}"
VFI_MOTION_FLOW_OCC_WEIGHT="${VFI_MOTION_FLOW_OCC_WEIGHT:-}"
VFI_MOTION_MEAN_NORM_MODE="${VFI_MOTION_MEAN_NORM_MODE:-}"
VFI_LAMBDA_TEMP_LAT="${VFI_LAMBDA_TEMP_LAT:-0.0}"
VFI_LAMBDA_TEMP_LAT_2ND="${VFI_LAMBDA_TEMP_LAT_2ND:-0.0}"
METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR:-}"
SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR:-}"
SEA_RAFT_CKPT_PATH="${SEA_RAFT_CKPT_PATH:-}"
SEA_RAFT_CFG="${SEA_RAFT_CFG:-}"
SEA_RAFT_ITERS="${SEA_RAFT_ITERS:-}"

# Reserved Phase-3 Training Timestep / Shift Interface (default empty/0 -> zero change vs native Wan shift=5.0 uniform)
VFI_TRAIN_SIGMA_SHIFT="${VFI_TRAIN_SIGMA_SHIFT:-}"
VFI_TIMESTEP_SAMPLING="${VFI_TIMESTEP_SAMPLING:-}"
VFI_LOGIT_NORMAL_MEAN="${VFI_LOGIT_NORMAL_MEAN:-}"
VFI_LOGIT_NORMAL_STD="${VFI_LOGIT_NORMAL_STD:-}"
VFI_DISABLE_BELL_WEIGHT="${VFI_DISABLE_BELL_WEIGHT:-0}"

# Stage-2 Decoded Motion-RoI Perceptual & Semantic Supervision (default empty/0 -> strictly off)
VFI_LAMBDA_ROI_PIX="${VFI_LAMBDA_ROI_PIX:-}"
VFI_LAMBDA_ROI_LPIPS="${VFI_LAMBDA_ROI_LPIPS:-}"
VFI_LAMBDA_ROI_DINO="${VFI_LAMBDA_ROI_DINO:-}"
VFI_ROI_LPIPS_NET="${VFI_ROI_LPIPS_NET:-}"
VFI_DINOV3_MODEL_PATH="${VFI_DINOV3_MODEL_PATH:-}"
VFI_ROI_GATE_SIGMA="${VFI_ROI_GATE_SIGMA:-}"
VFI_ROI_DISABLE_SYNC_GATE="${VFI_ROI_DISABLE_SYNC_GATE:-0}"
VFI_ROI_ENDPOINT_MODE="${VFI_ROI_ENDPOINT_MODE:-}"
VFI_ROI_VAE_WARMUP_SLOTS="${VFI_ROI_VAE_WARMUP_SLOTS:-}"
VFI_ROI_DISABLE_VAE_GRAD_CKPT="${VFI_ROI_DISABLE_VAE_GRAD_CKPT:-0}"
VFI_ROI_SUPERVISE_KEYFRAME="${VFI_ROI_SUPERVISE_KEYFRAME:-0}"
VFI_ROI_BG_FLOOR="${VFI_ROI_BG_FLOOR:-}"
VFI_ROI_TAIL_FRAC="${VFI_ROI_TAIL_FRAC:-}"
VFI_ROI_JACOBIAN_MODE="${VFI_ROI_JACOBIAN_MODE:-}"
VFI_ROI_JACOBIAN_SIGMA_FLOOR="${VFI_ROI_JACOBIAN_SIGMA_FLOOR:-}"
VFI_ROI_LOG_GRAD_NORMS="${VFI_ROI_LOG_GRAD_NORMS:-0}"
VFI_ROI_DEBUG_VIS_DIR="${VFI_ROI_DEBUG_VIS_DIR:-}"
VFI_ROI_DEBUG_VIS_MAX_SAVES="${VFI_ROI_DEBUG_VIS_MAX_SAVES:-}"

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
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  VFI_EXTRA_ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi
if [[ "${USE_MANIFEST_WEIGHTS}" == "1" || "${USE_MANIFEST_WEIGHTS,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--use_manifest_weights)
fi
if [[ "${AUTO_RESUME}" == "1" || "${AUTO_RESUME,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--auto_resume)
fi
if [[ -n "${RESUME_STATE_DIR}" ]]; then
  VFI_EXTRA_ARGS+=(--resume_state_dir "${RESUME_STATE_DIR}")
fi
if [[ -n "${SAVE_STATE_EVERY_UPDATES}" ]]; then
  VFI_EXTRA_ARGS+=(--save_state_every_updates "${SAVE_STATE_EVERY_UPDATES}")
fi
if [[ -n "${STOP_FILE}" ]]; then
  VFI_EXTRA_ARGS+=(--stop_file "${STOP_FILE}")
fi
if [[ "${ENABLE_GRACEFUL_STOP}" == "1" || "${ENABLE_GRACEFUL_STOP,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--enable_graceful_stop)
fi
if [[ "${SAVE_WEIGHTS_ON_STOP}" == "1" || "${SAVE_WEIGHTS_ON_STOP,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--save_weights_on_stop)
fi
if [[ "${VFI_LOSS_MODE}" != "standard" ]]; then
  VFI_EXTRA_ARGS+=(
    --vfi_loss_mode "${VFI_LOSS_MODE}"
    --vfi_motion_weight_source "${VFI_MOTION_WEIGHT_SOURCE}"
    --vfi_motion_alpha "${VFI_MOTION_ALPHA}"
    --vfi_lambda_temp_lat "${VFI_LAMBDA_TEMP_LAT}"
    --vfi_lambda_temp_lat_2nd "${VFI_LAMBDA_TEMP_LAT_2ND}"
  )
fi
if [[ -n "${VFI_MOTION_FLOW_FG_RATIO}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_motion_flow_fg_ratio "${VFI_MOTION_FLOW_FG_RATIO}")
fi
if [[ -n "${VFI_MOTION_FLOW_OCC_WEIGHT}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_motion_flow_occ_weight "${VFI_MOTION_FLOW_OCC_WEIGHT}")
fi
if [[ -n "${VFI_MOTION_MEAN_NORM_MODE}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_motion_mean_norm_mode "${VFI_MOTION_MEAN_NORM_MODE}")
fi
if [[ -n "${METRIC_WEIGHTS_DIR}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_metric_weights_dir "${METRIC_WEIGHTS_DIR}")
fi
if [[ -n "${SEA_RAFT_REPO_DIR}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_sea_raft_repo_dir "${SEA_RAFT_REPO_DIR}")
fi
if [[ -n "${SEA_RAFT_CKPT_PATH}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_sea_raft_ckpt_path "${SEA_RAFT_CKPT_PATH}")
fi
if [[ -n "${SEA_RAFT_CFG}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_sea_raft_cfg "${SEA_RAFT_CFG}")
fi
if [[ -n "${SEA_RAFT_ITERS}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_sea_raft_iters "${SEA_RAFT_ITERS}")
fi
if [[ -n "${VFI_TRAIN_SIGMA_SHIFT}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_train_sigma_shift "${VFI_TRAIN_SIGMA_SHIFT}")
fi
if [[ -n "${VFI_TIMESTEP_SAMPLING}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_timestep_sampling "${VFI_TIMESTEP_SAMPLING}")
fi
if [[ -n "${VFI_LOGIT_NORMAL_MEAN}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_logit_normal_mean "${VFI_LOGIT_NORMAL_MEAN}")
fi
if [[ -n "${VFI_LOGIT_NORMAL_STD}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_logit_normal_std "${VFI_LOGIT_NORMAL_STD}")
fi
if [[ "${VFI_DISABLE_BELL_WEIGHT}" == "1" || "${VFI_DISABLE_BELL_WEIGHT,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_disable_bell_weight)
fi
if [[ -n "${VFI_LAMBDA_ROI_PIX}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_lambda_roi_pix "${VFI_LAMBDA_ROI_PIX}")
fi
if [[ -n "${VFI_LAMBDA_ROI_LPIPS}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_lambda_roi_lpips "${VFI_LAMBDA_ROI_LPIPS}")
fi
if [[ -n "${VFI_LAMBDA_ROI_DINO}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_lambda_roi_dino "${VFI_LAMBDA_ROI_DINO}")
fi
if [[ -n "${VFI_ROI_LPIPS_NET}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_lpips_net "${VFI_ROI_LPIPS_NET}")
fi
if [[ -n "${VFI_DINOV3_MODEL_PATH}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_dinov3_model_path "${VFI_DINOV3_MODEL_PATH}")
fi
if [[ -n "${VFI_ROI_GATE_SIGMA}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_gate_sigma "${VFI_ROI_GATE_SIGMA}")
fi
if [[ "${VFI_ROI_DISABLE_SYNC_GATE}" == "1" || "${VFI_ROI_DISABLE_SYNC_GATE,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_disable_sync_gate)
fi
if [[ -n "${VFI_ROI_ENDPOINT_MODE}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_endpoint_mode "${VFI_ROI_ENDPOINT_MODE}")
fi
if [[ -n "${VFI_ROI_VAE_WARMUP_SLOTS}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_vae_warmup_slots "${VFI_ROI_VAE_WARMUP_SLOTS}")
fi
if [[ "${VFI_ROI_DISABLE_VAE_GRAD_CKPT}" == "1" || "${VFI_ROI_DISABLE_VAE_GRAD_CKPT,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_disable_vae_grad_ckpt)
fi
if [[ "${VFI_ROI_SUPERVISE_KEYFRAME}" == "1" || "${VFI_ROI_SUPERVISE_KEYFRAME,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_supervise_keyframe)
fi
if [[ -n "${VFI_ROI_BG_FLOOR}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_bg_floor "${VFI_ROI_BG_FLOOR}")
fi
if [[ -n "${VFI_ROI_TAIL_FRAC}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_tail_frac "${VFI_ROI_TAIL_FRAC}")
fi
if [[ -n "${VFI_ROI_JACOBIAN_MODE}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_jacobian_mode "${VFI_ROI_JACOBIAN_MODE}")
fi
if [[ -n "${VFI_ROI_JACOBIAN_SIGMA_FLOOR}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_jacobian_sigma_floor "${VFI_ROI_JACOBIAN_SIGMA_FLOOR}")
fi
if [[ "${VFI_ROI_LOG_GRAD_NORMS}" == "1" || "${VFI_ROI_LOG_GRAD_NORMS,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_log_grad_norms)
fi
if [[ -n "${VFI_ROI_DEBUG_VIS_DIR}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_debug_vis_dir "${VFI_ROI_DEBUG_VIS_DIR}")
fi
if [[ -n "${VFI_ROI_DEBUG_VIS_MAX_SAVES}" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_roi_debug_vis_max_saves "${VFI_ROI_DEBUG_VIS_MAX_SAVES}")
fi

if [[ "${TILED}" == "1" || "${TILED,,}" == "true" ]]; then
  VFI_EXTRA_ARGS+=(--tiled)
fi
if [[ -n "${VFI_TILED_MIN_PIXELS}" && "${VFI_TILED_MIN_PIXELS}" != "0" ]]; then
  VFI_EXTRA_ARGS+=(--vfi_tiled_min_pixels "${VFI_TILED_MIN_PIXELS}")
fi
if [[ "${VFI_MULTI_BUCKET}" == "1" || "${VFI_MULTI_BUCKET,,}" == "true" ]]; then
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  VFI_EXTRA_ARGS+=(--vfi_multi_bucket)
  [[ -n "${VFI_RES_BUCKETS}" ]] && VFI_EXTRA_ARGS+=(--vfi_res_buckets "${VFI_RES_BUCKETS}")
  [[ -n "${VFI_RES_BUCKET_WEIGHTS}" ]] && VFI_EXTRA_ARGS+=(--vfi_res_bucket_weights "${VFI_RES_BUCKET_WEIGHTS}")
  [[ -n "${VFI_STRIDES}" ]] && VFI_EXTRA_ARGS+=(--vfi_strides "${VFI_STRIDES}")
  [[ -n "${VFI_STRIDE_WEIGHTS}" ]] && VFI_EXTRA_ARGS+=(--vfi_stride_weights "${VFI_STRIDE_WEIGHTS}")
  [[ -n "${VFI_LENGTH_SCHEDULE}" ]] && VFI_EXTRA_ARGS+=(--vfi_length_schedule "${VFI_LENGTH_SCHEDULE}")
  [[ -n "${VFI_RES_SAMPLING_MODE}" ]] && VFI_EXTRA_ARGS+=(--vfi_res_sampling_mode "${VFI_RES_SAMPLING_MODE}")
  [[ -n "${VFI_MAX_TOKENS}" ]] && VFI_EXTRA_ARGS+=(--vfi_max_tokens "${VFI_MAX_TOKENS}")
  [[ -n "${VFI_RES_CACHE_PATH}" ]] && VFI_EXTRA_ARGS+=(--vfi_res_cache_path "${VFI_RES_CACHE_PATH}")
  [[ -n "${VFI_RES_PROBE_WORKERS}" ]] && VFI_EXTRA_ARGS+=(--vfi_res_probe_workers "${VFI_RES_PROBE_WORKERS}")
fi

ACCEL_EXTRA_ARGS=()
if [[ -n "${MAIN_PROCESS_PORT}" ]]; then
  ACCEL_EXTRA_ARGS+=(--main_process_port "${MAIN_PROCESS_PORT}")
fi

accelerate launch --config_file "${ACCELERATE_CONFIG}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  "${ACCEL_EXTRA_ARGS[@]}" \
  examples/wanvideo/vfi/train_vfi.py \
  --dataset_base_path "${DATASET_BASE_PATH}" \
  --dataset_metadata_path "${DATASET_METADATA_PATH}" \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  --num_frames "${NUM_FRAMES}" \
  --vfi_stride "${VFI_STRIDE}" \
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
