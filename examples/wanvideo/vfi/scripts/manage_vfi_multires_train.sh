#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# One-Command Start / Stop / Status / Logs Manager for Multi-Resolution (480p/720p/1080p)
# + Multi-Stride (4x/8x/16x) + Variable-Length Token-Budget VFI Post-Training on 8x A100.
#
# Pre-configured for:
#   - Backbone       : Wan2.2-TI2V-5B (`framewise` 100ch by default; switch to
#                      `VFI_COND_MODE=framewise_token VFI_USE_MASK=0` anytime with identical CLI)
#   - Resolution Mix : 480p (480x832, 20%) + 720p (704x1280, 40%) + 1080p (1056x1920, 40%)
#                      with `allow_downscale` zero-upscaling (1080p strictly >=1080p,
#                      720p mixes native 720p + downscaled 1080p, 480p covers all clips)
#   - Stride Mix     : 4x (50%) / 8x (30%) / 16x (20%) across all sources (unrestricted)
#   - Length Budget  : Token-Budget default (480p/720p up to 65f; 1080p biased to 17f/33f
#                      with 49f/65f tail; `VFI_MAX_TOKENS=40000` guards both `framewise`
#                      and `framewise_token` against OOM)
#   - Manifest       : `./outputs/vfi_curation/manifests_with_hfr/curated_main_100k.jsonl`
#
# Usage:
#   # Optional: pre-scan & inspect native resolution distribution (~20-40s, writes sidecar cache)
#   bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh probe
#
#   # 1) Start post-training from existing 480p framewise checkpoint (default):
#   RESUME_FROM_CHECKPOINT=./models/train/wan2.2_5b_main100k_lr6e5_framewise/step-12500.safetensors \
#   bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh start
#
#   # 2) Same command for framewise_token (48ch):
#   VFI_COND_MODE=framewise_token VFI_USE_MASK=0 \
#   OUTPUT_PATH=./models/train/wan2.2_5b_multires_1080p_4x8x16x_ftok_bidir \
#   RESUME_FROM_CHECKPOINT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors \
#   bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh start
#
#   # 3) Status / Graceful Stop / In-Place Resume / Logs:
#   bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh status
#   bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh stop [--save-weights]
#   bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh start
#   bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh logs
# ======================================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

CMD="${1:-status}"

_EFF_COND_MODE="${VFI_COND_MODE:-framewise}"
_EFF_TOKEN_ATTN="${VFI_TOKEN_ATTN_MODE:-bidirectional}"
if [[ "${_EFF_COND_MODE}" == "framewise_token" ]]; then
  DEFAULT_OUT="./models/train/wan2.2_5b_multires_1080p_4x8x16x_ftok_${_EFF_TOKEN_ATTN}"
  DEFAULT_RESUME="./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors"
  DEFAULT_USE_MASK="0"
else
  DEFAULT_OUT="./models/train/wan2.2_5b_multires_1080p_4x8x16x_${_EFF_COND_MODE}"
  DEFAULT_RESUME="./models/train/vfi_sel_5b_main100k_lr6e5/framewise/step-12500.safetensors"
  DEFAULT_USE_MASK="1"
fi
export OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUT}}"

if [[ "${CMD}" == "probe" ]]; then
  shift || true
  DATASET_METADATA_PATH="${DATASET_METADATA_PATH:-./outputs/vfi_curation/manifests_with_hfr/curated_main_100k.jsonl}"
  VFI_RES_PROBE_WORKERS="${VFI_RES_PROBE_WORKERS:-32}"
  HFR_ROOT="${HFR_ROOT:-/DATA/cby/data/vfi_hfr}"
  OPENVID_VIDEOS_DIR="${OPENVID_VIDEOS_DIR:-/ssd/ssd0/mnt_206/02_data/04_raw_aigc_data/video_interpolation/nkp37/OpenVid-1M/video_folder}"
  INTER4K_DIR="${INTER4K_DIR:-${HFR_ROOT}/inter4k_1080p_train}"
  XTRAIN_DIR="${XTRAIN_DIR:-${HFR_ROOT}/x4k1000fps_train}"
  SPORTSSLOMO_DIR="${SPORTSSLOMO_DIR:-${HFR_ROOT}/sportsslomo}"
  ADOBE240_DIR="${ADOBE240_DIR:-${HFR_ROOT}/adobe240fps}"
  BVI_HFR_DIR="${BVI_HFR_DIR:-${HFR_ROOT}/bvi_hfr}"
  BVI_VFI_DIR="${BVI_VFI_DIR:-${HFR_ROOT}/bvi_vfi}"
  SYNTH_PARALLAX_DIR="${SYNTH_PARALLAX_DIR:-./outputs/vfi_curation/synth_parallax_v2}"
  SYNTH_BLENDER_DIR="${SYNTH_BLENDER_DIR:-./outputs/vfi_curation/synth_blender3d_v1}"

  if [[ -z "${DATASET_BASE_PATH:-}" ]]; then
    DATASET_BASE_PATH="openvidhd=${OPENVID_VIDEOS_DIR}"
    [[ -d "${INTER4K_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},inter4k=${INTER4K_DIR}"
    [[ -d "${XTRAIN_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},x4k1000fps_train=${XTRAIN_DIR}"
    [[ -d "${SPORTSSLOMO_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},sportsslomo=${SPORTSSLOMO_DIR}"
    [[ -d "${ADOBE240_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},adobe240fps=${ADOBE240_DIR}"
    [[ -d "${BVI_HFR_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},bvi_hfr=${BVI_HFR_DIR}"
    [[ -d "${BVI_VFI_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},bvi_vfi=${BVI_VFI_DIR}"
    [[ -d "${SYNTH_PARALLAX_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},synth_parallax=${SYNTH_PARALLAX_DIR}"
    [[ -d "${SYNTH_BLENDER_DIR}" ]] && DATASET_BASE_PATH="${DATASET_BASE_PATH},synth_blender3d=${SYNTH_BLENDER_DIR}"
  fi

  PROBE_ARGS=(
    --metadata_path "${DATASET_METADATA_PATH}"
    --dataset_base_path "${DATASET_BASE_PATH}"
    --num_workers "${VFI_RES_PROBE_WORKERS}"
    --spatial_divisor 32
  )
  [[ -n "${VFI_RES_CACHE_PATH:-}" ]] && PROBE_ARGS+=(--cache_path "${VFI_RES_CACHE_PATH}")
  exec python examples/wanvideo/vfi/data_curation/enrich_manifest_resolution.py "${PROBE_ARGS[@]}" "$@"
fi

# Only apply multi-res defaults on fresh runs (when `<OUTPUT_PATH>/run_config.env` does not yet exist);
# on resume, let `manage_vfi_train.sh` load all persisted settings and apply only explicit caller overrides.
if [[ ! -f "${OUTPUT_PATH}/run_config.env" ]]; then
  export BACKBONE="${BACKBONE:-5b}"
  export VFI_COND_MODE="${VFI_COND_MODE:-${_EFF_COND_MODE}}"
  export VFI_USE_MASK="${VFI_USE_MASK:-${DEFAULT_USE_MASK}}"
  export VFI_TOKEN_ATTN_MODE="${VFI_TOKEN_ATTN_MODE:-${_EFF_TOKEN_ATTN}}"
  export RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-${DEFAULT_RESUME}}"
  export DATASET_METADATA_PATH="${DATASET_METADATA_PATH:-./outputs/vfi_curation/manifests_with_hfr/curated_main_100k.jsonl}"
  export VFI_MULTI_BUCKET="${VFI_MULTI_BUCKET:-1}"
  export VFI_RES_BUCKETS="${VFI_RES_BUCKETS:-480p,720p,1080p}"
  export VFI_RES_BUCKET_WEIGHTS="${VFI_RES_BUCKET_WEIGHTS:-480p:0.2,720p:0.4,1080p:0.4}"
  export VFI_STRIDES="${VFI_STRIDES:-4,8,16}"
  export VFI_STRIDE_WEIGHTS="${VFI_STRIDE_WEIGHTS:-4:0.5,8:0.3,16:0.2}"
  export VFI_RES_SAMPLING_MODE="${VFI_RES_SAMPLING_MODE:-allow_downscale}"
  export VFI_MAX_TOKENS="${VFI_MAX_TOKENS:-40000}"
  export VFI_RES_PROBE_WORKERS="${VFI_RES_PROBE_WORKERS:-32}"
  export LEARNING_RATE="${LEARNING_RATE:-1e-5}"
  export WARM_UP_STEPS="${WARM_UP_STEPS:-100}"
  export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
  export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-3125}"
  export SAVE_STEPS="${SAVE_STEPS:-2000}"
  export SAVE_STATE_EVERY_UPDATES="${SAVE_STATE_EVERY_UPDATES:-200}"
  export TRAIN_SEED="${TRAIN_SEED:-42}"
  export LOG_TRAIN_STATS="${LOG_TRAIN_STATS:-1}"
fi

exec bash "${SCRIPT_DIR}/manage_vfi_train.sh" "$@"
