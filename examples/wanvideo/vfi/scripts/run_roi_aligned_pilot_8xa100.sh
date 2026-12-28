#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# 8x A100-80GB Wan2.2-TI2V-5B Stage-2 Decoded Motion-RoI Aligned Pilot (`A1` Baseline)
#   Motion-RoI Pixel MSE + Spatially-Aligned LPIPS + Spatially-Aligned DINOv3 MSE
#
# Strict Controlled Protocol (Apples-to-Apples vs Stage-1 `D-039`..`D-044`):
#   - Warm-start from `RESUME_CKPT` (e.g. `framewise/step-12500.safetensors` [`D-024`]),
#     `OpenVidHD main_100k`, `MAX_TRAIN_STEPS=1000` updates, `LEARNING_RATE=2e-5`,
#     `GRADIENT_ACCUMULATION_STEPS=4`, `TRAIN_SEED=42`.
#   - Also supports `VFI_COND_MODE=framewise_token` (`D-035`/`D-047`, `LEARNING_RATE=1e-5`).
#   - Uses 8-GPU Rank-Synchronized Stratified Gating (`sigma <= 0.625` -> exact 25.00%
#     low/mid-noise steps, zero straggler skew, exact Uniform{0..999} marginal distribution).
#   - Zero inference-time overhead (`0.00 ms / 0.00 MB`, pure DiT `.safetensors` export).
#
# Supported STAGE values:
#   - STAGE=smoke       (default): 10-update latency/VRAM/grad-norm-ratio diagnostic +
#                                  Rank-0 4x4 visual comparison PNGs (`GT | Pred | Diffx3 | RoI`)
#                                  for `a1_full` (`1step`).
#   - STAGE=smoke_2step:           10-update diagnostic + visual PNGs for `a1_2step` (`2step_midpoint`).
#   - STAGE=a1_full:               Full 1,000-upd `flow_sea_raft + Motion-RoI (Pix + LPIPS + DINOv3)` [1step] + eval.
#   - STAGE=a1_no_pix:             Full 1,000-upd `flow_sea_raft + Motion-RoI (LPIPS + DINOv3)` [no Pixel MSE] + eval.
#   - STAGE=a1_2step:              Full 1,000-upd `flow_sea_raft + Motion-RoI (Pix + LPIPS + DINOv3)` [2step_midpoint] + eval.
#   - STAGE=all:                   Run `a1_full -> a1_no_pix -> a1_2step` sequentially + eval + summary.
#   - STAGE=eval_only:             Skip training; evaluate existing pilot checkpoints & compare benchmarks.
#
# Example (Smoke test first — ~5 min on 8x A100; HFR manifest, multi-source roots & SEA-RAFT default to /DATA/cby/...):
#   STAGE=smoke \
#   RESUME_CKPT=./models/train/wan2.2_5b_main100k_lr6e5_framewise/step-12500.safetensors \
#   VFI_DINOV3_MODEL_PATH=/DATA/dgg/models/facebook/dinov3-vitb16-pretrain-lvd1689m \
#   bash examples/wanvideo/vfi/scripts/run_roi_aligned_pilot_8xa100.sh
# ======================================================================================

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

STAGE="${STAGE:-smoke}"
MODE="${MODE:-posttrain}"                   # "posttrain" (default) or "scratch"
BACKBONE="${BACKBONE:-5b}"                  # "5b" (Wan2.2-TI2V-5B) or "1.3b"
VFI_COND_MODE="${VFI_COND_MODE:-framewise}" # "framewise" (100ch, D-024) or "framewise_token" (48ch, D-035)
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-linear}"
VFI_TOKEN_ATTN_MODE="${VFI_TOKEN_ATTN_MODE:-bidirectional}"
VFI_USE_MASK="${VFI_USE_MASK:-1}"
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-latent_first}"
OFFLINE="${OFFLINE:-1}"

# Data, multi-source HFR roots, checkpoints & offline teacher paths (aligned with manage_vfi_train.sh)
HFR_ROOT="${HFR_ROOT:-/DATA/cby/data/vfi_hfr}"
OPENVID_VIDEOS_DIR="${OPENVID_VIDEOS_DIR:-${VIDEOS_DIR:-/ssd/ssd0/mnt_206/02_data/04_raw_aigc_data/video_interpolation/nkp37/OpenVid-1M/video_folder}}"
INTER4K_DIR="${INTER4K_DIR:-${HFR_ROOT}/inter4k_1080p_train}"
XTRAIN_DIR="${XTRAIN_DIR:-${HFR_ROOT}/x4k1000fps_train}"
SPORTSSLOMO_DIR="${SPORTSSLOMO_DIR:-${HFR_ROOT}/sportsslomo}"
ADOBE240_DIR="${ADOBE240_DIR:-${HFR_ROOT}/adobe240fps}"
BVI_HFR_DIR="${BVI_HFR_DIR:-${HFR_ROOT}/bvi_hfr}"
BVI_VFI_DIR="${BVI_VFI_DIR:-${HFR_ROOT}/bvi_vfi}"
SYNTH_PARALLAX_DIR="${SYNTH_PARALLAX_DIR:-./outputs/vfi_curation/synth_parallax_v2}"
SYNTH_BLENDER_DIR="${SYNTH_BLENDER_DIR:-./outputs/vfi_curation/synth_blender3d_v1}"

build_default_multi_base_path() {
  local spec="openvidhd=${OPENVID_VIDEOS_DIR}"
  [[ -d "${INTER4K_DIR}" ]] && spec="${spec},inter4k=${INTER4K_DIR}"
  [[ -d "${XTRAIN_DIR}" ]] && spec="${spec},x4k1000fps_train=${XTRAIN_DIR}"
  [[ -d "${SPORTSSLOMO_DIR}" ]] && spec="${spec},sportsslomo=${SPORTSSLOMO_DIR}"
  [[ -d "${ADOBE240_DIR}" ]] && spec="${spec},adobe240fps=${ADOBE240_DIR}"
  [[ -d "${BVI_HFR_DIR}" ]] && spec="${spec},bvi_hfr=${BVI_HFR_DIR}"
  [[ -d "${BVI_VFI_DIR}" ]] && spec="${spec},bvi_vfi=${BVI_VFI_DIR}"
  [[ -d "${SYNTH_PARALLAX_DIR}" ]] && spec="${spec},synth_parallax=${SYNTH_PARALLAX_DIR}"
  [[ -d "${SYNTH_BLENDER_DIR}" ]] && spec="${spec},synth_blender3d=${SYNTH_BLENDER_DIR}"
  echo "${spec}"
}

DATASET_BASE_PATH="${DATASET_BASE_PATH:-${MULTI_BASE_PATH:-$(build_default_multi_base_path)}}"
CURATED_MANIFEST="${CURATED_MANIFEST:-./outputs/vfi_curation/manifests_with_hfr/curated_main_100k.jsonl}"
EXCLUDE_VIDEOS_TXT="${EXCLUDE_VIDEOS_TXT:-./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt}"
USE_MANIFEST_WEIGHTS="${USE_MANIFEST_WEIGHTS:-0}"
RESUME_CKPT="${RESUME_CKPT:-}"
METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR:-./vfi_metric_weights}"
VFI_DINOV3_MODEL_PATH="${VFI_DINOV3_MODEL_PATH:-/DATA/cby/utils/downloader/DownloadTool-master/facebook/dinov3-vitb16-pretrain-lvd1689m}"

case "${MODE,,}" in
  posttrain)
    DEFAULT_MAX_STEPS=1000
    DEFAULT_WARMUP=100
    DEFAULT_SAVE_STEPS=2000
    DEFAULT_EXP_ROOT="./models/train/vfi_roi_pilot_${BACKBONE,,}_${VFI_COND_MODE}_post1k"
    DEFAULT_TAG_PREFIX="wan2.2_${BACKBONE,,}_roipilot"
    ;;
  scratch)
    DEFAULT_MAX_STEPS=3125
    DEFAULT_WARMUP=200
    DEFAULT_SAVE_STEPS=2500
    DEFAULT_EXP_ROOT="./models/train/vfi_roi_pilot_${BACKBONE,,}_${VFI_COND_MODE}_scratch"
    DEFAULT_TAG_PREFIX="wan2.2_${BACKBONE,,}_roiscr"
    ;;
  *)
    echo "[Error] Unsupported MODE='${MODE}'. Expected 'posttrain' or 'scratch'." >&2
    exit 1
    ;;
esac

EXP_ROOT="${EXP_ROOT:-${DEFAULT_EXP_ROOT}}"
TAG_PREFIX="${TAG_PREFIX:-${DEFAULT_TAG_PREFIX}}"
SHARED_PROMPT_CACHE="${SHARED_PROMPT_CACHE:-${EXP_ROOT}/fixed_prompt_context.pt}"
TIMING_LOG="${EXP_ROOT}/roi_pilot_timing.log"

MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-${DEFAULT_MAX_STEPS}}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
SAVE_STEPS="${SAVE_STEPS:-${DEFAULT_SAVE_STEPS}}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
WARM_UP_STEPS="${WARM_UP_STEPS:-${DEFAULT_WARMUP}}"
TRAIN_SEED="${TRAIN_SEED:-42}"
LOG_TRAIN_STATS="${LOG_TRAIN_STATS:-1}"

# Stage-1 motion focus base (default: offline SEA-RAFT + Mixture-of-Laplace uncertainty)
MOTION_SOURCE="${MOTION_SOURCE:-flow_sea_raft}"
MOTION_ALPHA="${MOTION_ALPHA:-1.5}"
SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR:-/DATA/cby/project/SEA-RAFT}"
SEA_RAFT_CKPT_PATH="${SEA_RAFT_CKPT_PATH:-/DATA/cby/utils/downloader/DownloadTool-master/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/model.safetensors}"
SEA_RAFT_CFG="${SEA_RAFT_CFG:-config/eval/spring-M.json}"
SEA_RAFT_ITERS="${SEA_RAFT_ITERS:-4}"

# Stage-2 Decoded Motion-RoI defaults (calibrated from 8x A100 smoke grad-norm diagnostics:
#   `bounded_inv_sigma` eliminates 4.02x low-sigma LPIPS spikes under Wan bell weight;
#   `0.50 / 0.08 / 0.07` balances gated-step grad ratios to ~0.21 / 0.42 / 0.30 vs FM [total ~0.93x])
VFI_LAMBDA_ROI_PIX="${VFI_LAMBDA_ROI_PIX:-0.50}"
VFI_LAMBDA_ROI_LPIPS="${VFI_LAMBDA_ROI_LPIPS:-0.08}"
VFI_LAMBDA_ROI_DINO="${VFI_LAMBDA_ROI_DINO:-0.07}"
VFI_ROI_LPIPS_NET="${VFI_ROI_LPIPS_NET:-alex}"
VFI_ROI_GATE_SIGMA="${VFI_ROI_GATE_SIGMA:-0.625}"
VFI_ROI_BG_FLOOR="${VFI_ROI_BG_FLOOR:-0.05}"
VFI_ROI_TAIL_FRAC="${VFI_ROI_TAIL_FRAC:-0.05}"
VFI_ROI_VAE_WARMUP_SLOTS="${VFI_ROI_VAE_WARMUP_SLOTS:-3}"
VFI_ROI_JACOBIAN_MODE="${VFI_ROI_JACOBIAN_MODE:-bounded_inv_sigma}"
VFI_ROI_JACOBIAN_SIGMA_FLOOR="${VFI_ROI_JACOBIAN_SIGMA_FLOOR:-0.20}"
VFI_ROI_SUPERVISE_KEYFRAME="${VFI_ROI_SUPERVISE_KEYFRAME:-0}"
VFI_ROI_LOG_GRAD_NORMS="${VFI_ROI_LOG_GRAD_NORMS:-0}"
SMOKE_STEPS="${SMOKE_STEPS:-10}"
SMOKE_VIS_MAX_SAVES="${SMOKE_VIS_MAX_SAVES:-8}"

# Evaluation settings
MANIFEST_JSON="${MANIFEST_JSON:-./outputs/vfi_manifests/davis_val_480p_65f_4x.json}"
CROSS_MANIFEST_JSON="${CROSS_MANIFEST_JSON:-}"
EXTRA_CROSS_MANIFESTS="${EXTRA_CROSS_MANIFESTS:-}"
EVAL_ROOT="${EVAL_ROOT:-./outputs/vfi_benchmarks}"
PROTOCOLS="${PROTOCOLS:-resize_crop_480p}"
NUM_GPUS="${NUM_GPUS:-8}"
NUM_STEPS="${NUM_STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-1.0}"
SKIP_EXISTING_EVAL="${SKIP_EXISTING_EVAL:-1}"
ENABLE_EVAL="${ENABLE_EVAL:-1}"
ALLOW_MISSING_CKPT="${ALLOW_MISSING_CKPT:-0}"
EVAL_STEPS="${EVAL_STEPS:-final}"

IS_SMOKE="0"
if [[ "${STAGE}" == "smoke" || "${STAGE}" == "smoke_2step" ]]; then
  IS_SMOKE="1"
  MAX_TRAIN_STEPS="${SMOKE_STEPS}"
  SAVE_STEPS=$((MAX_TRAIN_STEPS * GRADIENT_ACCUMULATION_STEPS))
  ENABLE_EVAL="0"
  LOG_TRAIN_STATS="1"
  VFI_ROI_LOG_GRAD_NORMS="1"
  EXP_ROOT="${SMOKE_EXP_ROOT:-${EXP_ROOT}_smoke}"
  SHARED_PROMPT_CACHE="${EXP_ROOT}/fixed_prompt_context.pt"
  TIMING_LOG="${EXP_ROOT}/roi_pilot_smoke_timing.log"
fi

FINAL_LOGGER_STEP=$((MAX_TRAIN_STEPS * GRADIENT_ACCUMULATION_STEPS))
mkdir -p "${EXP_ROOT}"

log_timing() {
  local msg="$1"
  local ts
  ts="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "[${ts}] ${msg}" | tee -a "${TIMING_LOG}"
}

resolve_arm_final_ckpt() {
  local out_dir="$1"
  python -c "
import json, os, sys
out_dir = os.path.abspath(sys.argv[1])
expected_updates = int(sys.argv[2]) if sys.argv[2] else None
legacy_step = sys.argv[3]
meta_path = os.path.join(out_dir, 'final_checkpoint.json')
if os.path.isfile(meta_path):
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
    except Exception:
        sys.exit(1)
    if not isinstance(meta, dict):
        sys.exit(1)
    cands = []
    if meta.get('final_checkpoint_name'):
        cands.append(os.path.join(out_dir, str(meta['final_checkpoint_name'])))
    if meta.get('final_checkpoint_path'):
        cands.append(os.path.abspath(str(meta['final_checkpoint_path'])))
    resolved = next((p for p in cands if os.path.isfile(p) and os.path.getsize(p) > 0), None)
    if resolved is None:
        sys.exit(1)
    if expected_updates is not None:
        rec_u = meta.get('completed_updates')
        if rec_u is None or int(rec_u) != expected_updates:
            sys.exit(1)
    print(resolved)
    sys.exit(0)
legacy_path = os.path.join(out_dir, f'step-{legacy_step}.safetensors')
if os.path.isfile(legacy_path) and os.path.getsize(legacy_path) > 0:
    print(legacy_path)
    sys.exit(0)
sys.exit(1)
" "${out_dir}" "${MAX_TRAIN_STEPS}" "${FINAL_LOGGER_STEP}"
}

ckpt_tag_from_path() {
  local ckpt_path="$1"
  local stem
  stem="$(basename "${ckpt_path}" .safetensors)"
  echo "${stem//-/}"
}

preflight_check() {
  local need_train="$1"
  local need_lpips="$2"
  local need_dino="$3"

  if [[ "${need_train}" == "1" ]]; then
    if [[ ! -f "${CURATED_MANIFEST}" ]]; then
      echo "[Error] CURATED_MANIFEST not found: '${CURATED_MANIFEST}'." >&2
      exit 1
    fi
    if [[ "${MODE,,}" == "posttrain" ]]; then
      if [[ -z "${RESUME_CKPT}" || ! -f "${RESUME_CKPT}" ]]; then
        echo "[Error] MODE=posttrain requires an existing RESUME_CKPT (e.g. D-024 step-12500.safetensors), got '${RESUME_CKPT}'." >&2
        exit 1
      fi
    fi
    if [[ "${MOTION_SOURCE}" == "flow_sea_raft" ]]; then
      if [[ -z "${SEA_RAFT_REPO_DIR}" || ! -d "${SEA_RAFT_REPO_DIR}" ]]; then
        echo "[Error] Offline SEA-RAFT repo directory missing: SEA_RAFT_REPO_DIR='${SEA_RAFT_REPO_DIR}'." >&2
        exit 1
      fi
      if [[ -z "${SEA_RAFT_CKPT_PATH}" || ( ! -f "${SEA_RAFT_CKPT_PATH}" && ! -d "${SEA_RAFT_CKPT_PATH}" ) ]]; then
        echo "[Error] Offline SEA-RAFT checkpoint missing: SEA_RAFT_CKPT_PATH='${SEA_RAFT_CKPT_PATH}'." >&2
        exit 1
      fi
      if [[ -n "${SEA_RAFT_CFG}" && ! -f "${SEA_RAFT_CFG}" && ! -f "${SEA_RAFT_REPO_DIR}/${SEA_RAFT_CFG}" ]]; then
        echo "[Error] Offline SEA-RAFT config JSON missing: '${SEA_RAFT_CFG}' (also checked '${SEA_RAFT_REPO_DIR}/${SEA_RAFT_CFG}')." >&2
        exit 1
      fi
    elif [[ "${MOTION_SOURCE}" == "flow_pwc" && ! -f "${METRIC_WEIGHTS_DIR}/flolpips/pwc_net.pth" ]]; then
      echo "[Error] Offline PWC-Net weight missing: '${METRIC_WEIGHTS_DIR}/flolpips/pwc_net.pth'." >&2
      exit 1
    fi
  fi

  if [[ "${need_lpips}" == "1" ]]; then
    local lpips_file="alexnet.safetensors"
    if [[ "${VFI_ROI_LPIPS_NET}" == "vgg" ]]; then
      lpips_file="vgg.safetensors"
    fi
    if [[ ! -f "${METRIC_WEIGHTS_DIR}/lpips/${lpips_file}" ]]; then
      echo "[Error] Offline LPIPS weight missing: '${METRIC_WEIGHTS_DIR}/lpips/${lpips_file}'." >&2
      exit 1
    fi
  fi

  if [[ "${need_dino}" == "1" ]]; then
    if [[ -z "${VFI_DINOV3_MODEL_PATH}" || ! -d "${VFI_DINOV3_MODEL_PATH}" ]]; then
      echo "[Error] Offline DINOv3 local directory missing: VFI_DINOV3_MODEL_PATH='${VFI_DINOV3_MODEL_PATH}'." >&2
      echo "        Set VFI_DINOV3_MODEL_PATH=/path/to/dinov3-vitb16-pretrain-lvd1689m." >&2
      exit 1
    fi
  fi

  if [[ "${ENABLE_EVAL}" == "1" ]]; then
    if [[ -z "${MANIFEST_JSON}" || ! -f "${MANIFEST_JSON}" ]]; then
      echo "[Error] ENABLE_EVAL=1 requires an existing MANIFEST_JSON, got '${MANIFEST_JSON}'." >&2
      exit 1
    fi
  fi
}

eval_checkpoint_on_manifest() {
  local ckpt_path="$1"
  local method_tag="$2"
  local manifest="$3"

  if [[ ! -f "${ckpt_path}" ]]; then
    if [[ "${ALLOW_MISSING_CKPT}" == "1" ]]; then
      echo "[Eval] Skipping missing checkpoint (ALLOW_MISSING_CKPT=1): ${ckpt_path}"
      return 0
    fi
    echo "[Error] Required checkpoint missing for evaluation: ${ckpt_path}" >&2
    return 1
  fi

  local t0 t1 dt
  t0="$(date +%s)"
  log_timing "EVAL START | tag=${method_tag} | manifest=$(basename "${manifest}") | ckpt=${ckpt_path}"

  local prompt_cache_arg=""
  if [[ -f "${SHARED_PROMPT_CACHE}" ]]; then
    prompt_cache_arg="${SHARED_PROMPT_CACHE}"
  fi

  local eval_use_mask="${VFI_USE_MASK}"
  local eval_attn_mode="auto"
  if [[ "${VFI_COND_MODE}" == "framewise_token" ]]; then
    eval_use_mask="auto"
    eval_attn_mode="${VFI_TOKEN_ATTN_MODE}"
  fi

  DIT_CKPT="${ckpt_path}" \
  METHOD_TAG="${method_tag}" \
  MANIFEST_JSON="${manifest}" \
  METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  PROTOCOLS="${PROTOCOLS}" \
  NUM_GPUS="${NUM_GPUS}" \
  NUM_STEPS="${NUM_STEPS}" \
  CFG_SCALE="${CFG_SCALE}" \
  VFI_COND_MODE="${VFI_COND_MODE}" \
  VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE}" \
  VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER}" \
  VFI_USE_MASK="${eval_use_mask}" \
  VFI_TOKEN_ATTN_MODE="${eval_attn_mode}" \
  PROMPT_CACHE="${prompt_cache_arg}" \
  SKIP_EXISTING="${SKIP_EXISTING_EVAL}" \
  bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

  t1="$(date +%s)"
  dt=$((t1 - t0))
  log_timing "EVAL DONE  | tag=${method_tag} | manifest=$(basename "${manifest}") | elapsed=${dt}s"
}

eval_arm() {
  local arm_key="$1"
  local out_dir="${EXP_ROOT}/${arm_key}"
  if [[ "${ENABLE_EVAL}" != "1" ]]; then
    return 0
  fi

  local ckpt_path ckpt_tag
  IFS=',' read -r -a STEP_ARRAY <<< "${EVAL_STEPS}"
  for st in "${STEP_ARRAY[@]}"; do
    st="$(echo "${st}" | xargs)"
    [[ -z "${st}" ]] && continue
    if [[ "${st,,}" == "final" ]]; then
      ckpt_path="$(resolve_arm_final_ckpt "${out_dir}" || true)"
    else
      ckpt_path="${out_dir}/step-${st}.safetensors"
    fi
    if [[ -z "${ckpt_path}" || ! -f "${ckpt_path}" ]]; then
      if [[ "${ALLOW_MISSING_CKPT}" == "1" ]]; then
        continue
      fi
      echo "[Error] Failed to resolve '${st}' checkpoint under ${out_dir}." >&2
      return 1
    fi
    ckpt_tag="$(ckpt_tag_from_path "${ckpt_path}")"
    eval_checkpoint_on_manifest "${ckpt_path}" "${TAG_PREFIX}_${arm_key}_${ckpt_tag}" "${MANIFEST_JSON}"

    if [[ "${st,,}" == "final" && -n "${CROSS_MANIFEST_JSON}" ]]; then
      eval_checkpoint_on_manifest "${ckpt_path}" "${TAG_PREFIX}_${arm_key}_${ckpt_tag}" "${CROSS_MANIFEST_JSON}"
    fi
    if [[ "${st,,}" == "final" && -n "${EXTRA_CROSS_MANIFESTS}" ]]; then
      IFS=',' read -r -a EXTRA_M <<< "${EXTRA_CROSS_MANIFESTS}"
      for em in "${EXTRA_M[@]}"; do
        em="$(echo "${em}" | xargs)"
        [[ -z "${em}" ]] && continue
        eval_checkpoint_on_manifest "${ckpt_path}" "${TAG_PREFIX}_${arm_key}_${ckpt_tag}" "${em}"
      done
    fi
  done
}

run_pilot_arm() {
  local arm_key="$1"
  local lam_pix="$2"
  local lam_lpips="$3"
  local lam_dino="$4"
  local endpoint_mode="$5"
  local out_dir="${EXP_ROOT}/${arm_key}"
  local vis_dir="${VFI_ROI_DEBUG_VIS_DIR:-}"
  if [[ -z "${vis_dir}" && "${IS_SMOKE}" == "1" ]]; then
    vis_dir="${EXP_ROOT}/smoke_vis/${arm_key}"
  fi

  local final_ckpt
  final_ckpt="$(resolve_arm_final_ckpt "${out_dir}" || true)"

  echo "======================================================================"
  echo "[RoI Pilot] Arm=${arm_key} | Stage=${STAGE} | Mode=${MODE} | Cond=${VFI_COND_MODE} (${VFI_TOKEN_ATTN_MODE})"
  echo "            Manifest: ${CURATED_MANIFEST}"
  echo "            BasePath: ${DATASET_BASE_PATH}"
  echo "            FM: motion=${MOTION_SOURCE} (alpha=${MOTION_ALPHA})"
  if [[ "${MOTION_SOURCE}" == "flow_sea_raft" ]]; then
    echo "            SEA-RAFT: repo=${SEA_RAFT_REPO_DIR} | cfg=${SEA_RAFT_CFG} | iters=${SEA_RAFT_ITERS} | ckpt=${SEA_RAFT_CKPT_PATH}"
  fi
  echo "            Decoded RoI: pix=${lam_pix}, lpips=${lam_lpips} (${VFI_ROI_LPIPS_NET}), dino=${lam_dino}"
  echo "            Gate: sigma<=${VFI_ROI_GATE_SIGMA} (sync stratified), endpoint=${endpoint_mode}, jac=${VFI_ROI_JACOBIAN_MODE}(floor=${VFI_ROI_JACOBIAN_SIGMA_FLOOR})"
  echo "            Budget: ${MAX_TRAIN_STEPS} updates (lr=${LEARNING_RATE}, seed=${TRAIN_SEED}) -> ${out_dir}"
  if [[ -n "${vis_dir}" ]]; then
    echo "            Smoke Visual Comparison PNGs -> ${vis_dir} (max=${SMOKE_VIS_MAX_SAVES})"
  fi
  echo "======================================================================"

  if [[ -n "${final_ckpt}" && -f "${final_ckpt}" ]]; then
    log_timing "TRAIN SKIP | arm=${arm_key} | found existing ${final_ckpt}"
  else
    local t0 t1 dt resume_arg=""
    if [[ "${MODE,,}" == "posttrain" ]]; then
      resume_arg="${RESUME_CKPT}"
    fi
    local train_use_mask="${VFI_USE_MASK}"
    if [[ "${VFI_COND_MODE}" == "framewise_token" ]]; then
      train_use_mask="0"
    fi

    t0="$(date +%s)"
    log_timing "TRAIN START | arm=${arm_key} | pix=${lam_pix}/lpips=${lam_lpips}/dino=${lam_dino}/ep=${endpoint_mode} | updates=${MAX_TRAIN_STEPS}"

    BACKBONE="${BACKBONE}" \
    OFFLINE="${OFFLINE}" \
    DATASET_BASE_PATH="${DATASET_BASE_PATH}" \
    DATASET_METADATA_PATH="${CURATED_MANIFEST}" \
    USE_MANIFEST_WEIGHTS="${USE_MANIFEST_WEIGHTS}" \
    OUTPUT_PATH="${out_dir}" \
    VFI_COND_MODE="${VFI_COND_MODE}" \
    VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE}" \
    VFI_TOKEN_ATTN_MODE="${VFI_TOKEN_ATTN_MODE}" \
    VFI_USE_MASK="${train_use_mask}" \
    VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER}" \
    LEARNING_RATE="${LEARNING_RATE}" \
    WARM_UP_STEPS="${WARM_UP_STEPS}" \
    TRAIN_SEED="${TRAIN_SEED}" \
    GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
    SAVE_STEPS="${SAVE_STEPS}" \
    MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS}" \
    NUM_EPOCHS="${NUM_EPOCHS}" \
    LOG_TRAIN_STATS="${LOG_TRAIN_STATS}" \
    EXCLUDE_VIDEOS_TXT="${EXCLUDE_VIDEOS_TXT}" \
    CACHED_PROMPT_EMB_PATH="${SHARED_PROMPT_CACHE}" \
    RESUME_FROM_CHECKPOINT="${resume_arg}" \
    VFI_LOSS_MODE="vfi_motion" \
    VFI_MOTION_WEIGHT_SOURCE="${MOTION_SOURCE}" \
    VFI_MOTION_ALPHA="${MOTION_ALPHA}" \
    VFI_LAMBDA_TEMP_LAT="0.0" \
    VFI_LAMBDA_TEMP_LAT_2ND="0.0" \
    METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR}" \
    SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR}" \
    SEA_RAFT_CKPT_PATH="${SEA_RAFT_CKPT_PATH}" \
    SEA_RAFT_CFG="${SEA_RAFT_CFG}" \
    SEA_RAFT_ITERS="${SEA_RAFT_ITERS}" \
    VFI_LAMBDA_ROI_PIX="${lam_pix}" \
    VFI_LAMBDA_ROI_LPIPS="${lam_lpips}" \
    VFI_LAMBDA_ROI_DINO="${lam_dino}" \
    VFI_ROI_LPIPS_NET="${VFI_ROI_LPIPS_NET}" \
    VFI_DINOV3_MODEL_PATH="${VFI_DINOV3_MODEL_PATH}" \
    VFI_ROI_GATE_SIGMA="${VFI_ROI_GATE_SIGMA}" \
    VFI_ROI_ENDPOINT_MODE="${endpoint_mode}" \
    VFI_ROI_VAE_WARMUP_SLOTS="${VFI_ROI_VAE_WARMUP_SLOTS}" \
    VFI_ROI_SUPERVISE_KEYFRAME="${VFI_ROI_SUPERVISE_KEYFRAME}" \
    VFI_ROI_BG_FLOOR="${VFI_ROI_BG_FLOOR}" \
    VFI_ROI_TAIL_FRAC="${VFI_ROI_TAIL_FRAC}" \
    VFI_ROI_JACOBIAN_MODE="${VFI_ROI_JACOBIAN_MODE}" \
    VFI_ROI_JACOBIAN_SIGMA_FLOOR="${VFI_ROI_JACOBIAN_SIGMA_FLOOR}" \
    VFI_ROI_LOG_GRAD_NORMS="${VFI_ROI_LOG_GRAD_NORMS}" \
    VFI_ROI_DEBUG_VIS_DIR="${vis_dir}" \
    VFI_ROI_DEBUG_VIS_MAX_SAVES="${VFI_ROI_DEBUG_VIS_MAX_SAVES:-${SMOKE_VIS_MAX_SAVES}}" \
    bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

    t1="$(date +%s)"
    dt=$((t1 - t0))
    log_timing "TRAIN DONE  | arm=${arm_key} | elapsed=${dt}s"
  fi

  if [[ -n "${vis_dir}" && -d "${vis_dir}" ]]; then
    echo "[RoI Smoke Visuals] Saved comparison grids in: ${vis_dir}"
    ls -lh "${vis_dir}"/*.png 2>/dev/null || true
  fi

  eval_arm "${arm_key}"
}

is_pos_float() {
  python -c "import sys; sys.exit(0 if float(sys.argv[1]) > 0.0 else 1)" "$1"
}

NEED_LPIPS="0"
if is_pos_float "${VFI_LAMBDA_ROI_LPIPS}"; then
  NEED_LPIPS="1"
fi
NEED_DINO="0"
if is_pos_float "${VFI_LAMBDA_ROI_DINO}"; then
  NEED_DINO="1"
fi

case "${STAGE}" in
  smoke)
    preflight_check 1 "${NEED_LPIPS}" "${NEED_DINO}"
    run_pilot_arm "a1_full" "${VFI_LAMBDA_ROI_PIX}" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "1step"
    ;;
  smoke_2step)
    preflight_check 1 "${NEED_LPIPS}" "${NEED_DINO}"
    run_pilot_arm "a1_2step" "${VFI_LAMBDA_ROI_PIX}" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "2step_midpoint"
    ;;
  a1_full)
    preflight_check 1 "${NEED_LPIPS}" "${NEED_DINO}"
    run_pilot_arm "a1_full" "${VFI_LAMBDA_ROI_PIX}" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "1step"
    ;;
  a1_no_pix)
    preflight_check 1 "${NEED_LPIPS}" "${NEED_DINO}"
    run_pilot_arm "a1_no_pix" "0.0" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "1step"
    ;;
  a1_2step)
    preflight_check 1 "${NEED_LPIPS}" "${NEED_DINO}"
    run_pilot_arm "a1_2step" "${VFI_LAMBDA_ROI_PIX}" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "2step_midpoint"
    ;;
  all)
    preflight_check 1 "${NEED_LPIPS}" "${NEED_DINO}"
    run_pilot_arm "a1_full" "${VFI_LAMBDA_ROI_PIX}" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "1step"
    run_pilot_arm "a1_no_pix" "0.0" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "1step"
    run_pilot_arm "a1_2step" "${VFI_LAMBDA_ROI_PIX}" "${VFI_LAMBDA_ROI_LPIPS}" "${VFI_LAMBDA_ROI_DINO}" "2step_midpoint"
    ;;
  eval_only)
    preflight_check 0 0 0
    eval_arm "a1_full"
    eval_arm "a1_no_pix"
    eval_arm "a1_2step"
    ;;
  *)
    echo "[Error] Unsupported STAGE='${STAGE}'. Choose: smoke | smoke_2step | a1_full | a1_no_pix | a1_2step | all | eval_only" >&2
    exit 1
    ;;
esac

echo "[RoI Pilot] Completed STAGE=${STAGE}. Timing log: ${TIMING_LOG}"
