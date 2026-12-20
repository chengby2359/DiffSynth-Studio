#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# 8x A100-80GB Wan2.2-TI2V-5B Stage-1 Motion-Focused VFI Loss Single-Factor Ablation
#
# Strict Scientific Discipline:
#   - All Stage-1 runs lock the exact native Wan `shift=5.0` uniform timestep distribution
#     (zero Phase-3 timestep/shift modifications) and fixed `TRAIN_SEED=42` + shared prompt cache.
#   - Every arm changes ONE factor at a time relative to `P1-0 (ctrl_std)`:
#       * P1-0  (ctrl_std):       standard FlowMatchSFTLoss control
#       * P1-1a (flow_pwc):       ONLY add `flow_pwc` camera-stripped motion weight (alpha=1.5, lambda_temp_lat=0)
#       * P1-1b (struct_res):     ONLY swap motion source to illumination-invariant `struct_residual` (alpha=1.5)
#       * P1-1c (ltd):            ONLY swap motion source to pure-latent `ltd` (alpha=1.5)
#       * P1-2  (temp_lat_only):  ONLY add 1st-order latent velocity temporal diff (motion=none, lambda_temp_lat=0.15)
#       * P1-3  (flow_temp):      Combine `flow_pwc` (alpha=1.5) + `lambda_temp_lat=0.15` (if both prove positive)
#
# Supported MODE values:
#   - MODE=posttrain (default): Resume from `RESUME_CKPT` (e.g. `framewise_token/step-12500.safetensors`)
#                               for `MAX_TRAIN_STEPS=1000` updates (~1.2-1.7h / arm on 8x A100).
#   - MODE=scratch:             Train from base Wan2.2-TI2V-5B for `MAX_TRAIN_STEPS=3125` updates.
#
# Supported STAGE values:
#   - STAGE=smoke:    10-update latency/VRAM/motion-weight diagnostic (`ctrl_std` vs `flow_pwc`, no eval)
#   - STAGE=p1_core:  (default) Recommended first batch: P1-0 -> P1-1a -> P1-2 + eval
#   - STAGE=p1_ext:   Extended batch: P1-1b -> P1-1c -> P1-3 + eval
#   - STAGE=p1_0 | p1_1a | p1_1b | p1_1c | p1_2 | p1_3: Run & eval a single arm
#   - STAGE=eval_only: Skip training; evaluate existing checkpoints & update leaderboards
# ======================================================================================

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

STAGE="${STAGE:-p1_core}"
MODE="${MODE:-posttrain}"                   # "posttrain" (default) or "scratch"
BACKBONE="${BACKBONE:-5b}"                  # "5b" (Wan2.2-TI2V-5B) or "1.3b"
VFI_COND_MODE="${VFI_COND_MODE:-framewise_token}"
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-linear}"
VFI_TOKEN_ATTN_MODE="${VFI_TOKEN_ATTN_MODE:-bidirectional}"
VFI_USE_MASK="${VFI_USE_MASK:-0}"
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-latent_first}"
OFFLINE="${OFFLINE:-1}"

# Data & checkpoint paths
VIDEOS_DIR="${VIDEOS_DIR:-./data/OpenVidHD/videos}"
CURATED_MANIFEST="${CURATED_MANIFEST:-./outputs/vfi_curation/manifests/curated_full_100k.jsonl}"
EXCLUDE_VIDEOS_TXT="${EXCLUDE_VIDEOS_TXT:-./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt}"
RESUME_CKPT="${RESUME_CKPT:-}"              # Required for MODE=posttrain (unless STAGE=eval_only)
METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR:-./vfi_metric_weights}"

case "${MODE,,}" in
  posttrain)
    DEFAULT_MAX_STEPS=1000
    DEFAULT_WARMUP=100
    DEFAULT_SAVE_STEPS=2000
    DEFAULT_EXP_ROOT="./models/train/vfi_loss_p1_${BACKBONE,,}_${VFI_COND_MODE}_post1k"
    DEFAULT_TAG_PREFIX="wan2.2_${BACKBONE,,}_p1post"
    ;;
  scratch)
    DEFAULT_MAX_STEPS=3125
    DEFAULT_WARMUP=200
    DEFAULT_SAVE_STEPS=2500
    DEFAULT_EXP_ROOT="./models/train/vfi_loss_p1_${BACKBONE,,}_${VFI_COND_MODE}_scratch"
    DEFAULT_TAG_PREFIX="wan2.2_${BACKBONE,,}_p1scr"
    ;;
  *)
    echo "[Error] Unsupported MODE='${MODE}'. Expected 'posttrain' or 'scratch'." >&2
    exit 1
    ;;
esac

EXP_ROOT="${EXP_ROOT:-${DEFAULT_EXP_ROOT}}"
TAG_PREFIX="${TAG_PREFIX:-${DEFAULT_TAG_PREFIX}}"
SHARED_PROMPT_CACHE="${SHARED_PROMPT_CACHE:-${EXP_ROOT}/fixed_prompt_context.pt}"
TIMING_LOG="${EXP_ROOT}/loss_ablation_timing.log"

MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-${DEFAULT_MAX_STEPS}}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
SAVE_STEPS="${SAVE_STEPS:-${DEFAULT_SAVE_STEPS}}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
WARM_UP_STEPS="${WARM_UP_STEPS:-${DEFAULT_WARMUP}}"
TRAIN_SEED="${TRAIN_SEED:-42}"
LOG_TRAIN_STATS="${LOG_TRAIN_STATS:-1}"

# Stage-1 loss hyperparams (strictly single-factor defaults)
MOTION_ALPHA="${MOTION_ALPHA:-1.5}"
LAMBDA_TEMP_LAT="${LAMBDA_TEMP_LAT:-0.15}"
SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR:-}"
SEA_RAFT_CKPT_PATH="${SEA_RAFT_CKPT_PATH:-}"
SEA_RAFT_CFG="${SEA_RAFT_CFG:-}"

# Evaluation settings
MANIFEST_JSON="${MANIFEST_JSON:-./outputs/vfi_manifests/davis_val_480p_65f_4x.json}"
CROSS_MANIFEST_JSON="${CROSS_MANIFEST_JSON:-}"             # e.g. ./outputs/vfi_manifests/snufilm_hard_extreme.json
EXTRA_CROSS_MANIFESTS="${EXTRA_CROSS_MANIFESTS:-}"         # optional comma-separated extra manifests (e.g. X-Test)
EVAL_ROOT="${EVAL_ROOT:-./outputs/vfi_benchmarks}"
PROTOCOLS="${PROTOCOLS:-resize_crop_480p}"
NUM_GPUS="${NUM_GPUS:-8}"
NUM_STEPS="${NUM_STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-1.0}"
SKIP_EXISTING_EVAL="${SKIP_EXISTING_EVAL:-1}"
ENABLE_EVAL="${ENABLE_EVAL:-1}"
ALLOW_MISSING_CKPT="${ALLOW_MISSING_CKPT:-0}"
EVAL_STEPS="${EVAL_STEPS:-final}"

# Smoke overrides
if [[ "${STAGE}" == "smoke" ]]; then
  MAX_TRAIN_STEPS="${SMOKE_STEPS:-10}"
  SAVE_STEPS=$((MAX_TRAIN_STEPS * GRADIENT_ACCUMULATION_STEPS))
  ENABLE_EVAL="0"
  LOG_TRAIN_STATS="1"
  EXP_ROOT="${SMOKE_EXP_ROOT:-${EXP_ROOT}_smoke}"
  SHARED_PROMPT_CACHE="${EXP_ROOT}/fixed_prompt_context.pt"
  TIMING_LOG="${EXP_ROOT}/loss_ablation_smoke_timing.log"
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
  local need_pwc="$2"
  local need_eval="${3:-${ENABLE_EVAL}}"

  if [[ "${need_train}" == "1" ]]; then
    if [[ ! -f "${CURATED_MANIFEST}" ]]; then
      echo "[Error] CURATED_MANIFEST not found: '${CURATED_MANIFEST}'." >&2
      exit 1
    fi
    if [[ "${MODE,,}" == "posttrain" ]]; then
      if [[ -z "${RESUME_CKPT}" || ! -f "${RESUME_CKPT}" ]]; then
        echo "[Error] MODE=posttrain requires an existing RESUME_CKPT (e.g. step-12500.safetensors), got '${RESUME_CKPT}'." >&2
        exit 1
      fi
    fi
  fi

  if [[ "${need_pwc}" == "1" ]]; then
    if [[ ! -f "${METRIC_WEIGHTS_DIR}/flolpips/pwc_net.pth" ]]; then
      echo "[Error] Offline PWC-Net weight missing: '${METRIC_WEIGHTS_DIR}/flolpips/pwc_net.pth'." >&2
      echo "        Set METRIC_WEIGHTS_DIR=/path/to/vfi_metric_weights before running flow_pwc arms." >&2
      exit 1
    fi
  fi

  if [[ "${need_eval}" == "1" ]]; then
    if [[ -z "${MANIFEST_JSON}" || ! -f "${MANIFEST_JSON}" ]]; then
      echo "[Error] ENABLE_EVAL=1 requires an existing primary MANIFEST_JSON, got '${MANIFEST_JSON}'." >&2
      exit 1
    fi
    if [[ -n "${CROSS_MANIFEST_JSON}" && ! -f "${CROSS_MANIFEST_JSON}" ]]; then
      echo "[Error] CROSS_MANIFEST_JSON not found: '${CROSS_MANIFEST_JSON}'." >&2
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
  if [[ -z "${manifest}" || ! -f "${manifest}" ]]; then
    echo "[Error] Evaluation manifest not found: '${manifest}'" >&2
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
        echo "[Eval] Skipping missing '${st}' checkpoint under ${out_dir}."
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

run_one_arm() {
  local arm_key="$1"
  local loss_mode="$2"
  local motion_src="$3"
  local alpha="$4"
  local lam_temp="$5"
  local out_dir="${EXP_ROOT}/${arm_key}"
  local final_ckpt
  final_ckpt="$(resolve_arm_final_ckpt "${out_dir}" || true)"

  echo "======================================================================"
  echo "[LossAblation P1] Arm=${arm_key} | Mode=${MODE} | Cond=${VFI_COND_MODE} (${VFI_TOKEN_ATTN_MODE})"
  echo "                  Loss: mode=${loss_mode}, motion_src=${motion_src}, alpha=${alpha}, lambda_temp_lat=${lam_temp}"
  echo "                  Timestep: LOCKED native Wan shift=5.0 uniform (zero distribution shift)"
  echo "                  Budget: ${MAX_TRAIN_STEPS} updates (seed=${TRAIN_SEED}) -> ${out_dir}"
  echo "======================================================================"

  if [[ -n "${final_ckpt}" && -f "${final_ckpt}" ]]; then
    log_timing "TRAIN SKIP | arm=${arm_key} | found existing ${final_ckpt}"
  else
    local t0 t1 dt resume_arg=""
    if [[ "${MODE,,}" == "posttrain" ]]; then
      resume_arg="${RESUME_CKPT}"
    fi
    t0="$(date +%s)"
    log_timing "TRAIN START | arm=${arm_key} | mode=${MODE} | loss=${loss_mode}/${motion_src}/a=${alpha}/lt=${lam_temp} | updates=${MAX_TRAIN_STEPS}"

    local train_use_mask="${VFI_USE_MASK}"
    if [[ "${VFI_COND_MODE}" == "framewise_token" ]]; then
      train_use_mask="0"
    fi

    # Strictly zero Phase-3 timestep overrides in Stage-1 loss ablations
    BACKBONE="${BACKBONE}" \
    OFFLINE="${OFFLINE}" \
    DATASET_BASE_PATH="${VIDEOS_DIR}" \
    DATASET_METADATA_PATH="${CURATED_MANIFEST}" \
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
    VFI_LOSS_MODE="${loss_mode}" \
    VFI_MOTION_WEIGHT_SOURCE="${motion_src}" \
    VFI_MOTION_ALPHA="${alpha}" \
    VFI_LAMBDA_TEMP_LAT="${lam_temp}" \
    VFI_LAMBDA_TEMP_LAT_2ND="0.0" \
    METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR}" \
    SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR}" \
    SEA_RAFT_CKPT_PATH="${SEA_RAFT_CKPT_PATH}" \
    SEA_RAFT_CFG="${SEA_RAFT_CFG}" \
    VFI_TRAIN_SIGMA_SHIFT="" \
    VFI_TIMESTEP_SAMPLING="" \
    VFI_DISABLE_BELL_WEIGHT="0" \
    bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

    t1="$(date +%s)"
    dt=$((t1 - t0))
    final_ckpt="$(resolve_arm_final_ckpt "${out_dir}" || true)"
    if [[ -z "${final_ckpt}" || ! -f "${final_ckpt}" ]]; then
      echo "[Error] Training finished for '${arm_key}', but no valid final checkpoint found in '${out_dir}/final_checkpoint.json'." >&2
      exit 1
    fi
    log_timing "TRAIN DONE  | arm=${arm_key} | final_ckpt=$(basename "${final_ckpt}") | elapsed=${dt}s ($((dt / 60)) min)"
  fi

  eval_arm "${arm_key}"
}

case "${STAGE}" in
  smoke)
    preflight_check 1 1 0
    run_one_arm "p1_0_ctrl_std" "standard" "none" "0.0" "0.0"
    run_one_arm "p1_1a_flow_pwc" "vfi_motion" "flow_pwc" "${MOTION_ALPHA}" "0.0"
    python -c "
import json, os, sys
root = os.path.abspath(sys.argv[1])
for arm in ('p1_0_ctrl_std', 'p1_1a_flow_pwc'):
    p = os.path.join(root, arm, 'train_stats_summary.json')
    if os.path.isfile(p):
        with open(p, 'r', encoding='utf-8') as f:
            d = json.load(f)
        print(f'[Smoke Summary] {arm}: steady_update_s={d.get(\"mean_update_s_steady\")}s | '
              f'peak_vram={d.get(\"max_peak_vram_allocated_gib\")}GiB | '
              f'all_finite={d.get(\"all_ranks_finite\")} | '
              f'components={d.get(\"mean_loss_components\")}')
" "${EXP_ROOT}"
    ;;
  p1_core)
    preflight_check 1 1 "${ENABLE_EVAL}"
    run_one_arm "p1_0_ctrl_std" "standard" "none" "0.0" "0.0"
    run_one_arm "p1_1a_flow_pwc" "vfi_motion" "flow_pwc" "${MOTION_ALPHA}" "0.0"
    run_one_arm "p1_2_temp_lat" "vfi_motion" "none" "0.0" "${LAMBDA_TEMP_LAT}"
    ;;
  p1_ext)
    preflight_check 1 1 "${ENABLE_EVAL}"
    run_one_arm "p1_1b_struct_res" "vfi_motion" "struct_residual" "${MOTION_ALPHA}" "0.0"
    run_one_arm "p1_1c_ltd" "vfi_motion" "ltd" "${MOTION_ALPHA}" "0.0"
    run_one_arm "p1_3_flow_temp" "vfi_motion" "flow_pwc" "${MOTION_ALPHA}" "${LAMBDA_TEMP_LAT}"
    ;;
  p1_0)
    preflight_check 1 0 "${ENABLE_EVAL}"
    run_one_arm "p1_0_ctrl_std" "standard" "none" "0.0" "0.0"
    ;;
  p1_1a)
    preflight_check 1 1 "${ENABLE_EVAL}"
    run_one_arm "p1_1a_flow_pwc" "vfi_motion" "flow_pwc" "${MOTION_ALPHA}" "0.0"
    ;;
  p1_1b)
    preflight_check 1 0 "${ENABLE_EVAL}"
    run_one_arm "p1_1b_struct_res" "vfi_motion" "struct_residual" "${MOTION_ALPHA}" "0.0"
    ;;
  p1_1c)
    preflight_check 1 0 "${ENABLE_EVAL}"
    run_one_arm "p1_1c_ltd" "vfi_motion" "ltd" "${MOTION_ALPHA}" "0.0"
    ;;
  p1_2)
    preflight_check 1 0 "${ENABLE_EVAL}"
    run_one_arm "p1_2_temp_lat" "vfi_motion" "none" "0.0" "${LAMBDA_TEMP_LAT}"
    ;;
  p1_3)
    preflight_check 1 1 "${ENABLE_EVAL}"
    run_one_arm "p1_3_flow_temp" "vfi_motion" "flow_pwc" "${MOTION_ALPHA}" "${LAMBDA_TEMP_LAT}"
    ;;
  eval_only)
    preflight_check 0 0 "${ENABLE_EVAL}"
    for arm in p1_0_ctrl_std p1_1a_flow_pwc p1_1b_struct_res p1_1c_ltd p1_2_temp_lat p1_3_flow_temp; do
      if [[ -d "${EXP_ROOT}/${arm}" ]]; then
        eval_arm "${arm}"
      fi
    done
    ;;
  *)
    echo "[Error] Unknown STAGE='${STAGE}'. Choose from: smoke | p1_core | p1_ext | p1_0 | p1_1a | p1_1b | p1_1c | p1_2 | p1_3 | eval_only" >&2
    exit 1
    ;;
esac

echo "======================================================================"
echo "[LossAblation P1] Stage '${STAGE}' complete! Timing log: ${TIMING_LOG}"
echo "======================================================================"
