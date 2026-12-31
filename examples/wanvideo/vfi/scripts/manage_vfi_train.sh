#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# One-Command Start / Graceful Stop / Status / Logs Manager for 8x A100 VFI Training
#
# Pre-configured for Wan2.2-TI2V-5B (48ch) `framewise_token` (`bidirectional`) post-training
# on `manifests_with_hfr/curated_main_100k.jsonl`, with full DeepSpeed ZeRO-2 optimizer state
# persistence, exact DataLoader cursor resumption, and continuous TensorBoard / CSV logging.
#
# Usage:
#   # 1) First start (saves resolved parameters to <OUTPUT_PATH>/run_config.env):
#   OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
#   bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start
#
#   # 2) Check status / GPU progress / latest loss / TensorBoard command:
#   bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh status
#
#   # 3) Graceful pause (waits for current optimizer update, saves full ZeRO-2 state, exits):
#   bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh stop
#   #    (Add `--save-weights` to also export `step-N.safetensors` at the pause step)
#
#   # 4) Resume in-place (auto-loads <OUTPUT_PATH>/run_config.env + latest_resume_state.json):
#   bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start
#
#   # 5) Extend target step budget on resume (e.g. from 3125 -> 6250 updates):
#   MAX_TRAIN_STEPS=6250 bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start
#
#   # 6) Follow live log (Ctrl+C only exits tail; background training keeps running):
#   bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh logs
# ======================================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

CMD="${1:-status}"
shift || true

DEFAULT_OUTPUT_PATH="./models/train/wan2.2_5b_main100k_hfr_lr1e5_ftok_bidir"
OUTPUT_PATH="${OUTPUT_PATH:-${DEFAULT_OUTPUT_PATH}}"
CONFIG_FILE="${OUTPUT_PATH}/run_config.env"
PID_FILE="${OUTPUT_PATH}/train.pid"
LOG_FILE="${OUTPUT_PATH}/train.log"
STOP_FILE="${STOP_FILE:-${OUTPUT_PATH}/STOP}"

MANAGED_VARS=(
  DIFFSYNTH_MODEL_BASE_PATH
  OFFLINE
  BACKBONE
  VFI_COND_MODE
  VFI_TOKEN_ATTN_MODE
  VFI_PRE_INTERP_MODE
  VFI_USE_MASK
  VFI_CHANNEL_ORDER
  HEIGHT
  WIDTH
  NUM_FRAMES
  VFI_STRIDE
  TILED
  VFI_TILED_MIN_PIXELS
  VFI_MULTI_BUCKET
  VFI_RES_BUCKETS
  VFI_RES_BUCKET_WEIGHTS
  VFI_STRIDES
  VFI_STRIDE_WEIGHTS
  VFI_LENGTH_SCHEDULE
  VFI_RES_SAMPLING_MODE
  VFI_MAX_TOKENS
  VFI_RES_CACHE_PATH
  VFI_RES_PROBE_WORKERS
  HFR_ROOT
  OPENVID_VIDEOS_DIR
  INTER4K_DIR
  XTRAIN_DIR
  SPORTSSLOMO_DIR
  ADOBE240_DIR
  BVI_HFR_DIR
  BVI_VFI_DIR
  SYNTH_PARALLAX_DIR
  SYNTH_BLENDER_DIR
  DATASET_BASE_PATH
  DATASET_METADATA_PATH
  EXCLUDE_VIDEOS_TXT
  CACHED_PROMPT_EMB_PATH
  RESUME_FROM_CHECKPOINT
  LEARNING_RATE
  WARM_UP_STEPS
  GRADIENT_ACCUMULATION_STEPS
  MAX_TRAIN_STEPS
  NUM_EPOCHS
  SAVE_STEPS
  SAVE_STATE_EVERY_UPDATES
  TRAIN_SEED
  LOG_TRAIN_STATS
  DATASET_NUM_WORKERS
  USE_MANIFEST_WEIGHTS
  SAVE_WEIGHTS_ON_STOP
  MAIN_PROCESS_PORT
  ACCELERATE_CONFIG
  CUDA_VISIBLE_DEVICES
)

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

load_and_merge_config() {
  # Snapshot caller-supplied overrides before sourcing persisted run_config.env
  declare -A CALLER_SET=()
  declare -A CALLER_VAL=()
  local var
  for var in "${MANAGED_VARS[@]}"; do
    if [[ -n "${!var+x}" ]]; then
      CALLER_SET["${var}"]=1
      CALLER_VAL["${var}"]="${!var}"
    fi
  done

  if [[ -f "${CONFIG_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${CONFIG_FILE}"
  fi

  for var in "${MANAGED_VARS[@]}"; do
    if [[ -n "${CALLER_SET[${var}]:-}" ]]; then
      printf -v "${var}" '%s' "${CALLER_VAL[${var}]}"
    fi
  done

  # Apply defaults for Wan2.2-TI2V-5B framewise_token (bidirectional) + HFR main100k post-training
  DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
  OFFLINE="${OFFLINE:-1}"
  BACKBONE="${BACKBONE:-5b}"
  VFI_COND_MODE="${VFI_COND_MODE:-framewise_token}"
  VFI_TOKEN_ATTN_MODE="${VFI_TOKEN_ATTN_MODE:-bidirectional}"
  VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-linear}"
  VFI_USE_MASK="${VFI_USE_MASK:-0}"
  VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-latent_first}"
  HEIGHT="${HEIGHT:-480}"
  WIDTH="${WIDTH:-832}"
  NUM_FRAMES="${NUM_FRAMES:-65}"
  VFI_STRIDE="${VFI_STRIDE:-4}"
  TILED="${TILED:-0}"
  VFI_TILED_MIN_PIXELS="${VFI_TILED_MIN_PIXELS:-0}"
  VFI_MULTI_BUCKET="${VFI_MULTI_BUCKET:-0}"
  VFI_RES_BUCKETS="${VFI_RES_BUCKETS:-}"
  VFI_RES_BUCKET_WEIGHTS="${VFI_RES_BUCKET_WEIGHTS:-}"
  VFI_STRIDES="${VFI_STRIDES:-}"
  VFI_STRIDE_WEIGHTS="${VFI_STRIDE_WEIGHTS:-}"
  VFI_LENGTH_SCHEDULE="${VFI_LENGTH_SCHEDULE:-}"
  VFI_RES_SAMPLING_MODE="${VFI_RES_SAMPLING_MODE:-}"
  VFI_MAX_TOKENS="${VFI_MAX_TOKENS:-}"
  VFI_RES_CACHE_PATH="${VFI_RES_CACHE_PATH:-}"
  VFI_RES_PROBE_WORKERS="${VFI_RES_PROBE_WORKERS:-}"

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

  # Keep root `/` safe from cache growth
  export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/DATA/cby/cache/nv}"
  export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/DATA/cby/cache/xdg}"
  export HF_HOME="${HF_HOME:-/DATA/cby/cache/hf}"
  mkdir -p "${CUDA_CACHE_PATH}" "${XDG_CACHE_HOME}" "${HF_HOME}"

  # Rebuild DATASET_BASE_PATH if unset OR if caller overrode source roots without explicit DATASET_BASE_PATH
  if [[ -z "${DATASET_BASE_PATH:-}" || ( -z "${CALLER_SET[DATASET_BASE_PATH]:-}" && ( -n "${CALLER_SET[OPENVID_VIDEOS_DIR]:-}" || -n "${CALLER_SET[HFR_ROOT]:-}" || -n "${CALLER_SET[SYNTH_PARALLAX_DIR]:-}" || -n "${CALLER_SET[SYNTH_BLENDER_DIR]:-}" ) ) ]]; then
    DATASET_BASE_PATH="$(build_default_multi_base_path)"
  fi

  DATASET_METADATA_PATH="${DATASET_METADATA_PATH:-./outputs/vfi_curation/manifests_with_hfr/curated_main_100k.jsonl}"
  EXCLUDE_VIDEOS_TXT="${EXCLUDE_VIDEOS_TXT:-./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt}"
  CACHED_PROMPT_EMB_PATH="${CACHED_PROMPT_EMB_PATH:-./models/train/vfi_sel_5b_main100k_lr1e5/fixed_prompt_context.pt}"
  RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors}"

  LEARNING_RATE="${LEARNING_RATE:-1e-5}"
  WARM_UP_STEPS="${WARM_UP_STEPS:-100}"
  GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
  MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-3125}"
  NUM_EPOCHS="${NUM_EPOCHS:-20}"
  SAVE_STEPS="${SAVE_STEPS:-2000}"
  SAVE_STATE_EVERY_UPDATES="${SAVE_STATE_EVERY_UPDATES:-250}"
  TRAIN_SEED="${TRAIN_SEED:-42}"
  LOG_TRAIN_STATS="${LOG_TRAIN_STATS:-1}"
  DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-4}"
  USE_MANIFEST_WEIGHTS="${USE_MANIFEST_WEIGHTS:-0}"
  SAVE_WEIGHTS_ON_STOP="${SAVE_WEIGHTS_ON_STOP:-0}"
  MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-}"
  ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-examples/wanvideo/vfi/scripts/accelerate_config_zero2.yaml}"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"
}

persist_config() {
  mkdir -p "${OUTPUT_PATH}"
  local tmp_cfg="${CONFIG_FILE}.tmp.$$"
  {
    echo "# Auto-generated by manage_vfi_train.sh (safe to edit or override via env vars)"
    local var
    for var in "${MANAGED_VARS[@]}"; do
      printf '%s=%q\n' "${var}" "${!var:-}"
    done
  } > "${tmp_cfg}"
  mv -f "${tmp_cfg}" "${CONFIG_FILE}"
}

get_running_pid() {
  if [[ ! -f "${PID_FILE}" ]]; then
    return 1
  fi
  local pid
  pid="$(tr -d '[:space:]' < "${PID_FILE}" 2>/dev/null || true)"
  if [[ -z "${pid}" || ! "${pid}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  if kill -0 "${pid}" 2>/dev/null; then
    echo "${pid}"
    return 0
  fi
  return 1
}

print_state_summary() {
  python - "${OUTPUT_PATH}" <<'PY'
import glob, json, os, sys

out_dir = os.path.abspath(sys.argv[1])
ptr_path = os.path.join(out_dir, "latest_resume_state.json")
fin_path = os.path.join(out_dir, "final_checkpoint.json")

if os.path.isfile(ptr_path):
    with open(ptr_path, "r", encoding="utf-8") as f:
        ptr = json.load(f)
    tgt = ptr.get("max_train_steps")
    tgt_s = str(tgt) if tgt is not None else "?"
    print(
        f"  Resume State : status={ptr.get('status')} | updates={ptr.get('completed_updates')}/{tgt_s} | "
        f"micro_steps={ptr.get('logger_micro_steps')} | next=epoch {ptr.get('next_epoch_id')} batch {ptr.get('next_epoch_micro_steps')}"
    )
    print(
        f"                 dir={ptr.get('state_rel_path')} | reason={ptr.get('stop_reason')} | saved_at={ptr.get('saved_at')}"
    )
    if ptr.get("last_saved_weights_name"):
        print(f"                 latest_weights={ptr.get('last_saved_weights_name')}")
else:
    print("  Resume State : (none yet)")

if os.path.isfile(fin_path):
    with open(fin_path, "r", encoding="utf-8") as f:
        fin = json.load(f)
    print(
        f"  Final Ckpt   : {fin.get('final_checkpoint_name')} | updates={fin.get('completed_updates')} | "
        f"micro_steps={fin.get('logger_micro_steps')} | completed_at={fin.get('completed_at')}"
    )

ckpts = sorted(glob.glob(os.path.join(out_dir, "step-*.safetensors")))
if ckpts:
    items = [f"{os.path.basename(p)} ({os.path.getsize(p)/(1024**3):.2f}GiB)" for p in ckpts[-6:]]
    prefix = "... " if len(ckpts) > 6 else ""
    print(f"  Weight Ckpts : ({len(ckpts)} total) {prefix}{', '.join(items)}")
PY
}

cmd_start() {
  local extra_args=("$@")
  local pid
  if pid="$(get_running_pid)"; then
    echo "[Error] Training is already running for '${OUTPUT_PATH}' (PID=${pid})." >&2
    echo "        Use 'status' to inspect or 'stop' to pause cleanly first." >&2
    exit 1
  fi

  load_and_merge_config

  if [[ ! -f "${DATASET_METADATA_PATH}" ]]; then
    echo "[Error] DATASET_METADATA_PATH not found: '${DATASET_METADATA_PATH}'." >&2
    exit 1
  fi

  local has_resume_state=0
  if [[ -f "${OUTPUT_PATH}/latest_resume_state.json" ]]; then
    has_resume_state=1
    if [[ -n "${MAX_TRAIN_STEPS:-}" ]]; then
      if python - "${OUTPUT_PATH}/latest_resume_state.json" "${MAX_TRAIN_STEPS}" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    ptr = json.load(f)
done = int(ptr.get("completed_updates", 0))
tgt = int(sys.argv[2])
sys.exit(0 if done >= tgt else 1)
PY
      then
        echo "[VFI Train Manager] Target already reached for '${OUTPUT_PATH}' (completed_updates >= MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS})."
        print_state_summary || true
        echo "  To continue training further, bump MAX_TRAIN_STEPS, e.g.:"
        echo "  MAX_TRAIN_STEPS=$((MAX_TRAIN_STEPS + 1000)) OUTPUT_PATH=${OUTPUT_PATH} bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start"
        return 0
      fi
    fi
  else
    if [[ -n "${RESUME_FROM_CHECKPOINT}" && ! -f "${RESUME_FROM_CHECKPOINT}" ]]; then
      echo "[Error] Initial RESUME_FROM_CHECKPOINT not found: '${RESUME_FROM_CHECKPOINT}'." >&2
      echo "        Provide the path to your bidirectional framewise_token step-12500.safetensors." >&2
      exit 1
    fi
  fi

  persist_config
  rm -f "${STOP_FILE}" "${PID_FILE}"

  local mode_label="FRESH POST-TRAIN (weights init: ${RESUME_FROM_CHECKPOINT})"
  if [[ "${has_resume_state}" == "1" ]]; then
    mode_label="IN-PLACE AUTO-RESUME (full ZeRO-2 optimizer + scheduler + cursor)"
  fi

  echo "======================================================================"
  echo "[VFI Train Manager] START | ${mode_label}"
  echo "  Output Dir   : ${OUTPUT_PATH}"
  echo "  Config File  : ${CONFIG_FILE}"
  echo "  Model / Mode : BACKBONE=${BACKBONE} | ${VFI_COND_MODE} (${VFI_TOKEN_ATTN_MODE})"
  if [[ "${VFI_MULTI_BUCKET}" == "1" || "${VFI_MULTI_BUCKET,,}" == "true" ]]; then
    echo "  Multi-Bucket : res=${VFI_RES_BUCKETS:-480p,720p,1080p} (${VFI_RES_BUCKET_WEIGHTS:-480p:0.2,720p:0.4,1080p:0.4}) | strides=${VFI_STRIDES:-4,8,16} (${VFI_STRIDE_WEIGHTS:-4:0.5,8:0.3,16:0.2}) | mode=${VFI_RES_SAMPLING_MODE:-allow_downscale} | max_tok=${VFI_MAX_TOKENS:-40000}"
  fi
  echo "  Manifest     : ${DATASET_METADATA_PATH}"
  echo "  Base Paths   : ${DATASET_BASE_PATH}"
  echo "  Budget / LR  : MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS} | LR=${LEARNING_RATE} | WARMUP=${WARM_UP_STEPS} | SEED=${TRAIN_SEED}"
  echo "  Checkpoints  : SAVE_STEPS=${SAVE_STEPS} micro-steps | SAVE_STATE_EVERY_UPDATES=${SAVE_STATE_EVERY_UPDATES} updates"
  echo "  Log File     : ${LOG_FILE}"
  echo "======================================================================"

  # Export all resolved parameters for train_full_480p_8xa100.sh
  export DIFFSYNTH_MODEL_BASE_PATH OFFLINE BACKBONE
  export VFI_COND_MODE VFI_TOKEN_ATTN_MODE VFI_PRE_INTERP_MODE VFI_USE_MASK VFI_CHANNEL_ORDER
  export HEIGHT WIDTH NUM_FRAMES VFI_STRIDE TILED VFI_TILED_MIN_PIXELS
  export VFI_MULTI_BUCKET VFI_RES_BUCKETS VFI_RES_BUCKET_WEIGHTS VFI_STRIDES VFI_STRIDE_WEIGHTS
  export VFI_LENGTH_SCHEDULE VFI_RES_SAMPLING_MODE VFI_MAX_TOKENS VFI_RES_CACHE_PATH VFI_RES_PROBE_WORKERS
  export DATASET_BASE_PATH DATASET_METADATA_PATH EXCLUDE_VIDEOS_TXT CACHED_PROMPT_EMB_PATH
  export RESUME_FROM_CHECKPOINT OUTPUT_PATH
  export LEARNING_RATE WARM_UP_STEPS GRADIENT_ACCUMULATION_STEPS MAX_TRAIN_STEPS NUM_EPOCHS
  export SAVE_STEPS SAVE_STATE_EVERY_UPDATES TRAIN_SEED LOG_TRAIN_STATS DATASET_NUM_WORKERS
  export USE_MANIFEST_WEIGHTS SAVE_WEIGHTS_ON_STOP MAIN_PROCESS_PORT ACCELERATE_CONFIG
  export AUTO_RESUME="1"
  export ENABLE_GRACEFUL_STOP="1"
  export STOP_FILE="${STOP_FILE}"
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES
  else
    unset CUDA_VISIBLE_DEVICES || true
  fi

  {
    echo ""
    echo "==================== SESSION START $(date '+%Y-%m-%d %H:%M:%S') ===================="
    echo "mode=${mode_label} | max_train_steps=${MAX_TRAIN_STEPS} | lr=${LEARNING_RATE}"
  } >> "${LOG_FILE}"

  if [[ "${FOREGROUND:-0}" == "1" ]]; then
    echo "$$" > "${PID_FILE}"
    trap 'rm -f "${PID_FILE}"' EXIT
    if [[ "${#extra_args[@]}" -gt 0 ]]; then
      bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh "${extra_args[@]}" 2>&1 | tee -a "${LOG_FILE}"
    else
      bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh 2>&1 | tee -a "${LOG_FILE}"
    fi
    exit "${PIPESTATUS[0]}"
  fi

  local launch_cmd=(bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh)
  if [[ "${#extra_args[@]}" -gt 0 ]]; then
    launch_cmd+=("${extra_args[@]}")
  fi
  if command -v setsid >/dev/null 2>&1; then
    nohup setsid "${launch_cmd[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
  else
    nohup "${launch_cmd[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
  fi
  local bg_pid=$!
  echo "${bg_pid}" > "${PID_FILE}"

  sleep 2
  if ! kill -0 "${bg_pid}" 2>/dev/null; then
    echo "[Error] Training process exited immediately (PID=${bg_pid}). Recent log output:" >&2
    tail -n 30 "${LOG_FILE}" >&2 || true
    rm -f "${PID_FILE}"
    exit 1
  fi

  echo "[VFI Train Manager] Started in background (PID=${bg_pid})."
  echo "  Watch logs  : OUTPUT_PATH=${OUTPUT_PATH} bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh logs"
  echo "  Check status: OUTPUT_PATH=${OUTPUT_PATH} bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh status"
  echo "  Pause safely: OUTPUT_PATH=${OUTPUT_PATH} bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh stop"
  echo "  TensorBoard : tensorboard --logdir ${OUTPUT_PATH}/tensorboard_log"
}

cmd_stop() {
  local save_weights=0
  local wait_timeout="${STOP_WAIT_TIMEOUT:-900}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --save-weights|--save_weights)
        save_weights=1
        shift
        ;;
      --timeout)
        wait_timeout="${2:?--timeout requires seconds}"
        shift 2
        ;;
      *)
        echo "[Error] Unknown option for stop: '$1'. Supported: --save-weights, --timeout <sec>" >&2
        exit 1
        ;;
    esac
  done

  local pid
  if ! pid="$(get_running_pid)"; then
    echo "[VFI Train Manager] No running training process found for '${OUTPUT_PATH}'."
    rm -f "${PID_FILE}" "${STOP_FILE}"
    print_state_summary || true
    return 0
  fi

  mkdir -p "$(dirname "${STOP_FILE}")"
  if [[ "${save_weights}" == "1" ]]; then
    echo "save_weights" > "${STOP_FILE}"
    echo "[VFI Train Manager] Sent graceful STOP (+ standalone safetensors export) -> '${STOP_FILE}' (PID=${pid})."
  else
    : > "${STOP_FILE}"
    echo "[VFI Train Manager] Sent graceful STOP -> '${STOP_FILE}' (PID=${pid})."
  fi
  echo "  Waiting for current optimizer update to finish and commit full ZeRO-2 resume state (timeout=${wait_timeout}s)..."

  local waited=0
  while kill -0 "${pid}" 2>/dev/null; do
    if [[ "${waited}" -ge "${wait_timeout}" ]]; then
      echo ""
      echo "[Warning] Timed out after ${wait_timeout}s waiting for PID=${pid} to exit." >&2
      echo "          Check '${LOG_FILE}' to see if ZeRO-2 checkpoint saving is still in progress." >&2
      exit 1
    fi
    sleep 2
    waited=$((waited + 2))
    if (( waited % 10 == 0 )); then
      echo "  ... still saving/finishing update (${waited}s elapsed)"
    fi
  done

  rm -f "${PID_FILE}"
  echo "[VFI Train Manager] Training paused cleanly after ${waited}s; GPUs released."
  print_state_summary || true
  echo "  Resume anytime with: OUTPUT_PATH=${OUTPUT_PATH} bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start"
}

cmd_status() {
  echo "======================================================================"
  echo "[VFI Train Manager] STATUS | ${OUTPUT_PATH}"
  echo "======================================================================"
  local pid
  if pid="$(get_running_pid)"; then
    if [[ -f "${STOP_FILE}" ]]; then
      echo "  Process      : STOPPING (PID=${pid}, STOP sentinel pending)"
    else
      echo "  Process      : RUNNING (PID=${pid})"
    fi
  else
    echo "  Process      : STOPPED"
  fi

  if [[ -f "${CONFIG_FILE}" ]]; then
    echo "  Config File  : ${CONFIG_FILE}"
  fi
  if [[ -d "${OUTPUT_PATH}/resume_states" ]]; then
    local state_sz
    state_sz="$(du -sh "${OUTPUT_PATH}/resume_states" 2>/dev/null | awk '{print $1}')"
    echo "  State Disk   : ${state_sz:-?} (${OUTPUT_PATH}/resume_states)"
  fi

  print_state_summary || true

  if [[ -f "${OUTPUT_PATH}/loss.csv" ]]; then
    echo "  Recent Loss  :"
    tail -n 5 "${OUTPUT_PATH}/loss.csv" | sed 's/^/    /'
  fi
  if [[ -f "${LOG_FILE}" ]]; then
    echo "  Recent Log   : (${LOG_FILE})"
    tail -n 8 "${LOG_FILE}" | sed 's/^/    /'
  fi
  echo "  TensorBoard  : tensorboard --logdir ${OUTPUT_PATH}/tensorboard_log"
}

cmd_logs() {
  if [[ ! -f "${LOG_FILE}" ]]; then
    echo "[Error] Log file not found yet: '${LOG_FILE}'." >&2
    exit 1
  fi
  echo "[VFI Train Manager] Tailing '${LOG_FILE}' (Ctrl+C exits log view only; training continues)..."
  tail -n "${LOG_LINES:-80}" -f "${LOG_FILE}"
}

case "${CMD}" in
  start|resume)
    cmd_start "$@"
    ;;
  stop|pause)
    cmd_stop "$@"
    ;;
  status)
    cmd_status "$@"
    ;;
  logs|tail)
    cmd_logs "$@"
    ;;
  *)
    echo "Usage: [OUTPUT_PATH=...] bash $0 {start|stop [--save-weights] [--timeout N]|status|logs}" >&2
    exit 1
    ;;
esac
