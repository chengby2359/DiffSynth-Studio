#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Custom Low-FPS Video Folder Multi-Method VFI Inference, Latency & Comparison Suite
# ==============================================================================
# Runs a folder of custom low-FPS test videos (no GT, audio strictly discarded) across
# our `wan_vfi` (single or multiple checkpoints) and external VFI baselines
# (`rife`, `gimm_vfi`, `bim_vfi`, `eden`, `ldf_vfi`, `ldmvfi`, `wan_fun_inp`, `linear`/`nearest`),
# supporting:
#   - First-window-only mode (`FIRST_WINDOW_ONLY=1`, default 17 -> 65 frames at 4x) or full video
#   - Aspect-preserving 480p (`scale_480p`) and 1080p (`scale_1080p`) with internal Pad/Unpad
#   - Automatic `--tiled` VAE for `wan_vfi` at 1080p / `native_pad` (`TILED=auto`)
#   - Per-method standalone audio-free MP4 (`videos/<clip>.mp4`) + shared `input_low/<clip>.mp4`
#   - Smart lossless PNG saving (`SAVE_PNGS=auto`: ON for first-window, OFF for full-video)
#   - Per-method isolated Conda environment / Python execution
#   - Synchronized CUDA latency profiling (with Encoder/DiT/Decoder/Pad breakdown for `wan_vfi`)
#     exported to `<EVAL_ROOT>/<MANIFEST_NAME>/latency_reports/latency_summary.{md,csv,json}`
#   - Optional multi-method grid/row comparison MP4s (`RENDER_COMPARE=1`, no GT, no audio)
#
# Quick-start example (8x A100, first window 17->65, both 480p & 1080p):
#   VIDEOS_DIR=/path/to/my_low_fps_videos \
#   FIRST_WINDOW_ONLY=1 \
#   PROTOCOLS=scale_480p,scale_1080p \
#   NUM_GPUS=8 \
#   WARMUP_RUNS=1 \
#   DIT_CKPT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors \
#   PROMPT_CACHE=./models/train/vfi_sel_5b_main100k_lr1e5/fixed_prompt_context.pt \
#   RIFE_REPO_DIR=/path/to/Practical-RIFE RIFE_CKPT_PATH=/path/to/Practical-RIFE/train_log \
#   GIMM_REPO_DIR=/path/to/GIMM-VFI GIMM_CKPT_PATH=/path/to/gimmvfi_r_arb.pt \
#   BIM_REPO_DIR=/path/to/BiM-VFI BIM_CKPT_PATH=/path/to/BiM-VFI/pretrained/bim_vfi.pth \
#   EDEN_REPO_DIR=/path/to/EDEN EDEN_CKPT_PATH=/path/to/EDEN/checkpoints/eden.pt \
#   LDF_REPO_DIR=/path/to/LDF-VFI LDF_CKPT_PATH=/path/to/LDF-VFI/transformer LDF_CONDA_ENV=ldf_vfi \
#   LDMVFI_REPO_DIR=/path/to/LDMVFI LDMVFI_CKPT_PATH=/path/to/ldmvfi-vqflow-f32-c256-concat_max.ckpt LDMVFI_CONDA_ENV=ldmvfi \
#   bash examples/wanvideo/vfi/benchmark/scripts/run_custom_videos_suite.sh
#
# Multiple Wan-VFI checkpoints in one run (semicolon-separated `tag|ckpt_path|extra_cli_args`):
#   WAN_VFI_SPECS="ours_token_50s|/path/token/step-12500.safetensors|--num_inference_steps 50;ours_fw_50s|/path/fw/step-12500.safetensors|--num_inference_steps 50"

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CUDA_HOME:-${CONDA_PREFIX}}"
fi

export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export MODELSCOPE_OFFLINE="${MODELSCOPE_OFFLINE:-1}"
export IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1

# ------------------------------------------------------------------------------
# 1. Input Videos, Windowing & Output Layout
# ------------------------------------------------------------------------------
VIDEOS_DIR="${VIDEOS_DIR:-}"
MANIFEST_JSON="${MANIFEST_JSON:-}"
if [[ -z "${VIDEOS_DIR}" && -z "${MANIFEST_JSON}" ]]; then
  echo "[Error] Please set VIDEOS_DIR=/path/to/low_fps_videos (or an existing MANIFEST_JSON)." >&2
  exit 1
fi

if [[ -z "${DATASET_NAME:-}" ]]; then
  if [[ -n "${VIDEOS_DIR}" ]]; then
    DATASET_NAME="$(basename "${VIDEOS_DIR%/}")"
  else
    DATASET_NAME="$(basename "${MANIFEST_JSON}" .json)"
  fi
fi
DATASET_NAME="$(echo "${DATASET_NAME}" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[._-]+//; s/[._-]+$//')"
DATASET_NAME="${DATASET_NAME:-custom_low_fps}"

MANIFEST_DIR="${MANIFEST_DIR:-./outputs/vfi_manifests}"
EVAL_ROOT="${EVAL_ROOT:-./outputs/vfi_custom_eval}"
FIRST_WINDOW_ONLY="${FIRST_WINDOW_ONLY:-1}"       # 1: first WINDOW_LOW_FRAMES (17->65 at 4x); 0: full video
WINDOW_LOW_FRAMES="${WINDOW_LOW_FRAMES:-17}"
INTERP_FACTOR="${INTERP_FACTOR:-4}"
ALLOW_SHORT_CLIPS="${ALLOW_SHORT_CLIPS:-0}"       # 0: strict >=17f (skip shorter); 1: keep short clips
DEFAULT_INPUT_FPS="${DEFAULT_INPUT_FPS:-16.0}"
MAX_VIDEOS="${MAX_VIDEOS:-}"                      # Optional cap when scanning VIDEOS_DIR

PROTOCOLS="${PROTOCOLS:-scale_480p,scale_1080p}"  # e.g. scale_480p, scale_1080p, resize_crop_480p, native_pad
HEIGHT="${HEIGHT:-480}"                           # Used only by `resize_crop_480p`
WIDTH="${WIDTH:-832}"                             # Used only by `resize_crop_480p`
NUM_GPUS="${NUM_GPUS:-8}"                         # Default 8 for batch throughput; set 1 for strict single-GPU latency
WARMUP_RUNS="${WARMUP_RUNS:-1}"                   # Untimed warmup runs per GPU on first clip
TILED="${TILED:-auto}"                            # auto (ON for 1080p/native_pad, OFF for 480p), 1, or 0
SAVE_PNGS="${SAVE_PNGS:-auto}"                    # auto (ON for first-window, OFF for full-video), true, or false
SAVE_VIDEO="${SAVE_VIDEO:-auto}"                  # auto (ON for low_fps_input), true, or false
VIDEO_FPS_MODE="${VIDEO_FPS_MODE:-input}"         # input (matches input FPS, does NOT multiply by INTERP_FACTOR), output (input_fps * INTERP_FACTOR), or auto
OUTPUT_FPS="${OUTPUT_FPS:-}"                      # Optional explicit numeric FPS override for `videos/*.mp4` (overrides VIDEO_FPS_MODE)
VIDEO_QUALITY="${VIDEO_QUALITY:-7}"
SAVE_PREVIEW_VIDEOS="${SAVE_PREVIEW_VIDEOS:-0}"   # Per-method 2-panel previews (0=off since multi-method compare runs at end)
PREVIEW_FPS_MODE="${PREVIEW_FPS_MODE:-input}"     # input (matches input FPS, avoids 4x speedup), output, or auto
PREVIEW_FPS="${PREVIEW_FPS:-}"                    # Optional explicit numeric FPS override for per-method previews
SKIP_EXISTING="${SKIP_EXISTING:-1}"               # 1: resume safely with config-hash & persisted latency recovery; 0: overwrite
OFFLINE="${OFFLINE:-1}"

# Post-processing: latency summary & multi-method comparison MP4
LATENCY_SORT_BY="${LATENCY_SORT_BY:-e2e_s}"
RENDER_COMPARE="${RENDER_COMPARE:-1}"             # 1: render [Low-FPS | Method1 | ... | Ours] MP4s at end
COMPARE_LAYOUT="${COMPARE_LAYOUT:-grid}"          # grid or row
COMPARE_GRID_COLS="${COMPARE_GRID_COLS:-}"        # Optional explicit column count for grid layout
COMPARE_MAX_CLIPS="${COMPARE_MAX_CLIPS:-}"        # Optional cap on clips rendered into compare MP4
COMPARE_FPS_MODE="${COMPARE_FPS_MODE:-input}"     # input (matches input video FPS, avoids 4x speedup), output, or auto
COMPARE_FPS="${COMPARE_FPS:-}"                    # Optional explicit numeric FPS override for compare MP4 (overrides COMPARE_FPS_MODE)

# ------------------------------------------------------------------------------
# 2. Method Selection & Per-Method Config / Conda Env Overrides
# ------------------------------------------------------------------------------
# `METHODS=auto` runs every method whose checkpoint/repo path is provided below.
# Or pass an explicit comma-separated list, e.g.:
#   METHODS="wan_vfi,rife,gimm_vfi,bim_vfi,eden,ldf_vfi,ldmvfi"
METHODS="${METHODS:-auto}"
INCLUDE_LINEAR="${INCLUDE_LINEAR:-0}"
INCLUDE_NEAREST="${INCLUDE_NEAREST:-0}"

# Default DiffSynth Python / Conda env (used for manifest prep, wan_vfi, report export, render_previews)
DIFFSYNTH_CONDA_ENV="${DIFFSYNTH_CONDA_ENV:-}"
DIFFSYNTH_PYTHON="${DIFFSYNTH_PYTHON:-}"

# --- Our method (`wan_vfi`) ---
WAN_VFI_SPECS="${WAN_VFI_SPECS:-}"                # Optional semicolon-separated `tag|ckpt_path|extra_args`
DIT_CKPT="${DIT_CKPT:-}"
LORA_CKPT="${LORA_CKPT:-}"
WAN_METHOD_TAG="${WAN_METHOD_TAG:-}"
BASE_DIT_PATH="${BASE_DIT_PATH:-}"
VAE_PATH="${VAE_PATH:-}"
PROMPT_CACHE="${PROMPT_CACHE:-}"
T5_PATH="${T5_PATH:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
NUM_STEPS="${NUM_STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-1.0}"
SIGMA_SHIFT="${SIGMA_SHIFT:-5.0}"
SEED="${SEED:-0}"
VFI_COND_MODE="${VFI_COND_MODE:-auto}"
VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-auto}"
VFI_CHANNEL_ORDER="${VFI_CHANNEL_ORDER:-auto}"
VFI_USE_MASK="${VFI_USE_MASK:-auto}"
VFI_TOKEN_ATTN_MODE="${VFI_TOKEN_ATTN_MODE:-auto}"
VFI_DISABLE_KV_CACHE="${VFI_DISABLE_KV_CACHE:-0}"
VFI_RIFE_REPO_DIR="${VFI_RIFE_REPO_DIR:-}"
VFI_RIFE_CKPT_PATH="${VFI_RIFE_CKPT_PATH:-}"
REPLACE_KEYFRAMES="${REPLACE_KEYFRAMES:-0}"
WAN_CONDA_ENV="${WAN_CONDA_ENV:-${DIFFSYNTH_CONDA_ENV}}"
WAN_PYTHON="${WAN_PYTHON:-${DIFFSYNTH_PYTHON}}"
WAN_EXTRA_ARGS="${WAN_EXTRA_ARGS:-}"

# --- RIFE ---
RIFE_REPO_DIR="${RIFE_REPO_DIR:-}"
RIFE_CKPT_PATH="${RIFE_CKPT_PATH:-}"
RIFE_SCALE="${RIFE_SCALE:-1.0}"
RIFE_METHOD_TAG="${RIFE_METHOD_TAG:-rife}"
RIFE_CONDA_ENV="${RIFE_CONDA_ENV:-${DIFFSYNTH_CONDA_ENV}}"
RIFE_PYTHON="${RIFE_PYTHON:-${DIFFSYNTH_PYTHON}}"
RIFE_EXTRA_ARGS="${RIFE_EXTRA_ARGS:-}"

# --- GIMM-VFI ---
GIMM_REPO_DIR="${GIMM_REPO_DIR:-}"
GIMM_CKPT_PATH="${GIMM_CKPT_PATH:-}"
GIMM_CONFIG_PATH="${GIMM_CONFIG_PATH:-}"
GIMM_DS_FACTOR="${GIMM_DS_FACTOR:-1.0}"
GIMM_METHOD_TAG="${GIMM_METHOD_TAG:-gimm_vfi}"
GIMM_CONDA_ENV="${GIMM_CONDA_ENV:-${DIFFSYNTH_CONDA_ENV}}"
GIMM_PYTHON="${GIMM_PYTHON:-${DIFFSYNTH_PYTHON}}"
GIMM_EXTRA_ARGS="${GIMM_EXTRA_ARGS:-}"

# --- BiM-VFI ---
BIM_REPO_DIR="${BIM_REPO_DIR:-}"
BIM_CKPT_PATH="${BIM_CKPT_PATH:-}"
BIM_PYR_LEVEL="${BIM_PYR_LEVEL:-auto}"
BIM_COSTVOL_BACKEND="${BIM_COSTVOL_BACKEND:-auto}"
BIM_METHOD_TAG="${BIM_METHOD_TAG:-bim_vfi}"
BIM_CONDA_ENV="${BIM_CONDA_ENV:-${DIFFSYNTH_CONDA_ENV}}"
BIM_PYTHON="${BIM_PYTHON:-${DIFFSYNTH_PYTHON}}"
BIM_EXTRA_ARGS="${BIM_EXTRA_ARGS:-}"

# --- EDEN ---
EDEN_REPO_DIR="${EDEN_REPO_DIR:-}"
EDEN_CKPT_PATH="${EDEN_CKPT_PATH:-}"
EDEN_DENOISE_STEPS="${EDEN_DENOISE_STEPS:-2}"
EDEN_ATTN_BACKEND="${EDEN_ATTN_BACKEND:-auto}"
EDEN_MIXED_PRECISION="${EDEN_MIXED_PRECISION:-no}"
EDEN_SEED="${EDEN_SEED:-0}"
EDEN_METHOD_TAG="${EDEN_METHOD_TAG:-eden}"
EDEN_CONDA_ENV="${EDEN_CONDA_ENV:-${DIFFSYNTH_CONDA_ENV}}"
EDEN_PYTHON="${EDEN_PYTHON:-${DIFFSYNTH_PYTHON}}"
EDEN_EXTRA_ARGS="${EDEN_EXTRA_ARGS:-}"

# --- LDF-VFI (typically isolated Conda env) ---
LDF_REPO_DIR="${LDF_REPO_DIR:-}"
LDF_CKPT_PATH="${LDF_CKPT_PATH:-}"
LDF_COND_VAE_PATH="${LDF_COND_VAE_PATH:-}"
LDF_SAMPLE_STEPS="${LDF_SAMPLE_STEPS:-16}"
LDF_SIGMA_SHIFT="${LDF_SIGMA_SHIFT:-8.0}"
LDF_SEED="${LDF_SEED:-42}"
LDF_METHOD_TAG="${LDF_METHOD_TAG:-ldf_vfi}"
LDF_CONDA_ENV="${LDF_CONDA_ENV:-}"
LDF_PYTHON="${LDF_PYTHON:-}"
LDF_EXTRA_ARGS="${LDF_EXTRA_ARGS:-}"

# --- LDMVFI (isolated Conda env with cupy) ---
LDMVFI_REPO_DIR="${LDMVFI_REPO_DIR:-}"
LDMVFI_CKPT_PATH="${LDMVFI_CKPT_PATH:-}"
LDMVFI_CONFIG_PATH="${LDMVFI_CONFIG_PATH:-}"
LDMVFI_DDIM_STEPS="${LDMVFI_DDIM_STEPS:-200}"
LDMVFI_DDIM_ETA="${LDMVFI_DDIM_ETA:-1.0}"
LDMVFI_SEED="${LDMVFI_SEED:-0}"
LDMVFI_METHOD_TAG="${LDMVFI_METHOD_TAG:-ldmvfi}"
LDMVFI_CONDA_ENV="${LDMVFI_CONDA_ENV:-}"
LDMVFI_PYTHON="${LDMVFI_PYTHON:-}"
LDMVFI_EXTRA_ARGS="${LDMVFI_EXTRA_ARGS:-}"

# --- Wan2.1-Fun-1.3B-InP ---
INP_BASE_DIT_PATH="${INP_BASE_DIT_PATH:-}"
INP_T5_PATH="${INP_T5_PATH:-}"
INP_VAE_PATH="${INP_VAE_PATH:-}"
INP_CLIP_PATH="${INP_CLIP_PATH:-}"
INP_TOKENIZER_PATH="${INP_TOKENIZER_PATH:-}"
INP_NUM_STEPS="${INP_NUM_STEPS:-50}"
INP_METHOD_TAG="${INP_METHOD_TAG:-wan_fun_inp}"
INP_CONDA_ENV="${INP_CONDA_ENV:-${DIFFSYNTH_CONDA_ENV}}"
INP_PYTHON="${INP_PYTHON:-${DIFFSYNTH_PYTHON}}"
INP_EXTRA_ARGS="${INP_EXTRA_ARGS:-}"

# ------------------------------------------------------------------------------
# 3. Environment Execution Helpers
# ------------------------------------------------------------------------------
is_truthy() {
  local v="${1:-}"
  [[ "${v}" == "1" || "${v,,}" == "true" || "${v,,}" == "yes" || "${v,,}" == "on" ]]
}

resolve_conda_env_prefix() {
  local env_name="$1"
  local base_dir=""
  if command -v conda >/dev/null 2>&1; then
    base_dir="$(conda info --base 2>/dev/null || true)"
  fi
  if [[ -z "${base_dir}" && -n "${CONDA_PREFIX:-}" ]]; then
    if [[ "$(basename "$(dirname "${CONDA_PREFIX}")")" == "envs" ]]; then
      base_dir="$(dirname "$(dirname "${CONDA_PREFIX}")")"
    else
      base_dir="${CONDA_PREFIX}"
    fi
  fi
  if [[ -n "${base_dir}" && -d "${base_dir}/envs/${env_name}" ]]; then
    echo "${base_dir}/envs/${env_name}"
    return 0
  fi
  return 1
}

run_in_env() {
  local conda_env="$1"
  local explicit_py="$2"
  local ngpus="$3"
  local script_path="$4"
  shift 4

  local py_bin=""
  local env_prefix=""
  if [[ -n "${explicit_py}" ]]; then
    py_bin="${explicit_py}"
    env_prefix="$(dirname "$(dirname "${py_bin}")")"
  elif [[ -n "${conda_env}" ]]; then
    if env_prefix="$(resolve_conda_env_prefix "${conda_env}")" && [[ -x "${env_prefix}/bin/python" ]]; then
      py_bin="${env_prefix}/bin/python"
    fi
  fi

  if [[ -n "${py_bin}" ]]; then
    local env_path="${PATH}"
    local env_cuda="${CUDA_HOME:-}"
    if [[ -n "${env_prefix}" && -d "${env_prefix}/bin" ]]; then
      env_path="${env_prefix}/bin:${env_path}"
      if [[ -f "${env_prefix}/include/cuda.h" || -d "${env_prefix}/targets" ]]; then
        env_cuda="${env_prefix}"
      fi
    fi
    if [[ "${ngpus}" -gt 1 ]]; then
      PATH="${env_path}" CUDA_HOME="${env_cuda}" \
        "${py_bin}" -m torch.distributed.run --standalone --nproc_per_node="${ngpus}" "${script_path}" "$@"
    else
      PATH="${env_path}" CUDA_HOME="${env_cuda}" "${py_bin}" "${script_path}" "$@"
    fi
  elif [[ -n "${conda_env}" ]]; then
    if [[ "${ngpus}" -gt 1 ]]; then
      conda run --no-capture-output -n "${conda_env}" \
        torchrun --standalone --nproc_per_node="${ngpus}" "${script_path}" "$@"
    else
      conda run --no-capture-output -n "${conda_env}" python "${script_path}" "$@"
    fi
  else
    if [[ "${ngpus}" -gt 1 ]]; then
      torchrun --standalone --nproc_per_node="${ngpus}" "${script_path}" "$@"
    else
      python "${script_path}" "$@"
    fi
  fi
}

# ------------------------------------------------------------------------------
# 4. Stage 1: Build Deterministic No-GT Low-FPS Manifest (if not pre-supplied)
# ------------------------------------------------------------------------------
if [[ -z "${MANIFEST_JSON}" ]]; then
  PREP_ARGS=(
    low-fps-videos
    --videos_dir "${VIDEOS_DIR}"
    --output_dir "${MANIFEST_DIR}"
    --dataset_name "${DATASET_NAME}"
    --interp_factor "${INTERP_FACTOR}"
    --window_low_frames "${WINDOW_LOW_FRAMES}"
    --default_input_fps "${DEFAULT_INPUT_FPS}"
  )
  if is_truthy "${FIRST_WINDOW_ONLY}"; then
    PREP_ARGS+=(--first_window_only)
    SUBSET_TAG="first${WINDOW_LOW_FRAMES}_${INTERP_FACTOR}x"
  else
    PREP_ARGS+=(--clip_mode full)
    SUBSET_TAG="full_${INTERP_FACTOR}x"
  fi
  if is_truthy "${ALLOW_SHORT_CLIPS}"; then
    PREP_ARGS+=(--allow_short_clips)
  fi
  if [[ -n "${MAX_VIDEOS}" ]]; then
    PREP_ARGS+=(--max_videos "${MAX_VIDEOS}")
  fi

  echo "======================================================================"
  echo "[CustomVFI] Stage 1: Scanning '${VIDEOS_DIR}' -> Manifest (${SUBSET_TAG})"
  echo "======================================================================"
  run_in_env "${DIFFSYNTH_CONDA_ENV}" "${DIFFSYNTH_PYTHON}" 1 \
    examples/wanvideo/vfi/benchmark/prepare_manifests.py "${PREP_ARGS[@]}"
  MANIFEST_JSON="${MANIFEST_DIR}/${DATASET_NAME}_${SUBSET_TAG}.json"
fi

if [[ ! -f "${MANIFEST_JSON}" ]]; then
  echo "[Error] Manifest JSON not found: ${MANIFEST_JSON}" >&2
  exit 1
fi
MANIFEST_STEM="$(basename "${MANIFEST_JSON}" .json)"

# ------------------------------------------------------------------------------
# 5. Resolve Method List
# ------------------------------------------------------------------------------
SELECTED_METHODS=()
if [[ "${METHODS,,}" == "auto" ]]; then
  if [[ -n "${WAN_VFI_SPECS}" || -n "${DIT_CKPT}" || -n "${LORA_CKPT}" ]]; then
    SELECTED_METHODS+=("wan_vfi")
  fi
  [[ -n "${RIFE_REPO_DIR}" ]] && SELECTED_METHODS+=("rife")
  [[ -n "${GIMM_REPO_DIR}" && -n "${GIMM_CKPT_PATH}" ]] && SELECTED_METHODS+=("gimm_vfi")
  [[ -n "${BIM_REPO_DIR}" ]] && SELECTED_METHODS+=("bim_vfi")
  [[ -n "${EDEN_REPO_DIR}" ]] && SELECTED_METHODS+=("eden")
  [[ -n "${LDF_REPO_DIR}" && -n "${LDF_CKPT_PATH}" ]] && SELECTED_METHODS+=("ldf_vfi")
  [[ -n "${LDMVFI_REPO_DIR}" && -n "${LDMVFI_CKPT_PATH}" ]] && SELECTED_METHODS+=("ldmvfi")
  [[ -n "${INP_BASE_DIT_PATH}" ]] && SELECTED_METHODS+=("wan_fun_inp")
  is_truthy "${INCLUDE_LINEAR}" && SELECTED_METHODS+=("linear")
  is_truthy "${INCLUDE_NEAREST}" && SELECTED_METHODS+=("nearest")
else
  IFS=',' read -r -a RAW_METHODS <<< "${METHODS}"
  for m in "${RAW_METHODS[@]}"; do
    m="$(echo "${m}" | xargs)"
    [[ -n "${m}" ]] && SELECTED_METHODS+=("${m}")
  done
fi

if [[ "${#SELECTED_METHODS[@]}" -eq 0 ]]; then
  echo "[Error] No methods selected. Set DIT_CKPT/WAN_VFI_SPECS and/or external *_REPO_DIR variables, or set METHODS=linear." >&2
  exit 1
fi

COMMON_IO_ARGS=(
  --save_video "${SAVE_VIDEO}"
  --save_pngs "${SAVE_PNGS}"
  --video_fps_mode "${VIDEO_FPS_MODE}"
  --video_quality "${VIDEO_QUALITY}"
  --warmup_runs "${WARMUP_RUNS}"
  --save_preview_videos "${SAVE_PREVIEW_VIDEOS}"
  --preview_fps_mode "${PREVIEW_FPS_MODE}"
)
is_truthy "${OFFLINE}" && COMMON_IO_ARGS+=(--offline)
is_truthy "${SKIP_EXISTING}" && COMMON_IO_ARGS+=(--skip_existing)
[[ -n "${OUTPUT_FPS}" ]] && COMMON_IO_ARGS+=(--output_fps "${OUTPUT_FPS}")
[[ -n "${PREVIEW_FPS}" ]] && COMMON_IO_ARGS+=(--preview_fps "${PREVIEW_FPS}")

# ------------------------------------------------------------------------------
# 6. Stage 2: Run All Selected Methods Across Requested Spatial Protocols
# ------------------------------------------------------------------------------
IFS=',' read -r -a PROTO_ARRAY <<< "${PROTOCOLS}"

for PROTO in "${PROTO_ARRAY[@]}"; do
  PROTO="$(echo "${PROTO}" | xargs)"
  [[ -z "${PROTO}" ]] && continue

  SUITE_DIR="${EVAL_ROOT}/${MANIFEST_STEM}/${PROTO}"
  INPUT_LOW_DIR="${SUITE_DIR}/input_low"
  mkdir -p "${SUITE_DIR}"

  WAN_TILED_ARGS=()
  if [[ "${TILED,,}" == "auto" ]]; then
    if [[ "${PROTO}" == "scale_1080p" || "${PROTO}" == "native_pad" ]]; then
      WAN_TILED_ARGS+=(--tiled)
    fi
  elif is_truthy "${TILED}"; then
    WAN_TILED_ARGS+=(--tiled)
  fi

  PROTO_METHOD_DIRS=()

  echo "======================================================================"
  echo "[CustomVFI] Stage 2: Manifest=${MANIFEST_STEM} | Protocol=${PROTO} | GPUs=${NUM_GPUS} | Methods=${SELECTED_METHODS[*]}"
  echo "======================================================================"

  for METHOD in "${SELECTED_METHODS[@]}"; do
    case "${METHOD}" in
      wan_vfi)
        SPECS_LIST=()
        if [[ -n "${WAN_VFI_SPECS}" ]]; then
          IFS=';' read -r -a SPECS_LIST <<< "${WAN_VFI_SPECS}"
        else
          PRIMARY_CKPT="${DIT_CKPT:-${LORA_CKPT}}"
          if [[ -z "${PRIMARY_CKPT}" ]]; then
            echo "[Error] 'wan_vfi' requested but neither DIT_CKPT, LORA_CKPT, nor WAN_VFI_SPECS is set." >&2
            exit 1
          fi
          if [[ -n "${WAN_METHOD_TAG}" ]]; then
            DEFAULT_TAG="${WAN_METHOD_TAG}"
          else
            CKPT_PARENT="$(basename "$(dirname "${PRIMARY_CKPT}")")"
            CKPT_STEM="$(basename "${PRIMARY_CKPT}" .safetensors)"
            DEFAULT_TAG="${CKPT_PARENT}_${CKPT_STEM}"
          fi
          SPECS_LIST=("${DEFAULT_TAG}|${PRIMARY_CKPT}|${WAN_EXTRA_ARGS}")
        fi

        for SPEC in "${SPECS_LIST[@]}"; do
          SPEC="$(echo "${SPEC}" | xargs)"
          [[ -z "${SPEC}" ]] && continue
          IFS='|' read -r S_TAG S_CKPT S_EXTRA <<< "${SPEC}"
          S_TAG="$(echo "${S_TAG}" | xargs)"
          S_CKPT="$(echo "${S_CKPT}" | xargs)"
          S_EXTRA="$(echo "${S_EXTRA:-}" | xargs)"

          M_OUT="${SUITE_DIR}/${S_TAG}"
          WAN_ARGS=(
            --manifest "${MANIFEST_JSON}"
            --output_dir "${M_OUT}"
            --method wan_vfi
            --method_tag "${S_TAG}"
            --spatial_protocol "${PROTO}"
            --height "${HEIGHT}" --width "${WIDTH}"
            --vfi_cond_mode "${VFI_COND_MODE}"
            --vfi_pre_interp_mode "${VFI_PRE_INTERP_MODE}"
            --vfi_channel_order "${VFI_CHANNEL_ORDER}"
            --vfi_token_attn_mode "${VFI_TOKEN_ATTN_MODE}"
            --num_inference_steps "${NUM_STEPS}"
            --cfg_scale "${CFG_SCALE}"
            --sigma_shift "${SIGMA_SHIFT}"
            --seed "${SEED}"
            --save_input_low_dir "${INPUT_LOW_DIR}"
            "${COMMON_IO_ARGS[@]}"
            ${WAN_TILED_ARGS[@]+"${WAN_TILED_ARGS[@]}"}
          )
          if [[ -n "${LORA_CKPT}" && "${S_CKPT}" == "${LORA_CKPT}" && -z "${DIT_CKPT}" ]]; then
            WAN_ARGS+=(--lora_checkpoint "${S_CKPT}")
          else
            WAN_ARGS+=(--dit_checkpoint "${S_CKPT}")
          fi
          [[ -n "${BASE_DIT_PATH}" ]] && WAN_ARGS+=(--base_dit_path "${BASE_DIT_PATH}")
          [[ -n "${VAE_PATH}" ]] && WAN_ARGS+=(--vae_path "${VAE_PATH}")
          [[ -n "${PROMPT_CACHE}" ]] && WAN_ARGS+=(--cached_prompt_emb_path "${PROMPT_CACHE}")
          [[ -n "${T5_PATH}" ]] && WAN_ARGS+=(--t5_path "${T5_PATH}")
          [[ -n "${TOKENIZER_PATH}" ]] && WAN_ARGS+=(--tokenizer_path "${TOKENIZER_PATH}")
          [[ -n "${VFI_RIFE_REPO_DIR}" ]] && WAN_ARGS+=(--vfi_rife_repo_dir "${VFI_RIFE_REPO_DIR}")
          [[ -n "${VFI_RIFE_CKPT_PATH}" ]] && WAN_ARGS+=(--vfi_rife_ckpt_path "${VFI_RIFE_CKPT_PATH}")
          if [[ "${VFI_USE_MASK}" == "1" || "${VFI_USE_MASK,,}" == "true" ]]; then
            WAN_ARGS+=(--vfi_use_mask)
          elif [[ "${VFI_USE_MASK}" == "0" || "${VFI_USE_MASK,,}" == "false" ]]; then
            WAN_ARGS+=(--no_vfi_mask)
          fi
          is_truthy "${VFI_DISABLE_KV_CACHE}" && WAN_ARGS+=(--disable_vfi_kv_cache)
          is_truthy "${REPLACE_KEYFRAMES}" && WAN_ARGS+=(--replace_keyframes)
          if [[ -n "${S_EXTRA}" ]]; then
            read -r -a S_EXTRA_ARR <<< "${S_EXTRA}"
            WAN_ARGS+=("${S_EXTRA_ARR[@]}")
          fi

          echo "--- [CustomVFI | ${PROTO}] Running wan_vfi (${S_TAG}) ---"
          run_in_env "${WAN_CONDA_ENV}" "${WAN_PYTHON}" "${NUM_GPUS}" \
            examples/wanvideo/vfi/benchmark/run_benchmark_infer.py "${WAN_ARGS[@]}"
          PROTO_METHOD_DIRS+=("${M_OUT}")
        done
        ;;

      rife)
        : "${RIFE_REPO_DIR:?Please set RIFE_REPO_DIR to run method 'rife'}"
        M_OUT="${SUITE_DIR}/${RIFE_METHOD_TAG}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --repo_dir "${RIFE_REPO_DIR}"
          --output_dir "${M_OUT}"
          --method_tag "${RIFE_METHOD_TAG}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --scale "${RIFE_SCALE}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
        )
        [[ -n "${RIFE_CKPT_PATH}" ]] && ARGS+=(--ckpt_path "${RIFE_CKPT_PATH}")
        if [[ -n "${RIFE_EXTRA_ARGS}" ]]; then
          read -r -a EXTRA_ARR <<< "${RIFE_EXTRA_ARGS}"
          ARGS+=("${EXTRA_ARR[@]}")
        fi
        echo "--- [CustomVFI | ${PROTO}] Running rife (${RIFE_METHOD_TAG}) ---"
        run_in_env "${RIFE_CONDA_ENV}" "${RIFE_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/adapters/rife_adapter.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      gimm_vfi)
        : "${GIMM_REPO_DIR:?Please set GIMM_REPO_DIR to run method 'gimm_vfi'}"
        : "${GIMM_CKPT_PATH:?Please set GIMM_CKPT_PATH to run method 'gimm_vfi'}"
        M_OUT="${SUITE_DIR}/${GIMM_METHOD_TAG}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --repo_dir "${GIMM_REPO_DIR}"
          --ckpt_path "${GIMM_CKPT_PATH}"
          --output_dir "${M_OUT}"
          --method_tag "${GIMM_METHOD_TAG}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --ds_factor "${GIMM_DS_FACTOR}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
        )
        [[ -n "${GIMM_CONFIG_PATH}" ]] && ARGS+=(--config_path "${GIMM_CONFIG_PATH}")
        if [[ -n "${GIMM_EXTRA_ARGS}" ]]; then
          read -r -a EXTRA_ARR <<< "${GIMM_EXTRA_ARGS}"
          ARGS+=("${EXTRA_ARR[@]}")
        fi
        echo "--- [CustomVFI | ${PROTO}] Running gimm_vfi (${GIMM_METHOD_TAG}) ---"
        run_in_env "${GIMM_CONDA_ENV}" "${GIMM_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/adapters/gimm_vfi_adapter.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      bim_vfi)
        : "${BIM_REPO_DIR:?Please set BIM_REPO_DIR to run method 'bim_vfi'}"
        M_OUT="${SUITE_DIR}/${BIM_METHOD_TAG}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --repo_dir "${BIM_REPO_DIR}"
          --output_dir "${M_OUT}"
          --method_tag "${BIM_METHOD_TAG}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --pyr_level "${BIM_PYR_LEVEL}"
          --costvol_backend "${BIM_COSTVOL_BACKEND}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
        )
        [[ -n "${BIM_CKPT_PATH}" ]] && ARGS+=(--ckpt_path "${BIM_CKPT_PATH}")
        if [[ -n "${BIM_EXTRA_ARGS}" ]]; then
          read -r -a EXTRA_ARR <<< "${BIM_EXTRA_ARGS}"
          ARGS+=("${EXTRA_ARR[@]}")
        fi
        echo "--- [CustomVFI | ${PROTO}] Running bim_vfi (${BIM_METHOD_TAG}) ---"
        run_in_env "${BIM_CONDA_ENV}" "${BIM_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/adapters/bim_vfi_adapter.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      eden)
        : "${EDEN_REPO_DIR:?Please set EDEN_REPO_DIR to run method 'eden'}"
        M_OUT="${SUITE_DIR}/${EDEN_METHOD_TAG}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --repo_dir "${EDEN_REPO_DIR}"
          --output_dir "${M_OUT}"
          --method_tag "${EDEN_METHOD_TAG}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --denoise_steps "${EDEN_DENOISE_STEPS}"
          --attn_backend "${EDEN_ATTN_BACKEND}"
          --mixed_precision "${EDEN_MIXED_PRECISION}"
          --seed "${EDEN_SEED}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
        )
        [[ -n "${EDEN_CKPT_PATH}" ]] && ARGS+=(--ckpt_path "${EDEN_CKPT_PATH}")
        if [[ -n "${EDEN_EXTRA_ARGS}" ]]; then
          read -r -a EXTRA_ARR <<< "${EDEN_EXTRA_ARGS}"
          ARGS+=("${EXTRA_ARR[@]}")
        fi
        echo "--- [CustomVFI | ${PROTO}] Running eden (${EDEN_METHOD_TAG}) ---"
        run_in_env "${EDEN_CONDA_ENV}" "${EDEN_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/adapters/eden_adapter.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      ldf_vfi)
        : "${LDF_REPO_DIR:?Please set LDF_REPO_DIR to run method 'ldf_vfi'}"
        : "${LDF_CKPT_PATH:?Please set LDF_CKPT_PATH to run method 'ldf_vfi'}"
        M_OUT="${SUITE_DIR}/${LDF_METHOD_TAG}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --repo_dir "${LDF_REPO_DIR}"
          --ckpt_path "${LDF_CKPT_PATH}"
          --output_dir "${M_OUT}"
          --method_tag "${LDF_METHOD_TAG}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --sample_steps "${LDF_SAMPLE_STEPS}"
          --sigma_shift "${LDF_SIGMA_SHIFT}"
          --seed "${LDF_SEED}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
        )
        [[ -n "${LDF_COND_VAE_PATH}" ]] && ARGS+=(--cond_vae_path "${LDF_COND_VAE_PATH}")
        if [[ -n "${LDF_EXTRA_ARGS}" ]]; then
          read -r -a EXTRA_ARR <<< "${LDF_EXTRA_ARGS}"
          ARGS+=("${EXTRA_ARR[@]}")
        fi
        echo "--- [CustomVFI | ${PROTO}] Running ldf_vfi (${LDF_METHOD_TAG}) ---"
        run_in_env "${LDF_CONDA_ENV}" "${LDF_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/adapters/ldf_vfi_adapter.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      ldmvfi)
        : "${LDMVFI_REPO_DIR:?Please set LDMVFI_REPO_DIR to run method 'ldmvfi'}"
        : "${LDMVFI_CKPT_PATH:?Please set LDMVFI_CKPT_PATH to run method 'ldmvfi'}"
        M_OUT="${SUITE_DIR}/${LDMVFI_METHOD_TAG}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --repo_dir "${LDMVFI_REPO_DIR}"
          --ckpt_path "${LDMVFI_CKPT_PATH}"
          --output_dir "${M_OUT}"
          --method_tag "${LDMVFI_METHOD_TAG}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --ddim_steps "${LDMVFI_DDIM_STEPS}"
          --ddim_eta "${LDMVFI_DDIM_ETA}"
          --seed "${LDMVFI_SEED}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
        )
        [[ -n "${LDMVFI_CONFIG_PATH}" ]] && ARGS+=(--config_path "${LDMVFI_CONFIG_PATH}")
        if [[ -n "${LDMVFI_EXTRA_ARGS}" ]]; then
          read -r -a EXTRA_ARR <<< "${LDMVFI_EXTRA_ARGS}"
          ARGS+=("${EXTRA_ARR[@]}")
        fi
        echo "--- [CustomVFI | ${PROTO}] Running ldmvfi (${LDMVFI_METHOD_TAG}) ---"
        run_in_env "${LDMVFI_CONDA_ENV}" "${LDMVFI_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/adapters/ldmvfi_adapter.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      wan_fun_inp)
        M_OUT="${SUITE_DIR}/${INP_METHOD_TAG}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --output_dir "${M_OUT}"
          --method wan_fun_inp
          --method_tag "${INP_METHOD_TAG}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --num_inference_steps "${INP_NUM_STEPS}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
          ${WAN_TILED_ARGS[@]+"${WAN_TILED_ARGS[@]}"}
        )
        [[ -n "${INP_BASE_DIT_PATH}" ]] && ARGS+=(--base_dit_path "${INP_BASE_DIT_PATH}")
        [[ -n "${INP_T5_PATH}" ]] && ARGS+=(--t5_path "${INP_T5_PATH}")
        [[ -n "${INP_VAE_PATH}" ]] && ARGS+=(--vae_path "${INP_VAE_PATH}")
        [[ -n "${INP_CLIP_PATH}" ]] && ARGS+=(--clip_path "${INP_CLIP_PATH}")
        [[ -n "${INP_TOKENIZER_PATH}" ]] && ARGS+=(--tokenizer_path "${INP_TOKENIZER_PATH}")
        if [[ -n "${INP_EXTRA_ARGS}" ]]; then
          read -r -a EXTRA_ARR <<< "${INP_EXTRA_ARGS}"
          ARGS+=("${EXTRA_ARR[@]}")
        fi
        echo "--- [CustomVFI | ${PROTO}] Running wan_fun_inp (${INP_METHOD_TAG}) ---"
        run_in_env "${INP_CONDA_ENV}" "${INP_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/run_benchmark_infer.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      linear|nearest)
        M_OUT="${SUITE_DIR}/${METHOD}"
        ARGS=(
          --manifest "${MANIFEST_JSON}"
          --output_dir "${M_OUT}"
          --method "${METHOD}"
          --method_tag "${METHOD}"
          --spatial_protocol "${PROTO}"
          --height "${HEIGHT}" --width "${WIDTH}"
          --save_input_low_dir "${INPUT_LOW_DIR}"
          "${COMMON_IO_ARGS[@]}"
        )
        echo "--- [CustomVFI | ${PROTO}] Running ${METHOD} ---"
        run_in_env "${DIFFSYNTH_CONDA_ENV}" "${DIFFSYNTH_PYTHON}" "${NUM_GPUS}" \
          examples/wanvideo/vfi/benchmark/run_benchmark_infer.py "${ARGS[@]}"
        PROTO_METHOD_DIRS+=("${M_OUT}")
        ;;

      *)
        echo "[Error] Unknown method '${METHOD}'. Supported: wan_vfi, rife, gimm_vfi, bim_vfi, eden, ldf_vfi, ldmvfi, wan_fun_inp, linear, nearest." >&2
        exit 1
        ;;
    esac
  done

  # Stage 4 (per protocol): Optional Multi-Method Side-by-Side / Grid Comparison MP4 (no GT, no audio)
  if is_truthy "${RENDER_COMPARE}" && [[ "${#PROTO_METHOD_DIRS[@]}" -ge 1 ]]; then
    CMP_ARGS=(
      --manifest "${MANIFEST_JSON}"
      --method_dirs "${PROTO_METHOD_DIRS[@]}"
      --spatial_protocol "${PROTO}"
      --height "${HEIGHT}" --width "${WIDTH}"
      --layout "${COMPARE_LAYOUT}"
      --fps_mode "${COMPARE_FPS_MODE}"
      --output_dir "${SUITE_DIR}/compare_previews"
      --no_gt
      --labels
      --quality "${VIDEO_QUALITY}"
    )
    is_truthy "${OFFLINE}" && CMP_ARGS+=(--offline)
    [[ -n "${COMPARE_GRID_COLS}" ]] && CMP_ARGS+=(--grid_cols "${COMPARE_GRID_COLS}")
    [[ -n "${COMPARE_MAX_CLIPS}" ]] && CMP_ARGS+=(--max_clips "${COMPARE_MAX_CLIPS}")
    [[ -n "${COMPARE_FPS}" ]] && CMP_ARGS+=(--fps "${COMPARE_FPS}")

    echo "--- [CustomVFI | ${PROTO}] Rendering multi-method comparison MP4s -> ${SUITE_DIR}/compare_previews ---"
    run_in_env "${DIFFSYNTH_CONDA_ENV}" "${DIFFSYNTH_PYTHON}" 1 \
      examples/wanvideo/vfi/benchmark/render_previews.py "${CMP_ARGS[@]}"
  fi
done

# ------------------------------------------------------------------------------
# 7. Stage 3: Export Unified Cross-Method Latency & Stage-Breakdown Report
# ------------------------------------------------------------------------------
echo "======================================================================"
echo "[CustomVFI] Stage 3: Exporting Latency & Wan-VFI Stage Report"
echo "======================================================================"
run_in_env "${DIFFSYNTH_CONDA_ENV}" "${DIFFSYNTH_PYTHON}" 1 \
  examples/wanvideo/vfi/benchmark/export_latency_report.py \
  --search_dirs "${EVAL_ROOT}/${MANIFEST_STEM}" \
  --output_dir "${EVAL_ROOT}/${MANIFEST_STEM}/latency_reports" \
  --sort_by "${LATENCY_SORT_BY}"

echo "[CustomVFI] All done! Outputs under: ${EVAL_ROOT}/${MANIFEST_STEM}"
