#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Pure-Offline Single-Checkpoint VFI Benchmark Evaluator & Leaderboard Updater
# ==============================================================================
# Runs the 3-step incremental workflow for a single Wan2.1 (16/32/36ch) or Wan2.2-TI2V-5B (48/96/100ch / LoRA) VFI checkpoint:
#   0) (Auto for Wan2.2 base_in_dim=48 when missing) Evaluate `wan2.2_vae_oracle` upper-bound anchor
#   1) Inference only on this checkpoint (`run_benchmark_infer.py`, fresh timing by default)
#   2) Multi-metric evaluation only on this checkpoint (`evaluate_benchmark.py`)
#   3) Re-export unified leaderboard merging all evaluated methods under `${EVAL_ROOT}/${MANIFEST_STEM}`
#
# Required:
#   DIT_CKPT or LORA_CKPT  Checkpoint `.safetensors` to evaluate
#
# Common overrides (with defaults matching standard 480p DAVIS setup):
#   METHOD_TAG          Unique tag & output subfolder (default: auto-derived `<ckpt_dir>_<ckpt_stem>`)
#   MANIFEST_JSON       Default: ./outputs/vfi_manifests/davis_val_480p_65f_4x.json
#   METRIC_WEIGHTS_DIR  Default: ./vfi_metric_weights
#   VAE_PATH            Optional explicit VAE path (`Wan2.1_VAE.pth` or `Wan2.2_VAE.pth`); when unset,
#                       `run_benchmark_infer.py` auto-selects the matching VAE under `DIFFSYNTH_MODEL_BASE_PATH`
#                       according to checkpoint channels (32/36ch -> Wan2.1_VAE, 96/100ch -> Wan2.2_VAE)
#   RUN_WAN22_VAE_ORACLE Default: auto (auto-runs `wan2.2_vae_oracle` once when evaluating a 96/100ch Wan2.2 ckpt
#                       and `wan2.2_vae_oracle/eval_summary.json` does not exist yet; set 1 to force or 0 to disable)
#   EVAL_ROOT           Default: ./outputs/vfi_benchmarks
#   PROTOCOLS           Default: resize_crop_480p (or `resize_crop_480p,native_pad`)
#   NUM_GPUS            Default: 8 (set 1 for single-GPU python execution)
#   NUM_STEPS           Default: 50
#   CFG_SCALE           Default: 1.0
#   HEIGHT / WIDTH      Default: 480 / 832
#   VFI_CHANNEL_ORDER   Default: auto (`latent_first` or `mask_first`)
#   SKIP_EXISTING       Default: 0 (set 1 to resume & incrementally merge `efficiency_summary.json`)
#   PROFILE_FLOPS       Default: 0 (set 1 to measure task TFLOPs on Rank 0)
#   REPLACE_KEYFRAMES   Default: 0 (set 1 to pass `--replace_keyframes`)
#   REFERENCE_METHOD    Default: linear (passed to `export_leaderboard.py --reference_method`)
#   BASE_DIT_PATH       Optional base DiT (required when using LORA_CKPT offline)
#   PROMPT_CACHE        Optional explicit path to `fixed_prompt_context.pt`
#   T5_PATH             Optional local UMT5 weights (when CFG_SCALE != 1.0 or no prompt cache)
#   TOKENIZER_PATH      Optional local UMT5 tokenizer dir
#   METRICS             Optional comma-separated metric list override for `evaluate_benchmark.py`
#
# Usage examples:
#   # Wan2.1-1.3B (36ch/32ch) checkpoint:
#   DIT_CKPT=models/train/Wan2.1-VFI-1.3B_480p_full_112620/step-1000.safetensors \
#   METHOD_TAG=wan_vfi_112620_step1000 \
#   bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh
#
#   # Wan2.2-TI2V-5B (100ch/96ch) checkpoint (auto-uses Wan2.2_VAE + evaluates wan2.2_vae_oracle if missing):
#   DIT_CKPT=models/train/Wan2.2-VFI-TI2V-5B_480p_full/step-10000.safetensors \
#   METHOD_TAG=wan2.2_vfi_5b_repeat_step10000 \
#   bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

DIT_CKPT="${DIT_CKPT:-}"
LORA_CKPT="${LORA_CKPT:-}"
if [[ -z "${DIT_CKPT}" && -z "${LORA_CKPT}" ]]; then
  echo "[Error] Please set DIT_CKPT or LORA_CKPT." >&2
  exit 1
fi

PRIMARY_CKPT="${DIT_CKPT:-${LORA_CKPT}}"
if [[ -z "${METHOD_TAG:-}" ]]; then
  CKPT_PARENT="$(basename "$(dirname "${PRIMARY_CKPT}")")"
  CKPT_STEM="$(basename "${PRIMARY_CKPT}" .safetensors)"
  METHOD_TAG="${CKPT_PARENT}_${CKPT_STEM}"
fi

MANIFEST_JSON="${MANIFEST_JSON:-./outputs/vfi_manifests/davis_val_480p_65f_4x.json}"
METRIC_WEIGHTS_DIR="${METRIC_WEIGHTS_DIR:-./vfi_metric_weights}"
VAE_PATH="${VAE_PATH:-}"
RUN_WAN22_VAE_ORACLE="${RUN_WAN22_VAE_ORACLE:-auto}"
EVAL_ROOT="${EVAL_ROOT:-./outputs/vfi_benchmarks}"
PROTOCOLS="${PROTOCOLS:-resize_crop_480p}"
NUM_GPUS="${NUM_GPUS:-8}"

HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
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
SKIP_EXISTING="${SKIP_EXISTING:-0}"
PROFILE_FLOPS="${PROFILE_FLOPS:-0}"
REPLACE_KEYFRAMES="${REPLACE_KEYFRAMES:-0}"
REFERENCE_METHOD="${REFERENCE_METHOD:-linear}"
METRICS="${METRICS:-}"

MANIFEST_STEM="$(basename "${MANIFEST_JSON}" .json)"

export DIFFSYNTH_SKIP_DOWNLOAD=true
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MODELSCOPE_OFFLINE=1

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  LAUNCHER=(torchrun --standalone --nproc_per_node="${NUM_GPUS}")
else
  LAUNCHER=(python)
fi

RESOLVED_BASE_IN_DIM="$(python -c "
import sys
from diffsynth.models.wan_video_vfi import resolve_vfi_cond_config

def _parse_tri_bool(raw):
    s = (raw or '').lower()
    if s in ('', 'auto'):
        return None
    if s in ('1', 'true'):
        return True
    if s in ('0', 'false'):
        return False
    raise ValueError('Invalid VFI_USE_MASK=' + repr(raw) + '; expected auto, 1, true, 0, or false.')

cfg = resolve_vfi_cond_config(
    dit_checkpoint=sys.argv[1] or None,
    lora_checkpoint=sys.argv[2] or None,
    vfi_cond_mode=sys.argv[3] or 'auto',
    vfi_pre_interp_mode=sys.argv[4] or 'auto',
    vfi_use_mask=_parse_tri_bool(sys.argv[5]),
    vfi_channel_order=sys.argv[6] or 'auto',
    base_dit_path=sys.argv[7] or None,
    vae_path=sys.argv[8] or None,
    vfi_token_attn_mode=sys.argv[9] or 'auto',
)
print(cfg['base_in_dim'])
" "${DIT_CKPT}" "${LORA_CKPT}" "${VFI_COND_MODE}" "${VFI_PRE_INTERP_MODE}" "${VFI_USE_MASK}" "${VFI_CHANNEL_ORDER}" "${BASE_DIT_PATH:-}" "${VAE_PATH}" "${VFI_TOKEN_ATTN_MODE}")"
if [[ "${RESOLVED_BASE_IN_DIM}" != "16" && "${RESOLVED_BASE_IN_DIM}" != "48" ]]; then
  echo "[Error] Failed to resolve valid VFI base_in_dim (16 or 48), got '${RESOLVED_BASE_IN_DIM}'." >&2
  exit 1
fi

SHOULD_RUN_WAN22_ORACLE=0
if [[ "${RUN_WAN22_VAE_ORACLE}" == "1" || "${RUN_WAN22_VAE_ORACLE,,}" == "true" ]]; then
  SHOULD_RUN_WAN22_ORACLE=1
elif [[ "${RUN_WAN22_VAE_ORACLE,,}" == "auto" && "${RESOLVED_BASE_IN_DIM}" == "48" ]]; then
  SHOULD_RUN_WAN22_ORACLE=1
fi

VAE_ARGS=()
[[ -n "${VAE_PATH}" ]] && VAE_ARGS+=(--vae_path "${VAE_PATH}")

ORACLE_VAE_ARGS=()
if [[ -n "${WAN22_VAE_PATH:-}" ]]; then
  ORACLE_VAE_ARGS+=(--vae_path "${WAN22_VAE_PATH}")
elif [[ -n "${VAE_PATH}" && "${RESOLVED_BASE_IN_DIM}" == "48" ]]; then
  ORACLE_VAE_ARGS+=(--vae_path "${VAE_PATH}")
fi

CKPT_ARGS=()
[[ -n "${DIT_CKPT}" ]] && CKPT_ARGS+=(--dit_checkpoint "${DIT_CKPT}")
[[ -n "${LORA_CKPT}" ]] && CKPT_ARGS+=(--lora_checkpoint "${LORA_CKPT}")
[[ -n "${BASE_DIT_PATH:-}" ]] && CKPT_ARGS+=(--base_dit_path "${BASE_DIT_PATH}")
[[ -n "${PROMPT_CACHE:-}" ]] && CKPT_ARGS+=(--cached_prompt_emb_path "${PROMPT_CACHE}")
[[ -n "${T5_PATH:-}" ]] && CKPT_ARGS+=(--t5_path "${T5_PATH}")
[[ -n "${TOKENIZER_PATH:-}" ]] && CKPT_ARGS+=(--tokenizer_path "${TOKENIZER_PATH}")

OPT_INFER_ARGS=()
if [[ "${SKIP_EXISTING}" == "1" || "${SKIP_EXISTING,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--skip_existing)
fi
if [[ "${PROFILE_FLOPS}" == "1" || "${PROFILE_FLOPS,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--profile_flops)
fi
if [[ "${REPLACE_KEYFRAMES}" == "1" || "${REPLACE_KEYFRAMES,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--replace_keyframes)
fi
if [[ "${VFI_USE_MASK}" == "1" || "${VFI_USE_MASK,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--vfi_use_mask)
elif [[ "${VFI_USE_MASK}" == "0" || "${VFI_USE_MASK,,}" == "false" ]]; then
  OPT_INFER_ARGS+=(--no_vfi_mask)
elif [[ -n "${VFI_USE_MASK}" && "${VFI_USE_MASK,,}" != "auto" ]]; then
  echo "[Error] Invalid VFI_USE_MASK='${VFI_USE_MASK}'; expected auto, 1, true, 0, or false." >&2
  exit 1
fi
if [[ -n "${VFI_RIFE_REPO_DIR}" ]]; then
  OPT_INFER_ARGS+=(--vfi_rife_repo_dir "${VFI_RIFE_REPO_DIR}")
fi
if [[ -n "${VFI_RIFE_CKPT_PATH}" ]]; then
  OPT_INFER_ARGS+=(--vfi_rife_ckpt_path "${VFI_RIFE_CKPT_PATH}")
fi
if [[ "${VFI_DISABLE_KV_CACHE}" == "1" || "${VFI_DISABLE_KV_CACHE,,}" == "true" ]]; then
  OPT_INFER_ARGS+=(--disable_vfi_kv_cache)
fi

OPT_EVAL_ARGS=()
if [[ -n "${METRICS}" ]]; then
  OPT_EVAL_ARGS+=(--metrics "${METRICS}")
fi

IFS=',' read -r -a PROTO_ARRAY <<< "${PROTOCOLS}"

for PROTO in "${PROTO_ARRAY[@]}"; do
  PROTO="$(echo "${PROTO}" | xargs)"
  OUT_DIR="${EVAL_ROOT}/${MANIFEST_STEM}/${PROTO}/${METHOD_TAG}"
  TILED_ARGS=()
  if [[ "${PROTO}" == "native_pad" ]]; then
    TILED_ARGS+=(--tiled)
  fi

  # 0) Optional/Auto Wan2.2 VAE Oracle upper-bound anchor for 96/100ch checkpoints
  if [[ "${SHOULD_RUN_WAN22_ORACLE}" == "1" ]]; then
    ORACLE_DIR="${EVAL_ROOT}/${MANIFEST_STEM}/${PROTO}/wan2.2_vae_oracle"
    if [[ ! -f "${ORACLE_DIR}/eval_summary.json" ]]; then
      echo "======================================================================"
      echo "[EvalCkpt] Running Wan2.2 VAE Oracle Anchor | Manifest=${MANIFEST_STEM} | Protocol=${PROTO}"
      echo "======================================================================"
      "${LAUNCHER[@]}" examples/wanvideo/vfi/benchmark/run_benchmark_infer.py \
        --offline \
        --manifest "${MANIFEST_JSON}" \
        --output_dir "${ORACLE_DIR}" \
        --method wan2.2_vae_oracle \
        --method_tag wan2.2_vae_oracle \
        --spatial_protocol "${PROTO}" \
        --height "${HEIGHT}" --width "${WIDTH}" \
        "${ORACLE_VAE_ARGS[@]}" \
        "${TILED_ARGS[@]}" \
        --skip_existing

      "${LAUNCHER[@]}" examples/wanvideo/vfi/benchmark/evaluate_benchmark.py \
        --offline \
        --manifest "${MANIFEST_JSON}" \
        --pred_dirs "${ORACLE_DIR}" \
        --spatial_protocol "${PROTO}" \
        --height "${HEIGHT}" --width "${WIDTH}" \
        --metric_weights_dir "${METRIC_WEIGHTS_DIR}" \
        "${OPT_EVAL_ARGS[@]}"
    fi
  fi

  echo "======================================================================"
  echo "[EvalCkpt] Manifest=${MANIFEST_STEM} | Protocol=${PROTO} | Tag=${METHOD_TAG} (in_dim=${CKPT_IN_DIM:-auto})"
  echo "======================================================================"

  # 1) Inference for this checkpoint only
  "${LAUNCHER[@]}" examples/wanvideo/vfi/benchmark/run_benchmark_infer.py \
    --offline \
    --manifest "${MANIFEST_JSON}" \
    --output_dir "${OUT_DIR}" \
    --method wan_vfi \
    --method_tag "${METHOD_TAG}" \
    --spatial_protocol "${PROTO}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    --vfi_cond_mode "${VFI_COND_MODE}" \
    --vfi_pre_interp_mode "${VFI_PRE_INTERP_MODE}" \
    --vfi_channel_order "${VFI_CHANNEL_ORDER}" \
    --vfi_token_attn_mode "${VFI_TOKEN_ATTN_MODE}" \
    --num_inference_steps "${NUM_STEPS}" \
    --cfg_scale "${CFG_SCALE}" \
    --sigma_shift "${SIGMA_SHIFT}" \
    --seed "${SEED}" \
    "${VAE_ARGS[@]}" \
    "${TILED_ARGS[@]}" \
    "${CKPT_ARGS[@]}" \
    "${OPT_INFER_ARGS[@]}" \
    "$@"

  # 2) Multi-metric evaluation for this checkpoint only
  "${LAUNCHER[@]}" examples/wanvideo/vfi/benchmark/evaluate_benchmark.py \
    --offline \
    --manifest "${MANIFEST_JSON}" \
    --pred_dirs "${OUT_DIR}" \
    --spatial_protocol "${PROTO}" \
    --height "${HEIGHT}" --width "${WIDTH}" \
    --metric_weights_dir "${METRIC_WEIGHTS_DIR}" \
    "${OPT_EVAL_ARGS[@]}"
done

# 3) Export unified leaderboard combining all evaluated methods under `${EVAL_ROOT}/${MANIFEST_STEM}`
python examples/wanvideo/vfi/benchmark/export_leaderboard.py \
  --search_dirs "${EVAL_ROOT}/${MANIFEST_STEM}" \
  --output_dir "${EVAL_ROOT}/${MANIFEST_STEM}/leaderboards" \
  --reference_method "${REFERENCE_METHOD}"
