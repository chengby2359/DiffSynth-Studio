#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# 8x A100 End-to-End VFI Data Curation, Pilot Testing & Two-Stage Curriculum Launcher
#
# Supported MODE values:
#   1) MODE=pilot      (~2 mins on 8x A100): Score 5,000 videos + export `pilot_2k` curated
#                      vs `random_baseline_2000` for rapid A/B validation before full run.
#   2) MODE=full       (~1.5-3h on 8x A100): Single-pass SEA-RAFT scoring over full OpenVidHD
#                      (~433K videos, crash-safe resumable) + export all 3 presets:
#                      `curated_ablation_50k.jsonl`, `curated_main_100k.jsonl`, `curated_anneal_20k.jsonl`.
#   3) MODE=synth      Generate 2.5D multi-layer parallax & thin-occluder 65f sequences.
#   4) MODE=curriculum Run Stage-1 (`main_100k`) -> Stage-2 (`anneal_20k`, low-LR sharpening) training.
# ======================================================================================

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

MODE="${MODE:-full}"  # pilot | full | synth | curriculum
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-}"
DIST_TIMEOUT_HOURS="${DIST_TIMEOUT_HOURS:-24}"
CURATION_RUN_ID="${CURATION_RUN_ID:-$(date +%s)_$$}"
export CURATION_RUN_ID

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  if [[ -n "${MASTER_PORT}" ]]; then
    DIST_LAUNCHER=(torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}")
  else
    DIST_LAUNCHER=(torchrun --standalone --nproc_per_node="${NUM_GPUS}")
  fi
else
  DIST_LAUNCHER=(python)
fi

VIDEOS_DIR="${VIDEOS_DIR:-./data/OpenVidHD/videos}"
METADATA_CSV="${METADATA_CSV:-./data/OpenVidHD/OpenVidHD.csv}"
EXCLUDE_LIST="${EXCLUDE_LIST:-./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt}"
CURATION_OUT_DIR="${CURATION_OUT_DIR:-./outputs/vfi_curation}"

FLOW_BACKEND="${FLOW_BACKEND:-sea_raft}"
SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR:-/DATA/dgg/code/SEA-RAFT}"
SEA_RAFT_CFG="${SEA_RAFT_CFG:-config/eval/spring-M.json}"
SEA_RAFT_CKPT="${SEA_RAFT_CKPT:-/DATA/dgg/models/SEA-RAFT/Tartan-C-T-TSKH-spring540x960-M.pth}"
SEA_RAFT_ITERS="${SEA_RAFT_ITERS:-4}"
NUM_WORKERS="${NUM_WORKERS:-6}"
MAX_DECODE_FRAMES="${MAX_DECODE_FRAMES:-600}"
DECODE_TIMEOUT_SEC="${DECODE_TIMEOUT_SEC:-60}"
ENABLE_VISUALIZE="${ENABLE_VISUALIZE:-1}"

FLOW_ARGS=(--flow_backend "${FLOW_BACKEND}")
if [[ "${FLOW_BACKEND}" == "sea_raft" ]]; then
  FLOW_ARGS+=(
    --sea_raft_repo_dir "${SEA_RAFT_REPO_DIR}"
    --sea_raft_cfg "${SEA_RAFT_CFG}"
    --sea_raft_ckpt_path "${SEA_RAFT_CKPT}"
    --sea_raft_iters "${SEA_RAFT_ITERS}"
  )
fi

EXCLUDE_ARGS=()
if [[ -f "${EXCLUDE_LIST}" ]]; then
  EXCLUDE_ARGS+=(--exclude_list "${EXCLUDE_LIST}")
fi

if [[ "${MODE}" == "pilot" ]]; then
  PILOT_VIDEOS="${PILOT_VIDEOS:-5000}"
  PILOT_TARGET="${PILOT_TARGET:-2000}"
  PILOT_DIR="${CURATION_OUT_DIR}/pilot_${PILOT_VIDEOS}"

  "${DIST_LAUNCHER[@]}" \
    examples/wanvideo/vfi/data_curation/score_openvidhd.py \
    --videos_dir "${VIDEOS_DIR}" \
    --metadata_path "${METADATA_CSV}" \
    --output_dir "${PILOT_DIR}/scores" \
    --max_source_videos "${PILOT_VIDEOS}" \
    --num_workers "${NUM_WORKERS}" \
    --max_decode_frames "${MAX_DECODE_FRAMES}" \
    --decode_timeout_sec "${DECODE_TIMEOUT_SEC}" \
    --dist_timeout_hours "${DIST_TIMEOUT_HOURS}" \
    --run_id "${CURATION_RUN_ID}" \
    "${EXCLUDE_ARGS[@]}" \
    "${FLOW_ARGS[@]}"

  python examples/wanvideo/vfi/data_curation/build_curated_manifest.py \
    --score_jsonl "${PILOT_DIR}/scores/window_scores.jsonl" \
    --output_dir "${PILOT_DIR}/manifests" \
    --preset custom \
    --target_size "${PILOT_TARGET}" \
    --export_random_baseline \
    --videos_dir "${VIDEOS_DIR}" \
    --pilot_pool_jsonl "${PILOT_DIR}/scores/pilot_candidate_pool.jsonl" \
    "${EXCLUDE_ARGS[@]}"

  if [[ "${ENABLE_VISUALIZE}" == "1" ]]; then
    python examples/wanvideo/vfi/data_curation/visualize_curation.py \
      --pilot_dir "${PILOT_DIR}" \
      --videos_dir "${VIDEOS_DIR}"
  fi

elif [[ "${MODE}" == "full" ]]; then
  FULL_SCORE_DIR="${CURATION_OUT_DIR}/openvidhd_full_scores"
  MANIFEST_DIR="${CURATION_OUT_DIR}/manifests"

  "${DIST_LAUNCHER[@]}" \
    examples/wanvideo/vfi/data_curation/score_openvidhd.py \
    --videos_dir "${VIDEOS_DIR}" \
    --metadata_path "${METADATA_CSV}" \
    --output_dir "${FULL_SCORE_DIR}" \
    --num_workers "${NUM_WORKERS}" \
    --max_decode_frames "${MAX_DECODE_FRAMES}" \
    --decode_timeout_sec "${DECODE_TIMEOUT_SEC}" \
    --dist_timeout_hours "${DIST_TIMEOUT_HOURS}" \
    --run_id "${CURATION_RUN_ID}" \
    "${EXCLUDE_ARGS[@]}" \
    "${FLOW_ARGS[@]}"

  SCORE_JSONLS="${SCORE_JSONLS:-${FULL_SCORE_DIR}/window_scores.jsonl}"
  python examples/wanvideo/vfi/data_curation/build_curated_manifest.py \
    --score_jsonl "${SCORE_JSONLS}" \
    --output_dir "${MANIFEST_DIR}" \
    --preset all \
    --max_windows_per_video "${MAX_WINDOWS_PER_VIDEO:-2}" \
    --max_windows_per_video_hfr "${MAX_WINDOWS_PER_VIDEO_HFR:-8}" \
    --export_random_baseline \
    --videos_dir "${VIDEOS_DIR}" \
    --raw_metadata_path "${METADATA_CSV}" \
    "${EXCLUDE_ARGS[@]}"

  if [[ "${ENABLE_VISUALIZE}" == "1" ]]; then
    python examples/wanvideo/vfi/data_curation/visualize_curation.py \
      --score_jsonl "${SCORE_JSONLS}" \
      --curated_jsonl "${MANIFEST_DIR}/curated_main_100k.jsonl,${MANIFEST_DIR}/curated_ablation_50k.jsonl,${MANIFEST_DIR}/curated_anneal_20k.jsonl" \
      --funnel_json "${FULL_SCORE_DIR}/scoring_funnel_summary.json" \
      --audit_json "${MANIFEST_DIR}/curation_audit_report.json" \
      --output_dir "${CURATION_OUT_DIR}/visuals" \
      --videos_dir "${VIDEOS_DIR}"
  fi

elif [[ "${MODE}" == "synth" ]]; then
  SYNTH_DIR="${SYNTH_DIR:-${CURATION_OUT_DIR}/synth_parallax}"
  SYNTH_CLIPS="${SYNTH_CLIPS:-6000}"
  SYNTH_FORMAT="${SYNTH_FORMAT:-mp4}"
  SYNTH_CRF="${SYNTH_CRF:-14}"
  SYNTH_GOP="${SYNTH_GOP:-16}"
  IMAGES_DIR_ARG=()
  if [[ -n "${IMAGES_DIR:-}" ]]; then
    IMAGES_DIR_ARG+=(--images_dir "${IMAGES_DIR}")
  fi
  if [[ -n "${FG_RGBA_DIR:-}" ]]; then
    IMAGES_DIR_ARG+=(--fg_rgba_dir "${FG_RGBA_DIR}")
  fi
  SYNTH_RUN_ID="${CURATION_RUN_ID}" "${DIST_LAUNCHER[@]}" \
    examples/wanvideo/vfi/data_curation/synthesize_parallax_vfi.py \
    --output_dir "${SYNTH_DIR}" \
    --num_clips "${SYNTH_CLIPS}" \
    --output_format "${SYNTH_FORMAT}" \
    --crf "${SYNTH_CRF}" \
    --gop "${SYNTH_GOP}" \
    --run_id "${CURATION_RUN_ID}" \
    --resume \
    "${IMAGES_DIR_ARG[@]}" \
    "${FLOW_ARGS[@]}"

elif [[ "${MODE}" == "curriculum" ]]; then
  MANIFEST_DIR="${MANIFEST_DIR:-${CURATION_OUT_DIR}/manifests}"
  # Respect either MULTI_BASE_PATH or DATASET_BASE_PATH before falling back to VIDEOS_DIR
  MULTI_BASE_PATH="${MULTI_BASE_PATH:-${DATASET_BASE_PATH:-${VIDEOS_DIR}}}"
  BACKBONE="${BACKBONE:-5b}"
  OFFLINE="${OFFLINE:-1}"
  VFI_COND_MODE="${VFI_COND_MODE:-repeat}"
  VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE:-linear}"
  STAGE1_LR="${STAGE1_LR:-${LEARNING_RATE:-6e-5}}"
  STAGE2_LR="${STAGE2_LR:-1e-5}"
  STAGE1_STEPS="${STAGE1_STEPS:-3125}"
  STAGE2_STEPS="${STAGE2_STEPS:-1250}"
  if [[ "${BACKBONE,,}" == "5b" || "${BACKBONE,,}" == *"wan2.2"* ]]; then
    DEFAULT_S1_OUT="./models/train/Wan2.2-VFI-5B_curated_stage1"
    DEFAULT_S2_OUT="./models/train/Wan2.2-VFI-5B_curated_stage2_anneal"
  else
    DEFAULT_S1_OUT="./models/train/Wan2.1-VFI-1.3B_curated_stage1"
    DEFAULT_S2_OUT="./models/train/Wan2.1-VFI-1.3B_curated_stage2_anneal"
  fi
  STAGE1_OUT="${OUTPUT_PATH:-${DEFAULT_S1_OUT}}"
  STAGE2_OUT="${STAGE2_OUTPUT_PATH:-${DEFAULT_S2_OUT}}"

  TRAIN_EXCLUDE=()
  if [[ -f "${EXCLUDE_LIST}" ]]; then
    TRAIN_EXCLUDE+=(--exclude_videos_txt "${EXCLUDE_LIST}")
  fi

  echo "[Curriculum Stage 1] Backbone=${BACKBONE} | Main Stratified 100K Training (${STAGE1_STEPS} updates, lr=${STAGE1_LR})..."
  BACKBONE="${BACKBONE}" \
  OFFLINE="${OFFLINE}" \
  VFI_COND_MODE="${VFI_COND_MODE}" \
  VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE}" \
  LEARNING_RATE="${STAGE1_LR}" \
  DATASET_BASE_PATH="${MULTI_BASE_PATH}" \
  DATASET_METADATA_PATH="${MANIFEST_DIR}/curated_main_100k.jsonl" \
  OUTPUT_PATH="${STAGE1_OUT}" \
  bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh \
    --max_train_steps "${STAGE1_STEPS}" \
    --num_epochs 20 \
    "${TRAIN_EXCLUDE[@]}"

  STAGE1_FINAL_CKPT="$(python - "${STAGE1_OUT}" "${STAGE1_STEPS}" <<'PY'
import json, os, sys
out_dir = os.path.abspath(sys.argv[1])
expected_updates = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
meta_path = os.path.join(out_dir, "final_checkpoint.json")
if not os.path.isfile(meta_path):
    sys.stderr.write(f"[Error] Missing Stage-1 final checkpoint metadata: {meta_path}\n")
    sys.exit(1)
with open(meta_path, "r", encoding="utf-8") as f:
    meta = json.load(f)
cands = []
if meta.get("final_checkpoint_name"):
    cands.append(os.path.join(out_dir, str(meta["final_checkpoint_name"])))
if meta.get("final_checkpoint_path"):
    cands.append(os.path.abspath(str(meta["final_checkpoint_path"])))
resolved = next((p for p in cands if os.path.isfile(p) and os.path.getsize(p) > 0), None)
if resolved is None:
    sys.stderr.write(f"[Error] Stage-1 final checkpoint recorded in {meta_path} does not exist on disk.\n")
    sys.exit(1)
if expected_updates is not None:
    rec_u = meta.get("completed_updates")
    if rec_u is None or int(rec_u) != expected_updates:
        sys.stderr.write(
            f"[Error] Stage-1 checkpoint budget mismatch: completed_updates={rec_u} != expected {expected_updates}.\n"
        )
        sys.exit(1)
sys.stderr.write(
    f"[Curriculum] Resolved Stage-1 final checkpoint: {resolved} "
    f"(updates={meta.get('completed_updates')}, micro_steps={meta.get('logger_micro_steps')})\n"
)
print(resolved)
PY
)"

  if [[ -z "${STAGE1_FINAL_CKPT}" || ! -f "${STAGE1_FINAL_CKPT}" ]]; then
    echo "[Error] Unable to locate Stage-1 final checkpoint under '${STAGE1_OUT}'." >&2
    exit 1
  fi

  echo "[Curriculum Stage 2] Backbone=${BACKBONE} | High-Sharpness Hard/Extreme Annealing 20K (${STAGE2_STEPS} updates, lr=${STAGE2_LR})..."
  BACKBONE="${BACKBONE}" \
  OFFLINE="${OFFLINE}" \
  VFI_COND_MODE="${VFI_COND_MODE}" \
  VFI_PRE_INTERP_MODE="${VFI_PRE_INTERP_MODE}" \
  LEARNING_RATE="${STAGE2_LR}" \
  DATASET_BASE_PATH="${MULTI_BASE_PATH}" \
  DATASET_METADATA_PATH="${MANIFEST_DIR}/curated_anneal_20k.jsonl" \
  OUTPUT_PATH="${STAGE2_OUT}" \
  bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh \
    --resume_from_checkpoint "${STAGE1_FINAL_CKPT}" \
    --warm_up_steps 100 \
    --max_train_steps "${STAGE2_STEPS}" \
    --num_epochs 20 \
    "${TRAIN_EXCLUDE[@]}"
else
  echo "Unknown MODE=${MODE}. Choose from: pilot | full | synth | curriculum" >&2
  exit 1
fi
