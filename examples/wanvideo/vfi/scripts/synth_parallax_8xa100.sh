#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# 8x A100 2.5D Multi-Layer Parallax & Thin-Occlusion VFI Synthesis Launcher
#
# Extracts clean high-resolution background frames directly from existing local HFR
# corpora (Inter4K Train 1..800 / BVI-HFR / BVI-VFI), renders short-GOP high-quality
# MP4 clips (CRF 14, g=16, 65f @ 480x832) across 8 GPUs with calibrated 240x416
# SEA-RAFT scoring, and generates visual sample sheets + 2x2 dynamic MP4 previews.
#
# Supported STAGE values:
#   - STAGE=prep_bg  : Extract clean high-res backgrounds from Inter4K / BVI-HFR / BVI-VFI
#   - STAGE=preview  : (Default) prep_bg (if empty) -> synthesize 64 preview clips ->
#                      render sample contact sheet, 2x2 MP4 previews & comparison vs main_100k
#   - STAGE=full     : prep_bg (if empty) -> synthesize full dataset (default 6,000 clips,
#                      resumable) -> render visual report -> run 5B DataLoader smoke check
#   - STAGE=viz      : Re-render sample gallery & 2x2 MP4 previews from existing scores
#   - STAGE=smoke    : Verify OpenVidHDVFIDataset (Wan2.2 5B spatial_divisor=32) decode
# ======================================================================================

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/DATA/cby/cache/nv}"
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/DATA/cby/cache/xdg}"
export HF_HOME="${HF_HOME:-/DATA/cby/cache/hf}"
mkdir -p "${CUDA_CACHE_PATH}" "${XDG_CACHE_HOME}" "${HF_HOME}"

STAGE="${STAGE:-preview}"  # prep_bg | preview | full | viz | smoke
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-}"
RESUME="${RESUME:-1}"

# Unified server roots (matching `ingest_hfr_8xa100.sh`, overridable via env vars)
HFR_ROOT="${HFR_ROOT:-/DATA/cby/data/vfi_hfr}"
INTER4K_DIR="${INTER4K_DIR:-${HFR_ROOT}/inter4k_1080p_train}"
BVI_HFR_DIR="${BVI_HFR_DIR:-${HFR_ROOT}/bvi_hfr}"
BVI_VFI_DIR="${BVI_VFI_DIR:-${HFR_ROOT}/bvi_vfi}"
BG_VIDEO_DIRS="${BG_VIDEO_DIRS:-}"
BG_POOL_DIR="${BG_POOL_DIR:-${HFR_ROOT}/synth_bg_pool}"
FG_RGBA_DIR="${FG_RGBA_DIR:-}"

BG_FRAMES_PER_VIDEO="${BG_FRAMES_PER_VIDEO:-4}"
BG_MAX_IMAGES="${BG_MAX_IMAGES:-4000}"
BG_MIN_SHARPNESS="${BG_MIN_SHARPNESS:-18.0}"
BG_JOBS="${BG_JOBS:-16}"
EXCLUDE_LIST="${EXCLUDE_LIST:-./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt}"

# SEA-RAFT scorer config (matching `ingest_hfr_8xa100.sh`)
FLOW_BACKEND="${FLOW_BACKEND:-sea_raft}"
SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR:-/DATA/cby/project/SEA-RAFT}"
SEA_RAFT_CFG="${SEA_RAFT_CFG:-config/eval/spring-M.json}"
SEA_RAFT_CKPT="${SEA_RAFT_CKPT:-/DATA/cby/utils/downloader/DownloadTool-master/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/model.safetensors}"
SEA_RAFT_ITERS="${SEA_RAFT_ITERS:-4}"

# Versioned output directories & synthesis knobs (avoid colliding with v1 outputs)
PREVIEW_DIR="${PREVIEW_DIR:-./outputs/vfi_curation/synth_parallax_preview_v2}"
PREVIEW_CLIPS="${PREVIEW_CLIPS:-64}"
SYNTH_DIR="${SYNTH_DIR:-./outputs/vfi_curation/synth_parallax_v2}"
SYNTH_CLIPS="${SYNTH_CLIPS:-6000}"
WIDTH="${WIDTH:-832}"
HEIGHT="${HEIGHT:-480}"
NUM_FRAMES="${NUM_FRAMES:-65}"
FPS="${FPS:-60}"
BG_LIST_FILE="${BG_LIST_FILE:-${BG_POOL_DIR}/bg_train_list.txt}"
ARTICULATION_PROB="${ARTICULATION_PROB:-0.40}"

OUTPUT_FORMAT="${OUTPUT_FORMAT:-mp4}"  # mp4 | png
CRF="${CRF:-14}"
GOP="${GOP:-16}"
MP4_PRESET="${MP4_PRESET:-fast}"
OCCLUDER_PROB="${OCCLUDER_PROB:-0.65}"
DIFFICULTY_PROFILE="${DIFFICULTY_PROFILE:-hard_extreme}"  # hard_extreme | balanced | extreme_heavy
SHUTTER_SUBFRAMES="${SHUTTER_SUBFRAMES:-5}"
SHUTTER_BLUR_PROB="${SHUTTER_BLUR_PROB:-0.25}"
SEED="${SEED:-42}"

# Visualization / comparison against main_100k
MAIN_100K_JSONL="${MAIN_100K_JSONL:-./outputs/vfi_curation/manifests/curated_main_100k.jsonl}"
OPENVID_VIDEOS_DIR="${OPENVID_VIDEOS_DIR:-/ssd/ssd0/mnt_206/02_data/04_raw_aigc_data/video_interpolation/nkp37/OpenVid-1M/video_folder}"
OPENVID_SCORES="${OPENVID_SCORES:-./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl}"
PREVIEW_GRIDS="${PREVIEW_GRIDS:-3}"
PREVIEW_TILE_SIZE="${PREVIEW_TILE_SIZE:-416x240}"
PREVIEW_FPS="${PREVIEW_FPS:-16}"

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  if [[ -n "${MASTER_PORT}" ]]; then
    DIST_LAUNCHER=(torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}")
  else
    DIST_LAUNCHER=(torchrun --standalone --nproc_per_node="${NUM_GPUS}")
  fi
else
  DIST_LAUNCHER=(python)
fi

build_bg_video_dirs() {
  if [[ -n "${BG_VIDEO_DIRS}" ]]; then
    echo "${BG_VIDEO_DIRS}"
    return 0
  fi
  local spec=""
  if [[ -d "${INTER4K_DIR}" ]]; then
    spec="${spec:+${spec},}inter4k=${INTER4K_DIR}"
  fi
  if [[ -d "${BVI_HFR_DIR}" ]]; then
    spec="${spec:+${spec},}bvi_hfr=${BVI_HFR_DIR}"
  fi
  if [[ -d "${BVI_VFI_DIR}" ]]; then
    spec="${spec:+${spec},}bvi_vfi=${BVI_VFI_DIR}"
  fi
  echo "${spec}"
}

count_bg_images() {
  if [[ ! -d "${BG_POOL_DIR}" ]]; then
    echo "0"
    return 0
  fi
  find "${BG_POOL_DIR}" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.webp' \) | wc -l | tr -d '[:space:]'
}

run_prep_bg() {
  local vdirs
  vdirs="$(build_bg_video_dirs)"
  if [[ -z "${vdirs}" ]]; then
    echo "[Error] None of INTER4K_DIR ('${INTER4K_DIR}'), BVI_HFR_DIR ('${BVI_HFR_DIR}'), or BVI_VFI_DIR ('${BVI_VFI_DIR}') exist." >&2
    echo "        Set BG_VIDEO_DIRS='inter4k=/path/...,bvi_hfr=/path/...,bvi_vfi=/path/...' and retry." >&2
    exit 1
  fi

  local args=(
    --video_dirs "${vdirs}"
    --output_dir "${BG_POOL_DIR}"
    --frames_per_video "${BG_FRAMES_PER_VIDEO}"
    --max_images "${BG_MAX_IMAGES}"
    --min_sharpness "${BG_MIN_SHARPNESS}"
    --jobs "${BG_JOBS}"
    --seed "${SEED}"
  )
  if [[ "${RESUME}" == "1" ]]; then
    args+=(--resume)
  fi
  if [[ -f "${EXCLUDE_LIST}" ]]; then
    args+=(--exclude_list "${EXCLUDE_LIST}")
  fi

  echo "[Prep BG] Extracting clean HFR backgrounds from '${vdirs}' -> '${BG_POOL_DIR}'..."
  python examples/wanvideo/vfi/data_curation/extract_hfr_backgrounds.py "${args[@]}"
}

ensure_bg_pool() {
  local cnt
  cnt="$(count_bg_images)"
  if [[ "${cnt}" -gt 0 ]]; then
    echo "[Prep BG] Reusing existing background pool '${BG_POOL_DIR}' (${cnt} images)."
    return 0
  fi
  run_prep_bg
}

run_synth() {
  local target_dir="$1"
  local target_clips="$2"
  local run_id="synth_$(date +%s)_$$"

  local args=(
    --output_dir "${target_dir}"
    --num_clips "${target_clips}"
    --images_dir "${BG_POOL_DIR}"
    --width "${WIDTH}"
    --height "${HEIGHT}"
    --num_frames "${NUM_FRAMES}"
    --fps "${FPS}"
    --output_format "${OUTPUT_FORMAT}"
    --crf "${CRF}"
    --gop "${GOP}"
    --mp4_preset "${MP4_PRESET}"
    --occluder_prob "${OCCLUDER_PROB}"
    --articulation_prob "${ARTICULATION_PROB}"
    --difficulty_profile "${DIFFICULTY_PROFILE}"
    --shutter_subframes "${SHUTTER_SUBFRAMES}"
    --shutter_blur_prob "${SHUTTER_BLUR_PROB}"
    --seed "${SEED}"
    --flow_backend "${FLOW_BACKEND}"
    --run_id "${run_id}"
  )
  if [[ -n "${BG_LIST_FILE}" && -f "${BG_LIST_FILE}" ]]; then
    args+=(--bg_list_file "${BG_LIST_FILE}")
  fi
  if [[ -n "${FG_RGBA_DIR}" && -d "${FG_RGBA_DIR}" ]]; then
    args+=(--fg_rgba_dir "${FG_RGBA_DIR}")
  fi
  if [[ "${FLOW_BACKEND}" == "sea_raft" ]]; then
    args+=(
      --sea_raft_repo_dir "${SEA_RAFT_REPO_DIR}"
      --sea_raft_cfg "${SEA_RAFT_CFG}"
      --sea_raft_ckpt_path "${SEA_RAFT_CKPT}"
      --sea_raft_iters "${SEA_RAFT_ITERS}"
    )
  fi
  if [[ "${RESUME}" == "1" ]]; then
    args+=(--resume)
  fi

  echo "[Synth] Rendering ${target_clips} clips (${WIDTH}x${HEIGHT}x${NUM_FRAMES}f@${FPS}fps, ${OUTPUT_FORMAT}, CRF=${CRF}, g=${GOP}, GPUs=${NUM_GPUS}) -> '${target_dir}'..."
  SYNTH_RUN_ID="${run_id}" "${DIST_LAUNCHER[@]}" \
    examples/wanvideo/vfi/data_curation/synthesize_parallax_vfi.py "${args[@]}"
}

run_viz() {
  local target_dir="$1"
  local score_jsonl="${target_dir}/synth_window_scores.jsonl"
  local viz_out="${target_dir}/viz"
  if [[ ! -f "${score_jsonl}" ]]; then
    echo "[Error] Missing synth score file: ${score_jsonl}" >&2
    exit 1
  fi

  local base_spec="synth_parallax=${target_dir}"
  local cmp_args=(
    --datasets "synth_parallax=${score_jsonl}"
    --output_dir "${viz_out}"
    --samples_per_dataset 8
    --showcase_per_dataset 2
    --preview_video_grids "${PREVIEW_GRIDS}"
    --preview_tile_size "${PREVIEW_TILE_SIZE}"
    --preview_fps "${PREVIEW_FPS}"
  )

  if [[ -f "${MAIN_100K_JSONL}" ]]; then
    base_spec="openvidhd=${OPENVID_VIDEOS_DIR},${base_spec}"
    cmp_args+=(
      --reference_jsonl "${MAIN_100K_JSONL}"
      --reference_name "main_100k"
      --videos_dir "${base_spec}"
    )
    local ov_idx
    ov_idx="$(dirname "${OPENVID_SCORES}")/_video_basename_index.json"
    if [[ -f "${ov_idx}" ]]; then
      cmp_args+=(--openvid_basename_index "${ov_idx}")
    fi
    echo "[Synth Viz] Comparing synth_parallax vs main_100k + exporting ${PREVIEW_GRIDS}x 2x2 MP4 previews -> '${viz_out}'..."
  else
    cmp_args+=(
      --samples_only
      --videos_dir "${base_spec}"
    )
    echo "[Synth Viz] Exporting sample gallery & ${PREVIEW_GRIDS}x 2x2 MP4 previews -> '${viz_out}/samples'..."
  fi

  python examples/wanvideo/vfi/data_curation/compare_datasets_viz.py "${cmp_args[@]}"

  echo ""
  echo "================ 2.5D Parallax Preview Artifacts ================"
  echo "  Summary JSON  : ${target_dir}/synth_summary.json"
  echo "  Score JSONL   : ${score_jsonl}"
  echo "  Raw Clips Dir : ${target_dir}/clips/"
  echo "  Contact Sheet : ${viz_out}/samples/synth_parallax_samples.png"
  echo "  2x2 Previews  : ${viz_out}/samples/synth_parallax_preview_2x2*.mp4"
  if [[ -f "${viz_out}/dataset_comparison_report.html" ]]; then
    echo "  HTML Report   : ${viz_out}/dataset_comparison_report.html"
    echo "  Metrics MD    : ${viz_out}/comparison_summary.md"
  fi
}

run_smoke() {
  local target_dir="$1"
  local score_jsonl="${target_dir}/synth_window_scores.jsonl"
  if [[ ! -f "${score_jsonl}" ]]; then
    echo "[Error] Missing synth score file for smoke test: ${score_jsonl}" >&2
    exit 1
  fi
  echo "[Smoke] Verifying OpenVidHDVFIDataset (Wan2.2 5B spatial_divisor=32) on '${score_jsonl}'..."
  python - "synth_parallax=${target_dir}" "${score_jsonl}" <<'PY'
import sys
from examples.wanvideo.vfi.dataset import OpenVidHDVFIDataset

ds = OpenVidHDVFIDataset(
    base_path=sys.argv[1],
    metadata_path=sys.argv[2],
    num_frames=65,
    vfi_stride=4,
    height=480,
    width=832,
    spatial_divisor=32,
    random_temporal_crop=False,
    max_retries=1,
)
print(f"[Smoke] Loaded {len(ds)} synthetic clips.")
for idx in range(min(3, len(ds))):
    item = ds[idx]
    assert len(item["video"]) == 65, f"Expected 65 GT frames, got {len(item['video'])}"
    assert len(item["vfi_video"]) == 17, f"Expected 17 keyframes, got {len(item['vfi_video'])}"
    w, h = item["video"][0].size
    assert (h, w) == (480, 832), f"Unexpected frame size {(h, w)}"
    print(f"  [OK] idx={idx} | 65f GT + 17f low-FPS | path={item['video_path']}")
print("[Smoke] All synthetic parallax clips decoded cleanly!")
PY
}

case "${STAGE}" in
  prep_bg)
    run_prep_bg
    ;;
  preview)
    ensure_bg_pool
    run_synth "${PREVIEW_DIR}" "${PREVIEW_CLIPS}"
    run_viz "${PREVIEW_DIR}"
    run_smoke "${PREVIEW_DIR}"
    ;;
  full|generate)
    ensure_bg_pool
    run_synth "${SYNTH_DIR}" "${SYNTH_CLIPS}"
    run_viz "${SYNTH_DIR}"
    run_smoke "${SYNTH_DIR}"
    ;;
  viz)
    TARGET_VIZ_DIR="${TARGET_VIZ_DIR:-${PREVIEW_DIR}}"
    if [[ ! -f "${TARGET_VIZ_DIR}/synth_window_scores.jsonl" && -f "${SYNTH_DIR}/synth_window_scores.jsonl" ]]; then
      TARGET_VIZ_DIR="${SYNTH_DIR}"
    fi
    run_viz "${TARGET_VIZ_DIR}"
    ;;
  smoke)
    TARGET_SMOKE_DIR="${TARGET_SMOKE_DIR:-${SYNTH_DIR}}"
    if [[ ! -f "${TARGET_SMOKE_DIR}/synth_window_scores.jsonl" && -f "${PREVIEW_DIR}/synth_window_scores.jsonl" ]]; then
      TARGET_SMOKE_DIR="${PREVIEW_DIR}"
    fi
    run_smoke "${TARGET_SMOKE_DIR}"
    ;;
  *)
    echo "Unknown STAGE=${STAGE}. Choose from: prep_bg | preview | full | viz | smoke" >&2
    exit 1
    ;;
esac
