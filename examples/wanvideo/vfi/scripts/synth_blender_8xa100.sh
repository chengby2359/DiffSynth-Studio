#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# 8x A100 Blender 4.2.23 LTS Headless Cycles CUDA 3D VFI Data Synthesis Launcher
#
# Verified server layout & root-partition `/` safety:
#   - Blender 4.2.23 LTS : /DATA/cby/tools/blender-4.2/blender (CUDA + GPU OIDN verified)
#   - GSO 3D Assets      : /DATA/cby/data/vfi_3d_assets/mujoco_scanned_objects
#   - HF CC0 HDRIs       : /DATA/cby/data/vfi_3d_assets/open_hdri_1k (leodriesch/open-hdri-1k)
#   - Cache redirection  : CUDA_CACHE_PATH / XDG_CACHE_HOME / HF_HOME -> /DATA/cby/cache/*
#   - Per-clip temp PNGs : /dev/shm/vfi_blender_tmp (252 GB RAM disk, cleaned per clip)
#
# Supported STAGE values:
#   - STAGE=check_env       : Verify Blender 4.2 Cycles CUDA + GPU OIDN + flow sign calibration
#   - STAGE=prep_assets     : Audit GSO OBJ+PNG & HDRIs into train/val `gso_asset_catalog.json`
#                             (set DOWNLOAD_HDRI_COUNT=40 to pull 40 CC0 HDRIs via HF first)
#   - STAGE=prep_bg         : Extract HFR backgrounds (Inter4K/BVI-HFR) with 90/10 video-ID split
#   - STAGE=bench           : 1-GPU & 8-GPU throughput micro-benchmark (1 vs 2 workers/GPU)
#   - STAGE=preview         : (Default) 64-clip Stage-1 clean preview (16+16+16+16, DoF/MB off)
#                             + 8-GPU SEA-RAFT post-encode MP4 scoring + ROI/Aux/VAE diagnostics
#   - STAGE=paired          : Paired rendering ablation (16/32/64spp, OIDN, animseed, DoF, MB, AgX/Std)
#   - STAGE=full            : Full 8-GPU parallel 3D generation (train split) + SEA-RAFT scoring
#   - STAGE=val             : Held-out diagnostic validation set (val-only backgrounds, assets & HDRIs)
#   - STAGE=score           : Re-score existing MP4 clips via unified `score_synth_clips.py`
#   - STAGE=smoke           : Verify `OpenVidHDVFIDataset` (Wan2.2 5B spatial_divisor=32) decode
# ======================================================================================

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
# Keep PyTorch torchrun at OMP_NUM_THREADS=1, while letting each Blender worker use BLENDER_THREADS
# CPU cores for Cycles scene sync, BVH update, EXR/PNG I/O and FFmpeg libx264 encoding.
BLENDER_THREADS="${BLENDER_THREADS:-8}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

# Strict root `/` protection (root has ~15 GB free; redirect all caches to /DATA/cby/cache)
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/DATA/cby/cache/nv}"
export CUDA_CACHE_MAXSIZE="${CUDA_CACHE_MAXSIZE:-4294967296}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/DATA/cby/cache/xdg}"
export HF_HOME="${HF_HOME:-/DATA/cby/cache/hf}"
mkdir -p "${CUDA_CACHE_PATH}" "${XDG_CACHE_HOME}" "${HF_HOME}"

STAGE="${STAGE:-preview}"
NUM_GPUS="${NUM_GPUS:-8}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-1}"
MASTER_PORT="${MASTER_PORT:-}"
RESUME="${RESUME:-1}"

# Verified server tool & asset paths
BLENDER_BIN="${BLENDER_BIN:-/DATA/cby/tools/blender-4.2/blender}"
ASSETS_ROOT="${ASSETS_ROOT:-/DATA/cby/data/vfi_3d_assets}"
GSO_ASSETS_DIR="${GSO_ASSETS_DIR:-${ASSETS_ROOT}/mujoco_scanned_objects}"
HDRI_DIR="${HDRI_DIR:-${ASSETS_ROOT}/open_hdri_1k}"
ASSETS_CATALOG="${ASSETS_CATALOG:-${GSO_ASSETS_DIR}/gso_asset_catalog.json}"
DOWNLOAD_HDRI_COUNT="${DOWNLOAD_HDRI_COUNT:-0}"

HFR_ROOT="${HFR_ROOT:-/DATA/cby/data/vfi_hfr}"
INTER4K_DIR="${INTER4K_DIR:-${HFR_ROOT}/inter4k_1080p_train}"
BVI_HFR_DIR="${BVI_HFR_DIR:-${HFR_ROOT}/bvi_hfr}"
BVI_VFI_DIR="${BVI_VFI_DIR:-${HFR_ROOT}/bvi_vfi}"
BG_POOL_DIR="${BG_POOL_DIR:-${HFR_ROOT}/synth_bg_pool}"
SYNTH_TMP_ROOT="${SYNTH_TMP_ROOT:-/dev/shm/vfi_blender_tmp}"

OPENVID_VIDEOS_DIR="${OPENVID_VIDEOS_DIR:-/ssd/ssd0/mnt_206/02_data/04_raw_aigc_data/video_interpolation/nkp37/OpenVid-1M/video_folder}"
OPENVID_SCORES="${OPENVID_SCORES:-./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl}"
MAIN_100K_JSONL="${MAIN_100K_JSONL:-./outputs/vfi_curation/manifests/curated_main_100k.jsonl}"
EXCLUDE_LIST="${EXCLUDE_LIST:-./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt}"

# SEA-RAFT scorer config
FLOW_BACKEND="${FLOW_BACKEND:-sea_raft}"
SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR:-/DATA/cby/project/SEA-RAFT}"
SEA_RAFT_CFG="${SEA_RAFT_CFG:-config/eval/spring-M.json}"
SEA_RAFT_CKPT="${SEA_RAFT_CKPT:-/DATA/cby/utils/downloader/DownloadTool-master/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/model.safetensors}"
SEA_RAFT_ITERS="${SEA_RAFT_ITERS:-4}"

# Versioned output dirs (never collide with legacy dirs)
BLENDER_PREVIEW_DIR="${BLENDER_PREVIEW_DIR:-./outputs/vfi_curation/synth_blender3d_preview_v1}"
BLENDER_PAIRED_DIR="${BLENDER_PAIRED_DIR:-./outputs/vfi_curation/synth_blender3d_paired_v1}"
BLENDER_BENCH_DIR="${BLENDER_BENCH_DIR:-./outputs/vfi_curation/synth_blender3d_bench_v1}"
BLENDER_OUT_DIR="${BLENDER_OUT_DIR:-./outputs/vfi_curation/synth_blender3d_v1}"
BLENDER_VAL_DIR="${BLENDER_VAL_DIR:-./outputs/vfi_curation/synth_blender3d_val_v1}"

PREVIEW_CLIPS="${PREVIEW_CLIPS:-64}"
BLENDER_CLIPS="${BLENDER_CLIPS:-6000}"
VAL_CLIPS="${VAL_CLIPS:-64}"
WIDTH="${WIDTH:-832}"
HEIGHT="${HEIGHT:-480}"
NUM_FRAMES="${NUM_FRAMES:-65}"
FPS="${FPS:-60}"
SAMPLES="${SAMPLES:-32}"
CRF="${CRF:-14}"
GOP="${GOP:-16}"
SEED="${SEED:-42}"
BENCH_CONFIGS="${BENCH_CONFIGS:-}"
TEMPLATE_WEIGHTS="${TEMPLATE_WEIGHTS:-}"
EXPORT_AUX_PASSES="${EXPORT_AUX_PASSES:-0}"
AUX_SAVE_PROB="${AUX_SAVE_PROB:-0.0}"
EXPORT_FLOW_MODE="${EXPORT_FLOW_MODE:-none}"
MOTION_BLUR_PROB="${MOTION_BLUR_PROB:-0.30}"
DOF_PROB="${DOF_PROB:-0.35}"

# Optional Wan2.2 VAE reconstructability check on Stage-1 preview
RUN_VAE_ORACLE="${RUN_VAE_ORACLE:-1}"
WAN22_VAE_PATH="${WAN22_VAE_PATH:-${DIFFSYNTH_MODEL_BASE_PATH}/Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth}"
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

check_blender_bin() {
  if [[ ! -x "${BLENDER_BIN}" ]]; then
    echo "[Error] Blender binary not found or not executable: '${BLENDER_BIN}'" >&2
    exit 1
  fi
}

run_check_env() {
  check_blender_bin
  mkdir -p "${BLENDER_PREVIEW_DIR}"
  echo "[Blender Check] Testing Cycles CUDA + GPU OIDN & checking --debug-cycles device logs..."
  OMP_NUM_THREADS="${BLENDER_THREADS}" CUDA_VISIBLE_DEVICES=0 "${BLENDER_BIN}" -b -t "${BLENDER_THREADS}" --factory-startup --debug-cycles \
    --python examples/wanvideo/vfi/data_curation/blender_scene_worker.py -- \
    --mode check_env \
    --output_dir "${BLENDER_PREVIEW_DIR}" \
    --tmp_root "${SYNTH_TMP_ROOT}" \
    2>&1 | tee "${BLENDER_PREVIEW_DIR}/debug_cycles_probe.log" | grep -E "Blender Env Check|CUDA|OpenImageDenoise|Device" || true

  echo "[Blender Check] Running known-motion single-pass persistent-data flow calibration test..."
  OMP_NUM_THREADS="${BLENDER_THREADS}" CUDA_VISIBLE_DEVICES=0 "${BLENDER_BIN}" -b -t "${BLENDER_THREADS}" --factory-startup \
    --python examples/wanvideo/vfi/data_curation/blender_scene_worker.py -- \
    --mode flow_calib \
    --output_dir "${BLENDER_PREVIEW_DIR}" \
    --tmp_root "${SYNTH_TMP_ROOT}"
}

run_prep_assets() {
  check_blender_bin
  if [[ "${DOWNLOAD_HDRI_COUNT}" -gt 0 ]]; then
    python examples/wanvideo/vfi/data_curation/prep_gso_assets.py \
      --assets_dir "${GSO_ASSETS_DIR}" \
      --hdri_dir "${HDRI_DIR}" \
      --output_catalog "${ASSETS_CATALOG}" \
      --download_hdri_count "${DOWNLOAD_HDRI_COUNT}" \
      --fast_python_audit
  fi
  echo "[Prep Assets] Running real Blender 4.2 import/UV/texture/bbox audit on '${GSO_ASSETS_DIR}'..."
  CUDA_VISIBLE_DEVICES=0 python examples/wanvideo/vfi/data_curation/prep_gso_assets.py \
    --assets_dir "${GSO_ASSETS_DIR}" \
    --hdri_dir "${HDRI_DIR}" \
    --output_catalog "${ASSETS_CATALOG}" \
    --blender_bin "${BLENDER_BIN}" \
    --seed "${SEED}"
}

ensure_bg_pool() {
  if [[ -f "${BG_POOL_DIR}/bg_train_list.txt" && -s "${BG_POOL_DIR}/bg_train_list.txt" ]]; then
    echo "[Prep BG] Reusing existing split background pool '${BG_POOL_DIR}'."
    return 0
  fi
  local vdirs=""
  [[ -d "${INTER4K_DIR}" ]] && vdirs="${vdirs:+${vdirs},}inter4k=${INTER4K_DIR}"
  [[ -d "${BVI_HFR_DIR}" ]] && vdirs="${vdirs:+${vdirs},}bvi_hfr=${BVI_HFR_DIR}"
  [[ -d "${BVI_VFI_DIR}" ]] && vdirs="${vdirs:+${vdirs},}bvi_vfi=${BVI_VFI_DIR}"
  if [[ -z "${vdirs}" ]]; then
    echo "[Prep BG][Warn] No HFR dirs found; Blender will render with procedural 3D floors & HDRI/Nishita lighting."
    return 0
  fi
  local args=(
    --video_dirs "${vdirs}"
    --output_dir "${BG_POOL_DIR}"
    --frames_per_video 4
    --max_images 4000
    --val_video_ratio 0.10
    --jobs 16
    --resume
    --seed "${SEED}"
  )
  [[ -f "${EXCLUDE_LIST}" ]] && args+=(--exclude_list "${EXCLUDE_LIST}")
  python examples/wanvideo/vfi/data_curation/extract_hfr_backgrounds.py "${args[@]}"
}

launch_blender_parallel() {
  local mode="$1"
  local out_dir="$2"
  local num_clips="$3"
  local gpus="$4"
  local w_per_gpu="$5"
  local bg_list="$6"
  shift 6
  local extra_flags=("$@")

  check_blender_bin
  mkdir -p "${out_dir}/logs" "${SYNTH_TMP_ROOT}"

  local total_workers=$((gpus * w_per_gpu))
  local pids=()
  local w_idx=0

  echo "[Blender Launch] mode=${mode} | clips=${num_clips} | ${WIDTH}x${HEIGHT}x${NUM_FRAMES}f@${FPS}fps | GPUs=${gpus} x ${w_per_gpu}w = ${total_workers} workers (threads/w=${BLENDER_THREADS}) -> '${out_dir}'"
  local t_start
  t_start="$(date +%s)"

  for ((g = 0; g < gpus; g++)); do
    for ((k = 0; k < w_per_gpu; k++)); do
      local cmd=(
        "${BLENDER_BIN}" -b -t "${BLENDER_THREADS}" --factory-startup
        --python examples/wanvideo/vfi/data_curation/blender_scene_worker.py --
        --mode "${mode}"
        --output_dir "${out_dir}"
        --num_clips "${num_clips}"
        --start_idx "${w_idx}"
        --stride "${total_workers}"
        --width "${WIDTH}"
        --height "${HEIGHT}"
        --num_frames "${NUM_FRAMES}"
        --fps "${FPS}"
        --samples "${SAMPLES}"
        --crf "${CRF}"
        --gop "${GOP}"
        --seed "${SEED}"
        --assets_dir "${GSO_ASSETS_DIR}"
        --hdri_dir "${HDRI_DIR}"
        --bg_dir "${BG_POOL_DIR}"
        --tmp_root "${SYNTH_TMP_ROOT}"
      )
      [[ -f "${ASSETS_CATALOG}" ]] && cmd+=(--assets_catalog "${ASSETS_CATALOG}")
      [[ -n "${bg_list}" && -f "${bg_list}" ]] && cmd+=(--bg_list_file "${bg_list}")
      [[ -n "${TEMPLATE_WEIGHTS}" ]] && cmd+=(--template_weights "${TEMPLATE_WEIGHTS}")
      [[ "${RESUME}" == "1" ]] && cmd+=(--resume)
      if [[ "${#extra_flags[@]}" -gt 0 ]]; then
        cmd+=("${extra_flags[@]}")
      fi

      OMP_NUM_THREADS="${BLENDER_THREADS}" CUDA_VISIBLE_DEVICES="${g}" "${cmd[@]}" > "${out_dir}/logs/worker_${w_idx}.log" 2>&1 &
      pids+=($!)
      w_idx=$((w_idx + 1))
    done
  done

  local failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "[Blender Launch][ERROR] Worker ${i} (PID=${pids[$i]}) failed! Tail of log:" >&2
      tail -n 25 "${out_dir}/logs/worker_${i}.log" >&2 || true
      failed=$((failed + 1))
    fi
  done
  local elapsed=$(( $(date +%s) - t_start ))
  echo "[Blender Launch] Finished ${total_workers} worker(s) in ${elapsed}s (failed=${failed})."
  if [[ "${failed}" -gt 0 ]]; then
    exit 1
  fi
}

run_score() {
  local target_dir="$1"
  local score_jsonl="${target_dir}/synth_blender_window_scores.jsonl"
  local run_id="score_b3d_$(date +%s)_$$"
  local args=(
    --synth_dir "${target_dir}"
    --source_dataset synth_blender3d
    --output_jsonl "${score_jsonl}"
    --num_frames "${NUM_FRAMES}"
    --flow_backend "${FLOW_BACKEND}"
    --run_id "${run_id}"
  )
  if [[ "${FLOW_BACKEND}" == "sea_raft" ]]; then
    args+=(
      --sea_raft_repo_dir "${SEA_RAFT_REPO_DIR}"
      --sea_raft_cfg "${SEA_RAFT_CFG}"
      --sea_raft_ckpt_path "${SEA_RAFT_CKPT}"
      --sea_raft_iters "${SEA_RAFT_ITERS}"
    )
  fi
  [[ "${RESUME}" == "1" ]] && args+=(--resume)

  echo "[Score] Running unified post-encode MP4 240x416 SEA-RAFT scorer (GPUs=${NUM_GPUS}) -> '${score_jsonl}'..."
  OMP_NUM_THREADS=1 SCORE_RUN_ID="${run_id}" "${DIST_LAUNCHER[@]}" \
    examples/wanvideo/vfi/data_curation/score_synth_clips.py "${args[@]}"
}

run_viz_and_verify() {
  local target_dir="$1"
  local paired_dir="${2:-}"
  local score_jsonl="${target_dir}/synth_blender_window_scores.jsonl"
  local viz_out="${target_dir}/viz"
  local diag_out="${target_dir}/diagnostics"

  local base_spec="synth_blender3d=${target_dir}"
  local cmp_args=(
    --datasets "synth_blender3d=${score_jsonl}"
    --output_dir "${viz_out}"
    --samples_per_dataset 8
    --showcase_per_dataset 2
    --preview_video_grids "${PREVIEW_GRIDS}"
    --preview_tile_size "${PREVIEW_TILE_SIZE}"
    --preview_fps "${PREVIEW_FPS}"
  )
  if [[ -f "${MAIN_100K_JSONL}" ]]; then
    base_spec="openvidhd=${OPENVID_VIDEOS_DIR},${base_spec}"
    cmp_args+=(--reference_jsonl "${MAIN_100K_JSONL}" --reference_name "main_100k" --videos_dir "${base_spec}")
    local ov_idx
    ov_idx="$(dirname "${OPENVID_SCORES}")/_video_basename_index.json"
    [[ -f "${ov_idx}" ]] && cmp_args+=(--openvid_basename_index "${ov_idx}")
  else
    cmp_args+=(--samples_only --videos_dir "${base_spec}")
  fi
  python examples/wanvideo/vfi/data_curation/compare_datasets_viz.py "${cmp_args[@]}"

  local v_args=(
    --synth_dir "${target_dir}"
    --score_jsonl "${score_jsonl}"
    --output_dir "${diag_out}"
    --clips_per_template 2
    --preview_fps "${PREVIEW_FPS}"
  )
  [[ -n "${paired_dir}" && -d "${paired_dir}" ]] && v_args+=(--paired_dir "${paired_dir}")
  if [[ "${RUN_VAE_ORACLE}" == "1" && -f "${WAN22_VAE_PATH}" ]]; then
    v_args+=(--run_vae_oracle --vae_path "${WAN22_VAE_PATH}" --vae_max_clips 16)
  fi
  python examples/wanvideo/vfi/data_curation/verify_synth_preview.py "${v_args[@]}"
}

run_bench() {
  ensure_bg_pool
  local cfgs_str="${BENCH_CONFIGS:-1:1 1:2 ${NUM_GPUS}:1 ${NUM_GPUS}:2}"
  local extra_bench=()
  if [[ "${EXPORT_AUX_PASSES}" == "1" ]]; then
    extra_bench+=(--export_aux_passes --export_flow_mode "${EXPORT_FLOW_MODE}")
  fi
  echo "[Bench] Running throughput micro-benchmark (${WIDTH}x${HEIGHT}x${NUM_FRAMES}f, spp=${SAMPLES}, aux=${EXPORT_AUX_PASSES}, cfgs='${cfgs_str}')..."
  for cfg in ${cfgs_str}; do
    IFS=':' read -r g w <<< "${cfg}"
    local bdir="${BLENDER_BENCH_DIR}/g${g}_w${w}_${WIDTH}x${HEIGHT}_f${NUM_FRAMES}_spp${SAMPLES}_aux${EXPORT_AUX_PASSES}"
    rm -rf "${bdir}"
    mkdir -p "${bdir}"
    local t0 t1
    t0="$(date +%s)"
    RESUME=0 launch_blender_parallel "bench" "${bdir}" 16 "${g}" "${w}" "${BG_POOL_DIR}/bg_train_list.txt" "${extra_bench[@]}"
    t1="$(date +%s)"
    echo "$((t1 - t0))" > "${bdir}/wall_clock_s.txt"
  done
  python - "${BLENDER_BENCH_DIR}" <<'PY'
import glob, json, os, sys
import numpy as np
root = sys.argv[1]
rows = []
for d in sorted(glob.glob(os.path.join(root, "g*_w*_*"))):
    metas = sorted(glob.glob(os.path.join(d, "meta", "*.json")))
    if not metas:
        continue
    ms = [json.load(open(m)) for m in metas]
    e2e = [x["timings"]["e2e_s"] for x in ms]
    ren = [x["timings"]["cycles_render_s"] for x in ms]
    aux = [x["timings"]["aux_pass_s"] for x in ms]
    enc = [x["timings"]["mp4_encode_s"] for x in ms]
    wc_p = os.path.join(d, "wall_clock_s.txt")
    wall_s = float(open(wc_p).read().strip()) if os.path.isfile(wc_p) else 0.0
    cpm = (len(ms) / (wall_s / 60.0)) if wall_s > 0 else 0.0
    est_6k_h = (6000.0 / (len(ms) / wall_s) / 3600.0) if (wall_s > 0 and ms) else 0.0
    rows.append({
        "config": os.path.basename(d),
        "clips": len(ms),
        "wall_clock_s": round(wall_s, 1),
        "clips_per_min": round(cpm, 2),
        "est_6000_clips_hours": round(est_6k_h, 2),
        "use_persistent_data": bool(ms[0].get("use_persistent_data", False)),
        "aux_modes": sorted({str(x.get("aux_render_mode", "none")) for x in ms}),
        "per_clip_e2e_mean_s": round(float(np.mean(e2e)), 3),
        "per_clip_render_mean_s": round(float(np.mean(ren)), 3),
        "per_clip_aux_mean_s": round(float(np.mean(aux)), 3),
        "per_clip_encode_mean_s": round(float(np.mean(enc)), 3),
    })
out_p = os.path.join(root, "bench_throughput_report.json")
json.dump(rows, open(out_p, "w"), indent=2)
print("[Bench Summary]", json.dumps(rows, indent=2))
PY
}

run_smoke() {
  local target_dir="$1"
  local score_jsonl="${target_dir}/synth_blender_window_scores.jsonl"
  python - "synth_blender3d=${target_dir}" "${score_jsonl}" <<'PY'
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
print(f"[Smoke] Loaded {len(ds)} Blender 3D clips.")
for i in range(min(3, len(ds))):
    item = ds[i]
    assert len(item["video"]) == 65 and len(item["vfi_video"]) == 17
    assert item["video"][0].size == (832, 480)
    print(f"  [OK] idx={i} | 65f GT + 17f low-FPS | path={item['video_path']}")
print("[Smoke] Blender 3D multi-source DataLoader verification passed!")
PY
}

case "${STAGE}" in
  check_env)
    run_check_env
    ;;
  prep_assets)
    run_prep_assets
    ;;
  prep_bg)
    ensure_bg_pool
    ;;
  bench)
    run_bench
    ;;
  preview)
    ensure_bg_pool
    # Stage-1 clean preview: DoF=OFF, MotionBlur=OFF, export Pass 2 Mask+Depth+Adjacent Flow on all 64 preview clips
    launch_blender_parallel "preview64" "${BLENDER_PREVIEW_DIR}" "${PREVIEW_CLIPS}" "${NUM_GPUS}" "${WORKERS_PER_GPU}" \
      "${BG_POOL_DIR}/bg_train_list.txt" \
      --motion_blur_prob 0.0 --dof_prob 0.0 --export_aux_passes --export_flow_mode adjacent
    run_score "${BLENDER_PREVIEW_DIR}"
    run_viz_and_verify "${BLENDER_PREVIEW_DIR}" "${BLENDER_PAIRED_DIR}"
    run_smoke "${BLENDER_PREVIEW_DIR}"
    ;;
  paired)
    ensure_bg_pool
    launch_blender_parallel "paired_ablation" "${BLENDER_PAIRED_DIR}" 64 "${NUM_GPUS}" "${WORKERS_PER_GPU}" \
      "${BG_POOL_DIR}/bg_train_list.txt"
    run_score "${BLENDER_PAIRED_DIR}"
    if [[ -f "${BLENDER_PREVIEW_DIR}/synth_blender_window_scores.jsonl" ]]; then
      run_viz_and_verify "${BLENDER_PREVIEW_DIR}" "${BLENDER_PAIRED_DIR}"
    else
      run_viz_and_verify "${BLENDER_PAIRED_DIR}" "${BLENDER_PAIRED_DIR}"
    fi
    ;;
  full)
    ensure_bg_pool
    extra_full=(--motion_blur_prob "${MOTION_BLUR_PROB}" --dof_prob "${DOF_PROB}" --aux_save_prob "${AUX_SAVE_PROB}" --export_flow_mode "${EXPORT_FLOW_MODE}")
    [[ "${EXPORT_AUX_PASSES}" == "1" ]] && extra_full+=(--export_aux_passes)
    launch_blender_parallel "train" "${BLENDER_OUT_DIR}" "${BLENDER_CLIPS}" "${NUM_GPUS}" "${WORKERS_PER_GPU}" \
      "${BG_POOL_DIR}/bg_train_list.txt" "${extra_full[@]}"
    run_score "${BLENDER_OUT_DIR}"
    run_viz_and_verify "${BLENDER_OUT_DIR}"
    run_smoke "${BLENDER_OUT_DIR}"
    ;;
  val)
    ensure_bg_pool
    launch_blender_parallel "val" "${BLENDER_VAL_DIR}" "${VAL_CLIPS}" "${NUM_GPUS}" "${WORKERS_PER_GPU}" \
      "${BG_POOL_DIR}/bg_val_list.txt" \
      --motion_blur_prob "${MOTION_BLUR_PROB}" --dof_prob "${DOF_PROB}" --export_aux_passes --export_flow_mode adjacent
    run_score "${BLENDER_VAL_DIR}"
    run_smoke "${BLENDER_VAL_DIR}"
    ;;
  score)
    run_score "${TARGET_DIR:-${BLENDER_PREVIEW_DIR}}"
    ;;
  smoke)
    run_smoke "${TARGET_DIR:-${BLENDER_PREVIEW_DIR}}"
    ;;
  *)
    echo "Unknown STAGE=${STAGE}. Choose from: check_env | prep_assets | prep_bg | bench | preview | paired | full | val | score | smoke" >&2
    exit 1
    ;;
esac
