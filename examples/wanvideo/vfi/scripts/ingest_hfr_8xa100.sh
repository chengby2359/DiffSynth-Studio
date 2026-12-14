#!/usr/bin/env bash
set -euo pipefail

# ======================================================================================
# 8x A100 External HFR Dataset Preparation, Multi-GPU Anti-Leakage Ingestion,
# Multi-Source Stage-3 Merging & DataLoader Smoke Verification Launcher
#
# Target 65-frame HFR recipe (replaces 64-frame BVI-DVC with Adobe240fps):
#   1) Inter4K (official Train 1..800, recommended 1080p 60fps Lanczos 2x pre-downscale)
#   2) X-TRAIN / X4K1000FPS (train/ only, 65-frame PNG dirs, stride=1)
#   3) SportsSloMo (full downloaded corpus — do NOT report SportsSloMo test metrics!)
#   4) Adobe240fps (240fps handheld videos, natively supports .mp4/.mov/.m4v)
#
# Supported STAGE values:
#   - STAGE=prep_inter4k : Pre-downscale Inter4K raw 4K Train (1..800) -> 1080p 60fps CRF15
#   - STAGE=ingest       : 8-GPU lock-free sharded SEA-RAFT scoring + resume
#   - STAGE=merge        : Merge OpenVidHD + external HFR JSONLs -> manifests_with_hfr/
#   - STAGE=smoke        : 10s OpenVidHDVFIDataset multi-source 5B DataLoader verification
#   - STAGE=all          : Run ingest -> merge -> smoke (run prep_inter4k once beforehand)
# ======================================================================================

export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export CUDA_HOME="${CONDA_PREFIX}"
fi

STAGE="${STAGE:-all}"  # prep_inter4k | ingest | merge | smoke | all
NUM_GPUS="${NUM_GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-}"
RESUME="${RESUME:-1}"
ENABLE_VISUALIZE="${ENABLE_VISUALIZE:-1}"
ENABLE_BENCHMARK_DHASH="${ENABLE_BENCHMARK_DHASH:-0}"
BENCHMARK_DHASH_WORKERS="${BENCHMARK_DHASH_WORKERS:-8}"
STRICT_BENCHMARK_INDEX="${STRICT_BENCHMARK_INDEX:-0}"

# Unified roots (pre-configured for /DATA/cby, overridable via env vars)
HFR_ROOT="${HFR_ROOT:-/DATA/cby/data/vfi_hfr}"
SEA_RAFT_REPO_DIR="${SEA_RAFT_REPO_DIR:-/DATA/cby/project/SEA-RAFT}"
SEA_RAFT_CFG="${SEA_RAFT_CFG:-config/eval/spring-M.json}"
SEA_RAFT_CKPT="${SEA_RAFT_CKPT:-/DATA/cby/utils/downloader/DownloadTool-master/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/model.safetensors}"
SEA_RAFT_ITERS="${SEA_RAFT_ITERS:-4}"

INTER4K_RAW_DIR="${INTER4K_RAW_DIR:-${HFR_ROOT}/raw/inter4k_uhd}"
INTER4K_SCALE_WIDTH="${INTER4K_SCALE_WIDTH:-1920}"
INTER4K_SCALE_HEIGHT="${INTER4K_SCALE_HEIGHT:-1080}"
INTER4K_DIR="${INTER4K_DIR:-${HFR_ROOT}/inter4k_1080p_train}"
XTRAIN_DIR="${XTRAIN_DIR:-${HFR_ROOT}/x4k1000fps_train}"
SPORTSSLOMO_DIR="${SPORTSSLOMO_DIR:-${HFR_ROOT}/sportsslomo}"
ADOBE240_DIR="${ADOBE240_DIR:-${HFR_ROOT}/adobe240fps}"

OPENVID_VIDEOS_DIR="${OPENVID_VIDEOS_DIR:-./data/OpenVidHD/videos}"
OPENVID_SCORES="${OPENVID_SCORES:-./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl}"
SYNTH_SCORES="${SYNTH_SCORES:-}"
SYNTH_DIR="${SYNTH_DIR:-./outputs/vfi_curation/synth_parallax}"

BENCHMARK_MANIFEST_DIR="${BENCHMARK_MANIFEST_DIR:-./outputs/vfi_manifests}"
EXCLUDE_LIST="${EXCLUDE_LIST:-./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt}"
EXT_SCORES_DIR="${EXT_SCORES_DIR:-./outputs/vfi_curation/external_scores}"
BENCHMARK_DHASH_CACHE="${BENCHMARK_DHASH_CACHE:-${EXT_SCORES_DIR}/benchmark_dhash_cache.npz}"
MANIFEST_OUT_DIR="${MANIFEST_OUT_DIR:-./outputs/vfi_curation/manifests_with_hfr}"
VISUALS_OUT_DIR="${VISUALS_OUT_DIR:-./outputs/vfi_curation/visuals_with_hfr}"

# Comma-separated subset of datasets to ingest (defaults to all 4 target HFR corpora)
DATASETS="${DATASETS:-inter4k,x4k1000fps_train,sportsslomo,adobe240fps}"
MAX_FRAMES="${MAX_FRAMES:-0}"
MAX_WINDOWS_PER_SOURCE="${MAX_WINDOWS_PER_SOURCE:-12}"
MAX_WINDOWS_PER_VIDEO="${MAX_WINDOWS_PER_VIDEO:-2}"
MAX_WINDOWS_PER_VIDEO_HFR="${MAX_WINDOWS_PER_VIDEO_HFR:-8}"
PREP_JOBS="${PREP_JOBS:-16}"

if [[ "${NUM_GPUS}" -gt 1 ]]; then
  if [[ -n "${MASTER_PORT}" ]]; then
    DIST_LAUNCHER=(torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}")
  else
    DIST_LAUNCHER=(torchrun --standalone --nproc_per_node="${NUM_GPUS}")
  fi
else
  DIST_LAUNCHER=(python)
fi

build_multi_base_path() {
  local spec="openvidhd=${OPENVID_VIDEOS_DIR}"
  [[ -d "${INTER4K_DIR}" ]] && spec="${spec},inter4k=${INTER4K_DIR}"
  [[ -d "${XTRAIN_DIR}" ]] && spec="${spec},x4k1000fps_train=${XTRAIN_DIR}"
  [[ -d "${SPORTSSLOMO_DIR}" ]] && spec="${spec},sportsslomo=${SPORTSSLOMO_DIR}"
  [[ -d "${ADOBE240_DIR}" ]] && spec="${spec},adobe240fps=${ADOBE240_DIR}"
  if [[ -n "${SYNTH_SCORES}" && -f "${SYNTH_SCORES}" && -d "${SYNTH_DIR}" ]]; then
    spec="${spec},synth_parallax=${SYNTH_DIR}"
  fi
  echo "${spec}"
}

run_prep_inter4k() {
  if [[ ! -d "${INTER4K_RAW_DIR}" ]]; then
    echo "[Error] INTER4K_RAW_DIR does not exist: ${INTER4K_RAW_DIR}" >&2
    exit 1
  fi
  mkdir -p "${INTER4K_DIR}"

  local ff_sync_flag="-fps_mode passthrough"
  if ! ffmpeg -hide_banner -h long 2>&1 | grep -q -- "-fps_mode"; then
    ff_sync_flag="-vsync 0"
  fi

  echo "[Prep Inter4K] Transcoding official Train clips (1..800) from '${INTER4K_RAW_DIR}' -> '${INTER4K_DIR}' (${INTER4K_SCALE_WIDTH}x${INTER4K_SCALE_HEIGHT}, CRF 15, g=16, jobs=${PREP_JOBS})..."
  python - "${INTER4K_RAW_DIR}" <<'PY' | xargs -r -P "${PREP_JOBS}" -I {} bash -c '
    in="$1"
    out_dir="$2"
    sync_flag="$3"
    scale_w="$4"
    scale_h="$5"
    out="${out_dir}/$(basename "$in")"
    if [[ -f "$out" && -s "$out" ]]; then
      exit 0
    fi
    tmp="${out}.tmp.$$.mp4"
    ffmpeg -hide_banner -loglevel error -y -i "$in" \
      -vf "scale=${scale_w}:${scale_h}:flags=lanczos" ${sync_flag} \
      -c:v libx264 -preset fast -crf 15 -pix_fmt yuv420p -g 16 -an "$tmp"
    mv -f "$tmp" "$out"
  ' _ {} "${INTER4K_DIR}" "${ff_sync_flag}" "${INTER4K_SCALE_WIDTH}" "${INTER4K_SCALE_HEIGHT}"
import os, re, sys
root = os.path.abspath(sys.argv[1])
found = []
for cur, dirs, files in os.walk(root):
    dirs.sort()
    for fn in sorted(files):
        if not fn.lower().endswith(".mp4"):
            continue
        stem = os.path.splitext(fn)[0]
        m = re.fullmatch(r"(?:clip[_-]?)?0*(\d+)", stem, flags=re.IGNORECASE)
        if m and 1 <= int(m.group(1)) <= 800:
            found.append((int(m.group(1)), os.path.join(cur, fn)))
# Deduplicate by numeric ID in case raw folder contains multiple resolutions (prefer paths containing uhd/4k/60fps)
by_id = {}
for cid, fp in found:
    low = fp.replace("\\", "/").lower()
    score = 0 if ("60fps" in low and ("uhd" in low or "4k" in low)) else (1 if ("uhd" in low or "4k" in low) else 2)
    if cid not in by_id or score < by_id[cid][0]:
        by_id[cid] = (score, fp)
for cid in sorted(by_id.keys()):
    print(by_id[cid][1])
PY
  local cnt
  cnt="$(find "${INTER4K_DIR}" -maxdepth 1 -name '*.mp4' | wc -l)"
  echo "[Prep Inter4K] Done. Ready ${INTER4K_SCALE_WIDTH}x${INTER4K_SCALE_HEIGHT} Train MP4 files: ${cnt} in '${INTER4K_DIR}'."
}

ingest_one_dataset() {
  local ds="$1"
  local droot="$2"
  local strides="$3"
  local max_win="$4"
  local extra_flags="$5"
  local out_jsonl="${EXT_SCORES_DIR}/${ds}_scores.jsonl"

  if [[ ! -d "${droot}" ]]; then
    echo "[Ingest][Skip] Directory not found for '${ds}': ${droot}"
    return 0
  fi

  local run_id="${ds}_$(date +%s)_$$"
  local args=(
    --data_root "${droot}"
    --dataset_name "${ds}"
    --output_jsonl "${out_jsonl}"
    --sample_strides "${strides}"
    --max_windows_per_source "${max_win}"
    --max_frames "${MAX_FRAMES}"
    --flow_backend sea_raft
    --sea_raft_repo_dir "${SEA_RAFT_REPO_DIR}"
    --sea_raft_cfg "${SEA_RAFT_CFG}"
    --sea_raft_ckpt_path "${SEA_RAFT_CKPT}"
    --sea_raft_iters "${SEA_RAFT_ITERS}"
    --run_id "${run_id}"
  )
  if [[ "${ENABLE_BENCHMARK_DHASH}" == "1" ]]; then
    if [[ ! -d "${BENCHMARK_MANIFEST_DIR}" ]]; then
      echo "[Error] ENABLE_BENCHMARK_DHASH=1 but BENCHMARK_MANIFEST_DIR does not exist: ${BENCHMARK_MANIFEST_DIR}" >&2
      exit 1
    fi
    args+=(
      --benchmark_manifest_dir "${BENCHMARK_MANIFEST_DIR}"
      --benchmark_dhash_cache "${BENCHMARK_DHASH_CACHE}"
      --benchmark_dhash_workers "${BENCHMARK_DHASH_WORKERS}"
    )
    if [[ "${STRICT_BENCHMARK_INDEX}" == "1" ]]; then
      args+=(--strict_benchmark_index)
    fi
  fi
  if [[ "${RESUME}" == "1" ]]; then
    args+=(--resume)
  fi
  if [[ -n "${extra_flags}" ]]; then
    # shellcheck disable=SC2206
    args+=(${extra_flags})
  fi

  echo "[Ingest] Running '${ds}' from '${droot}' -> '${out_jsonl}' (GPUs=${NUM_GPUS}, strides=${strides}, resume=${RESUME}, dhash=${ENABLE_BENCHMARK_DHASH})..."
  INGEST_RUN_ID="${run_id}" "${DIST_LAUNCHER[@]}" \
    examples/wanvideo/vfi/data_curation/ingest_external_datasets.py \
    "${args[@]}"
}

run_ingest() {
  mkdir -p "${EXT_SCORES_DIR}"
  IFS=',' read -r -a ds_arr <<< "${DATASETS}"
  for raw_ds in "${ds_arr[@]}"; do
    local ds
    ds="$(echo "${raw_ds}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')"
    case "${ds}" in
      inter4k)
        ingest_one_dataset "inter4k" "${INTER4K_DIR}" "1,2,4" "4" ""
        ;;
      x4k1000fps_train|xtrain|x-train)
        ingest_one_dataset "x4k1000fps_train" "${XTRAIN_DIR}" "1" "1" ""
        ;;
      sportsslomo)
        # User decision: official Splits link is broken -> ingest full corpus (do NOT report SportsSloMo test metrics!)
        ingest_one_dataset "sportsslomo" "${SPORTSSLOMO_DIR}" "1,2,4" "${MAX_WINDOWS_PER_SOURCE}" "--min_fps_for_video 0.0"
        ;;
      adobe240fps)
        ingest_one_dataset "adobe240fps" "${ADOBE240_DIR}" "1,2,4" "${MAX_WINDOWS_PER_SOURCE}" "--min_fps_for_video 0.0"
        ;;
      *)
        echo "[Error] Unsupported dataset token in DATASETS: '${ds}'. Expected inter4k,x4k1000fps_train,sportsslomo,adobe240fps" >&2
        exit 1
        ;;
    esac
  done

  echo ""
  echo "================ External HFR Ingest Overview ================"
  python - "${EXT_SCORES_DIR}" <<'PY'
import glob, json, os, sys
from collections import Counter
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*_scores.jsonl"))):
    recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    bkt = Counter(r["motion_bucket"] for r in recs)
    st = Counter(r["sample_stride"] for r in recs)
    sharp = sum(r["sharpness"] for r in recs) / max(len(recs), 1)
    q = sum(r["vfi_quality_score"] for r in recs) / max(len(recs), 1)
    print(f"  {os.path.basename(p)}: N={len(recs):,} | sharp={sharp:.1f} | Q={q:.3f} | buckets={dict(bkt)} | strides={dict(st)}")
PY
}

run_merge() {
  if [[ ! -f "${OPENVID_SCORES}" ]]; then
    echo "[Error] Missing OpenVidHD base score table: ${OPENVID_SCORES}" >&2
    exit 1
  fi
  local score_list="${OPENVID_SCORES}"
  local ext_found=0
  for p in "${EXT_SCORES_DIR}"/*_scores.jsonl; do
    if [[ -f "${p}" && -s "${p}" ]]; then
      score_list="${score_list},${p}"
      ext_found=$((ext_found + 1))
    fi
  done
  if [[ -n "${SYNTH_SCORES}" && -f "${SYNTH_SCORES}" && -s "${SYNTH_SCORES}" ]]; then
    score_list="${score_list},${SYNTH_SCORES}"
  fi
  if [[ "${ext_found}" -eq 0 ]]; then
    echo "[Error] No non-empty external `*_scores.jsonl` found in '${EXT_SCORES_DIR}'. Run STAGE=ingest first." >&2
    exit 1
  fi

  local excl_args=()
  if [[ -f "${EXCLUDE_LIST}" ]]; then
    excl_args+=(--exclude_list "${EXCLUDE_LIST}")
  fi

  echo "[Merge] Building stratified multi-source manifests -> '${MANIFEST_OUT_DIR}'..."
  python examples/wanvideo/vfi/data_curation/build_curated_manifest.py \
    --score_jsonl "${score_list}" \
    --output_dir "${MANIFEST_OUT_DIR}" \
    --preset all \
    --max_windows_per_video "${MAX_WINDOWS_PER_VIDEO}" \
    --max_windows_per_video_hfr "${MAX_WINDOWS_PER_VIDEO_HFR}" \
    "${excl_args[@]}"

  echo ""
  cat "${MANIFEST_OUT_DIR}/curation_summary.md"

  if [[ "${ENABLE_VISUALIZE}" == "1" ]]; then
    local multi_base
    multi_base="$(build_multi_base_path)"
    python examples/wanvideo/vfi/data_curation/visualize_curation.py \
      --score_jsonl "${score_list}" \
      --curated_jsonl "${MANIFEST_OUT_DIR}/curated_main_100k.jsonl,${MANIFEST_OUT_DIR}/curated_ablation_50k.jsonl,${MANIFEST_OUT_DIR}/curated_anneal_20k.jsonl" \
      --audit_json "${MANIFEST_OUT_DIR}/curation_audit_report.json" \
      --output_dir "${VISUALS_OUT_DIR}" \
      --videos_dir "${multi_base}"
  fi
}

run_smoke() {
  local manifest="${1:-${MANIFEST_OUT_DIR}/curated_main_100k.jsonl}"
  if [[ ! -f "${manifest}" ]]; then
    echo "[Error] Manifest not found for smoke check: ${manifest}" >&2
    exit 1
  fi
  local multi_base
  multi_base="$(build_multi_base_path)"
  echo "[Smoke] Verifying OpenVidHDVFIDataset (5B spatial_divisor=32) on '${manifest}'"
  echo "        DATASET_BASE_PATH=${multi_base}"
  python - "${multi_base}" "${manifest}" <<'PY'
import sys
from collections import Counter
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
src_counts = Counter(ds._source_names[int(s)] for s in ds._source_ids)
print("Manifest per-source_dataset counts:", dict(sorted(src_counts.items())))

verified = set()
for i in range(len(ds)):
    sname = ds._source_names[int(ds._source_ids[i])]
    if sname in verified:
        continue
    item = ds[i]
    assert len(item["video"]) == 65, f"Expected 65 GT frames, got {len(item['video'])}"
    assert len(item["vfi_video"]) == 17, f"Expected 17 low-FPS keyframes, got {len(item['vfi_video'])}"
    w, h = item["video"][0].size
    assert (h, w) == (480, 832), f"Unexpected frame size {(h, w)}"
    print(
        f"  [OK] source={sname} | stride={int(ds._win_strides[i])} | "
        f"win=[{int(ds._win_starts[i])},{int(ds._win_ends[i])}] | path={item['video_path']}"
    )
    verified.add(sname)
    if len(verified) == len(src_counts):
        break
assert len(verified) == len(src_counts), f"Missing verified sources: {set(src_counts) - verified}"
print("[Smoke] All multi-source datasets decoded and verified successfully!")
PY
}

case "${STAGE}" in
  prep_inter4k)
    run_prep_inter4k
    ;;
  ingest)
    run_ingest
    ;;
  merge)
    run_merge
    ;;
  smoke)
    run_smoke "${MANIFEST_OUT_DIR}/curated_main_100k.jsonl"
    ;;
  all)
    run_ingest
    run_merge
    run_smoke "${MANIFEST_OUT_DIR}/curated_main_100k.jsonl"
    ;;
  *)
    echo "Unknown STAGE=${STAGE}. Choose from: prep_inter4k | ingest | merge | smoke | all" >&2
    exit 1
    ;;
esac
