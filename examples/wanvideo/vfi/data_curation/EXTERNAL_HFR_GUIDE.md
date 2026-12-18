# 外部高帧率（HFR）数据集接入与多源联合训练实操指南

> 本手册针对当前主线 **`Wan2.2-TI2V-5B`（100ch, 65 帧 GT $\leftrightarrow$ 17 帧输入, `480×832`, `vfi_stride=4`）**，提供从外部 HFR 数据下载/预处理、全 GT 帧向量化 dHash 防泄漏打分（支持 `torchrun` 8 卡无 NCCL 分片与断点续跑）、与 `OpenVidHD` 合并构建三档精选清单、DataLoader 10 秒冒烟检查到 8× A100 两阶段退火训练的一站式操作命令。
>
> 本文档默认路径已对齐你的服务器环境（全部支持环境变量覆盖）：
> - HFR 统一根目录：`HFR_ROOT=/DATA/cby/data/vfi_hfr`
> - SEA-RAFT 代码仓库：`SEA_RAFT_REPO_DIR=/DATA/cby/project/SEA-RAFT`
> - SEA-RAFT 权重（原生支持 `.safetensors`）：`SEA_RAFT_CKPT=/DATA/cby/utils/downloader/DownloadTool-master/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/model.safetensors`

---

## 1. 目标数据集选型与 65 帧兼容性总表

本仓库 4× VFI 强制要求单样本长度为 **`num_frames = 65`**（$16k+1$），若启用多步长 `sample_stride = s`，单段无硬切镜头需至少 $(65-1)\times s + 1$ 帧（`st=1/2/4/8` 分别需 `65 / 129 / 257 / 513` 帧）：

| 数据集 | `--dataset_name` | 官方规格（分辨率 / 采集帧率 / 单段长度） | 推荐步长 | 关键处理与注意事项 |
| :--- | :--- | :--- | :---: | :--- |
| **Inter4K**（首选） | `inter4k` | 1,000 条 MP4 / 4K 16:9 / 60fps / 300 帧（5s） | `1,2,4` | 入库器**默认仅放行官方 Train `1..800`**（隔离 `801..900` Val、`901..1000` Test）且自动屏蔽派生多分辨率副本；强烈建议先 $2\times$ 整数倍近无损缩放到 **1080p CRF-15 短 GOP** 再入库训练（兼顾速度与后续高分微调复用） |
| **X-TRAIN** (`X4K1000FPS`) | `x4k1000fps_train` | 4,408 个 PNG 目录 / `768×768` / 1000fps / 65 帧 | `1` | 官方仅 65 帧，仅 `st=1` 生效；务必**只放 `train/`**、勿混入 `val/` 或 `X-TEST`（黑名单已补全 `test01_`–`test15_`） |
| **SportsSloMo** | `sportsslomo` | 8,498 条预切 MP4 序列（源自 ~259 条 YouTube 240fps 慢放源视频） | `1,2,4` | ① **严禁运行官方 9 帧拆帧脚本**，直接扫描解压出的 `.mp4`；② 代码已默认 `--max_frames 0` 且对慢放容器默认 `min_fps_for_video=0.0`；③ **因官方 Splits 链接失效改用全量训练，使用该语料训练的模型不得在 SportsSloMo 上汇报评测指标** |
| **Adobe240fps**（替代 BVI-DVC） | `adobe240fps` | 133 条原始视频（~2.8 GB）/ 720p / 240fps / 数百–数千帧 | `1,2,4` | 原生兼容 `.mp4`/`.mov`/`.m4v`，体积小、手持大运动丰富，完美覆盖 `st=1,2,4` |
| **BVI-HFR**（120Hz 精品） | `bvi_hfr` | 22 条原始 8-bit `yuv420p` / `1920×1080` / 120fps / 10s（1,200 帧） | `1,2,4` | `STAGE=prep_bvi` 直接从 `Source_Sequences_120Hz.zip` 流式管道转短 GOP CRF-15 `.mp4`（**零 82GB 临时解压落盘**，自动兼容 zip 路径空格与大小整除校验） |
| **BVI-VFI**（120Hz 精品） | `bvi_vfi` | 36 条 1080p 120fps GT `.mp4` / 5s（600 帧，含 22 条 BVI-HFR + 14 条 UVG/LIVE-YT-HFR 等独有源） | `1,2,4` | ① `STAGE=prep_bvi` **默认按场景名自动剔除与 BVI-HFR 重合的 22 条序列**，保留完整 10s BVI-HFR + 仅约 14 条独有 BVI-VFI 序列，并重编码为短 GOP CRF-15 `.mp4`；② **训入后不得在 BVI-HFR / BVI-VFI / UVG 上汇报评测指标** |
| ~~原版 BVI-DVC~~ | ~~`bvi_dvc`~~ | 800 条 / 270p–4K / 24–120fps / **仅 64 帧** | — | **不参与 65 帧主训练**：官方严格截断为 64 帧，65 帧入库必为 0 产出（且 CLI 默认 Fail-Fast 报错）；切勿尾帧复制凑 65 帧 |

---

## 2. 服务器目录规划与数据下载 / 预处理

请按以下结构在 `/DATA/cby/data/vfi_hfr` 准备数据（**入库后请勿移动相对路径**，训练期 `DATASET_BASE_PATH` 会严格按 `source_dataset` 绑定对应目录）：

```text
/DATA/cby/data/vfi_hfr/
├── raw/
│   ├── inter4k_uhd/             # 下载解压的 Inter4K 原始 4K 60fps MP4 (1.mp4 ~ 1000.mp4)
│   ├── BVI-HFR/
│   │   └── Source_Sequences_120Hz.zip   # BVI-HFR 原始 1080p 120fps 8-bit YUV 压缩包 (无需手动解压!)
│   └── BVI-VFI/
│       └── bvi_vfi_1080p_120hz_gt.zip   # BVI-VFI 1080p 120fps GT MP4 压缩包 (无需手动解压!)
├── inter4k_1080p_train/         # STAGE=prep_inter4k 自动生成的 1..800.mp4 (1080p, CRF 15, g=16)
├── x4k1000fps_train/            # 仅 X-TRAIN 解压目录 (如 002/occ008.320/00000.png..00064.png)
├── sportsslomo/                 # SportsSloMo 原始长 .mp4 视频集合 (不拆 9 帧！)
├── adobe240fps/                 # Adobe240fps 原始 240fps 视频 (.mp4 / .mov / .m4v 均可直读)
├── bvi_hfr/                     # STAGE=prep_bvi 流式转码生成的 22 条 1080p 120fps MP4 (CRF 15, g=16)
└── bvi_vfi/                     # STAGE=prep_bvi 去重+转码生成的独有 BVI-VFI 1080p 120fps MP4 (CRF 15, g=16)
```

### 各库获取渠道与检查清单

1. **Inter4K**：
   - 官方仓库：`https://github.com/alexandrosstergiou/Inter4K`（下载 UHD 60fps 压缩包，约 15 GB），解压至 `/DATA/cby/data/vfi_hfr/raw/inter4k_uhd/`。
   - 执行预缩放脚本（仅转换官方训练集 `1..800.mp4` 至 `1920×1080` CRF 15 短 GOP，精确 $2\times$ 降采样，避免 4K 在线解码拖慢 8× A100 DataLoader 且支持后续高分微调复用；可通过 `INTER4K_SCALE_WIDTH` / `INTER4K_SCALE_HEIGHT` 自定义尺寸；若源目录含多个分辨率子目录会自动优先挑选 `60fps/UHD`）：
     ```bash
     STAGE=prep_inter4k bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
     ```
2. **X-TRAIN (`X4K1000FPS`)**：
   - 官方仓库：`https://github.com/JihyongOh/XVFI`（仅下载 `X-TRAIN`，勿下载/混入 `val` 和 `X-TEST`），解压至 `/DATA/cby/data/vfi_hfr/x4k1000fps_train/`。
   - 快速检查叶目录确实包含 65 张 PNG：`find /DATA/cby/data/vfi_hfr/x4k1000fps_train -name '*.png' | head -n 5`
3. **SportsSloMo（全量原视频）**：
   - 官方仓库：`https://github.com/neu-3dvi/SportsSloMo` 下载 `sportsslomo_video_seqs.zip` 原始长 `.mp4` 解压至 `/DATA/cby/data/vfi_hfr/sportsslomo/`。
   - **切勿执行官方 `extract_frames.py`**（9 帧目录会被 `< 65` 全部过滤）；无需手工切段，入库器会自动全片扫描（`--max_frames 0`）并按镜头切分，Stage-3 默认对 `hfr` 允许每视频最多 8 个非重叠窗口。
4. **Adobe240fps（替代 BVI-DVC）**：
   - 官方页面：`https://www.cs.ubc.ca/labs/imager/tr/2017/DeepVideoDeblurring/` 下载 `DeepVideoDeblurring_Dataset_Original_High_FPS_Videos.zip`（约 2.8 GB），解压至 `/DATA/cby/data/vfi_hfr/adobe240fps/`（`.m4v`/`.mov`/`.mp4` 均已原生支持）。
5. **BVI-HFR & BVI-VFI（1080p 120Hz 精品 HFR，自动流式转码与跨库去重）**：
   - 将下载好的 `Source_Sequences_120Hz.zip` 放在 `/DATA/cby/data/vfi_hfr/raw/BVI-HFR/`，`bvi_vfi_1080p_120hz_gt.zip` 放在 `/DATA/cby/data/vfi_hfr/raw/BVI-VFI/`（**无需手动解压，节省 ~82 GB 原始 YUV 磁盘空间**）。
   - 执行一次预处理阶段（[`prep_bvi_datasets.py`](prep_bvi_datasets.py) 会自动从 zip 管道直喂 `ffmpeg` 转短 GOP CRF-15 `yuv420p` `.mp4`，并默认从 `bvi_vfi` 自动剔除与 `bvi_hfr` 重合的 22 条场景，支持断点续跑；详细结果写入 `./outputs/vfi_curation/external_scores/prep_bvi_summary.json`）：
     ```bash
     STAGE=prep_bvi bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
     ```
   - 如仅新增这两个库且此前已入库了另外四个库，可直接增量跑：
     ```bash
     DATASETS="bvi_hfr,bvi_vfi" STAGE=ingest bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
     OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
     OPENVID_SCORES=./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl \
     STAGE=merge bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
     OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
     STAGE=smoke bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
     ```

---

## 3. 可选防泄漏检查（64-bit dHash 索引，默认关闭，按需开启）

`ingest_hfr_8xa100.sh` 中公开评测集 64-bit dHash 防泄漏校验现为**可选开关（默认 `ENABLE_BENCHMARK_DHASH=0`）**：
- 若已确认本地各 HFR 目录划分干净（不含 `X-TEST`/`SNU-FILM`/`DAVIS`/`OpenVidHD-Val`），可直接保持默认 `ENABLE_BENCHMARK_DHASH=0` 快速启动 8 卡入库；
- 若需严格防御跨库 YouTube 同源视频泄漏或发论文前做全量审计，传入 `ENABLE_BENCHMARK_DHASH=1` 开启即可（前提是 `./outputs/vfi_manifests/*.json` 已就绪）：
  ```bash
  ENABLE_BENCHMARK_DHASH=1 DATASETS="sportsslomo" STAGE=ingest \
    bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
  ```
- 开启后，入库器会对清单中**每个评测 clip 的全部 GT 帧**构建 64-bit 向量化 dHash 索引，已支持**跨清单路径去重、多线程并发解码（`BENCHMARK_DHASH_WORKERS=8`）与跨数据集持久化指纹缓存（默认 `./outputs/vfi_curation/external_scores/benchmark_dhash_cache.npz`）**，首次构建后后续库秒级复用：
  - 若 `--benchmark_manifest_dir` 路径写错或无有效清单，会直接报错中断；
  - 若个别评测 clip 媒体缺失或解码失败，**默认跳过该 clip 并打印清晰告警汇总**（详细失败列表写入 `*_ingest_summary.json`）；如需严格阻断，可加 `STRICT_BENCHMARK_INDEX=1`（或 `--strict_benchmark_index`）。

---

## 4. 一键 8× A100 入库、合并与冒烟验证（推荐）

[`scripts/ingest_hfr_8xa100.sh`](../scripts/ingest_hfr_8xa100.sh) 已内置你的全部 `/DATA/cby/...` 路径，默认使用 `torchrun --standalone --nproc_per_node=8` 无 NCCL 分片 + 断点续跑（`RESUME=1`）：

```bash
# Step 1) (仅需一次) 预处理 Inter4K 4K Train (1..800) 与 BVI-HFR / BVI-VFI 120Hz 压缩包 -> 短 GOP 1080p CRF15 MP4
STAGE=prep_inter4k bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
STAGE=prep_bvi bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh

# Step 2) 一键执行：8 卡打分入库 (ingest) -> HFR 样例可视化与 main_100k 指标对比 (compare) -> 合并 OpenVidHD 生成 manifests_with_hfr (merge) -> 10 秒 DataLoader 冒烟 (smoke)
# 注：只会处理本地已存在的 HFR 子目录，缺哪个库会自动提示跳过；若先下好了其中两三个库也能直接跑
OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
OPENVID_SCORES=./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl \
STAGE=all \
bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
```

> **分阶段/部分库运行示例**：
> - 只先跑某几个已下载好的库：`DATASETS="inter4k,adobe240fps" STAGE=ingest bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh`
> - **单独生成每组 HFR 样例可视化 + 与 `main_100k` 的 6D 指标可视化对比**（`< 30s`，产出单文件交互式 HTML 报告、4 张矢量 SVG 图表、跨库同屏对照图、分库分层采样图集及 2×2 动态 MP4 预览）：
>   ```bash
>   MAIN_100K_JSONL=./outputs/vfi_curation/manifests/curated_main_100k.jsonl \
>   OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
>   STAGE=compare bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
>   ```
>   产物默认输出至 `./outputs/vfi_curation/hfr_vs_main100k_viz/`：
>   - `dataset_comparison_report.html`（单文件自包含报告，含所有 SVG 与 Base64 样例图集，可直接下载到本地浏览器打开）；
>   - `01_overview_buckets_strides.svg` / `02_metric_boxplots_vs_main100k.svg` / `03_qvfi_decomposition_and_heatmap.svg` / `04_motion_physics_and_strides.svg`；
>   - `05_cross_dataset_showcase.png`（全库代表样例同屏横比）与 `samples/<dataset>_samples.png` + `samples/<dataset>_preview_2x2*.mp4`；
>   - `comparison_summary.md` & `comparison_diagnostics.json`。
>   （`COMPARE_EXPORT_VIDEOS` 为每库导出的 2×2 动态 MP4 个数，默认 `1`；传 `0` 关闭视频导出，传 `4` 即每库导出 4 个互不重复的 2×2 MP4 `_01.._04.mp4` = 16 条片段；单格分辨率由 `COMPARE_PREVIEW_TILE_SIZE` 控制，默认 `416x240` [可选 `832x480`]；调整静态样例行数可设 `COMPARE_SAMPLES_PER_DATASET=12`。）
> - **仅重跑样例图与 2×2 动态预览视频**（跳过指标重算与 SVG 生成，若已有指标图则自动原位刷新 HTML；可用 `COMPARE_SAMPLE_DATASETS` 指定只重跑某几个库）：
>   ```bash
>   COMPARE_EXPORT_VIDEOS=4 STAGE=compare_samples bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
>   # 或只重跑指定库：
>   COMPARE_SAMPLE_DATASETS="bvi_hfr,adobe240fps" COMPARE_EXPORT_VIDEOS=4 \
>   STAGE=compare_samples bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
>   ```
> - 仅重跑 Stage-3 合并与 HTML 可视化（`< 15s`，零视频重解码）：
>   ```bash
>   OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
>   OPENVID_SCORES=./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl \
>   STAGE=merge bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
>   ```
> - 仅用空闲 4 张卡入库：`CUDA_VISIBLE_DEVICES=4,5,6,7 NUM_GPUS=4 STAGE=ingest bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh`

---

## 5. 手动分步命令参考（需要微调超参时使用）

### 5.1 单库 8 卡断点入库（`ingest_external_datasets.py`）
```bash
SEA_RAFT_REPO=/DATA/cby/project/SEA-RAFT
SEA_RAFT_CKPT=/DATA/cby/utils/downloader/DownloadTool-master/MemorySlices/Tartan-C-T-TSKH-spring540x960-M/model.safetensors
OUT_DIR=./outputs/vfi_curation/external_scores
mkdir -p "${OUT_DIR}"

# 示例：8 卡扫描 SportsSloMo 全量原视频（自动全片扫描 + 慢放容器免误杀 + 断点续跑）
torchrun --standalone --nproc_per_node=8 \
  examples/wanvideo/vfi/data_curation/ingest_external_datasets.py \
  --data_root /DATA/cby/data/vfi_hfr/sportsslomo \
  --dataset_name sportsslomo \
  --output_jsonl "${OUT_DIR}/sportsslomo_scores.jsonl" \
  --sample_strides 1,2,4 \
  --max_windows_per_source 12 \
  --max_frames 0 \
  --benchmark_manifest_dir ./outputs/vfi_manifests \
  --flow_backend sea_raft \
  --sea_raft_repo_dir "${SEA_RAFT_REPO}" \
  --sea_raft_cfg config/eval/spring-M.json \
  --sea_raft_ckpt_path "${SEA_RAFT_CKPT}" \
  --sea_raft_iters 4 \
  --resume
```
入库完成后，同目录下会自动生成 `*_ingest_summary.json`，可直接查看：
- `benchmark_index_report`：每个评测清单实际索引的 clip 数、GT 帧数与跳过明细；
- `per_stride_stats`：各步长长度合格源数、候选窗数、dHash 拦截数、Stage-1 通过数、最终入选数；
- `gate_reject_counts`：各门控拒绝原因分布（如 `X-TRAIN` 在 1000fps 下有多少因 `trivial_static` 被过滤）。

### 5.2 合并 OpenVidHD 与多源 HFR 构建三档预设（`< 15s`）
**建议始终输出到独立目录 `manifests_with_hfr/`**，避免覆盖已有纯 OpenVidHD 基线清单：
```bash
ALL_SCORES="./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl"
ALL_SCORES="${ALL_SCORES},./outputs/vfi_curation/external_scores/inter4k_scores.jsonl"
ALL_SCORES="${ALL_SCORES},./outputs/vfi_curation/external_scores/x4k1000fps_train_scores.jsonl"
ALL_SCORES="${ALL_SCORES},./outputs/vfi_curation/external_scores/sportsslomo_scores.jsonl"
ALL_SCORES="${ALL_SCORES},./outputs/vfi_curation/external_scores/adobe240fps_scores.jsonl"
ALL_SCORES="${ALL_SCORES},./outputs/vfi_curation/external_scores/bvi_hfr_scores.jsonl"
ALL_SCORES="${ALL_SCORES},./outputs/vfi_curation/external_scores/bvi_vfi_scores.jsonl"

python examples/wanvideo/vfi/data_curation/build_curated_manifest.py \
  --score_jsonl "${ALL_SCORES}" \
  --output_dir ./outputs/vfi_curation/manifests_with_hfr \
  --preset all \
  --max_windows_per_video 2 \
  --max_windows_per_video_hfr 8 \
  --exclude_list ./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt

# 查看含按 source_dataset 精确统计表在内的审计摘要
cat ./outputs/vfi_curation/manifests_with_hfr/curation_summary.md
```

---

## 6. 启动 `Wan2.2-TI2V-5B`（100ch, `lr=6e-5`）多源训练与两阶段退火

多源映射规则：`DATASET_BASE_PATH`（或课程脚本的 `MULTI_BASE_PATH`）中的**每个 `key` 必须与入库时的 `--dataset_name` 完全一致**，且 `dir` 与 `--data_root` 一致。训练器启动时会严格校验所有 `source_dataset` 均已配置，运行期**绝不跨库回退读取同名文件**。

```bash
MULTI_BASE="openvidhd=/path/to/OpenVidHD/videos"
MULTI_BASE="${MULTI_BASE},inter4k=/DATA/cby/data/vfi_hfr/inter4k_1080p_train"
MULTI_BASE="${MULTI_BASE},x4k1000fps_train=/DATA/cby/data/vfi_hfr/x4k1000fps_train"
MULTI_BASE="${MULTI_BASE},sportsslomo=/DATA/cby/data/vfi_hfr/sportsslomo"
MULTI_BASE="${MULTI_BASE},adobe240fps=/DATA/cby/data/vfi_hfr/adobe240fps"
MULTI_BASE="${MULTI_BASE},bvi_hfr=/DATA/cby/data/vfi_hfr/bvi_hfr"
MULTI_BASE="${MULTI_BASE},bvi_vfi=/DATA/cby/data/vfi_hfr/bvi_vfi"

# 方式 A：使用 curate_openvidhd_8xa100.sh 一键执行 5B 两阶段课程退火 (Stage 1 main_100k -> Stage 2 anneal_20k)
MODE=curriculum \
BACKBONE=5b \
OFFLINE=1 \
VFI_COND_MODE=repeat \
STAGE1_LR=6e-5 \
STAGE2_LR=1e-5 \
STAGE1_STEPS=3125 \
STAGE2_STEPS=1250 \
MANIFEST_DIR=./outputs/vfi_curation/manifests_with_hfr \
MULTI_BASE_PATH="${MULTI_BASE}" \
OUTPUT_PATH=./models/train/Wan2.2-VFI-5B_main100k_hfr_lr6e5 \
STAGE2_OUTPUT_PATH=./models/train/Wan2.2-VFI-5B_anneal20k_hfr_lr1e5 \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh

# 方式 B：单独启动 Stage 1 (若想先跑主训练并观察评测曲线后再决定退火步数)
BACKBONE=5b \
OFFLINE=1 \
VFI_COND_MODE=repeat \
LEARNING_RATE=6e-5 \
DATASET_BASE_PATH="${MULTI_BASE}" \
DATASET_METADATA_PATH=./outputs/vfi_curation/manifests_with_hfr/curated_main_100k.jsonl \
EXCLUDE_VIDEOS_TXT=./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt \
MAX_TRAIN_STEPS=3125 \
SAVE_STEPS=4000 \
OUTPUT_PATH=./models/train/Wan2.2-VFI-5B_main100k_hfr_lr6e5 \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh
```
*(若后续 5B 三方法基线对照中 `pre_interp(rife)` 或 `framewise` 胜出，仅需替换 `VFI_COND_MODE` 并按需传入 `VFI_PRE_INTERP_MODE=rife VFI_RIFE_REPO_DIR=...`，数据清单与 `MULTI_BASE` 零改动复用。)*

---

## 7. 常见异常与快速排查

1. **入库报错 `produced 0 valid 65-frame windows`**：
   - 先看同级 `*_ingest_summary.json` 的 `source_counters` 与 `gate_reject_counts`：
     - `skipped_too_short` 占比高：多半是误传入了 64 帧原版 `BVI-DVC` 或 `SportsSloMo` 拆出的 9 帧目录；
     - `skipped_low_fps` 占比高：对自定义慢放 MP4 请加 `--min_fps_for_video 0.0`；
     - `trivial_static` 占比高：1000fps `X-TRAIN` 部分极慢段 4 帧几乎静止，被拒属正常现象。
2. **训练启动报错 `Multi-source base_path is missing root mapping(s)`**：
   - 检查 `DATASET_BASE_PATH` / `MULTI_BASE_PATH` 是否漏写了清单中某个 `source_dataset`（查看 `manifests_with_hfr/curation_summary.md` 的 `Per-source_dataset` 表核对精确键名）。
3. **训练日志偶尔打印 `Pinned window [w_start, w_end] exceeds decoded total_frames` 警告**：
   - 这是锁定窗口边界保护（防前移越界读取未审核帧），DataLoader 会自动重试下一条有效样本；若同一库大面积出现，说明训练期视频文件与入库时的文件版本不一致（例如替换过转码文件但未重跑入库）。
