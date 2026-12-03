# Wan2.1-T2V-1.3B 视频插帧 (4x VFI, 480p, 8× A100) 训练与推理指南

本目录基于 **Wan2.1-T2V-1.3B** 实现视频片段尺度的统一时空插帧（Video Frame Interpolation）：
- **训推分辨率（480p）**：默认 `height=480, width=832`（Wan2.1 原生 480p 分辨率，16 整除，潜在空间尺寸 `60×104`，65 帧对应 DiT 序列长度仅 `26,520` tokens）。
- **三种条件注入模式（`--vfi_cond_mode`）与 36/32 通道支持**：
  - `repeat`（默认基线）：17 帧经 3D VAE 编码为 `T=5` 后，第 0 时间步不动、后 4 个时间步 `repeat_interleave(4)` 复制对齐至 `T=17`。
  - `pre_interp`（方法 1：预插帧 + 3D VAE 编码，免复制）：17 帧先在像素/张量空间预插帧至 65 帧（`--vfi_pre_interp_mode {linear,nearest,zero,rife}`，默认 `linear`），再经 3D VAE 直接编码为 `T=17` 拼接。
  - `framewise`（方法 2：并行逐帧 VAE 编码，免复制）：对 17 帧关键帧沿 Batch 分块独立做 `T=1` VAE 编码（支持 `tiled` 高分模式并自动释放缓存），直接产出 `T=17` 拼接。
  - **通道配置**：默认 **36 通道**（`16` 通道带噪 `latents` + `16` 通道 `z_cond` + `4` 通道相位掩码 `mask`）；支持 `--no_vfi_mask`（或脚本环境变量 `VFI_USE_MASK=0`）切换为 **32 通道无掩码模式**（`16 + 16`）。训练时自动写入 `<output_path>/vfi_model_config.json`，`infer` 与 `benchmark` 默认以 `auto` 自动识别匹配。
- **输出通道（16 通道）**：Flow Matching 速度场预测，解码还原 65 帧连续视频。
- **固定文本特征预缓存**：训练默认启用固定插帧 Prompt 特征缓存，8 卡启动时仅由 Rank 0 计算一次 `(1, 512, 4096)` 的 `UMT5-XXL` 文本特征并落盘至 `<output_path>/fixed_prompt_context.pt`，随后全部 8 张 A100 直接加载 4MB 缓存特征而**完全无需加载约 9.5GB 的 UMT5 模型**；推理时亦自动检测并复用同目录下的 `fixed_prompt_context.pt`。

---

## 1. 默认优化的固定插帧 Prompt

在 `diffsynth/models/wan_video_vfi.py` 中定义了针对 Wan2.1 `UMT5-XXL` 预训练语料分布优化的默认插帧提示词 `DEFAULT_VFI_FIXED_PROMPT`：

> *"A high-quality video sequence featuring smooth, seamless, and continuous motion from start to finish. All movements follow a natural, physically accurate, and stable trajectory with uniform temporal pacing. Subjects and backgrounds maintain strict structural integrity, crisp edges, sharp fine textures, and consistent lighting across every frame with high temporal coherence."*

---

## 2. 在 8 卡 A100 服务器上启动训练

> 所有启动脚本（`scripts/` 与 `benchmark/scripts/`）已内置默认环境变量：
> - `DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/DATA/dgg/models}"`（支持外部传参覆盖）
> - 在 Conda 环境中自动 `export CUDA_HOME="${CONDA_PREFIX}"`

### 方式 A：`dit` 全量微调（推荐，DeepSpeed ZeRO-2，8× A100 单卡显存约 12–15 GB）
```bash
# 1) 基线模式 (repeat: 17f 3D VAE -> repeat_interleave 对齐, 36ch)
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=/path/to/OpenVidHD/OpenVidHD.csv \
OUTPUT_PATH=./models/train/Wan2.1-VFI-1.3B_480p_full_repeat \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

# 2) 方法 1：像素预插帧 (17->65) + 3D VAE 直接拼接（VFI_PRE_INTERP_MODE 可选 linear / nearest / zero / rife）
VFI_COND_MODE=pre_interp \
VFI_PRE_INTERP_MODE=linear \
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=/path/to/OpenVidHD/OpenVidHD.csv \
OUTPUT_PATH=./models/train/Wan2.1-VFI-1.3B_480p_full_preinterp_linear \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

# （可选 RIFE 光流预插帧：附加 VFI_PRE_INTERP_MODE=rife VFI_RIFE_REPO_DIR=/path/to/Practical-RIFE）
# （可选无掩码 32 通道模式：附加 VFI_USE_MASK=0）

# 3) 方法 2：17 帧并行逐帧 VAE 编码直接拼接 (framewise)
VFI_COND_MODE=framewise \
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=/path/to/OpenVidHD/OpenVidHD.csv \
OUTPUT_PATH=./models/train/Wan2.1-VFI-1.3B_480p_full_framewise \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh
```

### 方式 B：LoRA + 36 通道 `patch_embedding` 联合微调（8× A100 DDP）
```bash
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=/path/to/OpenVidHD/OpenVidHD.csv \
OUTPUT_PATH=./models/train/Wan2.1-VFI-1.3B_480p_lora \
bash examples/wanvideo/vfi/scripts/train_lora_480p_8xa100.sh
```

---

## 3. 480p 推理与定量评测（支持单视频 / 文件夹 8 卡并行）

`infer_vfi.py` 与启动脚本同时支持**单个视频文件**与**整个视频文件夹（递归扫描）**：
- 当传入**文件夹**时，`infer_vfi_480p.sh` / `eval_gt_480p_8xa100.sh` 自动通过 `torchrun --nproc_per_node=8` 将视频均匀分配到 8 张 A100 上并行推理；当传入**单个视频**时，自动使用单卡直接运行。
- **分目录保存对比视频并附带 Checkpoint 步数标签 `<ckpt_tag>`**（例如加载 `step-2000.safetensors` 时 `<ckpt_tag>` 为 `step-2000`；`vfi`、`input_low`、`gt` 分别存放在 `<output_dir>` 下的独立子文件夹中，多个步数的 checkpoint 可直接输出至同一 `<output_dir>` 对比）：
  - **插帧结果子目录 `vfi/`**：`<output_dir>/vfi/<stem>_vfi_<ckpt_tag>.mp4`
  - **低帧率输入子目录 `input_low/`**：`<output_dir>/input_low/<stem>_input_low.mp4`
  - **高帧率真值子目录 `gt/`**（`MODE=gt` / `--gt_video` 模式下生成）：`<output_dir>/gt/<stem>_gt.mp4`
  - **同屏拼接与指标子目录**：开启 `--save_side_by_side` 时输出至 `<output_dir>/compare/<stem>_compare_<ckpt_tag>.mp4`；GT 模式下单视频指标输出至 `<output_dir>/metrics/<stem>_metrics_<ckpt_tag>.json`，全局汇总指标输出至 `<output_dir>/summary_metrics_<ckpt_tag>.json`。

### 启动脚本一：低帧率单视频或文件夹插帧（`infer_vfi_480p.sh`）
- 默认处理完整视频（长视频自动按 17 帧窗口滑窗拼接）；若开启 `FIRST_CLIP_ONLY=1`（或 `--first_clip_only`），则仅处理每个视频的首个片段（**low-fps 前 17 帧 / GT 前 65 帧**），并**自动开启 CUDA 同步推理时延统计**，输出端到端（`e2e_s`）、编码器（`encoder_s`）、去噪主干（`dit_s` / `dit_per_step_s`）与解码器（`decoder_s`）的逐样本及全局稳态均值（保存至 `<output_dir>/latency_summary_<ckpt_tag>.json`；单视频测速可加 `WARMUP_RUNS=1` 预热）。

```bash
# 1) 推理整个文件夹（自动 8 卡并行；加 FIRST_CLIP_ONLY=1 仅处理每个低帧率视频的前 17 帧）
FIRST_CLIP_ONLY=1 \
INPUT_PATH=/path/to/low_fps_folder \
DIT_CKPT=./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
OUTPUT_DIR=./outputs/vfi_folder_480p \
bash examples/wanvideo/vfi/scripts/infer_vfi_480p.sh

# 2) 推理单个完整低帧率视频（自动单卡运行，可附加 --save_side_by_side 导出同屏拼接对比视频）
INPUT_PATH=/path/to/demo_low.mp4 \
DIT_CKPT=./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
OUTPUT_DIR=./outputs/vfi_single_480p \
bash examples/wanvideo/vfi/scripts/infer_vfi_480p.sh --save_side_by_side
```

### 启动脚本二：高帧率 GT 单视频或文件夹抽帧评测（`eval_gt_480p_8xa100.sh`）
```bash
# 对验证集文件夹执行 8 卡并行抽帧重建（默认 FIRST_CLIP_ONLY=1 仅取前 65 帧；设 FIRST_CLIP_ONLY=0 可评测完整长视频）
GT_PATH=/path/to/openvidhd_val_folder \
DIT_CKPT=./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
OUTPUT_DIR=./outputs/eval_480p \
bash examples/wanvideo/vfi/scripts/eval_gt_480p_8xa100.sh --save_side_by_side
```

---

## 4. 公开数据集标准化评测框架（`benchmark/`，支持双协议与 100% 纯离线）

面向科研论文横向对比与模型迭代归因，在 `examples/wanvideo/vfi/benchmark/` 下提供了**生成与评分完全解耦**的公开基准套件（数据集下载与外部方法部署详见 [`benchmark/DATASETS_AND_BASELINES.md`](benchmark/DATASETS_AND_BASELINES.md)，全部质量/时序/分布/效率指标的定义与解读详见 [`benchmark/METRICS_GUIDE.md`](benchmark/METRICS_GUIDE.md)）：

- **支持数据集**：`DAVIS-Seq`（65f/33f/Entire）、`SNU-FILM-Entire`（$4\times/8\times/16\times$）、`SNU-FILM 4-Splits`（Easy/Medium/Hard/Extreme）、`X-Test / X4K1000FPS`（33f $4\times/8\times/16\times$）、`OpenVidHD-Val`（源隔离验证集）及任意帧文件夹（`VFITex`、`DAVIS-7`）。
- **双空间分辨率协议**：同时支持 `resize_crop_480p`（统一等比中心裁剪至 `480×832` 或 `448×832`）与 `native_pad`（保持原始 720p/1080p/4K 分辨率填充推理后逆裁剪还原，自动搭配 `--tiled`）。
- **四维离线评测指标**：严格分离 `interpolated`（纯插值帧主指标）与 `keyframes`（关键帧重建保真），涵盖 `PSNR`、`SSIM`、`LPIPS (Alex/VGG)`、`FloLPIPS`（内置零 `cupy` 依赖纯 PyTorch PWC-Net）、`FID`、`FVD (Full & 16f)`、`Boundary Jump Ratio` 以及稳态 `E2E / Stage Latency / NFE / TFLOPs / Peak VRAM`。
- **内置基线与外部 SOTA 适配器**：原生支持 `wan_vfi`、`wan_vae_oracle`、`wan_fun_inp`（`PAI/Wan2.1-Fun-1.3B-InP`）、`linear/nearest`，并在 `benchmark/adapters/` 提供 `RIFE`、`GIMM-VFI`、`BiM-VFI`、`EDEN`、`LDF-VFI`、`LDMVFI` 标准适配器。

```bash
# 1) (联网机器执行一次) 预下载打包离线评测模型权重 (LPIPS / FID / FloLPIPS / FVD)
python examples/wanvideo/vfi/benchmark/prepare_metric_weights.py --download --metric_weights_dir ./vfi_metric_weights

# 2) 从服务器数据集目录生成确定性 Manifest JSON 清单 (零原图拷贝)
python examples/wanvideo/vfi/benchmark/prepare_manifests.py davis-seq \
  --data_root /data/vfi_benchmarks/DAVIS --output_dir ./outputs/vfi_manifests --split val --clip_lengths 65,33 --interp_factors 4,8

# 3) 在 8× A100 纯离线节点一键执行双协议 (resize_crop_480p + native_pad) 生成、多维评分与 Markdown/CSV/LaTeX 排行榜导出
MANIFEST_JSON=./outputs/vfi_manifests/davis_val_full_65f_4x.json \
METRIC_WEIGHTS_DIR=/path/to/vfi_metric_weights \
VAE_PATH=/path/to/Wan2.1_VAE.safetensors \
DIT_CKPT=./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
bash examples/wanvideo/vfi/benchmark/scripts/run_tier1_suite_8xa100.sh

# 4) 后续增量评测单个新 checkpoint（如不同 step 或新模型结构）并自动合并到同一个排行榜
DIT_CKPT=models/train/Wan2.1-VFI-1.3B_480p_full_112620/step-1000.safetensors \
METHOD_TAG=wan_vfi_112620_step1000 \
bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh
```

---

## 5. 科研级训练数据精选、多源高帧率接入与物理合成（`data_curation/`）

针对原始 `OpenVidHD` 随机抽取 65 帧存在的跨镜头硬切、3:2 重复卡顿帧、匀速镜头平移低信息增益及 24fps 快门模糊问题，`examples/wanvideo/vfi/data_curation/` 提供完整的离线数据量化与精选流水线（推荐搭配离线 [`princeton-vl/SEA-RAFT`](https://github.com/princeton-vl/SEA-RAFT) `spring-S/M` `iters=4` 极速光流后端）：

```bash
# 1) Pilot：抽样 5,000 条视频打分并导出 2k 精选集与同池 2k 随机对照集
MODE=pilot \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
METADATA_CSV=/path/to/OpenVidHD/OpenVidHD.csv \
SEA_RAFT_REPO_DIR=/path/to/SEA-RAFT \
SEA_RAFT_CKPT=/path/to/Tartan-C-T-TSKH-spring540x960-M.pth \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh

# 2) 全量 OpenVidHD 单遍流式打分（支持中断续跑）+ 一键导出三档标准预设 (ablation_50k / main_100k / anneal_20k)
# 多卡默认使用 `torchrun --standalone` 自动分配空闲端口（不会与同机 29500 端口训练冲突）；若同机已有训练占卡，可指定空闲卡如 `CUDA_VISIBLE_DEVICES=4,5,6,7 NUM_GPUS=4`（`NUM_GPUS=1` 自动走单卡 `python`）
MODE=full \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
METADATA_CSV=/path/to/OpenVidHD/OpenVidHD.csv \
SEA_RAFT_REPO_DIR=/path/to/SEA-RAFT \
SEA_RAFT_CKPT=/path/to/Tartan-C-T-TSKH-spring540x960-M.pth \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh

# 3) (可选) 接入开源高帧率库 (X-TRAIN / BVI-DVC / SportsSloMo / Inter4K) 与合成 2.5D 视差遮挡序列
python examples/wanvideo/vfi/data_curation/ingest_external_datasets.py \
  --data_root /data/X4K1000FPS/train --dataset_name x4k1000fps_train \
  --output_jsonl ./outputs/vfi_curation/x4k_scores.jsonl \
  --benchmark_manifest_dir ./outputs/vfi_manifests \
  --flow_backend sea_raft --sea_raft_repo_dir /path/to/SEA-RAFT --sea_raft_ckpt_path /path/to/spring-M.pth

MODE=synth SYNTH_CLIPS=5000 IMAGES_DIR=/path/to/clean_4k_photos \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh

# 合并多源分数表重生成三档预设 (<15s，无需重跑视频解码，训练时通过 key=dir 多源映射直接读取)：
# DATASET_BASE_PATH="openvidhd=/path/to/OpenVidHD/videos,x4k1000fps_train=/data/X4K1000FPS/train,synth_parallax=./outputs/vfi_curation/synth_parallax"

# 4) 启动两阶段课程训练：Stage 1 (main_100k, lr=1e-5) -> Stage 2 (anneal_20k 高锐度高难退火, lr=2e-6)
MODE=curriculum \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh
```

**Pilot 断点续跑与停顿定位**

- 结束旧作业后，保留原 `pilot_5000/scores/` 目录，以相同的卡数、采样参数和数据路径重跑原命令。各 rank 会跳过自己 `processed_videos_rank*.txt` 中的路径。这里也包含解码失败或无合格窗口的视频，产出窗口数以 `window_scores.jsonl` 为准。
- `NUM_WORKERS` 默认每卡 6 个。使用独立 worker 时，`DECODE_TIMEOUT_SEC`（默认 15）从分发视频起覆盖解码和完整 RGB 回传。worker 启动单独限时 60 秒，启动失败会使打分报错退出。`NUM_WORKERS=0` 为进程内调试模式。
- 每个活跃 rank 打印 PID 和首次进入的阶段。同一阶段停留超过 30 秒后会定期打印 `[StillWaiting]`。`decode_wait` 表示等待进程池产出，`stage1` 表示收到视频、正在提取候选窗口，`flow` 表示光流打分，`write_results` 表示写分数或处理记录。进度条在每条处理记录刷新到文件后增加。解码或传输超时的文件名、阶段和 worker PID 可在 `decode_errors_rank*.jsonl` 查到。
- Linux 上若同一阶段持续等待，可在另一终端执行 `kill -USR1 <活跃打分 rank 的 PID>`，在作业日志中查看该 rank 各 Python 线程的栈。完成后检查 `[Done] Merged`、`manifests/curation_audit_report.json` 及新增解码错误数量。

---

## 6. 单元测试与链路验证
```bash
python examples/wanvideo/vfi/test_vfi_pipeline.py
python examples/wanvideo/vfi/benchmark/test_vfi_benchmark.py
python examples/wanvideo/vfi/data_curation/test_data_curation.py
python examples/wanvideo/vfi/data_curation/test_decode_pool.py
```
