# Wan2.1-T2V-1.3B 视频插帧 (4x VFI, 480p, 8× A100) 训练与推理指南

本目录基于 **Wan2.1-T2V-1.3B** 实现视频片段尺度的统一时空插帧（Video Frame Interpolation）：
- **训推分辨率（480p）**：默认 `height=480, width=832`（Wan2.1 原生 480p 分辨率，16 整除，潜在空间尺寸 `60×104`，65 帧对应 DiT 序列长度仅 `26,520` tokens）。
- **输入通道（36 通道）**：默认 `--vfi_channel_order latent_first`，按通道拼接为 `16` 通道带噪目标潜在表示 `latents` + `16` 通道时序对齐后的低帧率视频潜在表示 `z_cond`（17 帧经 VAE 编码为 $T=5$ 后，第 0 时间步不动、后 4 个时间步连续复制 4 份对齐至 $T=17$）+ `4` 通道关键帧相位掩码 `mask`（$t=0$ 为 `[1,1,1,1]`，$t \ge 1$ 为 `[0,0,0,1]`）。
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
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=/path/to/OpenVidHD/OpenVidHD.csv \
OUTPUT_PATH=./models/train/Wan2.1-VFI-1.3B_480p_full \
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

## 5. 单元测试与链路验证
```bash
python examples/wanvideo/vfi/test_vfi_pipeline.py
python examples/wanvideo/vfi/benchmark/test_vfi_benchmark.py
```
