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

- 移除原草稿中的负向词（`"jitter"`, `"ghosting"`），避免 T5 正向交叉注意力引入伪影词激活（负向词已归入 `DEFAULT_VFI_NEGATIVE_PROMPT` 供可选 CFG 使用）；
- 将 `"volumetric lighting"`（特指丁达尔光束）替换为 `"consistent lighting"`，避免对常规场景引入雾化光效偏置；
- 可通过 `--fixed_prompt "..."` 自定义任意文本，或加 `--use_dataset_caption` 切换回读取数据集逐视频描述。

---

## 2. 在 8 卡 A100 服务器上启动训练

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

## 3. 480p 推理与定量评测

推理默认采用 `--spatial_mode resize_crop --height 480 --width 832`，与训练分辨率严格对齐，并自动复用 checkpoint 同目录下的 `fixed_prompt_context.pt` 免加载 UMT5：

### 模式一：输入低帧率视频进行 4× 插帧（支持长视频分段滑窗 `--chunk_low_frames 17`）
```bash
# 加载全量训练权重
python examples/wanvideo/vfi/infer_vfi.py \
  --input_video /path/to/low_fps_input.mp4 \
  --dit_checkpoint ./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
  --output_path ./outputs/interpolated_480p.mp4

# 加载 LoRA + patch_embedding 权重
python examples/wanvideo/vfi/infer_vfi.py \
  --input_video /path/to/low_fps_input.mp4 \
  --lora_checkpoint ./models/train/Wan2.1-VFI-1.3B_480p_lora/step-2000.safetensors \
  --output_path ./outputs/interpolated_480p_lora.mp4
```

### 模式二：输入高帧率 GT 视频抽帧重建并统计 PSNR / SSIM
```bash
python examples/wanvideo/vfi/infer_vfi.py \
  --gt_video /path/to/openvidhd_val.mp4 \
  --num_gt_frames 65 \
  --dit_checkpoint ./models/train/Wan2.1-VFI-1.3B_480p_full/step-2000.safetensors \
  --output_path ./outputs/val_reconstructed_480p.mp4 \
  --metrics_output ./outputs/val_metrics_480p.json
```

---

## 4. 单元测试与链路验证
```bash
python examples/wanvideo/vfi/test_vfi_pipeline.py
```
