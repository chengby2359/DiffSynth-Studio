# Video Frame Interpolation (VFI) Research & Engineering Guide

## 1. 总体目标（North Star Goal）

本工作区的核心目标是研究并构建**生成效果更好、推理速度更快**的生成式视频插帧（Video Frame Interpolation, VFI）模型：
- **更好（Higher Quality）**：追求更高的像素与感知重建保真度、复杂大运动下的物理合理轨迹、严格的时序连贯性，消除运动重影（ghosting）、结构崩坏与帧间闪烁。
- **更快（Faster Inference）**：持续降低端到端推理时延与计算/显存开销，精确定位并优化 Encoder、DiT 去噪主干与 Decoder 各阶段性能瓶颈。

**重要原则**：当前仓库中已实现的模型结构、通道数量与拼接顺序、时序对齐策略、掩码编码形式、分辨率、基模选择及训练策略，均属于**阶段性基线/探索方案而非不可违背的硬性契约**。在后续跨对话协作中，应基于实验现象与性能数据大胆质疑、改进或替换现有设计。

---

## 2. 跨对话上下文交接协议（Context Handoff Protocol）

为保证跨对话协作及本地 $\leftrightarrow$ 服务器双端迭代时的上下文连续性，采用 **`AGENTS.md`（稳定总纲）+ `examples/wanvideo/vfi/STATE.md`（动态演进看板）+ `examples/wanvideo/vfi/README.md`（当前运行手册）** 的三层单一事实来源（SSOT）机制：

1. **任务开始前（必读）**：凡涉及 VFI 方案讨论、架构修改、代码开发、Debug 或实验结果分析，第一步必须先读取 `examples/wanvideo/vfi/STATE.md`，对齐**当前代码实际采用的设计快照、核心模块路径、历史决策依据、实验指标台账及待探索问题**。
2. **任务推进后（必写）**：当落地了新模型/训练/加速方案、调整了默认超参或收到新的训推评测数据后，主动同步更新 `examples/wanvideo/vfi/STATE.md`；若命令行参数、启动脚本或输出目录规范发生变化，同步更新 `examples/wanvideo/vfi/README.md`，避免文档与代码漂移。

---

## 3. 开发与运行环境规范（Environments & Verification）

- **本地开发与验证环境（Windows）**：
  - 本地已配置好包含 PyTorch（支持 CUDA）与完整依赖的 `diffsynth-studio` Conda 环境，Python 解释器路径：
    `D:\Software\Miniforge3\envs\diffsynth-studio\python.exe`
  - 默认终端为 Windows PowerShell 5.1，串联多条命令时使用 `;`（勿使用 `&&`）。
  - 修改模型组件、张量构造、数据集或 Pipeline 逻辑后，优先在本地通过 `D:\Software\Miniforge3\envs\diffsynth-studio\python.exe` 运行单元测试（如 `examples/wanvideo/vfi/test_vfi_pipeline.py`）或最小张量/梯度验证脚本，确保前向/反向传播与数值行为正确。
- **远端大规模训推环境（8× A100 Linux 服务器）**：
  - 用于大规模视频数据集（如 OpenVidHD）多卡分布式训练、验证集 8 卡并行批量推理评测以及稳态 GPU 推理时延基准测试，本地与服务器通过 Git 分支同步代码与 `STATE.md`。

---

## 4. 实验设计与评测准则（Research & Evaluation Standards）

- **质量与效率双维度评估**：任何新方案（条件注入改进、时序对齐优化、损失函数设计、采样步数压缩/蒸馏、注意力或 VAE 加速等）均需同时评估：
  1. **生成质量**：定量指标（PSNR、SSIM 等）与定性视觉对比（`vfi/` vs `input_low/` vs `gt/`）。
  2. **推理效率**：CUDA 同步计时的端到端时延（`e2e_s`）及分阶段耗时占比（`encoder_s`、`dit_s`、`dit_per_step_s`、`decoder_s`）与显存占用。
- **可对比与可归因**：推进迭代时保持对照实验变量清晰，及时将各版本 Checkpoint 的配置差异、评测指标与失败/成功结论归档至 `examples/wanvideo/vfi/STATE.md`。
