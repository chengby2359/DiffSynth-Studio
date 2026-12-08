# VFI 研究进展与状态看板（STATE）

> 本文档记录视频插帧（VFI）项目的**当前活跃方案快照、演进记录、实验指标/时延台账与下一步优化方向**。所有模型结构与训推设定均为面向“更好、更快 VFI 模型”的阶段性探索方案，随实验迭代持续演进。

---

## 1. 当前活跃方案快照（Active Baseline v1 — 待持续迭代优化）

### 1.1 模型与条件注入设计（Baseline v1 与多模式消融架构）
- **基模与通道扩展（支持 `Wan2.1-T2V-1.3B` 36/32ch 与 `Wan2.2-TI2V-5B` 100/96ch）**：
  - **`Wan2.1-T2V-1.3B` 36 通道默认模式（`vfi_use_mask=True`）**：将 DiT 输入卷积 `patch_embedding` 从 `16` 通道扩展为 `36` 通道（`[latents_noisy(16), z_cond(16), mask(4)]`），注册 `model_hash = "ea08c104f85e252bd022a7701d9d84d5"`，配套 `Wan2.1_VAE`（`z_dim=16`, `upsampling_factor=8`, 空间整除粒度 `16`）。
  - **`Wan2.1-T2V-1.3B` 32 通道无掩码模式（`--no_vfi_mask` / `vfi_use_mask=False`）**：仅拼接 `[latents_noisy(16), z_cond(16)]`，注册 `model_hash = "f827244a60bce15ae10736f8a9a555b2"`。
  - **`Wan2.2-TI2V-5B` 100 通道含掩码模式（`vfi_use_mask=True`）**：将 5B DiT 输入卷积 `patch_embedding` 从 `48` 通道扩展为 `100` 通道（`[latents_noisy(48), z_cond(48), mask(4)]`，`require_vae_embedding=True`, `fuse_vae_embedding_in_latents=False`），输出 `48` 通道，注册 `model_hash = "e1152dffccb2a7a3872ef0d01f3fc8d5"`；配套 `Wan2.2_VAE`（`WanVideoVAE38`, $4\times 16\times 16$ 压缩，`z_dim=48`, `upsampling_factor=16`, 空间整除粒度 `32`，480p 65 帧潜在空间 `30×52`、DiT token 序列长度仅 `6,630`）。
  - **`Wan2.2-TI2V-5B` 96 通道无掩码模式（`--no_vfi_mask` / `vfi_use_mask=False`）**：仅拼接 `[latents_noisy(48), z_cond(48)]`，注册 `model_hash = "0a1f4a8aab4574e0ec37f3383dac4157"`。
  - 上述所有通道模式下新增通道权重均采用零初始化以保证第 0 步与基础模型完全等价；`resolve_vfi_cond_config` 自动按 Checkpoint `patch_embedding` 通道数匹配 `Wan2.1_VAE` / `Wan2.2_VAE`、空间整除粒度（`16` vs `32`）并强校验 `pipe.vae.z_dim`。
- **三种条件注入模式（`--vfi_cond_mode`）**：
  1. **`repeat`（Baseline v1 默认）**：17 帧低帧率视频经 3D VAE 编码为 `T_low=5`；`align_low_fps_latents` 保留第 `0` 个时间步不动，将第 `1..4` 个时间步沿时间维 `repeat_interleave(4)` 复制 4 份对齐至 `T=17`。
  2. **`pre_interp`（方法 1：像素空间预插帧 + 3D VAE 编码，免复制）**：17 帧先在像素/张量空间预插帧至 65 帧，再经 Wan 3D VAE 一次性编码为 `(B, 16, 17, h, w)` 直接拼接（与 GT 潜在表征完全同构，编码结束后自动 `clear_cache()`）；支持四种预插帧算子 `--vfi_pre_interp_mode`：`linear`（默认，GPU 向量化线性混合）、`nearest`（最近邻保持，零双影对照）、`zero`（关键帧原值保留、中间帧填零）、`rife`（冻结轻量光流 `Practical-RIFE` 批量预插帧）。
  3. **`framewise`（方法 2：17 帧并行逐帧 VAE 编码，免复制）**：通过 `encode_vfi_keyframes_framewise` 对 17 帧关键帧独立做单帧（`T=1`）VAE 编码（非 tiled 模式下沿 Batch 维分块并行计算，tiled 模式下支持逐帧分块编码，并在退出时显式 `clear_cache()` 释放 `_enc_feat_map` 显存），直接产出 `(B, 16, 17, h, w)` 纯净关键帧锚点并拼接。
- **训推配置防错同步（`vfi_model_config.json`）**：`train_vfi.py` 在训练启动时将 `in_dim / vfi_cond_mode / vfi_pre_interp_mode / vfi_use_mask / vfi_channel_order` 写入 `<output_path>/vfi_model_config.json`；`infer_vfi.py` 与 `benchmark/run_benchmark_infer.py` 默认以 `auto` 自动解析同级配置与 Checkpoint 通道数，防止跨方案评测错配。
- **时序与空间设定**：
  - **帧率倍率与窗口**：当前采用 `vfi_stride=4`（单片段 65 帧高帧率 GT $\leftrightarrow$ `[::4]` 抽帧 17 帧低帧率输入，满足 Wan 3D VAE 的 `4n + 1` 即 `16k + 1` 帧对齐）。
  - **关键帧相位掩码（`build_vfi_phase_mask`，36ch 模式启用）**：形状 `(B, 4, T, h, w)`，`t=0` 为 `[1, 1, 1, 1]`，`t>=1` 为 `[0, 0, 0, 1]`。
  - **默认分辨率**：`480p`（`height=480, width=832`，VAE 潜在空间 `60×104`，65 帧对应 DiT token 序列长度 `26,520`，默认关闭 VAE tiling `tiled=False`）。

### 1.2 训练、推理与评测基建
- **固定文本特征预缓存**：训练默认使用固定插帧提示词 `DEFAULT_VFI_FIXED_PROMPT`；8 卡启动时仅由 Rank 0 计算一次 `(1, 512, 4096)` 的 `UMT5-XXL` 特征并落盘至 `<output_path>/fixed_prompt_context.pt`，随后全部进程跳过加载约 9.5GB 的 UMT5 模型；推理自动检测并复用同目录下的缓存文件。
- **训练模式**：
  - `Full` 全量微调：DeepSpeed ZeRO-2，`trainable_models="dit"`。
  - `LoRA` 微调：DDP，`lora_base_model="dit"`，**额外解冻 36 通道 `patch_embedding` 全参数**，并在保存与加载 LoRA Checkpoint 时同步包含 `patch_embedding.` 权重。
- **多卡推理、分目录导出与分阶段时延剖析**：
  - 支持单视频与文件夹递归扫描（`torchrun` 8 卡均匀分片并行）。
  - 结果按 `vfi/`、`input_low/`、`gt/`、`compare/`、`metrics/` 分独立子目录保存，文件名携带 `<ckpt_tag>`（如 `step-2000`），便于同一输出目录下横向对比不同训练步数或方案。
  - 支持 `--first_clip_only`（low-fps 仅取前 17 帧 / GT 仅取前 65 帧），并内置 CUDA 同步推理测速，统计端到端（`e2e_s`）、VAE 编码（`encoder_s`）、DiT 去噪（`dit_s` / `dit_per_step_s`）与 VAE 解码（`decoder_s`）耗时（输出 `latency_summary_<ckpt_tag>.json`）。

### 1.3 核心代码模块索引

| 模块路径 | 当前职责 |
| :--- | :--- |
| `diffsynth/models/wan_video_vfi.py` | 三种条件构造（`repeat` / `pre_interp` [`linear`/`nearest`/`zero`/`rife`] / 并行分块 `framewise`）、4ch 相位掩码、DiT `16->36/32` & `48->100/96` 通道扩展、`vfi_model_config.json` 与本地离线模型自动解析、VAE 通道一致性校验、固定 Prompt 缓存读写 |
| `diffsynth/models/wan_video_dit.py` | `WanModel.forward` 支持当 `y is not None and require_vae_embedding` 时沿通道拼接条件 `y` |
| `diffsynth/configs/model_configs.py` | 注册 `Wan2.1-VFI-1.3B`（36/32ch）与 `Wan2.2-VFI-TI2V-5B`（100/96ch）模型配置与 `model_hash` |
| `diffsynth/pipelines/wan_video.py` | `WanVideoUnit_VFIShapeInitializer`、`WanVideoUnit_VFIEmbedder`（支持三种 `vfi_cond_mode` 与 36/32ch）及 `timing_stats` 分阶段 CUDA 同步计时 |
| `examples/wanvideo/vfi/dataset.py` | `OpenVidHDVFIDataset`（480p 中心裁剪缩放、窗口锁定 `[start_frame, end_frame]` 与多步长 `sample_stride`、多源 `video`/`frame_dir` 混合加载、防泄漏黑名单校验、8 卡 CoW 紧凑数组优化；主路径 `decord` + `video_io` passthrough 顺序解码回退） |
| `examples/wanvideo/vfi/video_io.py` | 零 PyTorch/DiffSynth 依赖的统一视频解码模块（自动探测 FFmpeg `-fps_mode passthrough` [>=5.1] / `-vsync 0` [<5.1] 禁用 `image2pipe` CFR 补帧、安全 FPS 回退、顺序索引读取、原生码流重复帧诊断），供 train / infer / eval / benchmark / data_curation 共用 |
| `examples/wanvideo/vfi/train_vfi.py` | `WanVFITrainingModule`、Rank-0 Prompt 预缓存、离线优先本地资产解析（`resolve_wan_vfi_model_configs` + `VAE z_dim` 校验）、步数/Epoch 截断自检（`summarize_vfi_step_budget`）、`--exclude_videos_txt` 防泄漏、`--use_manifest_weights` 加权采样、Full / LoRA 训练入口 |
| `examples/wanvideo/vfi/data_curation/` | **科研级 VFI 数据量化、精选、多源接入与物理合成套件**（六维指标 + 离线安全 `SEA-RAFT`/`PWC-Net` 算子、全量 OpenVidHD 单遍流式打分与 Pilot 小样本验证、三档嵌套预设 `50k/100k/20k` 导出、开源 HFR 多步长接入与 64-bit dHash 去重、2.5D 多层视差遮挡合成器、零依赖可视化审计套件 `visualize_curation.py` 及 `test_data_curation.py` 单元测试） |
| `examples/wanvideo/vfi/data_curation/DATA_CURATION_GUIDE.md` | **数据精选系统详细技术文档与论文参考手册**（四阶段漏斗、六维数学公式、多源接入与 2.5D 合成、Schema/输出目录、8× A100 工程架构、Pilot 实测基准与后续调优方向） |
| `examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh` | 8× A100 一键数据 Pilot 试跑、全量 `SEA-RAFT` 扫描、三档预设构建及两阶段课程退火训练（`main_100k -> anneal_20k`）启动脚本 |
| `examples/wanvideo/vfi/infer_vfi.py` | 单视频/文件夹多卡并行推理、长视频滑窗、`--first_clip_only`、PSNR/SSIM 评测与分阶段时延统计 |
| `examples/wanvideo/vfi/scripts/` | 8× A100 Full/LoRA 训练启动脚本（`train_full_480p_8xa100.sh` 支持 `BACKBONE=1.3b|5b`）、5B 三方法一键基线对比编排脚本（`run_baseline_selection_8xa100.sh`）、推理与 GT 评测脚本（`infer_vfi_480p.sh`、`eval_gt_480p_8xa100.sh`） |
| `examples/wanvideo/vfi/test_vfi_pipeline.py` | 自包含单元测试套件（对齐/掩码、`model_hash`、零初始化等价性、Full/LoRA 梯度更新、数据集、评测与时延汇总） |
| `examples/wanvideo/vfi/benchmark/` | **公开数据集标准评测框架**（支持 `DAVIS-Seq` / `SNU-FILM` / `X-Test` / `OpenVidHD-Val`、`resize_crop_480p` & `native_pad` 双空间协议、100% 纯离线 `PSNR/SSIM/LPIPS/FloLPIPS/FID/FVD/JumpRatio` 多维指标、`Wan-VAE Oracle` / `Wan-Fun-InP` 及 `RIFE` / `GIMM-VFI` / `BiM-VFI` / `EDEN` / `LDF-VFI` / `LDMVFI` 适配器、独立单/多方法对比预览渲染 `render_previews.py`、Markdown/CSV/LaTeX 排行榜导出） |
| `examples/wanvideo/vfi/benchmark/DATASETS_AND_BASELINES.md` | 公开测试集下载与目录结构规范、离线评测模型权重打包流程及 6 大开源对比方法接入指南 |
| `examples/wanvideo/vfi/benchmark/METRICS_GUIDE.md` | 评测指标详解手册（像素/结构、LPIPS/FloLPIPS、FID/FVD、JumpRatio、稳态效率与配对胜率的定义及诊断对照表） |
| `examples/wanvideo/vfi/benchmark/test_vfi_benchmark.py` | 公开基准评测框架端到端单元测试套件（LPIPS `.eval()` 确定性、双空间协议、Manifest 解析、递归调度器、纯 PyTorch FloLPIPS、离线闭环与排行榜导出） |

---

## 2. 方案演进记录（Iteration Log）

- **2026-11-25 — Baseline v1 初始方案搭建**：完成基于 `Wan2.1-T2V-1.3B` 的 36 通道条件拼接（16ch noisy latent + 16ch aligned low-fps latent + 4ch phase mask）模型扩展、Pipeline 单元、OpenVidHD 数据集加载与 Full/LoRA 训练推理代码。
- **2026-11-26 — 480p 训推适配与固定 Prompt 缓存**：训推默认分辨率切换至 `480×832` 以提升 8× A100 吞吐效率；新增 Rank-0 预缓存 `fixed_prompt_context.pt`，消除训练期 8 卡重复加载 9.5GB UMT5 的显存开销。
- **2026-11-26 (`886fa42`) — 默认通道顺序调整为 `latent_first`**：将 `y` 拼接顺序默认由 `mask_first` 调整为 `latent_first`（即 `[z_cond(16), mask(4)]`，总输入 `[latents(16), z_cond(16), mask(4)]`）。
- **2026-11-26 ~ 2026-11-30 (`9a47f24` ~ `dfa2993`) — 评测与推理剖析体系完善**：支持文件夹递归扫描 8 卡并行推理、`vfi/`+`input_low/`+`gt/` 分目录带 `<ckpt_tag>` 归档、`--first_clip_only` 首片段快速评测，以及 E2E / Encoder / DiT / Decoder 分阶段 CUDA 同步时延统计。
- **2026-12-01 — 公开数据集标准评测框架（`benchmark/`）落地**：完成对 `LDMVFI`、`SpeedVFI`、`ArbInterp`、`RDVFI`、`LDF-VFI` 等代表性论文与代码的系统对齐；修复 `diffsynth/models/lpips.py` 推理态 `Dropout` 未关闭隐患；搭建支持 `resize_crop_480p` 与 `native_pad` 双协议、100% 纯离线执行、插值帧/关键帧严格分离统计的序列级与帧对级公开基准框架，并接入同底座基线与 `RIFE` / `GIMM-VFI` / `BiM-VFI` / `EDEN` / `LDF-VFI` / `LDMVFI` 六大外部开源对比适配器。
- **2026-12-01 — 免特征复制条件注入对比方案（`pre_interp` & `framewise` + 36/32 通道支持）落地**：打通 `Pipeline`、`train_vfi.py`、`infer_vfi.py`、`benchmark/run_benchmark_infer.py` 及 8× A100 脚本的三种条件注入对照体系：（1）17→65 像素空间预插帧（内置 `linear`/`nearest`/`zero`/`rife`）后经 3D VAE 编码直接拼接；（2）17 帧沿 Batch 并行分块单帧 VAE 编码（含 `tiled` 兼容与 `_enc_feat_map` 显存清理）直接拼接；（3）支持 `--no_vfi_mask` 切换 32 通道无掩码架构及 `vfi_model_config.json` 训推自动匹配。
- **2026-12-02 — 科研级数据质量量化、OpenVidHD 多级精选与多源/合成数据 Pipeline（`data_curation/`）落地**：针对随机采样 65 帧存在的镜头切变、3:2 重复帧、匀速刚性平移低增益与 24fps 快门模糊四大瓶颈，构建完整数据工程体系：（1）建立含硬门控（硬切/重复帧/免 OCR 台标字幕黑边）与软排序（Sobel 锐度、模糊比、仿射相机流剥离前景残差 `flow_residual_p95`、拉格朗日轨迹非线性加速度 `flow_nonlinearity`、线性插值信息增益）的六维量化指标，集成离线安全 `SEA-RAFT`（`iters=4` 极速高精度 + 原生 Mixture-of-Laplace 遮挡不确定性热力图）；（2）实现 8× A100 单遍融合流式扫描 `score_openvidhd.py`（支持断点续跑、`>=48fps` 自动挖掘 `stride=2` 及 `--max_source_videos` 2 分钟 Pilot 测试）与三档预设构建器 `build_curated_manifest.py`（严格嵌套 `ablation_50k ⊂ main_100k` + 零 Easy 高锐度 `anneal_20k` + 分桶香农熵审计）；（3）提供开源高帧率库接入器 `ingest_external_datasets.py`（`X-TRAIN`/`BVI-DVC`/`SportsSloMo`/`Inter4K` 多步长扩展 + 64-bit dHash 防泄漏）与 2.5D 多层视差遮挡合成器 `synthesize_parallax_vfi.py`，并升级 `OpenVidHDVFIDataset` 支持窗口锁定与多源 `video`/`frame_dir` 混合训练。
- **2026-12-03 — RIFE v4.25/v4.26 适配加固 & 对比预览视频增强落地**：修复 `rife_adapter.py` 与 `VFI_RIFEPreInterpolator` 在 Practical-RIFE v4.25/v4.26 上的 128 整除 padding、外部任意目录 `train_log` 动态绑定、PyTorch 2.6+ `torch.load` 及非 `cuda:0` 设备隔离；为 `ExternalVFIAdapter`（`base_adapter.py`）补齐 `--save_preview_videos` / `--preview_fps`，并新增独立离线预览工具 `examples/wanvideo/vfi/benchmark/render_previews.py`（支持从已有 `predictions/` 补建单方法三联屏或多方法横排/网格带标签同屏对比视频）。
- **2026-12-03 — `Wan2.2-TI2V-5B`（100ch/96ch）VFI 与 `wan2.2_vae_oracle` 上界锚点支持落地**：在 `model_configs.py` 注册 100ch（`e1152dffccb2a7a3872ef0d01f3fc8d5`）与 96ch（`0a1f4a8aab4574e0ec37f3383dac4157`）`Wan2.2-TI2V-5B` 模型哈希；泛化 `wan_video_vfi.py`、`infer_vfi.py`、`train_vfi.py`、`dataset.py`、`run_benchmark_infer.py` 及 `eval_ckpt_8xa100.sh`，实现 16/48 潜通道自动识别、`Wan2.2_VAE`（`WanVideoVAE38`）离线自动匹配与错配拦截、动态空间整除粒度（`32` vs `16`），并在评测脚本中支持评测 96/100ch Checkpoint 时自动补跑 `wan2.2_vae_oracle` 同步合入统一排行榜。
- **2026-12-04 — `data_curation/` 8× A100 打分卡死根因修复、Pilot 5,000 跑通与分布标定/Stage-1 提速落地**：针对断点和重跑阶段主进程在 `0/122` 无输出卡死问题，（1）重构 `_video_decode_worker.py` 为 `FaultTolerantVideoDecodePool`（Pre-CUDA `posix_spawn` + `AF_UNIX` 域套接字、无 `pickle` 有界二进制 IPC、`cv2.setNumThreads(1)`、优先 `vr.next()` 顺序解码及关闭缺文件 `os.walk` 回退）；（2）在 `score_openvidhd.py` 新增合成片段 GPU 自检、`_StageWatchdog` 心跳/卡顿检测、`faulthandler`（含 `SIGUSR1`）及断点 `funnel_rankXX.json` 累计合并；（3）经 8× A100 实机看门狗堆栈定位 `quality_metrics.py` 1 通道 FP32 Sobel `F.conv2d` 触发 A100 cuDNN 内核死锁，已替换为无 cuDNN 依赖切片算子 `_sobel_3x3_valid`，并将直方图改为分块零原子比较；（4）8× A100 顺利跑通 Pilot 5,000（4,975 视频产出 4,072 干净窗口，导出 `custom_2000` 使 Hard+Ext 由 32.9% 升至 55.5%、前景流残差 +45.2%），新增零依赖可视化套件 `visualize_curation.py`，并依据 Pilot `diagnostics.json` 实测分布将 `s_sharp` 标定至 `[20, 100]`、`s_occ` 标定至 `max(occ/0.04, unc/0.20)`、`s_blur` 标定至 `[0.90, 1.00]`、`min_sharpness=15.0`、`--max_windows_per_video=4`、`DECODE_TIMEOUT_SEC=60`，同时完成 `extract_stage1_candidates_on_device` 视频级预计算与早退提速，并在 `build_curated_manifest.py` 新增 `--recompute_composite_score`。
- **2026-12-04 — 8 卡推理长视频 NCCL Watchdog 超时中断与断点续跑加固**：针对 8 卡并行推理长视频（及 `--skip_existing` 续跑）时先完成/跳过的 Rank 在 `dist.all_gather_object()` 上等待慢 Rank 超过 480s 触发 `ProcessGroupNCCL` 心跳看门狗报错的问题，（1）将 `infer_vfi.py`、`benchmark/run_benchmark_infer.py`、`benchmark/evaluate_benchmark.py` 的纯 CPU 元数据分布式通信由 `nccl` 切换为 `gloo`（12h 超时），消除 NCCL 看门狗误杀与 GPU 通信绑定；（2）默认设置 `IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1` 避免 `imageio-ffmpeg` 在 Linux CUDA 多线程进程中通过 `preexec_fn=os.setpgrp` 触发 `fork()` 死锁隐患；（3）将 `save_video_silent` 改为同目录临时文件原子替换（`os.replace`）防止中断残留损坏 MP4；（4）完善 `is_video_task_complete` 对 `vfi`/`input_low`/`gt`/`compare`/`metrics` 的全产物校验，并在 `--skip_existing` 下优先按待处理任务均匀分片、空闲 Rank 免加载大模型；（5）补齐各 Rank 开始/分块（含已耗时与 ETA）/保存阶段的实时日志（`flush=True`）。
- **2026-12-07 — `wan2.2_vae_oracle` 体检全面过关、锁定 `Wan2.2-TI2V-5B` 基模路线 & 5B 离线训推加固**：（1）在 `davis_val_480p_65f_4x` 上 `wan2.2_vae_oracle`（$4\times 16\times 16$, 48ch）实测取得 `PSNR(inter)=29.56`、`LPIPS=0.0584`（领先 Wan2.1 VAE `17.9%`）、`FloLPIPS=0.0659`（领先 `14.7%`）、`FVD(16f)=35.40`（领先 `10.1%`）、`PSNR(key)=30.93`（领先 `+1.28 dB`）且编解码 `E2E=5.335s` 与 Wan2.1 VAE (`5.281s`) 持平，叠加 480p 65f DiT 序列长度缩短 4× (`6,630` vs `26,520`)，**正式决策跳过 1.3B 重复对比、直接锁定 `Wan2.2-TI2V-5B`（100ch）作为统一底座**；（2）重构 `train_vfi.py` 资产解析为离线优先本地绑定的 `resolve_wan_vfi_model_configs` / `resolve_wan_vfi_tokenizer_config`（彻底避免纯离线节点将 `Wan2.2_VAE.pth` 误重定向至缺失的 `Wan-Series-Converted-Safetensors`），补充加载后 `VAE z_dim` 强校验与 `summarize_vfi_step_budget` 步数/Epoch 截断自检；（3）升级 `train_full_480p_8xa100.sh` 原生支持 `BACKBONE=5b|1.3b` 与防 Epoch 截断，并新增一键 5B 三方法对照编排脚本 `run_baseline_selection_8xa100.sh`（基于 `curated_ablation_50k.jsonl`，8× A100-80GB 串行各训 `MAX_TRAIN_STEPS=2000` 更新步 = `step-8000.safetensors` / `1.28 epochs`，自动评测 `DAVIS-480p` `4k & 8k` + `SNU-FILM/X-Test` `8k`）。
- **2026-12-07 — 修复推理/评测/回退训练读视频产生重复帧的 FFmpeg `image2pipe` CFR 补帧根因（统一 `video_io.py`）**：定位到推理产物 `input_low/` 部分视频出现重复帧的根因为 `imageio.get_reader(video_path)` 底层调用 `ffmpeg ... -f image2pipe -` 时未禁用 CFR 帧率同步（`image2pipe` 非 VFR muxer，FFmpeg 默认开启 `-fps_mode cfr` 按 `tbr` 与容器 `t=0` 补帧，导致 VFR、`tbr > avg_fps`、音画起始时间偏移 `start > 0`、MKV/WebM `1k tbn` 及丢包视频在解码阶段被插入大量重复帧），且与训练端 `decord` 1:1 原始帧解码口径不一致，同时 `dataset.py` 的 `imageio` 回退还存在 `get_data(fid)` 按 `fid / fps` seek 漂移及 `meta["fps"] == 0` 缺陷。新增零 PyTorch/DiffSynth 依赖的 `examples/wanvideo/vfi/video_io.py`（自动缓存探测 FFmpeg `>=5.1` 的 `-fps_mode passthrough` 或 `<5.1` 的 `-vsync 0`、安全 FPS 兜底、顺序索引读取及原生码流重复帧告警），统一接入 `infer_vfi.py`、`dataset.py`（回退路径）、`benchmark/manifest_schema.py`、`benchmark/prepare_manifests.py` 及 `data_curation/`，并在 `test_vfi_pipeline.py` 新增 VFR 与音画偏移 MP4 回归测试（三大单测套件全绿）。
- **2026-12-08 — 全量修复代码审查 9 项缺陷（4 P1 + 5 P2）及 3 处关联隐患**：（1）**最终权重权威落盘与解析（P1-1 / P1-2）**：`train_vfi.py` 消除早停与 `ModelLogger.on_training_end` 重复存盘并原子写入 `<output_path>/final_checkpoint.json`（含 `completed_updates` / `logger_micro_steps`），修正 `summarize_vfi_step_budget` 轮末残余梯度累积刷新计算（50k/8卡/ga=4/2000 updates 精确落点 `step-7998`）；`run_baseline_selection_8xa100.sh` 改为按 `final_checkpoint.json` 跳过训练与解析 `final` 评测（必评权重缺失默认 `exit 1`）；`curate_openvidhd_8xa100.sh` 课程训练 Stage-2 改为强制读取 Stage-1 `final_checkpoint.json`（根治此前加载 1/4 进度 `step-24000` 的问题）；（2）**评测 `--skip_existing` Fail-Fast 配置守卫（P1-3）**：`manifest_schema.py`、`run_benchmark_infer.py` 与 `base_adapter.py` 在推理前校验 `infer_config`（权重路径+文件指纹、步数/CFG/种子、空间协议、manifest hash 等，并向下兼容旧 `run_meta.json`），配置变化或孤立预测缺元数据时直接报错拦截，且推理启动前先写入 `status="running"` 元数据；（3）**FloLPIPS PWC-Net 对齐上游 `sniklaus/pytorch-pwc`（P1-4）**：删除 `_PWCDecoder.forward` 中多余的 `+ ten_upflow` 残差叠加，并在 `_pwc_backwarp` 补齐全 1 通道 `(tenMask > 0.999)` 边界有效性掩码（历史 `davis_val_480p_65f_4x` 排行榜的 FloLPIPS 需在 8×A100 上复用已有 `predictions/` PNG 重算回填）；（4）**5 项 P2 修复**：`infer_vfi.py` 关闭 `--skip_existing` 主动重跑时同步刷新 `input_low` 与 `gt`；`ingest_external_datasets.py` 补齐 `source_video_path + gt_frame_indices` 视频型验证集（OpenVidHD-Val）64-bit dHash 去重及单 clip 异常隔离；`quality_metrics.py` 修正 `flolpips_pwc` 权重键名并改用 `load_compatible_state_dict`；修复 `WanModel.forward` 中 `patchify` 5D 张量解包与展平以对齐 `model_fn_wan_video`；`video_io.py` 将 `probe_video_min_frames_passthrough` 的 reader 初始化纳入异常处理防止坏视频中断清单构建。本地三大单测套件（`test_vfi_pipeline.py` 11 项、`test_vfi_benchmark.py` 12 项、`test_data_curation.py` 7 项）全部通过。

---

## 3. 质量与速度实验台账（Quality & Speed Leaderboard）

> 每次在 8× A100 完成训练评测或测速后在此表追加记录（主指标默认统计纯插值帧 `interpolated`，支持 `resize_crop_480p` 与 `native_pad` 双协议；注：2026-12-08 前记录的历史 `FloLPIPS` 数值系 PWC-Net 前向修复前产出，需在服务器复用已有 `predictions/` 重跑 `evaluate_benchmark.py` 回填最新数值）：

| 日期 | 基准 & 协议 | 方案版本 / 对比方法 | 训练模式 & 步数 | PSNR(inter)↑ / SSIM↑ | LPIPS↓ / FloLPIPS↓ | FID↓ / FVD↓ | 时延 E2E (`Enc`/`DiT`/`Dec`) & 显存 | 视觉现象与分析结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-01 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `linear` | 无参数下界锚点 | `20.61` / `0.5491` | `0.1888` / `0.2398` | `43.71` / `725.52` (`16f: 667.10`) | `0.454s` (`7.0ms/f`, NFE=0) / `0.00 GiB` | 像素线性混合基准，`JumpRatio=0.926`，`PSNR(key)=100.00` |
| 2026-12-01 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vae_oracle` | 免训练上界诊断 | `29.69` / `0.8397` | `0.0711` / `0.0773` | `10.58` / `23.63` (`16f: 39.36`) | `5.281s` (`81.2ms/f`, NFE=0) / `4.45 GiB` | Wan2.1 3D VAE 物理重建天花板与耗时硬下限，`JumpRatio=1.011`，`PSNR(key)=29.65` |
| 2026-12-01 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `gimm_vfi` (RAFT) | 外部开源 SOTA (NeurIPS'24) | `25.47` / `0.7757` | `0.1413` / `0.2049` | `42.43` / `291.39` (`16f: 185.41`) | `8.180s` (`125.9ms/f`, NFE=16) / `3.76 GiB` | 光流/隐式运动像素对齐强（PSNR/SSIM 领先），但大运动下 FID/FVD/FloLPIPS 明显弱于生成式模型，`WinRate=87.5% (14W/2L)` |
| 2026-12-03 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `rife` (Practical-RIFE) | 外部轻量光流 SOTA | `23.99` / `0.7227` | `0.0875` / `0.1341` | `21.11` / `217.78` (`16f: 181.44`) | `1.398s` (`21.5ms/f`, NFE=48) / `0.48 GiB` | 单帧与运动感知极强（LPIPS 逼近 `wan_vae_oracle`），速度比 `wan_vfi` 快 48×、`WinRate=100% (16W/0L)`；但 65f 长程 `FVD(full)` 明显落后于 `wan_vfi`（217.78 vs 118.52），`JumpRatio=0.995` |
| 2026-12-01 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vfi_112620_step10000` (Baseline v1) | Full ZeRO-2 / `step-10000` | `22.45` / `0.6441` | `0.1552` / `0.1952` | `34.44` / `164.90` (`16f: 203.00`) | `67.691s` (`1041.4ms/f`, NFE=50) / `6.97 GiB` | 10k 步起 FloLPIPS/FID/FVD(full) 即优于 `gimm_vfi`，`PSNR(key)=26.43`，`JumpRatio=1.022` |
| 2026-12-03 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vfi_112620_step16000` (Baseline v1) | Full ZeRO-2 / `step-16000` | `23.01` / `0.6666` | `0.1427` / `0.1801` | `29.94` / `130.63` (`16f: 178.66`) | `102.457s*` (`1576.3ms/f`, NFE=50) / `6.97 GiB` | `PSNR(key)=26.97`，`JumpRatio=1.001`，`WinRate=81.2% (13W/3L)`；`*E2E` 疑受同机 GPU 争抢污染（正常稳态约 `67.7s`） |
| 2026-12-01 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vfi_112620_step20000` (Baseline v1) | Full ZeRO-2 / `step-20000` | `23.02` / `0.6634` | `0.1429` / `0.1815` | `28.80` / `150.59` (`16f: 175.10`) | `67.710s` (`1041.7ms/f`, NFE=50) / `6.97 GiB` | 指标全线上升，`PSNR(key)=27.31` 趋近平台，`JumpRatio=1.008` |
| 2026-12-01 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vfi_112620_step28000` (Baseline v1) | Full ZeRO-2 / `step-28000` | `23.15` / `0.6694` | `0.1379` / `0.1770` | `30.55` / `138.60` (`16f: 163.24`) | `67.695s` (`1041.5ms/f`, NFE=50) / `6.97 GiB` | LPIPS (`0.1379`) 正式反超 `gimm_vfi` (`0.1413`)，`WinRate=93.8% (15W/1L)` |
| 2026-12-01 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vfi_112620_step30000` (Baseline v1) | Full ZeRO-2 / `step-30000` | `23.29` / `0.6774` | `0.1339` / `0.1720` | `30.17` / `118.52` (`16f: 161.44`) | `67.642s` (`1040.7ms/f`, NFE=50) / `6.97 GiB` | 仍未收敛饱和；`FVD(full)` 领先 `rife` 45.6%、领先 `gimm_vfi` 59.3%，`JumpRatio=1.000`；短板为 `PSNR/LPIPS/FloLPIPS/FID` 落后 `rife`、`PSNR(key)=27.41` 距 VAE 上限差 `2.24 dB`，且 50 步 DiT 占时约 92% |
| 2026-12-03 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vfi_120120_step10000` (Baseline v1 LoRA) | LoRA r64 + `patch_embedding` / `step-10000` | `22.00` / `0.6201` | `0.1691` / `0.2072` | `38.17` / `203.64` (`16f: 265.22`) | `146.917s*` (`2260.3ms/f`, NFE=50) / `6.99 GiB` | 同步数全面落后 Full（`PSNR(key)=23.85` 低 `2.58 dB`），`WinRate=62.5% (10W/6L)`；`*E2E` 受同机争抢污染 |
| 2026-12-03 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan_vfi_120120_step16000` (Baseline v1 LoRA) | LoRA r64 + `patch_embedding` / `step-16000` | `22.21` / `0.6314` | `0.1663` / `0.2048` | `37.15` / `189.58` (`16f: 249.36`) | `102.384s*` (`1575.1ms/f`, NFE=50) / `6.99 GiB` | 相比 Full@16k 差距进一步扩大（PSNR `-0.80 dB`、LPIPS `+0.0236`、FVD `+59.0`、`PSNR(key)=24.34` 低 `2.63 dB`）；因 VFI 需重构 36ch→16ch 通路，低秩瓶颈+冻结 `head/modulation` 容量天花板过低，**结论：1.3B 底座正式路线弃用 LoRA，全面采用 Full ZeRO-2** |
| 2026-12-07 | `davis_val_480p_65f_4x` (16 clips) / `resize_crop_480p` | `wan2.2_vae_oracle` (`Wan2.2_VAE`) | 免训练上界诊断 ($4\times 16\times 16$, 48ch) | `29.56` / `0.8381` | **`0.0584`** / **`0.0659`** | `10.89` / `29.48` (`16f: 35.40`) | `5.335s` (`82.1ms/f`, NFE=0) / `6.02 GiB` | **体检大胜**：LPIPS 降 `17.9%`、FloLPIPS 降 `14.7%`、FVD(16f) 降 `10.1%`、`PSNR(key)=30.93` (+1.28 dB)、`JumpRatio=1.004`、`WinRate=100%`，编解码耗时与 Wan2.1 VAE 基本持平，**直接锁定 5B 基模路线** |
| 待回填 | `davis_val_480p_65f_4x` + `SNU-FILM/X-Test` / `resize_crop_480p` | `wan2.2_5b_abl50k_repeat` (`Wan2.2-TI2V-5B`, 100ch, `repeat`) | Full ZeRO-2 / `ablation_50k`, `2000` updates (`step-8000`) | *待评测* | *待评测* | *待评测* | *待测速* | 5B 100ch（`6,630` tokens）在 `ablation_50k` 上的 `repeat` 基线锚点（评 `step-4000` & `step-8000`） |
| 待回填 | `davis_val_480p_65f_4x` + `SNU-FILM/X-Test` / `resize_crop_480p` | `wan2.2_5b_abl50k_preinterp_rife` (`Wan2.2-TI2V-5B`, 100ch, `pre_interp(rife)`) | Full ZeRO-2 / `ablation_50k`, `2000` updates (`step-8000`) | *待评测* | *待评测* | *待评测* | *待测速* | 对比冻结 Practical-RIFE 预插帧 + 3D VAE 同子空间拼接在 PSNR/LPIPS/Hard 运动与 E2E（含 RIFE）耗时上的收益 |
| 待回填 | `davis_val_480p_65f_4x` + `SNU-FILM/X-Test` / `resize_crop_480p` | `wan2.2_5b_abl50k_framewise` (`Wan2.2-TI2V-5B`, 100ch, `framewise`) | Full ZeRO-2 / `ablation_50k`, `2000` updates (`step-8000`) | *待评测* | *待评测* | *待评测* | *待测速* | 对比 17 帧 Batch T=1 并行单帧 VAE 编码（零外部光流依赖、零跨帧纠缠）在大运动与关键帧保真上的表现 |
| 待回填 | `davis_val_480p_65f_4x` + `SNU-FILM` + `X-Test` | 数据消融：`Pilot-2k` vs `Random-2k` / `ablation_50k` / `main_100k -> anneal_20k` | Full ZeRO-2 (固定步数对照 & 两阶段退火) | *待评测* | *待评测* | *待评测* | *待测速* | 验证 SEA-RAFT 六维窗口精选、高帧率零模糊源扩充与 2.5D 遮挡合成对收敛提速与 PSNR/Hard 指标的提升 |

---

## 4. 下一步计划与候选研究方向（Next Steps & Open Directions）

### 4.1 近期直接待办（Immediate TODOs）
- [x] 在 8× A100 服务器上完成 Baseline v1（Full vs LoRA）与 `rife` / `gimm_vfi` / `wan_vae_oracle` / `wan2.2_vae_oracle` 在 `davis_val_480p_65f_4x` 的首轮基准对照，确认 Full ZeRO-2 路线并**正式锁定 `Wan2.2-TI2V-5B`（100ch）基模**。
- [ ] 在 8× A100 服务器上基于修复后的 `PurePyTorchPWCNet` 复用已有 `predictions/` 目录重跑 `evaluate_benchmark.py`（无需重新生成视频），刷新历史 `davis_val_480p_65f_4x` 排行榜的 `FloLPIPS` 并回填本看板。
- [ ] 在 8× A100-80GB 上运行 `run_baseline_selection_8xa100.sh`（`BACKBONE=5b`, `curated_ablation_50k.jsonl`, `MAX_TRAIN_STEPS=2000`，最终权重由 `final_checkpoint.json` 权威解析），串行完成 `repeat` / `pre_interp(rife)` / `framewise` 三方法对比（约 25–34h），并在 `DAVIS-480p`（`step-4000` & `final`）与 `SNU-FILM (Hard/Extreme)` / `X-Test`（`final`）上裁决最终基线。
- [ ] 在胜出 5B 基线上推进两阶段全量课程训练（`main_100k -> anneal_20k`）与提速优化（`num_inference_steps` 步数压缩、蒸馏、注意力加速）及 `render_previews.py` 视觉审计。

### 4.2 “更好（Quality）”候选探索方向
- **更精细的条件时序对齐与注入**：探索用潜在空间插值、可学习时序上采样模块或跨帧注意力替代当前的 `repeat_interleave(4)` 阶梯式复制，减少运动阶跃伪影。
- **关键帧一致性增强**：研究首尾/关键帧硬约束替换、关键帧重建辅助监督或更丰富的连续相位编码方式。
- **训练目标与噪声调度优化**：针对 VFI 强条件确定性较高的特点，探索 Flow Matching 时间步采样分布（timestep shift / logit-normal 偏置）与像素/感知/时序一致性损失。

### 4.3 “更快（Speed）”候选探索方向
- **无分类器引导（CFG）简化**：由于插帧条件强且使用固定文本特征，验证 `cfg_scale=1.0`（去掉 negative 分支，DiT 单步计算量直接减半）在训练/推理对齐下的质量无损性。
- **去噪步数压缩与蒸馏**：评估从默认 50 步下探至 4–12 步的质量衰减曲线，探索少步数一致性蒸馏或轨迹截断训练。
- **主干与编解码器加速**：结合 `Encoder / DiT / Decoder` 实测耗时占比，针对性引入高效注意力算子（FlashAttention / SageAttention / 局部时空稀疏注意力）或轻量化 VAE 加速策略。
