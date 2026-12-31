# Wan2.1-T2V-1.3B / Wan2.2-TI2V-5B 视频插帧 (4x VFI, 480p, 8× A100) 训练与推理指南

本目录基于 **Wan2.1-T2V-1.3B（16/32/36ch）** 与 **Wan2.2-TI2V-5B（48/96/100ch）** 实现视频片段尺度的统一时空插帧（Video Frame Interpolation）：
- **训推分辨率（480p）**：默认 `height=480, width=832`（同时满足 `16` 与 `32` 整除）：
  - `Wan2.1-T2V-1.3B`（`Wan2.1_VAE` $4\times 8\times 8$, 16ch）：潜在空间 `60×104`，65 帧 DiT 序列长度 `26,520` tokens；
  - `Wan2.2-TI2V-5B`（`Wan2.2_VAE` $4\times 16\times 16$, 48ch）：潜在空间 `30×52`，65 帧通道拼接 DiT 序列长度 `6,630` tokens，Token 拼接（`framewise_token`）为 `13,260` tokens。
- **四种条件注入模式（`--vfi_cond_mode`）与通道/Token 架构支持**：
  - `repeat`（默认基线）：17 帧经 3D VAE 编码为 `T=5` 后，第 0 时间步不动、后 4 个时间步 `repeat_interleave(4)` 复制对齐至 `T=17`。
  - `pre_interp`（方法 1：预插帧 + 3D VAE 编码，免复制）：17 帧先在像素/张量空间预插帧至 65 帧（`--vfi_pre_interp_mode {linear,nearest,zero,rife}`，默认 `linear`），再经 3D VAE 直接编码为 `T=17` 通道拼接。
  - `framewise`（方法 2：并行逐帧 VAE 编码 + 通道拼接，免复制）：对 17 帧关键帧沿 Batch 分块独立做 `T=1` VAE 编码（支持 `tiled` 高分模式并自动释放缓存），直接产出 `T=17` 通道拼接。
  - `framewise_token`（方法 3：并行逐帧 VAE 编码 + **Token 维度拼接**，零通道扩展）：Target 与 Condition **共享原版预训练 `patch_embedding`**（5B 保持 `48ch` / 1.3B 保持 `16ch`，无 Phase Mask / Stream Embedding，保留后续消融扩展位），Condition tokens 使用与目标潜帧槽位对齐的 3D RoPE `(t_k, h, w)` 与固定 `timestep=0`（通过 per-token AdaLN `t_mod_seq` 隐式区分流），仅截断 Target Tokens 预测输出与计算 Loss；支持 `4x / 8x / 16x` 槽对齐倍率（`2x` 继续走 `4x -> [::2]` 自动协议）。支持通过 `--vfi_token_attn_mode`（环境变量 `VFI_TOKEN_ATTN_MODE`）切换两种注意力拓扑：
    - `bidirectional`（默认，向后兼容）：全双向 Joint Self-Attention；
    - `asymmetric`：非对称注意力拓扑（`Cond -> Cond` 独立编码、`Target -> [Target, Cond]` 全访问）；推理期默认单次预填充全层 `Condition KV-Cache` 跨步复用（末层仅计算 K/V，去噪完成即释放），可附加 `--disable_vfi_kv_cache`（`VFI_DISABLE_KV_CACHE=1`）关闭缓存。
  - **通道配置与自动解析**：通道拼接默认含 4ch 相位掩码（`36ch` / `100ch`），支持 `--no_vfi_mask`（`VFI_USE_MASK=0`）切换无掩码（`32ch` / `96ch`）；`framewise_token` 保持原生 `16ch` / `48ch`（自动规范化 `vfi_use_mask=False`）。训练根据**实际加载模型属性**写入 `<output_path>/vfi_model_config.json`；`infer` 与 `benchmark` 默认以 `auto` 读取同级配置（48ch/16ch 或纯 LoRA 缺少配置时拒绝猜测，需显式传 `--vfi_cond_mode framewise_token`）。
- **输出通道（16 通道 [1.3B] / 48 通道 [5B]）**：Flow Matching 速度场预测，解码还原 65 帧连续视频。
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

### 方式 A：`dit` 全量微调（推荐，DeepSpeed ZeRO-2；支持 `BACKBONE=5b` 与 `BACKBONE=1.3b`）
> **步数口径提示**：8 卡 `GRADIENT_ACCUMULATION_STEPS=4`（`EBS=32`）下，`MAX_TRAIN_STEPS=2000` 为 2,000 次优化器更新，对应 `ModelLogger` 最终保存文件 `step-8000.safetensors`（曝光 64,000 条样本）；设置 `MAX_TRAIN_STEPS` 时脚本自动把 `NUM_EPOCHS` 默认提至 `20` 防止在 `ablation_50k` 上于 1 epoch 处提前截断。

```bash
# 0) 推荐：一键 8× A100-80GB 串行完成 Wan2.2-TI2V-5B (100ch) 三方法基线选型
#    (repeat -> pre_interp(rife) -> framewise, curated_ablation_50k.jsonl, 2000 updates = step-8000, ~25-34h)
#    自动复用共享 Prompt 缓存、支持断点跳过，并自动评测 DAVIS-480p (4k & 8k) + CROSS_MANIFEST_JSON (8k)
STAGE=run_all \
BACKBONE=5b \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
CURATED_MANIFEST=./outputs/vfi_curation/manifests/curated_ablation_50k.jsonl \
VFI_RIFE_REPO_DIR=/path/to/Practical-RIFE \
MANIFEST_JSON=./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
CROSS_MANIFEST_JSON=./outputs/vfi_manifests/snufilm_hard_extreme.json \
bash examples/wanvideo/vfi/scripts/run_baseline_selection_8xa100.sh

# 1) 单次启动基线模式 (BACKBONE=5b 切换 Wan2.2-TI2V-5B 100ch；默认 1.3b 36ch；纯离线可加 OFFLINE=1)
BACKBONE=5b \
OFFLINE=1 \
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=./outputs/vfi_curation/manifests/curated_ablation_50k.jsonl \
MAX_TRAIN_STEPS=2000 \
OUTPUT_PATH=./models/train/Wan2.2-VFI-TI2V-5B_480p_full_repeat \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

# 2) 方法 1：像素预插帧 (17->65) + 3D VAE 直接拼接（VFI_PRE_INTERP_MODE 可选 linear / nearest / zero / rife）
BACKBONE=5b \
OFFLINE=1 \
VFI_COND_MODE=pre_interp \
VFI_PRE_INTERP_MODE=rife \
VFI_RIFE_REPO_DIR=/path/to/Practical-RIFE \
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=./outputs/vfi_curation/manifests/curated_ablation_50k.jsonl \
MAX_TRAIN_STEPS=2000 \
OUTPUT_PATH=./models/train/Wan2.2-VFI-TI2V-5B_480p_full_preinterp_rife \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

# （可选无掩码 32/96 通道模式：附加 VFI_USE_MASK=0）

# 3) 方法 2：17 帧并行逐帧 VAE 编码直接通道拼接 (framewise, 100ch)
BACKBONE=5b \
OFFLINE=1 \
VFI_COND_MODE=framewise \
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=./outputs/vfi_curation/manifests/curated_ablation_50k.jsonl \
MAX_TRAIN_STEPS=2000 \
OUTPUT_PATH=./models/train/Wan2.2-VFI-TI2V-5B_480p_full_framewise \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

# 4a) 方法 3 (冒烟测试)：17 帧逐帧 VAE 编码 + Token 维拼接 (framewise_token, 原生 48ch, 对齐 3D RoPE, t_cond=0)
#     先跑 10 updates (SAVE_STEPS=40) 实测 8× A100 ZeRO-2 峰值显存、CUDA 同步 update 耗时与全 Rank 有限性 (train_stats_summary.json)
BACKBONE=5b \
OFFLINE=1 \
VFI_COND_MODE=framewise_token \
LOG_TRAIN_STATS=1 \
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=./outputs/vfi_curation/manifests/curated_main_100k.jsonl \
LEARNING_RATE=6e-5 \
WARM_UP_STEPS=5 \
MAX_TRAIN_STEPS=10 \
SAVE_STEPS=40 \
NUM_EPOCHS=1 \
OUTPUT_PATH=./models/train/_smoke_5b_framewise_token \
bash examples/wanvideo/vfi/scripts/train_full_480p_8xa100.sh

# 4b) 方法 3 (正式对照)：Wan2.2-TI2V-5B (48ch) framewise_token 在 main_100k (lr=1e-5, 3125 updates) 上同条件训练与自动评测
STAGE=framewise_token \
BACKBONE=5b \
OFFLINE=1 \
LEARNING_RATE=1e-5 \
MAX_TRAIN_STEPS=3125 \
TAG_PREFIX=wan2.2_5b_main100k_lr1e5 \
EXP_ROOT=./models/train/vfi_sel_5b_main100k_lr1e5 \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
CURATED_MANIFEST=./outputs/vfi_curation/manifests/curated_main_100k.jsonl \
MANIFEST_JSON=./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
EVAL_STEPS="4000,8000,final" \
bash examples/wanvideo/vfi/scripts/run_baseline_selection_8xa100.sh

# 4c) 方法 3 提速分支 (非对称注意力 + Condition KV-Cache，独立输出目录 framewise_token_asym + 可选确定性种子 TRAIN_SEED)
#     一次启动 3,125 updates 自动保留 step-4000 / 8000 / 12500，支持中途独立评测 step-4000 且不覆盖双向目录
STAGE=framewise_token_asym \
BACKBONE=5b \
OFFLINE=1 \
LEARNING_RATE=1e-5 \
WARM_UP_STEPS=200 \
MAX_TRAIN_STEPS=3125 \
SAVE_STEPS=2000 \
TRAIN_SEED=42 \
LOG_TRAIN_STATS=1 \
TAG_PREFIX=wan2.2_5b_main100k_lr1e5 \
EXP_ROOT=./models/train/vfi_sel_5b_main100k_lr1e5 \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
CURATED_MANIFEST=./outputs/vfi_curation/manifests/curated_main_100k.jsonl \
MANIFEST_JSON=./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
EVAL_STEPS="4000,8000,final" \
bash examples/wanvideo/vfi/scripts/run_baseline_selection_8xa100.sh
```

### 方式 B：LoRA + 36 通道 `patch_embedding` 联合微调（8× A100 DDP）
```bash
DATASET_BASE_PATH=/path/to/OpenVidHD/videos \
DATASET_METADATA_PATH=/path/to/OpenVidHD/OpenVidHD.csv \
OUTPUT_PATH=./models/train/Wan2.1-VFI-1.3B_480p_lora \
bash examples/wanvideo/vfi/scripts/train_lora_480p_8xa100.sh
```

### 方式 C：复杂快速运动阶段一运动聚焦损失与严格单因素消融（`run_loss_ablation_8xa100.sh`）
- 全部逻辑收口在 `examples/wanvideo/vfi/vfi_loss.py`（默认 `--vfi_loss_mode standard` 与原生 `FlowMatchSFTLoss` 100% 兼容、零推理开销、`vfi_model_config.json` 不变）。
- `run_loss_ablation_8xa100.sh` 严格锁定原生 Wan `shift=5.0` 均匀时间步分布与 `TRAIN_SEED=42`，支持 `MODE=posttrain`（从 `RESUME_CKPT` 续训 1,000 updates 快速裁决）与 `MODE=scratch`（从基模 3,125 updates 对比），并将分项统计（`loss/fm`、`loss/temp_lat`、`stats/sigma`、`stats/motion_w_p95`、`stats/motion_w_max`、`stats/motion_top5_ratio`）同步写入 TensorBoard、`loss.csv` 与 `train_stats_summary.json`。

```bash
# 1) 10-update 冒烟体检：核对 flow_pwc 真实单步耗时增量 (<3%)、显存与运动权重分布
STAGE=smoke \
MODE=posttrain \
RESUME_CKPT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
CURATED_MANIFEST=./outputs/vfi_curation/manifests/curated_main_100k.jsonl \
METRIC_WEIGHTS_DIR=./vfi_metric_weights \
bash examples/wanvideo/vfi/scripts/run_loss_ablation_8xa100.sh

# 2) 核心三组单因素消融 (P1-0 ctrl_std -> P1-1a flow_pwc alpha=1.5 -> P1-2 temp_lat=0.15)
#    自动评测 DAVIS-480p + SNU-FILM Hard/Extreme + X-Test 4x
STAGE=p1_core \
MODE=posttrain \
RESUME_CKPT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
CURATED_MANIFEST=./outputs/vfi_curation/manifests/curated_main_100k.jsonl \
METRIC_WEIGHTS_DIR=./vfi_metric_weights \
MANIFEST_JSON=./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
CROSS_MANIFEST_JSON=./outputs/vfi_manifests/snu_film_split_hard_2x.json \
EXTRA_CROSS_MANIFESTS="./outputs/vfi_manifests/snu_film_split_extreme_2x.json,./outputs/vfi_manifests/xtest_33f_4x.json" \
bash examples/wanvideo/vfi/scripts/run_loss_ablation_8xa100.sh

# 3) 按需扩展对照 (P1-1b struct_residual / P1-1c ltd / P1-3 flow_pwc+temp_lat)
STAGE=p1_ext MODE=posttrain RESUME_CKPT=... bash examples/wanvideo/vfi/scripts/run_loss_ablation_8xa100.sh

# 4) 单独使用 train_full_480p_8xa100.sh 透传运动聚焦损失（或独立 Phase-3 时间步/shift 消融）：
#    VFI_LOSS_MODE=vfi_motion VFI_MOTION_WEIGHT_SOURCE=flow_pwc VFI_MOTION_ALPHA=1.5 VFI_LAMBDA_TEMP_LAT=0.0
#    预留 Phase-3 时间步接口（默认留空/0，请勿与 Phase-1 损失消融混用）：
#    VFI_TRAIN_SIGMA_SHIFT=3.0 | VFI_TIMESTEP_SAMPLING=logit_normal VFI_DISABLE_BELL_WEIGHT=1
```

### 方式 D：带完整优化器状态的可启停长程续训（`manage_vfi_train.sh` / `--auto_resume`）
- `train_vfi.py` 支持 `--auto_resume`、`--save_state_every_updates N`、`--enable_graceful_stop`、`--stop_file <path>` 与 `--save_weights_on_stop`，在 `<output_path>/resume_states/state_step-<micro>/` 下以原子提交+单份滚动清理方式保留最新一份完整训练状态（DeepSpeed ZeRO-2 模型/fp32 优化器状态、`scheduler_state.pt`、各 Rank RNG、`trainer_state.json` 及精确 `DataLoader` 游标），由 `<output_path>/latest_resume_state.json` 指向。
- **优雅停机**：在每个 optimizer update 边界（`sync_gradients`）全卡同步检测 `<output_path>/STOP` 文件及 `SIGTERM`/`SIGUSR1`/首次 `SIGINT`；当前 update 完成后立即原子落盘完整状态并自动清理 `STOP` 文件退出释放 GPU（不会写入 `final_checkpoint.json`；若需在暂停步同时导出独立 `step-<N>.safetensors`，可加 `--save-weights` 或向 `STOP` 文件写入 `save_weights`）。
- **原地续跑与日志连续性**：同目录再次启动自动跳过已训 batch（`skip_first_batches`）、接着原 `completed_updates` / `num_steps` 递增，并通过 `SummaryWriter(purge_step=resumed_step+1)` 与 `loss.csv` 尾部裁剪确保同目录内 TensorBoard 与 CSV 曲线连续无回折。
- [`scripts/manage_vfi_train.sh`](scripts/manage_vfi_train.sh) 默认预置 `Wan2.2-TI2V-5B`（48ch `framewise_token` `bidirectional`）+ `manifests_with_hfr/curated_main_100k.jsonl` 续训参数，并在首次 `start` 时持久化配置至 `<OUTPUT_PATH>/run_config.env`：

```bash
# 1) 首次启动（将参数持久化至 <OUTPUT_PATH>/run_config.env 并后台脱离终端运行）
OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
OUTPUT_PATH=./models/train/wan2.2_5b_main100k_hfr_lr1e5_ftok_bidir \
RESUME_FROM_CHECKPOINT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors \
MAX_TRAIN_STEPS=3125 \
bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start

# 2) 查看运行状态、当前 updates/step 进度、状态目录磁盘占用与 TensorBoard 命令
bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh status

# 3) 随时优雅停机（等待当前 update 跑完并保存完整 ZeRO-2 优化器状态后退出释放 8 卡）
bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh stop
#    若希望停机步同时导出独立 safetensors 权重：
#    bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh stop --save-weights

# 4) 随时原地续训（自动读取 run_config.env + latest_resume_state.json，无需重填路径参数）
bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start

# 5) 训满目标步数后无缝加训（沿用原优化器状态继续）
MAX_TRAIN_STEPS=6250 bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh start

# 6) 实时查看日志（Ctrl+C 仅退出日志查看，不影响后台训练）
bash examples/wanvideo/vfi/scripts/manage_vfi_train.sh logs
```

### 方式 E：Stage-2 解码 Motion-RoI 感知与语义监督（`run_roi_aligned_pilot_8xa100.sh` / `vfi_roi_loss.py`）
- 全部逻辑独立于 `examples/wanvideo/vfi/vfi_roi_loss.py`（零 `diffsynth/` 核心改动、零推理开销；冻结离线 LPIPS 与 `DINOv3-ViT-B/16` 封装在非 `nn.Module` 容器中，导出 DiT `.safetensors` 与 `model_hash` 保持纯洁）。
- 通过 `decode_wan_vae_single_slot_functional` 对 Top-1 高运动因果槽位做状态机安全单槽可微解码（默认前驱 3 槽无梯度预热 + `use_reentrant=False` 检查点，仅监督 3 帧纯插值帧）、8 卡同步分层门控（默认 `sigma <= 0.625`，精确 25% 触发且不改变单卡均匀时间步边际分布，支持 `--auto_resume` 断点保存）、防稀释 RoI 权重（`bg_floor=0.05`）及逆 $\sigma$ Jacobian 尺度平衡，并支持 `1step` 与解析 Wan 中点 `2step_midpoint` 端点推演。
- [`scripts/run_roi_aligned_pilot_8xa100.sh`](scripts/run_roi_aligned_pilot_8xa100.sh) 默认以多源 HFR 清单 `./outputs/vfi_curation/manifests_with_hfr/curated_main_100k.jsonl`（自动拼接多源 `DATASET_BASE_PATH`）与离线 `SEA-RAFT` 双向光流（含不确定性）作为运动权重源，并预置经 8× A100 冒烟梯度比校准后的默认超参（`VFI_ROI_JACOBIAN_MODE=bounded_inv_sigma`、`VFI_LAMBDA_ROI_PIX=0.50`、`VFI_LAMBDA_ROI_LPIPS=0.08`、`VFI_LAMBDA_ROI_DINO=0.07`），支持 `STAGE={smoke, smoke_2step, a1_full, a1_no_pix, a1_2step, all, eval_only}`（`smoke` 默认跑 10 updates，输出梯度范数比诊断与 Rank-0 4×4 可视化对比图 `[GT | Pred | |Pred-GT|x3 | RoI]`）：

```bash
# 1) 10-update 冒烟体检（默认 STAGE=smoke，核对时延、显存、梯度范数比与 Rank-0 4×4 解码对齐可视化）
STAGE=smoke \
VFI_COND_MODE=framewise \
RESUME_CKPT=./models/train/wan2.2_5b_main100k_lr6e5_framewise/step-12500.safetensors \
bash examples/wanvideo/vfi/scripts/run_roi_aligned_pilot_8xa100.sh

# 2) 1,000-update 正式 Pilot 对照（a1_full / a1_no_pix / a1_2step / all，支持 MODE=posttrain 或 scratch）
STAGE=a1_full \
MODE=posttrain \
VFI_COND_MODE=framewise \
RESUME_CKPT=./models/train/wan2.2_5b_main100k_lr6e5_framewise/step-12500.safetensors \
MANIFEST_JSON=./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
bash examples/wanvideo/vfi/scripts/run_roi_aligned_pilot_8xa100.sh

# 3) 单独使用 train_full_480p_8xa100.sh 透传 Stage-2 Decoded RoI 环境变量（默认留空/0 严格关闭）：
#    VFI_LOSS_MODE=vfi_motion VFI_MOTION_WEIGHT_SOURCE=flow_sea_raft \
#    VFI_LAMBDA_ROI_PIX=0.50 VFI_LAMBDA_ROI_LPIPS=0.08 VFI_LAMBDA_ROI_DINO=0.07 \
#    VFI_DINOV3_MODEL_PATH=/DATA/cby/utils/downloader/DownloadTool-master/facebook/dinov3-vitb16-pretrain-lvd1689m \
#    VFI_ROI_ENDPOINT_MODE=1step|2step_midpoint VFI_ROI_GATE_SIGMA=0.625 \
#    VFI_ROI_JACOBIAN_MODE=bounded_inv_sigma VFI_ROI_LOG_GRAD_NORMS=1 VFI_ROI_DEBUG_VIS_DIR=./outputs/roi_vis

# 4) 可视化运动强度图 (m_eff) 与 Top-K 高运动槽 / 空间 Top-5% 潜格子选择（支持 --manifest_json / --dataset_metadata_path / --video_path / --synthetic_demo）：
python examples/wanvideo/vfi/visualize_motion_topk.py \
  --manifest_json ./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
  --clip_ids breakdance,bmx-trees,parkour \
  --motion_source flow_sea_raft \
  --output_dir ./outputs/vfi_motion_topk_vis
```

### 方式 F：多分辨率（480p / 720p / 1080p）+ 多倍率（4× / 8× / 16×）+ 随机长度 Token-Budget 同步分桶续训（`manage_vfi_multires_train.sh` / `--vfi_multi_bucket`）
- 统一支持 **`framewise`（100ch）** 与 **`framewise_token`（48ch `bidirectional` / `asymmetric`）**，通过 `--vfi_multi_bucket`（环境变量 `VFI_MULTI_BUCKET=1`）开启 8 卡同步分桶训练：
  - **32 整除零放大档位（`Wan2.2-TI2V-5B`）**：`480p`（`480×832`，默认 `20%`）、`720p`（`704×1280`，默认 `40%`）、`1080p`（`1056×1920`，默认 `40%`）。默认 `--vfi_res_sampling_mode native_tier` 严格满足 `orig_h >= H && orig_w >= W`（原生 720p 如 SportsSloMo/Adobe240fps 仅入 `720p` + `480p` 桶，原生 1080p 如 Inter4K/BVI-HFR/OpenVidHD-1080p 入 `1080p` + `480p` 桶，绝不上采样伪造高分；可切换 `allow_downscale`）。
  - **混合倍率与随机长度**：默认 `--vfi_strides 4,8,16`（`--vfi_stride_weights 4:0.5,8:0.3,16:0.2`），长度自动按 `(N-1) % 4 == 0` 且 `(N-1) % stride == 0` 约束从 Token-Budget 默认档位抽取（`480p`: `5/9/17/33/49/65f`；`720p`: `9/17/33/49/65f`；`1080p`: `17/33f` 为主 + `49/65f` 尾部；可通过 `--vfi_length_schedule` 自定义）。
  - **Token-Budget 显存安全门控（`--vfi_max_tokens`, 默认 `40000`）**：`framewise` 下 `1080p 65f`（`33,660` tok）全部保留；`framewise_token` 下自动放行 `1080p 17f/33f`（4×/8×/16×）与 `49f 8×/16×` 并裁剪超出 `40,000` tok 的 1080p 超长组合；同时 DiT 已启用零展开紧致分段 AdaLN、`float32` RoPE 及 `encode_vfi_keyframes_framewise` 像素预算自适应分块，并支持 `--vfi_tiled_min_pixels` 按需触发高分分块 VAE 编码。
  - **8 卡无木桶同步与原地续训**：`SynchronizedVFIBucketSampler` 保证同一 micro-step 全卡使用完全相同的 `(H, W, num_frames, vfi_stride)`（解码失败重试严格限制在同一桶池内），开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并持久化 `vfi_trained_strides` 至 `vfi_model_config.json` 及 `vfi_bucket_fingerprint` 至 `--auto_resume` 状态校验；首次启动时 Rank 0 自动对清单缺失原生分辨率的唯一媒体做免像素解码头部探测并落盘侧车缓存 `<manifest>.res_cache.json`。

```bash
# 0) (可选，强烈推荐先跑一遍 ~20-40s) 离线头部探测并打印多源分辨率与零放大档位审计表，生成侧车缓存 `.res_cache.json`
bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh probe

# 1) 启动 Wan2.2-TI2V-5B `framewise` (100ch) 从现有 480p 权重续训（默认 480p:20% / 720p:40% / 1080p:40%，4x/8x/16x 混训）
RESUME_FROM_CHECKPOINT=./models/train/vfi_sel_5b_main100k_lr6e5/framewise/step-12500.safetensors \
bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh start

# 2) 切换 `framewise_token` (48ch) 使用完全相同的接口与 Token-Budget 保护
VFI_COND_MODE=framewise_token VFI_USE_MASK=0 \
OUTPUT_PATH=./models/train/wan2.2_5b_multires_1080p_4x8x16x_ftok_bidir \
RESUME_FROM_CHECKPOINT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors \
bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh start

# 3) 查看进度 / 优雅停机 / 原地续训 / 实时日志（与 manage_vfi_train.sh 完全同套运维命令）
bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh status
bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh stop --save-weights
bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh start
bash examples/wanvideo/vfi/scripts/manage_vfi_multires_train.sh logs
```

---

## 3. 480p 推理与定量评测（支持单视频 / 文件夹 8 卡并行）

`infer_vfi.py` 与启动脚本同时支持**单个视频文件**与**整个视频文件夹（递归扫描）**：
- 当传入**文件夹**时，`infer_vfi_480p.sh` / `eval_gt_480p_8xa100.sh` 自动通过 `torchrun --nproc_per_node=8` 将视频均匀分配到 8 张 A100 上并行推理；当传入**单个视频**时，自动使用单卡直接运行。
- **分目录保存对比视频并附带实验+步数标签 `<ckpt_tag>`**（默认自动拼入父目录实验名，例如加载 `repeat/step-2000.safetensors` 时 `<ckpt_tag>` 为 `repeat_step-2000`，亦可通过 `--ckpt_tag` / `CKPT_TAG` 显式指定；开启 `--skip_existing` 时会校验 `.infer_meta_<ckpt_tag>.json` 防止跨实验配置混用；`vfi`、`input_low`、`gt` 分别存放在 `<output_dir>` 下的独立子文件夹中，多个实验/步数的 checkpoint 可安全输出至同一 `<output_dir>` 对比）：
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
- **双/四空间分辨率协议**：同时支持 `resize_crop_480p`（统一等比中心裁剪至 `480×832` 或 `448×832`）、`native_pad`（保持原始分辨率 Pad/Unpad），以及面向自有测试视频的 **`scale_480p` / `scale_1080p`**（短边等比缩放至 480/1080、长边取偶数不裁剪、横竖屏自适应 + 内部 Pad/Unpad 精确还原）。
- **自有 Low-FPS 测试视频文件夹多方法推理（无 GT，丢弃音频）**：支持 `prepare_manifests.py low-fps-videos`（首窗口 `17→65` 帧或全视频）+ 一键编排脚本 `benchmark/scripts/run_custom_videos_suite.sh`（支持跨 Conda 环境调度我们的方法与全部 6 大外部基线、1080p 自动对 `wan_vfi` 开启 `--tiled`、导出无音频独立 MP4 与首窗口无损 PNG、`videos/` 及 `previews/`/`compare_previews/` 全部默认保持原输入 FPS 不乘倍率 [`VIDEO_FPS_MODE=input` / `PREVIEW_FPS_MODE=input` / `COMPARE_FPS_MODE=input`]、以及 `export_latency_report.py` 跨方法时延 & `wan_vfi` 分阶段时延汇总表，详见 [`benchmark/DATASETS_AND_BASELINES.md`](benchmark/DATASETS_AND_BASELINES.md) 第 4 节）。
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

# 4) 后续增量评测单个新 checkpoint（如不同 step、Wan2.1 36/32ch 或 Wan2.2-TI2V-5B 100/96ch）并自动合并到同一个排行榜
DIT_CKPT=models/train/Wan2.1-VFI-1.3B_480p_full_112620/step-1000.safetensors \
METHOD_TAG=wan_vfi_112620_step1000 \
bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

# 5) 评测 Wan2.2-TI2V-5B (100ch repeat, latent_first) checkpoint：
#    自动识别 100ch -> 匹配 Wan2.2_VAE、自动补跑一次 wan2.2_vae_oracle 上界锚点，并一并合入 leaderboard.{md,csv,tex}
DIT_CKPT=/path/to/Wan2.2-VFI-TI2V-5B/step-XXXXX.safetensors \
METHOD_TAG=wan2.2_vfi_5b_repeat_stepXXXXX \
bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

# 6) 评测 framewise_token 非对称注意力 + Condition KV-Cache 零训练四组对照 (B: 无缓存 / C: 开缓存 / D: 双向 NFE=25)
#    注意显式传入共享 PROMPT_CACHE 与历史 Group A 对齐参数，避免额外加载 UMT5 导致时延/显存失真
COMMON_CKPT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors
COMMON_PROMPT_CACHE=./models/train/vfi_sel_5b_main100k_lr1e5/fixed_prompt_context.pt
COMMON_MANIFEST=./outputs/vfi_manifests/davis_val_480p_65f_4x.json

# Group B: asymmetric + KV-Cache OFF (NFE=50)
DIT_CKPT="${COMMON_CKPT}" PROMPT_CACHE="${COMMON_PROMPT_CACHE}" MANIFEST_JSON="${COMMON_MANIFEST}" \
METHOD_TAG=wan2.2_5b_main100k_lr1e5_framewise_token_step12500_zs_asym_nocache \
VFI_COND_MODE=framewise_token VFI_TOKEN_ATTN_MODE=asymmetric VFI_DISABLE_KV_CACHE=1 \
NUM_STEPS=50 CFG_SCALE=1.0 SIGMA_SHIFT=5.0 SEED=0 PROTOCOLS=resize_crop_480p HEIGHT=480 WIDTH=832 \
bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

# Group C: asymmetric + KV-Cache ON (NFE=50)
DIT_CKPT="${COMMON_CKPT}" PROMPT_CACHE="${COMMON_PROMPT_CACHE}" MANIFEST_JSON="${COMMON_MANIFEST}" \
METHOD_TAG=wan2.2_5b_main100k_lr1e5_framewise_token_step12500_zs_asym_kv \
VFI_COND_MODE=framewise_token VFI_TOKEN_ATTN_MODE=asymmetric VFI_DISABLE_KV_CACHE=0 \
NUM_STEPS=50 CFG_SCALE=1.0 SIGMA_SHIFT=5.0 SEED=0 PROTOCOLS=resize_crop_480p HEIGHT=480 WIDTH=832 \
bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

# Group D: bidirectional + NFE=25 (iso-latency baseline)
DIT_CKPT="${COMMON_CKPT}" PROMPT_CACHE="${COMMON_PROMPT_CACHE}" MANIFEST_JSON="${COMMON_MANIFEST}" \
METHOD_TAG=wan2.2_5b_main100k_lr1e5_framewise_token_step12500_bidir_nfe25 \
VFI_COND_MODE=framewise_token VFI_TOKEN_ATTN_MODE=bidirectional \
NUM_STEPS=25 CFG_SCALE=1.0 SIGMA_SHIFT=5.0 SEED=0 PROTOCOLS=resize_crop_480p HEIGHT=480 WIDTH=832 \
bash examples/wanvideo/vfi/benchmark/scripts/eval_ckpt_8xa100.sh

# 7) 自动检测可供对比的评测目录并定向导出子集排行榜 / 多方法对比预览视频（交互向导 + CLI 双模式）
#    默认写入独立隔离目录 `<manifest_root>/comparisons/<run_name>/`（不覆盖主 `leaderboards/`）
#    交互模式在执行前会完整展示默认参数，直接回车按默认运行或输入编号按需修改：
python examples/wanvideo/vfi/benchmark/compare_benchmarks.py
# 仅列出全部可对比分组与方法：
python examples/wanvideo/vfi/benchmark/compare_benchmarks.py --list
# 非交互定向复现（免手填 --manifest，自动校验分辨率与共有预测 clips）：
python examples/wanvideo/vfi/benchmark/compare_benchmarks.py \
  --group davis_val_480p_65f_4x:resize_crop_480p \
  --methods rife eden '*framewise_token*step12500' \
  --action both --compare_name token_vs_sota --clip_ids breakdance parkour --fps 15
```

---

## 5. 科研级训练数据精选、多源高帧率接入与物理合成（`data_curation/`）

针对原始 `OpenVidHD` 随机抽取 65 帧存在的跨镜头硬切、3:2 重复卡顿帧、匀速镜头平移低信息增益及 24fps 快门模糊问题，`examples/wanvideo/vfi/data_curation/` 提供完整的离线数据量化与精选流水线（方法原理、数学定义、输出 Schema 与调优方向详见 [`data_curation/DATA_CURATION_GUIDE.md`](data_curation/DATA_CURATION_GUIDE.md)，推荐搭配离线 [`princeton-vl/SEA-RAFT`](https://github.com/princeton-vl/SEA-RAFT) `spring-S/M` `iters=4` 极速光流后端）：

```bash
# 1) 小样本快速测试 (Pilot Mode, 8× A100 约 2 分钟)：抽样 5,000 条视频打分并导出 2k 精选集 vs 同池 2k 随机对照集
MODE=pilot \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
METADATA_CSV=/path/to/OpenVidHD/OpenVidHD.csv \
SEA_RAFT_REPO_DIR=/path/to/SEA-RAFT \
SEA_RAFT_CKPT=/path/to/Tartan-C-T-TSKH-spring540x960-M.pth \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh

# 2) 全量 OpenVidHD 单遍流式打分 (~1.5-3h，支持中断续跑) + 一键导出三档标准预设 (ablation_50k / main_100k / anneal_20k)
# 多卡默认使用 `torchrun --standalone` 自动分配空闲端口（不会与同机 29500 端口训练冲突）；若同机已有训练占卡，可指定空闲卡如 `CUDA_VISIBLE_DEVICES=4,5,6,7 NUM_GPUS=4`（`NUM_GPUS=1` 自动走单卡 `python`）
MODE=full \
VIDEOS_DIR=/path/to/OpenVidHD/videos \
METADATA_CSV=/path/to/OpenVidHD/OpenVidHD.csv \
SEA_RAFT_REPO_DIR=/path/to/SEA-RAFT \
SEA_RAFT_CKPT=/path/to/Tartan-C-T-TSKH-spring540x960-M.pth \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh

# 3) (可选) 接入开源高帧率库 (Inter4K Train / X-TRAIN / SportsSloMo / Adobe240fps / BVI-HFR / BVI-VFI) 与合成 2.5D 视差遮挡序列
#    详细下载、1080p/BVI 短 GOP 预转码、8 卡无 NCCL 断点入库与防泄漏说明见 `data_curation/EXTERNAL_HFR_GUIDE.md`
STAGE=prep_inter4k bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
STAGE=prep_bvi bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh
OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
OPENVID_SCORES=./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl \
STAGE=all bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh

# 单独生成每组外部 HFR 样例可视化（含 2x2 MP4）+ 与 `main_100k` 的 6D 指标可视化对比报告：
MAIN_100K_JSONL=./outputs/vfi_curation/manifests/curated_main_100k.jsonl \
OPENVID_VIDEOS_DIR=/path/to/OpenVidHD/videos \
STAGE=compare bash examples/wanvideo/vfi/scripts/ingest_hfr_8xa100.sh

# 也可手动单库 8 卡入库并合并多源分数表重生成三档预设 (<15s，无需重跑视频解码)：
# torchrun --standalone --nproc_per_node=8 examples/wanvideo/vfi/data_curation/ingest_external_datasets.py \
#   --data_root /DATA/cby/data/vfi_hfr/inter4k_1080p_train --dataset_name inter4k \
#   --output_jsonl ./outputs/vfi_curation/external_scores/inter4k_scores.jsonl \
#   --sample_strides 1,2,4 --benchmark_manifest_dir ./outputs/vfi_manifests \
#   --flow_backend sea_raft --sea_raft_repo_dir /DATA/cby/project/SEA-RAFT \
#   --sea_raft_ckpt_path /path/to/spring-M/model.safetensors --resume
#
# python examples/wanvideo/vfi/data_curation/build_curated_manifest.py \
#   --score_jsonl "./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl,./outputs/vfi_curation/external_scores/inter4k_scores.jsonl,./outputs/vfi_curation/external_scores/x4k1000fps_train_scores.jsonl,./outputs/vfi_curation/external_scores/sportsslomo_scores.jsonl,./outputs/vfi_curation/external_scores/adobe240fps_scores.jsonl" \
#   --output_dir ./outputs/vfi_curation/manifests_with_hfr --preset all \
#   --max_windows_per_video 2 --max_windows_per_video_hfr 8 \
#   --exclude_list ./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt

# 2.5D 轻量合成（v2：8 类破对称轮廓 + 4x Nyquist 防混叠旋转 + 1 级铰接 + MP4 统一回读打分；支持 WIDTH/HEIGHT/NUM_FRAMES/FPS 配置）
STAGE=preview bash examples/wanvideo/vfi/scripts/synth_parallax_8xa100.sh

# Blender 4.2.23 LTS 无头 Cycles CUDA + GPU OIDN 真 3D 合成（持久数据 animation=True + 无 DoF/MB 单趟 Beauty/MultiLayer EXR + 6 类物理模板 + GSO OBJ + HF CC0 HDRI）
# 可配置 WIDTH/HEIGHT/NUM_FRAMES/FPS、BLENDER_THREADS=8、BENCH_CONFIGS、EXPORT_AUX_PASSES=0|1 与 EXPORT_FLOW_MODE
# 1) 环境与单趟持久数据光流符号标定自检 + GSO 资产/HDRI 2D 网格纹理质检入库（按需加 DOWNLOAD_HDRI_COUNT=40 拉取 HF CC0 HDRI）：
STAGE=check_env bash examples/wanvideo/vfi/scripts/synth_blender_8xa100.sh
STAGE=prep_assets bash examples/wanvideo/vfi/scripts/synth_blender_8xa100.sh
# 2) 64 条 Stage-1 可控预览（16+16+16+16，关闭 DoF/MotionBlur + 几何真值 + Wan2.2 VAE 重建检查）、配对渲染对照与吞吐基准：
STAGE=preview bash examples/wanvideo/vfi/scripts/synth_blender_8xa100.sh
STAGE=paired bash examples/wanvideo/vfi/scripts/synth_blender_8xa100.sh
STAGE=bench bash examples/wanvideo/vfi/scripts/synth_blender_8xa100.sh
# 3) 独立版本目录构建桶对齐四组消融清单 (A_real100 / B_real95_2d5 / C_real95_b3d5 / D_real95_mix5)：
python examples/wanvideo/vfi/data_curation/build_curated_manifest.py \
  --score_jsonl "./outputs/vfi_curation/openvidhd_full_scores/window_scores.jsonl,./outputs/vfi_curation/external_scores/inter4k_scores.jsonl,./outputs/vfi_curation/external_scores/x4k1000fps_train_scores.jsonl,./outputs/vfi_curation/external_scores/sportsslomo_scores.jsonl,./outputs/vfi_curation/external_scores/adobe240fps_scores.jsonl,./outputs/vfi_curation/external_scores/bvi_hfr_scores.jsonl,./outputs/vfi_curation/synth_parallax_v2/synth_window_scores.jsonl,./outputs/vfi_curation/synth_blender3d_v1/synth_blender_window_scores.jsonl" \
  --output_dir ./outputs/vfi_curation/manifests_synth_ablation_v1 \
  --preset synth_ablation_4arm --synth_ablation_ratio 0.05 \
  --exclude_list ./outputs/vfi_manifests/openvidhd_val_exclude_filenames.txt

# 4) 启动 Wan2.2-TI2V-5B (100ch) 两阶段多源课程训练：Stage 1 (main_100k, lr=6e-5) -> Stage 2 (anneal_20k, lr=1e-5)
MODE=curriculum \
BACKBONE=5b \
OFFLINE=1 \
STAGE1_LR=6e-5 \
STAGE2_LR=1e-5 \
MANIFEST_DIR=./outputs/vfi_curation/manifests_with_hfr \
MULTI_BASE_PATH="openvidhd=/path/to/OpenVidHD/videos,inter4k=/DATA/cby/data/vfi_hfr/inter4k_1080p_train,x4k1000fps_train=/DATA/cby/data/vfi_hfr/x4k1000fps_train,sportsslomo=/DATA/cby/data/vfi_hfr/sportsslomo,adobe240fps=/DATA/cby/data/vfi_hfr/adobe240fps,bvi_hfr=/DATA/cby/data/vfi_hfr/bvi_hfr,bvi_vfi=/DATA/cby/data/vfi_hfr/bvi_vfi" \
bash examples/wanvideo/vfi/scripts/curate_openvidhd_8xa100.sh
```

---

## 6. 单元测试与链路验证
```bash
python examples/wanvideo/vfi/test_vfi_pipeline.py
python examples/wanvideo/vfi/benchmark/test_vfi_benchmark.py
python examples/wanvideo/vfi/data_curation/test_data_curation.py
```
