# 公开数据集获取、目录组织规范与对比方法离线接入指南

本文档是 `examples/wanvideo/vfi/benchmark/` 评测框架的配套资产手册，详细说明：
1. **公开数据集的获取方式、标准目录结构与 Manifest 生成命令**；
2. **100% 纯离线评测模型权重的预下载打包与离线校验流程**；
3. **双空间分辨率协议（`resize_crop_480p` vs `native_pad`）说明**；
4. **同底座基线与 6 大外部开源 SOTA 方法（`RIFE`、`GIMM-VFI`、`BiM-VFI`、`EDEN`、`LDF-VFI`、`LDMVFI`）的权重准备与接入命令**。

---

## 1. 公开测试集获取方式与标准目录结构

建议在服务器上建立统一的公开评测数据集根目录（例如 `/data/vfi_benchmarks/`；若服务器上已有部分数据集存放在其他位置，无需移动数据，直接在 `prepare_manifests.py` 的 `--data_root` 中传入实际目录即可）。

### 1.1 `DAVIS-2017`（Tier 1 主基准：`DAVIS-65f` / `DAVIS-33f` / `DAVIS-Entire`）
- **科研对标**：直接对齐 **SpeedVFI (ICML 2026)** 主实验（筛选 $\ge 65$ 帧序列，$17\to 65$ $4\times$ 及 $9\to 65$ $8\times$）与消融实验（$\ge 33$ 帧序列，$9\to 33$ $4\times$），同时对标 `LDMVFI`、`ArbInterp`。
- **官方下载命令**（ETH Zurich 官方源，免登录直连）：
  ```bash
  mkdir -p /data/vfi_benchmarks/raw && cd /data/vfi_benchmarks/raw
  # 480p 版本（约 800MB，快速验证）
  wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
  # Full-Resolution 1080p/4K 版本（约 13GB，强烈推荐用于同时支撑 resize_crop_480p 与 native_pad 双协议）
  wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-Full-Resolution.zip

  unzip -q DAVIS-2017-trainval-480p.zip -d /data/vfi_benchmarks/
  unzip -q -o DAVIS-2017-trainval-Full-Resolution.zip -d /data/vfi_benchmarks/
  ```
- **标准目录组织结构**：
  ```text
  /data/vfi_benchmarks/DAVIS/
  ├── ImageSets/
  │   └── 2017/
  │       ├── train.txt                    # 60 段训练序列名
  │       ├── val.txt                      # 30 段标准验证序列名
  │       └── trainval.txt                 # 全部 90 段序列名
  └── JPEGImages/
      ├── 480p/                            # 854×480 JPG 帧序列
      │   ├── blackswan/
      │   │   ├── 00000.jpg
      │   │   ├── 00001.jpg
      │   │   └── ...
      │   └── ...
      └── Full-Resolution/                 # 1920×1080 / 3840×2160 全分辨率帧序列
          ├── blackswan/
          │   └── 00000.jpg ...
          └── ...
  ```
- **生成 Manifest 命令**：
  ```bash
  # 生成验证集 (val) 与全集 (all) 的 65f / 33f (4x, 8x) 清单
  python examples/wanvideo/vfi/benchmark/prepare_manifests.py davis-seq \
    --data_root /data/vfi_benchmarks/DAVIS \
    --output_dir ./outputs/vfi_manifests \
    --split val \
    --resolution_variant full \
    --clip_lengths 65,33 \
    --interp_factors 4,8
  ```

---

### 1.2 `SNU-FILM`（Tier 1 主基准 `SNU-FILM-Entire` + Tier 2 兼容 `SNU-FILM 4-Splits`）
- **科研对标**：
  - `SNU-FILM-Entire`：对齐 **LDF-VFI (CVPR 2026)**，在全部 31 段 240fps 实拍长视频（11 段 GoPro + 20 段 YouTube）上评测 $4\times, 8\times, 16\times$ 的序列级与跨窗口时序连贯性；
  - `SNU-FILM 4-Splits`（`Easy / Medium / Hard / Extreme`，各 310 组共 1,240 组）：对齐 `LDMVFI`、`EDEN`、`GIMM-VFI`、`BiM-VFI` 的运动幅度分层曲线。
- **官方获取方式**：
  - 官方项目页：`https://myungsub.github.io/CAIN/`（下载 `SNU-FILM.zip`，约 2.7GB，许可证 MIT）；解压后自动包含 `test/` 全部原图序列与 4 个 `test-*.txt` 列表。
- **标准目录组织结构**（构建器同时兼容 `test-*.txt` 存放在 `SNU-FILM/` 根目录或 `SNU-FILM/eval_modes/` 子目录，并自动剥离文本行内 `data/SNU-FILM/` 前缀）：
  ```text
  /data/vfi_benchmarks/SNU-FILM/
  ├── test-easy.txt                        # (或位于 eval_modes/test-easy.txt) 310 行
  ├── test-medium.txt                      # 310 行
  ├── test-hard.txt                        # 310 行
  ├── test-extreme.txt                     # 310 行
  └── test/
      ├── GOPRO_test/                      # 11 个高速实拍序列目录
      │   ├── GOPR0384_11_00/
      │   │   ├── 0001.png
      │   │   └── ...
      │   └── ...
      └── YouTube_test/                    # 20 个高动态视频序列目录
          ├── video_01/
          │   ├── 000001.png
          │   └── ...
          └── ...
  ```
- **生成 Manifest 命令**：
  ```bash
  # 1) 序列级主轨（65f 单窗口 + 0 整段视频，4x / 8x / 16x）
  python examples/wanvideo/vfi/benchmark/prepare_manifests.py snu-film-entire \
    --data_root /data/vfi_benchmarks/SNU-FILM \
    --output_dir ./outputs/vfi_manifests \
    --clip_lengths 65,0 \
    --interp_factors 4,8,16

  # 2) 经典四难度子集帧对副轨（Easy / Medium / Hard / Extreme）
  python examples/wanvideo/vfi/benchmark/prepare_manifests.py snu-film-splits \
    --data_root /data/vfi_benchmarks/SNU-FILM \
    --output_dir ./outputs/vfi_manifests
  ```

---

### 1.3 `X4K1000FPS / X-Test`（Tier 1 极限运动与 4K 分辨率泛化基准）
- **科研对标**：对齐 **LDF-VFI (CVPR 2026)**、**ArbInterp (ICLR 2026)**、**VFIMamba (NeurIPS 2024)**。包含 15 段 `4096×2160` 1000fps 高难度运动片段，每段固定 **33 帧**（`0000.png`–`0032.png`），天然满足 $33 = 4 \times 8 + 1$，可无缝评测 $4\times (9\to 33)$、$8\times (5\to 33)$、$16\times (3\to 33)$。
- **官方获取方式**：
  - 访问官方仓库 `https://github.com/JihyongOh/XVFI` 下载独立的 **`X-TEST`** 压缩包（仅约 1.8GB，无需下载 `X-TRAIN`）。
- **标准目录组织结构**（同时兼容保留 `Type1/Type2/Type3` 子目录或直接扁平解压 `TEST01..TEST15`）：
  ```text
  /data/vfi_benchmarks/X4K1000FPS/
  └── test/
      ├── Type1/
      │   ├── TEST01_0045_f0433/
      │   │   ├── 0000.png
      │   │   └── ... (共 33 帧至 0032.png)
      │   └── ...
      ├── Type2/
      └── Type3/
  ```
- **生成 Manifest 命令**：
  ```bash
  python examples/wanvideo/vfi/benchmark/prepare_manifests.py xtest \
    --data_root /data/vfi_benchmarks/X4K1000FPS \
    --output_dir ./outputs/vfi_manifests \
    --interp_factors 4,8,16
  ```

---

### 1.4 `OpenVidHD-Val`（源隔离域内留出验证集）与扩展集（`VFITex` / `DAVIS-7`）
- **`OpenVidHD-Val`**：直接从服务器现有 `OpenVidHD` 视频目录按固定随机种子抽取 50 段 $\ge 65$ 帧视频，并同步输出 `openvidhd_val_exclude_filenames.txt` 防止训练数据泄漏：
  ```bash
  python examples/wanvideo/vfi/benchmark/prepare_manifests.py openvidhd-val \
    --videos_dir /path/to/OpenVidHD/videos \
    --metadata_csv /path/to/OpenVidHD/OpenVidHD.csv \
    --output_dir ./outputs/vfi_manifests \
    --num_videos 50 --clip_length 65 --interp_factors 4,8
  ```
- **`VFITex`（动态纹理） / `DAVIS-7`（VIDIM 9 帧 $8\times$ 协议）**：
  - `VFITex` 下载自 `https://github.com/danier97/ST-MFNet`；`DAVIS-7` 生成说明见 `https://vidim-interpolation.github.io/`。解压为 `<root>/<seq_name>/*.png` 后统一调用 `frame-folder` 子命令：
  ```bash
  python examples/wanvideo/vfi/benchmark/prepare_manifests.py frame-folder \
    --data_root /data/vfi_benchmarks/VFITex --dataset_name vfitex \
    --output_dir ./outputs/vfi_manifests --clip_lengths 65,0 --interp_factors 4
  ```

---

## 2. 纯离线评测模型权重准备流程（100% Pure Offline）

在**任意一台可联网的机器**（如本地开发机或集群登录节点）执行一次预下载打包：

```bash
python examples/wanvideo/vfi/benchmark/prepare_metric_weights.py \
  --download \
  --metric_weights_dir ./vfi_metric_weights
```

该目录结构如下（总计约 450MB，无任何 `cupy` 或 TensorFlow 依赖）：
```text
vfi_metric_weights/
├── weights_manifest.json          # 自动生成的 SHA256 校验清单
├── lpips/
│   ├── alexnet.safetensors        # DiffSynth-Studio/ImageMetrics
│   └── vgg.safetensors            # DiffSynth-Studio/ImageMetrics
├── fid/
│   └── model.safetensors          # InceptionV3 2048-D 权重
├── flolpips/
│   └── pwc_net.pth                # PWC-Net 光流权重 (配合内置纯 PyTorch 9x9 相关层)
└── fvd/
    └── i3d_torchscript.pt         # Kinetics-400 I3D TorchScript 权重
```

将 `vfi_metric_weights/` 拷贝至离线 8× A100 计算节点后，运行纯离线完整性与前向自检：

```bash
python examples/wanvideo/vfi/benchmark/prepare_metric_weights.py \
  --verify_offline \
  --metric_weights_dir /path/to/vfi_metric_weights \
  --device cuda
```

---

## 3. 开源对比方法（Baselines）离线部署与运行命令

所有外部适配器均读取相同的 `--manifest` 与 `--spatial_protocol {resize_crop_480p, native_pad}`，输出完全一致的 `predictions/<clip_id>/*.png` 与 `efficiency_summary.json`，随后统一交由 `evaluate_benchmark.py --offline` 打分。

| 方法 | 官方代码与预训练权重仓库 | 适配器启动示例（在其对应 Conda 环境执行） |
| :--- | :--- | :--- |
| **Wan2.1-Fun-1.3B-InP**<br>*(同底座预训练基线)* | `PAI/Wan2.1-Fun-1.3B-InP` (DiffSynth 原生支持) | `python examples/wanvideo/vfi/benchmark/run_benchmark_infer.py --offline --method wan_fun_inp --method_tag wan2.1_fun_1.3b_inp --manifest <manifest.json> --output_dir <out_dir> --base_dit_path <dit> --t5_path <t5> --vae_path <vae> --clip_path <clip> --tokenizer_path <tok> --spatial_protocol resize_crop_480p` |
| **RIFE v4.x**<br>*(ECCV'22 实时光流标杆)* | https://github.com/hzwer/Practical-RIFE (`train_log/` 权重包) | `python examples/wanvideo/vfi/benchmark/adapters/rife_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/Practical-RIFE --ckpt_path /path/to/Practical-RIFE/train_log --output_dir <out_dir> --spatial_protocol resize_crop_480p` |
| **GIMM-VFI**<br>*(NeurIPS'24 隐式连续运动)* | https://github.com/GSeanCDAT/GIMM-VFI (`gimmvfi_r_arb.pt`) | `python examples/wanvideo/vfi/benchmark/adapters/gimm_vfi_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/GIMM-VFI --ckpt_path /path/to/gimmvfi_r_arb.pt --output_dir <out_dir> --spatial_protocol resize_crop_480p` |
| **BiM-VFI**<br>*(CVPR'25 非均匀双向运动)* | https://github.com/KAIST-VICLab/BiM-VFI (`pretrained/bim_vfi.pth`) | `torchrun --standalone --nproc_per_node=8 examples/wanvideo/vfi/benchmark/adapters/bim_vfi_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/BiM-VFI --ckpt_path /path/to/BiM-VFI/pretrained/bim_vfi.pth --output_dir <out_dir> --spatial_protocol resize_crop_480p` *(单卡将 `torchrun ...` 换为 `python`)* |
| **EDEN**<br>*(CVPR'25 两步大运动扩散)* | https://github.com/bbldCVer/EDEN (`zhZ524/EDEN`: `eden.pt`) | `torchrun --standalone --nproc_per_node=8 examples/wanvideo/vfi/benchmark/adapters/eden_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/EDEN --ckpt_path /path/to/EDEN/checkpoints/eden.pt --output_dir <out_dir> --spatial_protocol resize_crop_480p` *(单卡将 `torchrun ...` 换为 `python`)* |
| **LDF-VFI**<br>*(CVPR'26 自回归块扩散)* | https://github.com/xypeng9903/LDF-VFI (`onecat-ai/LDF-VFI`: `transformer/` + `Wan2.1_VAE_cond_v2.pth`) | `torchrun --standalone --nproc_per_node=8 examples/wanvideo/vfi/benchmark/adapters/ldf_vfi_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/LDF-VFI --ckpt_path /path/to/LDF-VFI/transformer --cond_vae_path /path/to/LDF-VFI/Wan2.1_VAE_cond_v2.pth --output_dir <out_dir> --spatial_protocol resize_crop_480p` *(单卡直接将 `torchrun ...` 换为 `python`)* |
| **LDMVFI**<br>*(AAAI'24 潜在扩散 + VQ-FIGAN)* | https://github.com/danier97/LDMVFI (`ldmvfi-vqflow-f32-c256-concat_max.ckpt`) | `torchrun --standalone --nproc_per_node=8 examples/wanvideo/vfi/benchmark/adapters/ldmvfi_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/LDMVFI --ckpt_path /path/to/ldmvfi-vqflow-f32-c256-concat_max.ckpt --output_dir <out_dir> --spatial_protocol resize_crop_480p --ddim_steps 200 --ddim_eta 1.0 --seed 0` *(单卡直接将 `torchrun ...` 换为 `python`)* |

### 3.1 预览对比视频生成（自动出图 & 离线补建 / 多方法同屏对比）

- **多卡并行推理**：所有继承自 `ExternalVFIAdapter` 的适配器现均支持 `torchrun --standalone --nproc_per_node=8`（纯 CPU `gloo` 后端，12h 超时，自动按待处理 clip 均衡分片并汇总 `efficiency_summary.json` / `run_meta.json`）；单卡稳态测速时直接用 `python` 启动即可。
- **推理期自动保存预览**：所有外部适配器（继承自 `ExternalVFIAdapter`）与 `run_benchmark_infer.py` 均支持 `--save_preview_videos N`（默认 `4`，`0` 关闭、`<0` 全部）与 `--preview_fps <fps>`，在测速统计之后于 `<output_dir>/previews/` 下写出 `[Low-FPS | Pred | GT]` 对比 MP4。
- **从已有 `predictions/` 离线补建（单方法 / 多方法同屏）**：使用 `examples/wanvideo/vfi/benchmark/render_previews.py`：
  ```bash
  # 1) 针对某个已有 predictions/ 子文件夹补建单方法 previews/<clip_id>_<method_tag>.mp4
  python examples/wanvideo/vfi/benchmark/render_previews.py \
    --offline \
    --manifest <manifest.json> \
    --method_dirs <out_dir>/rife/predictions/<clip_id> \
    --fps 15

  # 2) 多方法同屏网格对比 [Low-FPS | RIFE | GIMM-VFI | Wan-VFI | GT]（自动带标题栏与 [KEY]/[INTERP] 帧标）
  python examples/wanvideo/vfi/benchmark/render_previews.py \
    --offline \
    --manifest <manifest.json> \
    --method_dirs <dir>/rife <dir>/gimm_vfi <dir>/wan_vfi_step30000 \
    --clip_ids <clip_id_1> <clip_id_2> \
    --layout grid --grid_cols 3 --fps 15 \
    --output_dir <dir>/compare_previews
  ```
- **一键检测可对比目录 + 交互/CLI 定向输出子集排行榜与对比视频（推荐）**：使用 `examples/wanvideo/vfi/benchmark/compare_benchmarks.py` 自动扫描 `./outputs/vfi_benchmarks`（按 `(manifest, spatial_protocol)` 分组并自动关联 `./outputs/vfi_manifests`、校验分辨率与共有预测 clips），输出至独立隔离目录 `<manifest_root>/comparisons/<run_name>/`（不覆盖主 `leaderboards/`）：
  ```bash
  # 1) 启动终端交互向导（按编号选分组与方法；执行前集中展示全部默认参数，回车即运行或输编号修改）
  python examples/wanvideo/vfi/benchmark/compare_benchmarks.py

  # 2) 仅列出当前所有可供对比的分组与方法就绪状态/核心指标
  python examples/wanvideo/vfi/benchmark/compare_benchmarks.py --list

  # 3) 非交互定向对比若干方法并同时导出 leaderboard + render_preview（自动匹配 manifest 与分辨率）
  python examples/wanvideo/vfi/benchmark/compare_benchmarks.py \
    --group davis_val_480p_65f_4x:resize_crop_480p \
    --methods rife eden '*framewise_token*step12500' wan2.2_vae_oracle \
    --action both \
    --compare_name token_vs_sota \
    --clip_ids breakdance parkour \
    --layout grid --grid_cols 3 --fps 15
  ```

### 3.2 `LDF-VFI` 离线测评补充说明

- **权重目录结构**（来自 HuggingFace `onecat-ai/LDF-VFI`）：
  ```text
  /path/to/LDF-VFI-weights/
  ├── transformer/                 # Diffusers 格式 DiT 目录（含 config.json 与 *.safetensors）
  └── Wan2.1_VAE_cond_v2.pth       # Conditional Wan2.1 VAE 解码器权重
  ```
  `ldf_vfi_adapter.py` 自动兼容 `--ckpt_path` 指向 `.../transformer` 或其父目录，且当 `--cond_vae_path` 省略时会自动在同级/父级目录查找 `Wan2.1_VAE_cond_v2.pth`；默认已启用官方评估配置（`--attention_type slide_chunk_all_block_2x1x1`、`--vae_type wan2_1_cond_v2`、`--sample_steps 16`、`--sigma_shift 8.0`、`--t_cond 0.1`、`--num_frames 60`、`--chunk_len 20`、`--tile_min_h 256`、`--tile_min_w 256`、`--tile_stride_h 192`、`--tile_stride_w 192`、`--vae_batch_size 16`、`--seed 42`），并默认复用 `vae` 作为 `lq_encoder` 以减半 VAE 显存占用。
- **运行环境隔离**：`ldf_vfi_adapter.py` 不依赖 `diffsynth`、`torchcodec` 或 `cupy`，直接在 LDF-VFI 对应 Conda 环境（`python=3.11, torch>=2.5.1, diffusers>=0.33.1, einops, safetensors, pillow, numpy, tqdm`）运行推理即可；推理结束后切回 `diffsynth-studio` 环境，执行 `evaluate_benchmark.py --offline` 与 `export_leaderboard.py` 完成统一口径打分与排行榜合并（**切勿混用** LDF-VFI 仓库自带 `calculate_metrics.py`/`calculate_fvd.py` 的分数）。

### 3.3 `EDEN` 离线测评补充说明

- **权重与源码结构**（源码 `https://github.com/bbldCVer/EDEN`，合并推理权重来自 HuggingFace `zhZ524/EDEN`）：
  ```text
  /path/to/EDEN/
  ├── configs/eval_eden.yaml       # 默认自动读取标定常数 (cos_sim_mean/std, vae_scaler/shift) 与 model_args
  ├── checkpoints/eden.pt          # HuggingFace zhZ524/EDEN 下载的合并权重（含 ckpt["eden"]，非训练阶段 eden_dit/eden_vae）
  └── src/models/EDEN.py           # 适配器直接进程内加载，无需修改 EDEN 仓库任何文件
  ```
  `eden_adapter.py` 同时兼容 `--ckpt_path` 指向 `.../eden.pt` 文件、指向含 `eden.pt` 的目录或省略（按 `eval_eden.yaml` 自动查找）；完整复现官方推理协议：先在 **unpadded** 帧上计算 `difference` 余弦相似度条件，再经官方 `InputPadder`（`mode="replicate"`, `divisor=32`）填充，采用官方非均匀 2 步 Euler 网格 `[0.0, 0.75, 1.0]`（`NFE=2/pair`，`4x/8x/16x` 经递归二分累加精确 NFE），默认 FP32（`--mixed_precision no`）与逐 clip `--seed 0`。
- **免老环境直接运行（零 `cupy`/`lpips`/`cv2`/`torchdiffeq`/强制 `xformers` 依赖）**：`eden_adapter.py` 绕过了官方 `src/utils/__init__.py` 中仅评测才用到的 `cal_metrics`/`flolpips`/`cupy` 级联导入，并内置纯 PyTorch Euler 积分与 `--attn_backend auto`（CUDA 下有 `xformers` 优先使用 `xformers`，缺失则自动回退 PyTorch 2.x 原生 `SDPA`，在 1080p/4K `native_pad` 下同样 $O(N)$ 显存不 OOM）。因此**可直接复用 `diffsynth-studio` Conda 环境运行**，无需额外配置旧版 `torch==2.0.1 + cupy-cuda11x + xformers==0.0.22`。
- **标准评测与排行榜合入（切勿使用官方 `EDEN/eval.py` 分数）**：官方 `EDEN/eval.py` 存在 SNU-FILM 截掉最后 1 组样本（`testlist[:-1]`）、单卡 `model.module` 报错、多卡尾部重复计权、`cal_lpips` 漏 `no_grad`、3D 体积 SSIM 与本框架口径不一致及仅支持 2× 三元组等问题。请统一通过 `eden_adapter.py` 将预测输出至 `${EVAL_ROOT}/${MANIFEST_STEM}/${PROTO}/eden`，再用 `evaluate_benchmark.py --offline` 与 `export_leaderboard.py` 统一打分并合入排行榜：
  ```bash
  # 1) 8 卡并行推理（测精准单卡稳态速度时换为 python）
  torchrun --standalone --nproc_per_node=8 \
    examples/wanvideo/vfi/benchmark/adapters/eden_adapter.py \
    --offline \
    --manifest ./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
    --repo_dir /path/to/EDEN \
    --ckpt_path /path/to/EDEN/checkpoints/eden.pt \
    --output_dir ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/resize_crop_480p/eden \
    --method_tag eden \
    --spatial_protocol resize_crop_480p \
    --height 480 --width 832 \
    --skip_existing

  # 2) 统一离线多维打分与排行榜更新
  torchrun --standalone --nproc_per_node=8 \
    examples/wanvideo/vfi/benchmark/evaluate_benchmark.py \
    --offline \
    --manifest ./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
    --pred_dirs ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/resize_crop_480p/eden \
    --spatial_protocol resize_crop_480p \
    --height 480 --width 832 \
    --metric_weights_dir ./vfi_metric_weights

  python examples/wanvideo/vfi/benchmark/export_leaderboard.py \
    --search_dirs ./outputs/vfi_benchmarks/davis_val_480p_65f_4x \
    --output_dir ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/leaderboards \
    --reference_method linear
  ```

### 3.4 `BiM-VFI` 离线测评补充说明

- **权重与源码结构**（源码 `https://github.com/KAIST-VICLab/BiM-VFI`，预训练权重 `bim_vfi.pth` 来自官方 README Google Drive 链接）：
  ```text
  /path/to/BiM-VFI/
  ├── cfgs/bim_vfi_benchmark.yaml      # 默认自动读取 feat_channels=32 与 resume 权重线索
  ├── pretrained/bim_vfi.pth           # 官方预训练权重（放入此处时可省略 --ckpt_path 自动发现）
  └── modules/components/bim_vfi/      # 适配器直接进程内加载，无需修改 BiM-VFI 仓库任何文件
  ```
  `bim_vfi_adapter.py` 同时兼容 `--ckpt_path` 指向 `.../bim_vfi.pth` 文件、指向含权重的目录或省略（按 `cfgs/bim_vfi_benchmark.yaml` 的 `resume` 与 `pretrained/bim_vfi.pth` 自动查找），并兼容 PyTorch 2.6+ `weights_only=False` 及多卡 `torchrun` / 单卡任意 `--device cuda:k`。
- **完整对齐官方推理协议（无双重 padding + 自适应 `pyr_level`）**：
  - 不做外部 reflect padding，直接将原始未填充 `[0, 1]` FP32 帧送入 `BiMVFI.forward(..., run_with_gt=False)`，完整保留官方“先在原图计算 `tenMean_`/`tenStd_` 标准化，再经 `InputPadder(divisor=2^(pyr_level+1))` 在归一化空间右下补零并逆裁剪”的前向流程；
  - 默认 `--pyr_level auto` 按输入短边对齐官方配置（`>=2160 -> 7` [X-Test 4K]、`>=1080 -> 6` [1080p]、`>=448 -> 5` [480p / SNU-FILM 720p]、`<448 -> 3` [Vimeo 256p]），并自动拦截最粗层特征图退化为 `1px` 触发 `backwarp.py` 除零的风险（也可显式传整数如 `--pyr_level 5` / `7` 覆盖）；多倍率（`4x`/`8x`/`16x`）原生按任意时刻 $t=m/R$ 直接前向（`NFE = R - 1` / 区间）。
- **免老环境直接运行（零 `cupy`/`basicsr`/`pyiqa`/`stlpips`/`wandb`/`moviepy`/`cv2` 依赖）**：`bim_vfi_adapter.py` 绕过了官方 `modules/__init__.py` → `base_model.py` 的全套训练/评测重型依赖，并通过 `--costvol_backend auto`（可选 `cupy` / `torch`）自动检测 CuPy 内核可用性——若缺失 `cupy` 或 NVCC，自动回退至与官方 `costvol.py` 数学等价（9×9 通道 **SUM**、FP32）的纯 PyTorch 算子，**可直接复用 `diffsynth-studio` 环境完成全套质量评测**。
  > **推理效率口径提示**：纯 PyTorch 回退与 CuPy 在全部质量指标上数值等价（`<1e-5`），但若需在排行榜中汇报 BiM-VFI 官方融合 CUDA 内核的稳态时延 `e2e_s`，请在安装对应版本 `cupy` 后用单卡 `python` 启动（`auto` 会自动启用 `cupy` 并在 `run_meta.json` 记录 `costvol_backend`）。
- **标准评测与排行榜合入（切勿使用官方 `BiM-VFI/main.py --cfg cfgs/bim_vfi_benchmark.yaml` 分数）**：官方评测代码存在 3D 体积 `ssim_matlab` 与标准 2D SSIM 口径不兼容、`validate()` 中 NIQE 未除以 `bs` 且未 `clip(0,1)` 导致 uint8 溢出、`benchmark()` 单卡无分布式汇总、`save_imgs: True` 写错目录且 `.replace('.', '_pred.')` 破坏路径、离线初始化拉取 `pyiqa/lpips` 权重崩溃及仅支持固定三元组/X-Test `0->32` 协议等问题。请统一通过 `bim_vfi_adapter.py` 生成标准 PNG 预测，再调用 `evaluate_benchmark.py --offline` 与 `export_leaderboard.py` 统一度量并入榜：
  ```bash
  # 1) 8 卡并行推理（测精准单卡稳态速度时换为 CUDA_VISIBLE_DEVICES=0 python）
  torchrun --standalone --nproc_per_node=8 \
    examples/wanvideo/vfi/benchmark/adapters/bim_vfi_adapter.py \
    --offline \
    --manifest ./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
    --repo_dir /path/to/BiM-VFI \
    --ckpt_path /path/to/BiM-VFI/pretrained/bim_vfi.pth \
    --output_dir ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/resize_crop_480p/bim_vfi \
    --method_tag bim_vfi \
    --spatial_protocol resize_crop_480p \
    --height 480 --width 832 \
    --skip_existing

  # 2) 统一离线多维打分与排行榜更新
  torchrun --standalone --nproc_per_node=8 \
    examples/wanvideo/vfi/benchmark/evaluate_benchmark.py \
    --offline \
    --manifest ./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
    --pred_dirs ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/resize_crop_480p/bim_vfi \
    --spatial_protocol resize_crop_480p \
    --height 480 --width 832 \
    --metric_weights_dir ./vfi_metric_weights

  python examples/wanvideo/vfi/benchmark/export_leaderboard.py \
    --search_dirs ./outputs/vfi_benchmarks/davis_val_480p_65f_4x \
    --output_dir ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/leaderboards \
    --reference_method linear
  ```

### 3.5 `LDMVFI` 离线测评补充说明

- **权重与源码结构**（源码 `https://github.com/danier97/LDMVFI`，预训练权重来自官方 README Google Drive 链接）：
  ```text
  /path/to/LDMVFI/
  ├── configs/ldm/ldmvfi-vqflow-f32-c256-concat_max.yaml   # 默认自动读取模型结构配置
  └── ldmvfi-vqflow-f32-c256-concat_max.ckpt               # 官方预训练权重（经 --ckpt_path 指定）
  ```
- **运行环境隔离（`cupy` `dsepconv` 依赖）**：`LDMVFI` 的 `VQFlowNet` 解码器强依赖 `cupy_module/dsepconv.py`（自定义 CuPy CUDA 核）。请在 **LDMVFI 隔离 Conda 环境**（安装有 `cupy`、`taming-transformers`、`omegaconf`、`pytorch-lightning` 等）中运行 `ldmvfi_adapter.py` 产出标准 lossless PNG；推理完成后切回 `diffsynth-studio` 环境，调用 `evaluate_benchmark.py --offline` 与 `export_leaderboard.py` 统一打分入榜。
- **已知官方 `evaluate.py` / `evaluate_vqm.py` 缺陷（切勿混用官方分数）**：官方代码存在 `VQFlowNetInterface.encode()` 跨分辨率不重置 `h_padded/w_padded/pad_h/pad_w`、`calc_lpips`/`calc_flolpips` 每帧重复实例化模型、全量测试集预加载至 GPU 易 OOM、`Snufilm_*` 硬编码路径切片、`os.listdir()` 未排序、`torch.load` 缺 `map_location='cpu'` / `weights_only=False`、`DDIMSampler.register_buffer` 硬编码 `torch.device("cuda")`、默认未固定随机种子且仅支持 $2\times$ 三元组（无 $4\times/8\times/16\times$ 及 `FID/FVD/JumpRatio`）。请统一通过修复后的 `ldmvfi_adapter.py`（已补齐 `ema_scope()`、真实 `get_learned_conditioning` / `decode_first_stage` 接口、padding 状态重置、`--ddim_eta 1.0` 对齐官方默认、`--seed 0` 可复现及 `torch.cuda.set_device` 隔离）完成测评：
  ```bash
  # 1) 在 LDMVFI 环境中执行 8 卡并行推理（测精准单卡稳态速度时换为 CUDA_VISIBLE_DEVICES=0 python）
  torchrun --standalone --nproc_per_node=8 \
    examples/wanvideo/vfi/benchmark/adapters/ldmvfi_adapter.py \
    --offline \
    --manifest ./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
    --repo_dir /path/to/LDMVFI \
    --ckpt_path /path/to/ldmvfi-vqflow-f32-c256-concat_max.ckpt \
    --output_dir ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/resize_crop_480p/ldmvfi \
    --method_tag ldmvfi \
    --spatial_protocol resize_crop_480p \
    --height 480 --width 832 \
    --ddim_steps 200 --ddim_eta 1.0 --seed 0 \
    --skip_existing

  # 2) 切回 diffsynth-studio 环境执行统一离线多维打分与排行榜更新
  torchrun --standalone --nproc_per_node=8 \
    examples/wanvideo/vfi/benchmark/evaluate_benchmark.py \
    --offline \
    --manifest ./outputs/vfi_manifests/davis_val_480p_65f_4x.json \
    --pred_dirs ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/resize_crop_480p/ldmvfi \
    --spatial_protocol resize_crop_480p \
    --height 480 --width 832 \
    --metric_weights_dir ./vfi_metric_weights

  python examples/wanvideo/vfi/benchmark/export_leaderboard.py \
    --search_dirs ./outputs/vfi_benchmarks/davis_val_480p_65f_4x \
    --output_dir ./outputs/vfi_benchmarks/davis_val_480p_65f_4x/leaderboards \
    --reference_method linear
  ```

---

## 4. 自有 Low-FPS 测试视频文件夹多方法推理、480p/1080p 与时延剖析（无 GT，丢弃音频）

若你在某个文件夹下有一批自有低帧率输入视频（无高帧率 GT，可能含音频或混合分辨率/横竖屏），可直接复用本框架完成多方法推理、无音频 MP4/PNG 导出、480p & 1080p 测试与分阶段时延汇总：

### 4.1 关键能力与约定
- **无 GT Low-FPS 清单（`prepare_manifests.py low-fps-videos`）**：1:1 passthrough 探测帧数/FPS/分辨率（完全忽略音频、杜绝 FFmpeg CFR 重复帧）。
  - `--first_window_only`（默认 `--window_low_frames 17`、`--interp_factor 4`，即 **17→65 帧**）：默认严格要求视频 `>= 17` 帧（不足 17 帧自动跳过并打印清单，保证 17→65 帧时延均值口径完全统一）；附加 `--allow_short_clips` 可按实际帧数 `K -> (K-1)*4+1` 保留短片。
  - 省略 `--first_window_only`（或传 `--clip_mode full`）则推理完整视频。
- **480p & 1080p 空间协议（不裁剪、横竖屏自适应）**：
  - `scale_480p` / `scale_1080p`：按短边等比缩放至 `480` / `1080`（长边取偶数兼容 H.264，如 16:9 → `854×480` / `1920×1080`，9:16 → `480×854` / `1080×1920`；原片已达目标尺寸且宽高为偶数时零缩放直通）；各模型内部按各自整除粒度 Pad 后在输出时精确裁回目标尺寸。
- **严格丢弃音频 & 智能输出产物**：
  - 全部输出 MP4（`videos/<clip_id>.mp4`、`input_low/<clip_id>.mp4`、`previews/*.mp4`、`compare_previews/*.mp4`）均使用 `-an` 与 `macro_block_size=1`（偶数尺寸零隐式改尺寸）原子写出，**不含任何音频轨**。
  - **全部导出 MP4 默认保持原输入 FPS（不乘倍率）**：在无 GT `low_fps_input` 模式下，`videos/<clip_id>.mp4`、`input_low/<clip_id>.mp4`、`<method>/previews/*.mp4` 与 `compare_previews/*.mp4` 默认均保持原输入视频 FPS（`--video_fps_mode auto` / `--preview_fps_mode auto` / `--fps_mode auto`，一键脚本默认 `VIDEO_FPS_MODE=input` / `PREVIEW_FPS_MODE=input` / `COMPARE_FPS_MODE=input`，不再自动放大为 4× FPS；如需 4× 帧率可传 `=output`，或用 `--output_fps` / `--preview_fps` / `--fps` 指定固定数值）。
  - PNG 智能默认（`--save_pngs auto`）：首窗口模式默认同时保存无损 PNG（`predictions/<clip_id>/0000.png..0064.png`），全视频模式默认仅存 MP4（可显式传 `--save_pngs true` 开启）。
- **时延记录与分阶段剖析**：
  - 纯模型推理 CUDA 同步计时（含内部 Pad/Unpad，排除磁盘读视频/写 MP4 与 PNG）。
  - 我们的方法（`wan_vfi`）自动记录 `encoder_s`、`dit_s`（含 `dit_per_step_s`；非对称 KV-Cache 开启时拆分 `vfi_cond_prefill_s` / `dit_denoise_s`）、`decoder_s`、`pad_overhead_s`、各阶段占比与峰值显存；由 `export_latency_report.py` 导出全方法 E2E 表与分阶段表（`latency_summary.{md,csv,json}`）。

### 4.2 一键多方法编排脚本（支持跨 Conda 环境与多个 `wan_vfi` Checkpoint）

```bash
# 默认：首窗口 17->65 帧、同时跑 480p 与 1080p（1080p 对 wan_vfi 自动开 --tiled）、8 卡并发 + warmup=1
# （如需单卡零争抢稳态测速，将 NUM_GPUS=8 改为 NUM_GPUS=1）
VIDEOS_DIR=/path/to/my_low_fps_videos \
FIRST_WINDOW_ONLY=1 \
PROTOCOLS=scale_480p,scale_1080p \
NUM_GPUS=8 \
WARMUP_RUNS=1 \
DIT_CKPT=./models/train/vfi_sel_5b_main100k_lr1e5/framewise_token/step-12500.safetensors \
PROMPT_CACHE=./models/train/vfi_sel_5b_main100k_lr1e5/fixed_prompt_context.pt \
RIFE_REPO_DIR=/path/to/Practical-RIFE RIFE_CKPT_PATH=/path/to/Practical-RIFE/train_log \
GIMM_REPO_DIR=/path/to/GIMM-VFI GIMM_CKPT_PATH=/path/to/gimmvfi_r_arb.pt \
BIM_REPO_DIR=/path/to/BiM-VFI BIM_CKPT_PATH=/path/to/BiM-VFI/pretrained/bim_vfi.pth \
EDEN_REPO_DIR=/path/to/EDEN EDEN_CKPT_PATH=/path/to/EDEN/checkpoints/eden.pt \
LDF_REPO_DIR=/path/to/LDF-VFI LDF_CKPT_PATH=/path/to/LDF-VFI/transformer LDF_CONDA_ENV=ldf_vfi \
LDMVFI_REPO_DIR=/path/to/LDMVFI LDMVFI_CKPT_PATH=/path/to/ldmvfi-vqflow-f32-c256-concat_max.ckpt LDMVFI_CONDA_ENV=ldmvfi \
bash examples/wanvideo/vfi/benchmark/scripts/run_custom_videos_suite.sh
```

> 产物目录结构（以 `my_videos_first17_4x` 为例）：
> - `./outputs/vfi_custom_eval/my_videos_first17_4x/latency_reports/latency_summary.{md,csv,json}`（含 480p/1080p 全方法 E2E 表 + `wan_vfi` 分阶段时延表）
> - `./outputs/vfi_custom_eval/my_videos_first17_4x/{scale_480p,scale_1080p}/input_low/<clip>.mp4`（预处理后低帧率无音频参考）
> - `./outputs/vfi_custom_eval/my_videos_first17_4x/{scale_480p,scale_1080p}/<method_tag>/videos/<clip>.mp4`（各方法独立无音频结果 MP4）
> - `./outputs/vfi_custom_eval/my_videos_first17_4x/{scale_480p,scale_1080p}/<method_tag>/predictions/<clip>/0000.png..0064.png`（首窗口默认无损 PNG）
> - `./outputs/vfi_custom_eval/my_videos_first17_4x/{scale_480p,scale_1080p}/compare_previews/<clip>_compare.mp4`（多方法同屏无 GT 对比 MP4）

### 4.3 分步独立命令（按需在各自 Conda 环境单独执行）

```bash
# 1) 扫描文件夹生成无 GT 首窗口 17->65 清单（省略 --first_window_only 则跑全视频）
python examples/wanvideo/vfi/benchmark/prepare_manifests.py low-fps-videos \
  --videos_dir /path/to/my_low_fps_videos \
  --dataset_name my_videos \
  --interp_factor 4 \
  --first_window_only \
  --window_low_frames 17 \
  --output_dir ./outputs/vfi_manifests

# 2) 运行我们的方法（480p 不开 tiled；1080p 加 --tiled）
torchrun --standalone --nproc_per_node=8 \
  examples/wanvideo/vfi/benchmark/run_benchmark_infer.py \
  --offline \
  --manifest ./outputs/vfi_manifests/my_videos_first17_4x.json \
  --output_dir ./outputs/vfi_custom_eval/my_videos_first17_4x/scale_1080p/wan_vfi_token \
  --method wan_vfi --method_tag wan_vfi_token \
  --dit_checkpoint /path/to/step-12500.safetensors \
  --cached_prompt_emb_path /path/to/fixed_prompt_context.pt \
  --spatial_protocol scale_1080p --tiled \
  --warmup_runs 1 --skip_existing

# 3) 运行任意外部适配器（例如 RIFE / LDF-VFI / LDMVFI 等，在其对应 Conda 环境执行）
torchrun --standalone --nproc_per_node=8 \
  examples/wanvideo/vfi/benchmark/adapters/rife_adapter.py \
  --offline \
  --manifest ./outputs/vfi_manifests/my_videos_first17_4x.json \
  --repo_dir /path/to/Practical-RIFE --ckpt_path /path/to/Practical-RIFE/train_log \
  --output_dir ./outputs/vfi_custom_eval/my_videos_first17_4x/scale_1080p/rife \
  --spatial_protocol scale_1080p --warmup_runs 1 --skip_existing

# 4) 汇总全部方法端到端时延与我们方法分阶段时延表（Markdown / CSV / JSON）
python examples/wanvideo/vfi/benchmark/export_latency_report.py \
  --search_dirs ./outputs/vfi_custom_eval/my_videos_first17_4x \
  --output_dir ./outputs/vfi_custom_eval/my_videos_first17_4x/latency_reports

# 5) 渲染无 GT 多方法同屏对比 MP4（自动兼容 PNG 与 MP4 输出，无音频）
python examples/wanvideo/vfi/benchmark/render_previews.py \
  --offline --no_gt --labels --layout grid \
  --manifest ./outputs/vfi_manifests/my_videos_first17_4x.json \
  --method_dirs \
    ./outputs/vfi_custom_eval/my_videos_first17_4x/scale_1080p/rife \
    ./outputs/vfi_custom_eval/my_videos_first17_4x/scale_1080p/wan_vfi_token \
  --output_dir ./outputs/vfi_custom_eval/my_videos_first17_4x/scale_1080p/compare_previews
```
