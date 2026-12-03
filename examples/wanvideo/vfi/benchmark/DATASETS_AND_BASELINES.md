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
| **BiM-VFI**<br>*(CVPR'25 非均匀双向运动)* | https://github.com/KAIST-VICLab/BiM-VFI | `python examples/wanvideo/vfi/benchmark/adapters/bim_vfi_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/BiM-VFI --ckpt_path /path/to/bim_vfi.pth --output_dir <out_dir> --spatial_protocol resize_crop_480p` |
| **EDEN**<br>*(CVPR'25 两步大运动扩散)* | https://github.com/bbldCVer/EDEN (`checkpoints/`) | `python examples/wanvideo/vfi/benchmark/adapters/eden_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/EDEN --ckpt_path /path/to/EDEN/checkpoints --output_dir <out_dir> --spatial_protocol resize_crop_480p --use_official_cli` |
| **LDF-VFI**<br>*(CVPR'26 自回归块扩散)* | https://github.com/xypeng9903/LDF-VFI (`Wan2.1_VAE_cond_v2.pth` + DiT) | `python examples/wanvideo/vfi/benchmark/adapters/ldf_vfi_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/LDF-VFI --ckpt_path /path/to/ldf_dit.pth --cond_vae_path /path/to/Wan2.1_VAE_cond_v2.pth --output_dir <out_dir> --spatial_protocol resize_crop_480p` |
| **LDMVFI**<br>*(AAAI'24 潜在扩散 + VQ-FIGAN)* | https://github.com/danier97/LDMVFI (`ldmvfi-vqflow-f32-c256-concat_max.ckpt`) | `python examples/wanvideo/vfi/benchmark/adapters/ldmvfi_adapter.py --offline --manifest <manifest.json> --repo_dir /path/to/LDMVFI --ckpt_path /path/to/ldmvfi-vqflow-f32-c256-concat_max.ckpt --output_dir <out_dir> --spatial_protocol resize_crop_480p` |

### 3.1 预览对比视频生成（自动出图 & 离线补建 / 多方法同屏对比）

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
