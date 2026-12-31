# VFI 训练数据量化、四阶段漏斗精选与多源合成系统技术文档

> 本文档面向**后续方案优化**与**论文 Method / Appendix 撰写**，系统梳理 `examples/wanvideo/vfi/data_curation/` 的研究动机、四阶段漏斗筛选方法、六维量化数学定义、多源扩展与 2.5D 物理合成管线、输出文件规范、8× A100 工程架构及实测性能调优方向。

---

## 1. 研究动机与核心设计思想

### 1.1 随机采样 OpenVidHD 的四大核心瓶颈
在 4× 插帧（65 帧 GT $\leftrightarrow$ `[::4]` 抽帧 17 帧关键帧，480×832 分辨率）生成式 VFI 训练中，直接对原始 `OpenVidHD`（约 43.35 万条视频）随机裁剪 65 帧片段会引入严重的数据噪声与梯度的无效消耗：
1. **跨镜头硬切（Shot Cuts）**：单条视频内部若包含场景切变，模型在硬切前后帧间被迫学习“凭空突变”而非物理连续运动，导致推理时产生闪烁或结构崩塌。
2. **时序重复与卡顿帧（3:2 Pulldown / Frame Drops）**：大量网络视频存在转码插帧遗留的静止重复帧（相邻帧像素差接近 0），导致网络在插值帧学到“直接复制邻帧”的退化捷径。
3. **纯刚性相机平移与静止画面（Low Information Gain）**：大量视频仅含缓慢相机平移或几乎静止，线性像素混合即可达到 $>36\text{ dB}$ PSNR，对提升复杂非刚性前景插帧能力几乎无信息增益。
4. **24fps 快门运动模糊与大遮挡稀缺**：常规 24fps 视频在高速前景运动下常伴随严重动态模糊，使插值目标本身退化；同时复杂多层遮挡/去遮挡（disocclusion）与细长遮挡物（栅栏、树枝）样本比例过低。

### 1.2 五项核心设计原则
1. **窗口级时空锁定（Window-Pinned Training）**：最小数据单元不再是整条视频，而是无硬切的精确窗口 `(path, start_frame, end_frame, sample_stride)`，彻底杜绝训练期随机采到切变或静态片段。
2. **硬门控与软排序解耦（Hard Gates + Soft Ranking）**：先通过确定性物理/视觉缺陷门控剔除脏样本，再以六维连续指标构造综合质量分 $Q_{\text{VFI}} \in [0, 1]$ 并做难度分层采样。
3. **相机运动剥离（Camera-Motion Decoupling）**：通过 6-DoF 仿射变换拟合剥离背景相机平移/缩放，仅以**前景残差光流**与**拉格朗日粒子加速度**衡量真实插帧难度，避免高分池被“纯航拍/镜头横移”占满。
4. **防泄漏优先（Leakage-Free First）**：在任何抽样或打分之前优先剔除验证集黑名单；接入外部高帧率数据集时额外使用路径黑名单 + 64-bit 感知哈希（dHash）与公开评测集逐一比对拦截。
5. **打分与导出解耦（Zero Re-Decode Re-Curation）**：重计算的解码与 SEA-RAFT 推理仅执行一次（落盘 `window_scores.jsonl`）；后续调整筛选阈值、运动分桶比例、多源混合权重或构建消融/退火子集均可基于评分表在秒级内完成，无需重跑视频解码。

---

## 2. 端到端系统架构与四阶段筛选漏斗

### 2.1 全链路数据流架构

```mermaid
flowchart TD
    S0_IN["原始语料: OpenVidHD.csv (433K) + 排除列表"] --> S0["Stage 0: 纯 CPU 元数据预过滤 (防泄漏 / fps / 美学 / 标题黑名单)"]
    S0 -->|"MODE=pilot 确定性采样 5,000"| POOL["Pre-CUDA 并行解码池 (posix_spawn + AF_UNIX + 容器预检)"]
    S0 -->|"MODE=full 全量分片 (8 GPUs)"| POOL
    POOL -->|"240x416 RGB 代理帧 (最多前 600 帧)"| S1["Stage 1 (GPU): 单镜头切分 + 多步长滑窗 + 10 项硬门控 + 区间 NMS"]
    S1 -->|"<= 4 个干净窗口/视频"| S2["Stage 2 (GPU SEA-RAFT iters=4): 仿射相机流剥离 + 拉格朗日非线性 + 遮挡不确定性"]
    S2 --> WS["scores/window_scores.jsonl (单遍落盘, 断点续跑)"]

    EXT["外部 HFR 库 (X-TRAIN / BVI-DVC / SportsSloMo / Inter4K)"] --> ING["ingest_external_datasets.py (dHash 防泄漏 + 多步长扩展)"]
    SYN["高分辨率静图 / 程序化纹理"] --> PAR["synthesize_parallax_vfi.py (2.5D 多层视差与薄遮挡合成)"]
    ING --> WS_MULTI["多源评分 JSONL 合并"]
    PAR --> WS_MULTI
    WS --> WS_MULTI

    WS_MULTI --> S3["Stage 3: build_curated_manifest.py (复检 + 来源/难度双层分层抽样)"]
    S3 --> P_MAIN["curated_main_100k.jsonl (Stage-1 主训练集)"]
    S3 --> P_ABL["curated_ablation_50k.jsonl (严格嵌套子集)"]
    S3 --> P_ANN["curated_anneal_20k.jsonl (Stage-2 零 Easy 高锐度退火集)"]
    S0 -->|"Pilot / Exp-D0 等大随机抽样"| P_RAND["random_baseline_*.jsonl (未过滤随机裁切对照)"]

    P_MAIN --> DS["OpenVidHDVFIDataset (紧凑 NumPy 窗口锁定 + 多源加载)"]
    P_ANN --> DS
```

### 2.2 核心模块索引

| 模块路径 | 核心职责 |
| :--- | :--- |
| [`schema.py`](schema.py) | 定义 `MOTION_BUCKETS`、14 个 `DEFAULT_CAPTION_BLACKLIST_KEYWORDS`、硬门控配置 `CurationGateConfig`、三档预设 `PRESET_SPECS` 与窗口记录 `CuratedWindowRecord`（含可选 `orig_width`/`orig_height`） |
| [`enrich_manifest_resolution.py`](enrich_manifest_resolution.py) | 免像素解码并行头部探测工具（PIL / OpenCV / `ffprobe` / `decord` 回退）：按唯一媒体去重探测原生 `(orig_width, orig_height)`、生成轻量侧车缓存 `<manifest>.res_cache.json` 或回写 JSONL，并打印分库 1080p/720p/480p 零放大档位审计表 |
| [`_video_decode_worker.py`](_video_decode_worker.py) | 零 PyTorch 隔离解码池 `FaultTolerantVideoDecodePool`：MP4 容器预检、`posix_spawn` + `AF_UNIX` 无 `pickle` 有界二进制 IPC、`vr.next()` 顺序解码、超时/崩溃自动重建 |
| [`quality_metrics.py`](quality_metrics.py) | 六维指标与 GPU 算子实现：单镜头切分、无 cuDNN 依赖 `_sobel_3x3_valid`、分块零原子直方图、线性插值增益、离线安全 `SEA-RAFT` 后端、仿射相机流剥离、拉格朗日加速度、综合分 $Q_{\text{VFI}}$ |
| [`score_openvidhd.py`](score_openvidhd.py) | 8× A100 无 NCCL 分布式流式扫描器：Stage 0/1/2 执行、原子 `.rank_done_XX.json` 同步、逐条 `flush` 断点续跑、合成 GPU 自检与 `_StageWatchdog` 卡顿堆栈诊断 |
| [`build_curated_manifest.py`](build_curated_manifest.py) | Stage 3 精选构建器：去重、预设门槛复筛、来源×分桶双层分层抽样、嵌套子半集 `subsample_nested_half`、等大随机基线导出与审计报告生成 |
| [`ingest_external_datasets.py`](ingest_external_datasets.py) | 外部高帧率（`video` / `frame_dir`）多步长接入器，内置路径黑名单 + 64-bit dHash 防泄漏检查 |
| [`synthesize_parallax_vfi.py`](synthesize_parallax_vfi.py) | 2.5D 多层视差遮挡合成器，生成含二阶加速度、旋转缩放、薄遮挡物与可选线性光快门积分的 65 帧 PNG 序列 |
| [`visualize_curation.py`](visualize_curation.py) | 零依赖向量 SVG/PNG 统计图表、自动诊断引擎、分桶帧序列/误差热图拼图、`2×2` MP4 预览及单文件 HTML 报告生成器 |
| [`../scripts/curate_openvidhd_8xa100.sh`](../scripts/curate_openvidhd_8xa100.sh) | 一键启动脚本，支持 `MODE=pilot` / `full` / `synth` / `curriculum` |
| [`../dataset.py`](../dataset.py) | `OpenVidHDVFIDataset`：基于紧凑 NumPy 数组加载窗口锁定清单与多源 `key=dir` 映射，消除 8 卡 `fork` CoW 内存膨胀 |

---

## 3. 四阶段量化指标与数学定义（Paper-Ready Specification）

### Stage 0：元数据预过滤（纯 CPU）
在读取视频前对全量元数据进行确定性粗筛（函数 [`stage0_filter_openvidhd_metadata`](score_openvidhd.py#L77-L216)）：
1. **防泄漏与最短帧门控**：优先剔除 `--exclude_list`（如 `openvidhd_val_exclude_filenames.txt`）中的路径及同名文件；若元数据提供总帧数且 `< 65`（`num_frames`）直接剔除。
2. **Pilot 确定性子采样**（仅当指定 `--max_source_videos N` 时）：使用 `random.Random(pilot_seed=42)` 在质量门控**之前**抽取 $N$ 条并按路径排序，使 Pilot 能真实测量各门控的实际淘汰比例。
3. **元数据质量门槛**：
   - 帧率过滤：`fps > 0` 且 `fps < 20.0` 剔除；
   - 美学分过滤：`aesthetic_score < 4.0` 剔除；
   - 文本标题黑名单（14 个关键词，大小写不敏感子串匹配）：
     `slideshow`, `slide show`, `split screen`, `split-screen`, `collage`, `screen recording`, `screencast`, `powerpoint`, `whiteboard animation`, `logo animation`, `title card`, `lyric video`, `static image`, `still photograph`。

---

### Stage 1：隔离解码、单镜头切分与硬质量门控

#### 3.1.1 容器预检与代理尺度解码
- **亚毫秒 MP4 容器预检（`fast_validate_video_container`）**：在 FFmpeg/`decord` 打开文件前，遍历 ISO-BMFF 顶层 Box，直接拦截 `< 1 KB` 空/残片文件、`> 500 MB` 异常超大文件、非 ASCII 损坏 Box 头、长度越界截断（`offset + box_size > file_size`）以及缺少 `moov` 或 `mdat`/`moof` 的损坏 MP4。
- **代理尺度解码**：最多读取前 `max_decode_frames = 600` 帧（不足 65 帧抛出异常跳过），等比中心裁剪并缩放到 **`240×416`**（480p `480×832` 的精确 $1/2$ 尺度），控制内存与后续 GPU 光流耗时。

#### 3.1.2 无硬切单镜头切分（`segment_single_shots`）
在 GPU 上将 `240×416` RGB 张量记为 $I_t \in [0, 255]^{3 \times H_p \times W_p}$，计算相邻帧跳变信号：
- **全局像素 L1 差**：
  $$d_t^{\text{L1}} = \frac{1}{3 H_p W_p} \left\| I_{t+1} - I_t \right\|_1$$
- **4×4 空间网格 16-bin RGB 直方图距离**：将每帧划分为 $4 \times 4$ 个空间网格（共 $48$ 个通道-网格单元），统计 16 阶量化直方图 $h_t^{(c)} \in \Delta^{15}$，计算归一化 L1 距离：
  $$d_t^{\text{hist}} = \frac{1}{2 \cdot 48} \sum_{c=1}^{48} \left\| h_{t+1}^{(c)} - h_t^{(c)} \right\|_1 \in [0, 1]$$
- **局部峰值比与硬切判定**：在半径 `win_rad = 8` 的邻域（不含 $t$）上取局部中位数 $\tilde{d}_t^{\text{L1}}$ 与 $\tilde{d}_t^{\text{hist}}$，定义：
  $$r_t^{\text{L1}} = \frac{d_t^{\text{L1}}}{\max(\tilde{d}_t^{\text{L1}},\, 0.5)}, \qquad r_t^{\text{hist}} = \frac{d_t^{\text{hist}}}{\max(\tilde{d}_t^{\text{hist}},\, 0.03)}$$
  当满足下列任一条件时在 $t+1$ 处切断镜头，仅保留长度 $\ge 65$ 帧的连续子段：
  1. $d_t^{\text{hist}} \ge 0.42 \;\land\; r_t^{\text{hist}} \ge 2.5$；
  2. $d_t^{\text{L1}} \ge 18.0 \;\land\; r_t^{\text{L1}} \ge 6.0$；
  3. $r_t^{\text{L1}} \ge 9.0 \;\land\; d_t^{\text{L1}} \ge 10.0$。

#### 3.1.3 多步长滑窗、10 项硬门控与区间 NMS
- **滑窗与 HFR 双步长挖掘**：在每个无硬切镜头内以 `window_step = 32` 滑动取 65 帧窗口（`sample_stride = 1`）。若源视频 `fps >= 48.0` 且镜头长度 $\ge 129$ 帧，额外以 `sample_stride = 2`（跨度 `129` 帧隔帧采样 65 帧）构造候选窗口，以放大有效位移并利用高帧率低快门模糊优势。
- **D1 时序完整性指标**：
  - `cut_peak_ratio` $= \max_t d_t^{\text{L1}} / \max(\operatorname{median}_t d_t^{\text{L1}},\, 0.5)$，与 `hist_cut_max` $= \max_t d_t^{\text{hist}}$；
  - `dup_ratio`：当片段确有运动（$\max_t d_t^{\text{L1}} > 1.8$ 且 $\operatorname{median}_t d_t^{\text{L1}} > 0.8$）时，统计 $d_t^{\text{L1}} < \max(0.55,\, 0.08 \cdot \operatorname{median}_t d_t^{\text{L1}})$ 的过渡比例，捕获 3:2 pulldown 与掉帧卡顿。
- **D2 空间干净度与清晰度指标（BT.601 亮度 $Y$）**：
  - `letterbox_ratio`：上下/左右边缘（各至多 $1/3$）满足时序-空间标准差 $< 2.5$ 且均值 $< 18.0$（黑边）或 $> 242.0$（白边）的恒定边框面积占比；后续空间指标均在去除边框后的有效区域 $Y_{\text{act}}$ 上计算。
  - `sharpness` 与 `blur_ratio`：采用无 cuDNN 依赖的精确 3×3 Sobel 切片梯度幅值 $G_t = \sqrt{G_{x,t}^2 + G_{y,t}^2 + 10^{-6}}$，定义平均锐度 $\text{sharpness} = \overline{G}$ 与插值/关键帧锐度比：
    $$\text{blur\_ratio} = \frac{\text{mean}_{t \notin 4\mathbb{Z}}(G_t)}{\max(\text{mean}_{t \in 4\mathbb{Z}}(G_t),\, 10^{-3})}$$
  - `overlay_ratio`：免 OCR 静态台标/固定字幕检测——当场景中位数帧间运动 $> 1.5$ 时，定位时序标准差 $\operatorname{std}_t(Y_{\text{act}}) < 3.0$ 且平均梯度 $\overline{G} > 38.0$ 的静止强边缘，经 $5\times 5$ 最大池化膨胀覆盖文字内部后计算面积占比。
  - `blockiness`：8×8 宏块边界伪影指数，分别计算水平与垂直方向在 `mod 8 == 7` 边界处的平均邻像素差与非边界平均差的比值（分母下限 `0.25`），取均值。
- **D5 线性插值信息增益**：以 17 个关键帧（`[::4]`）在像素空间做线性混合得到 48 个中间预测帧，计算平均 PSNR（`linear_psnr`）及插帧信息增益：
  $$H_{\text{VFI}} = \operatorname{clip}\!\left(36.0 - \text{linear\_psnr},\; 0.0,\; 20.0\right)$$

**硬质量门控默认配置表（`CurationGateConfig`）**：

| 门控字段 | 默认阈值 | 拒绝原因标签 (`reject_reason`) | 针对的数据缺陷 |
| :--- | :--- | :--- | :--- |
| `max_cut_peak_ratio` & `hist_cut_max` | `>= 6.0` 且 `>= 0.20` | `shot_cut_peak` | 窗口内漏网硬切 |
| `max_hist_cut_dist` | `>= 0.42` | `shot_cut_hist` | 场景分布突变 |
| `max_dup_ratio` | `> 0.02` | `duplicate_frames` | 3:2 pulldown / 掉帧卡顿 |
| `max_letterbox_ratio` | `> 0.18` | `letterbox_bars` | 宽银幕上下黑边 / 竖屏侧边条 |
| `max_overlay_ratio` | `> 0.12` | `static_overlay` | 电视台标 / 固定硬字幕 / 水印 |
| `min_sharpness` | `< 15.0` | `low_sharpness` | 全局失焦 / 过模糊视频 |
| `min_blur_ratio` | `< 0.78` | `midframe_motion_blur` | 中间帧相对关键帧严重拖影模糊 |
| `max_blockiness` | `> 1.65` | `compression_blockiness` | 低码率 H.264 块效应压缩损伤 |
| `max_linear_psnr` | `> 36.0` | `trivial_static` | 静止或几乎无插帧信息增益片段 |
| `min_aesthetic_score` | `< 4.0` | `low_aesthetic` | 低美学质量样本 |

- **预排序与时间区间 NMS**：通过门控的候选窗口按
  $$\text{pre\_rank} = 0.4 \min\!\left(\max\!\left(\frac{\text{sharpness} - 20.0}{80.0},\, 0\right),\, 1\right) + 0.6 \min\!\left(\frac{H_{\text{VFI}}}{16.0},\, 1\right) + 0.08 \cdot \mathbb{I}[\text{sample\_stride} > 1]$$
  降序排列，执行不重叠时间区间 NMS，Stage 1/2 打分阶段每条源视频最多保留 `max_windows_per_video = 4` 个窗口送入 Stage 2 落盘（Stage 3 构建训练集时默认再按每源视频 `2` 个控制多样性）。
  - **Stage-1 视频级预计算优化**：在 `extract_stage1_candidates_on_device` 中通过 `precompute_video_stage1_maps` 对整段视频一次性计算亮度、黑边裁剪与逐帧 Sobel 梯度幅值，滑窗先经单次同步的锐度/模糊比/线性 PSNR 早退门控，再仅对存活窗口计算 `overlay_ratio` 与 `blockiness`，大幅减少冗余卷积与 CUDA-CPU 同步停顿。

---

### Stage 2：`SEA-RAFT` 深度运动复杂度量化与综合评分

对通过 Stage 1 的窗口，仅需提取 17 个关键帧（$t = 4k$）与 16 个中点帧（$t = 4k+2$）共 33 帧，构建 $3K = 48$ 个帧对（16 个整步 `4k→4k+4`、16 个前半步 `4k→4k+2`、16 个后半步 `4k+2→4k+4`），使用 `SEA-RAFT`（`spring-M`, `iters=4`, `BF16`）在 `240×416` 代理尺度上批量推理，并将位移按比例（$\times 2.0$）映射回 **`480×832` 像素坐标系**：

1. **D3 运动幅度（`flow_mean_480p`, `flow_p95_480p`）**：整步光流幅值 $\| \mathbf{v}_{k} \|_2$ 的全图均值及各间隔 95 分位均值。
2. **D4 相机流剥离前景残差（`flow_residual_p95`）**：
   对每个整步光流场拟合 6-DoF 全局仿射背景运动模型 $\mathbf{v}_{\text{cam}}(x, y) = \mathbf{A} [1,\, x,\, y]^\top$：
   - **Pass 1**：在全像素上做普通最小二乘求解 $\mathbf{A}^{(1)}$；
   - **Pass 2**：筛选残差位于底部 `trim_quantile = 0.75` 的背景内点重新加权最小二乘求解 $\mathbf{A}^{(2)}$（防止大前景物体污染相机拟合），得到前景残差光流：
     $$\mathbf{v}_{\text{res}} = \mathbf{v} - \mathbf{v}_{\text{cam}}, \qquad \text{flow\_residual\_p95} = \frac{1}{K}\sum_{k=1}^K \mathrm{Quantile}_{0.95}\!\left(\|\mathbf{v}_{\text{res}, k}\|_2\right)$$
3. **D4 拉格朗日轨迹非线性度（`flow_nonlinearity`）**：
   利用前半步光流 $\mathbf{v}_{k,1}$ 将后半步光流 $\mathbf{v}_{k,2}$ 反向双线性采样（`grid_sample`）对齐到同一质点轨迹，度量真实的拉格朗日加速度：
   $$\mathbf{a}_k(x) = \mathbf{v}_{k,2}\!\left(x + \mathbf{v}_{k,1}(x)\right) - \mathbf{v}_{k,1}(x), \qquad \text{flow\_nonlinearity} = \frac{1}{K}\sum_{k=1}^K \frac{\mathrm{Quantile}_{0.90}(\|\mathbf{a}_k\|_{480\text{p}})}{\mathrm{Quantile}_{0.90}(\|\mathbf{v}_k\|_{480\text{p}}) + 1.5}$$
4. **D4 Mixture-of-Laplace 遮挡不确定性（`flow_uncertainty`, `occlusion_ratio`）**：
   直接解析 `SEA-RAFT` 原生输出的 `info[-1]`（4 通道混合拉普拉斯分布参数），提取对数尺度方差热力图 $U(x) \ge 0$，计算均值 `flow_uncertainty` 与高不确定性像素占比 $\text{occlusion\_ratio} = \operatorname{mean}(U > 1.5)$。
5. **综合质量评分 $Q_{\text{VFI}}$（`vfi_quality_score`）**：
   依据 Pilot 5,000 `SEA-RAFT` 实测分布标定归一化区间，定义各分量（均截断至 $[0, 1]$）：
   $$\begin{aligned}
   S_{\text{spatial}} &= 0.90\,\mathrm{clip}\!\left(\frac{\text{sharpness}-20}{80}\right) + 0.10\,\mathrm{clip}\!\left(\frac{\text{blur\_ratio}-0.90}{0.10}\right), \\
   S_{\text{res}} &= \mathrm{clip}\!\left(\frac{\text{flow\_residual\_p95}}{40.0}\right), \qquad S_{\text{nonlin}} = \mathrm{clip}\!\left(\frac{\text{flow\_nonlinearity}}{0.65}\right), \\
   S_{\text{occ}} &= \mathrm{clip}\!\left(\max\!\left(\frac{\text{occlusion\_ratio}}{0.04},\, \frac{\text{flow\_uncertainty}}{0.20}\right)\right), \\
   S_{\text{gain}} &= \mathrm{clip}\!\left(\frac{H_{\text{VFI}}}{16.0}\right), \qquad S_{\text{aes}} = \mathrm{clip}\!\left(\frac{\text{aesthetic\_score}-4.0}{2.0}\right)
   \end{aligned}$$
   加权合成最终质量分：
   $$Q_{\text{VFI}} = 0.25\,S_{\text{spatial}} + 0.20\,S_{\text{res}} + 0.20\,S_{\text{nonlin}} + 0.15\,S_{\text{occ}} + 0.15\,S_{\text{gain}} + 0.05\,S_{\text{aes}}$$
6. **四档运动难度分桶（按 `flow_p95_480p`）**：
   - `easy`：$< 8.0\text{ px}$
   - `medium`：$[8.0,\, 20.0)\text{ px}$
   - `hard`：$[20.0,\, 45.0)\text{ px}$
   - `extreme`：$\ge 45.0\text{ px}$

---

### Stage 3：多源分层配额精选、嵌套预设与随机对照

由 [`build_curated_manifest.py`](build_curated_manifest.py) 基于 `window_scores.jsonl`（支持逗号合并多源分数表，并强校验 `clip_id` 无冲突）执行纯元数据秒级精选：
1. **预设级纯化前置（先过滤、后去重）**：先按当前预设的 `min_blur_ratio`、允许的运动桶（如 `anneal_20k` 剔除 `easy`）以及各 `source_group` 内部的 `min_sharpness_quantile` 筛选合格候选，避免高分 `easy` 或低锐度窗口在去重阶段挤掉同视频的合格 `hard/extreme` 窗口。
2. **分来源单视频去重（`_deduplicate_per_source_video`）**：在合格候选内按 `(vfi_quality_score, flow_residual_p95, clip_id)` 降序保留帧区间互不重叠的高分窗口；默认 `openvidhd` 每源视频至多保留 `2` 窗，外部多镜头长视频 `hfr` 源默认放宽至 `--max_windows_per_video_hfr 8`（可在审计报告 `source_dataset_counts` 查看各来源精确入选数）。
3. **双层配额分配与稀缺重分配（`_allocate_quotas_with_redistribution`）**：
   - 外层按来源组优先级 `("hfr", "synthetic", "openvidhd")` 分配名额；当仅输入 `openvidhd` 时，配额自动全量回退至 `openvidhd`。
   - 内层在每个来源组内按优先级 `("hard", "extreme", "medium", "easy")` 分配四桶名额，每桶内直接取 $Q_{\text{VFI}}$ 最高的 Top-K 窗口。
4. **标准预设规格表**：

| 预设名称 | 目标窗口数 | 难度桶目标占比 (`easy/med/hard/ext`) | 来源目标占比 (`openvidhd/hfr/synth`) | 锐度分位 & 模糊门槛 | 核心用途 |
| :--- | ---: | :---: | :---: | :--- | :--- |
| `custom` (`Pilot`) | `2,000` | `10% / 30% / 40% / 20%` | `80% / 15% / 5%` | `>= P10`, `blur >= 0.78` | 5,000 池 Pilot 快速 A/B 验证 |
| `main_100k` | `100,000` | `10% / 30% / 40% / 20%` | `80% / 15% / 5%` | `>= P15`, `blur >= 0.78` | Stage-1 全量主训练集 |
| `ablation_50k` | `50,000` | 同 `main_100k` | 同 `main_100k` | **严格嵌套 $\subset$ `main_100k`** | 各 `(source, bucket)` 内按排名等距抽半，用于架构/损失消融 |
| `anneal_20k` | `20,000` | **`0% / 15% / 50% / 35%`** | `50% / 35% / 15%` | **`>= P70`, `blur >= 0.90`** | Stage-2 零 Easy 高锐度低学习率退火微调 |

5. **同池随机对照基线（`export_random_unfiltered_baseline`）**：从完全相同的无泄漏池（Pilot 为 `pilot_candidate_pool.jsonl`，Full 为未应用美学/FPS/标题过滤的同源列表）随机抽取等大视频清单 `random_baseline_*.jsonl`（不锁定窗口，训练期沿用随机裁切），为消融实验提供严格公平的下界锚点。

---

## 4. 多源高帧率接入与 2.5D 物理遮挡合成

### 4.1 开源/自采高帧率库接入（[`ingest_external_datasets.py`](ingest_external_datasets.py)，详细实操见 [`EXTERNAL_HFR_GUIDE.md`](EXTERNAL_HFR_GUIDE.md)）
- **65 帧主配方与多步长时间扩展**：推荐接入 **`Inter4K`（官方 Train `1..800`）+ `X-TRAIN`（`st=1`）+ `SportsSloMo` + `Adobe240fps`**（原版 `BVI-DVC` 严格截断为 64 帧，不参与 65 帧主配方）。支持 `.mp4/.mkv/.mov/.avi/.webm/.m4v` 与 `frame_dir`（含单叶目录 `path="."`），内置 `--max_frames 0` 全片扫描、分块低内存镜头切分、Stage-1 门控前置统计、`container_fps`/`capture_fps` 语义解耦以及 `torchrun` 无 NCCL 8 卡分片与 `--resume` 断点续跑。
- **双层基准防泄漏机制与划分治理**：
  1. **划分与路径硬拦截**：内置 `test01_`–`test15_`、`/x-test/`、`/snu-film/test` 等路径黑名单，支持 `--include_list` / `--exclude_list`，对 `inter4k` 默认仅放行官方 Train `1..800` 且自动屏蔽多分辨率派生目录重复；
  2. **全 GT 帧向量化 64-bit dHash**：对 `--benchmark_manifest_dir` 下所有评测清单的**全部 GT 帧**建 `uint64` 哈希库（毫秒级 popcount 查表），并对候选窗口覆盖的**整个连续原帧区间 `[w_start, w_start + span)`** 执行拦截（彻底消除步长 2 奇偶相位漏检）；单个评测 clip 缺图/解码失败时默认跳过并输出详细告警与审计报告（可加 `--strict_benchmark_index` 严格中断）。

### 4.2 双轨合成管线：Blender 4.2 真 3D 主线 + 轻量 2.5D 升级
- **轻量 2.5D 轨道**（[`extract_hfr_backgrounds.py`](extract_hfr_backgrounds.py) + [`synthesize_parallax_vfi.py`](synthesize_parallax_vfi.py) + [`../scripts/synth_parallax_8xa100.sh`](../scripts/synth_parallax_8xa100.sh)）：支持源视频 ID 隔离的 `bg_train_list.txt` / `bg_val_list.txt`、可配置 `WIDTH/HEIGHT/NUM_FRAMES/FPS`、8 类破对称轮廓（含缺齿齿轮/标记螺旋桨/锯齿树冠/多窗镂空框）、4× Nyquist 防混叠可控旋转、1 级简单铰接、4 类全亚像素薄遮挡、版本化配置指纹防混用与统一后编码 MP4 回读打分（`aesthetic_score=5.5`）。
- **Blender 4.2 Cycles CUDA 真 3D 主线**（[`prep_gso_assets.py`](prep_gso_assets.py) + [`blender_scene_worker.py`](blender_scene_worker.py) + [`score_synth_clips.py`](score_synth_clips.py) + [`verify_synth_preview.py`](verify_synth_preview.py) + [`../scripts/synth_blender_8xa100.sh`](../scripts/synth_blender_8xa100.sh)）：
  - **渲染加速与资源隔离**：默认启用 `scene.render.use_persistent_data = True` 并改用原生 `bpy.ops.render.render(animation=True)` 跨帧常驻 CUDA 上下文/内核/HDRI 重要性图与静态 BVH（片段间自动清理）；无头 Cycles CUDA + GPU OIDN（显式 `denoising_use_gpu=True` + 启动反 CPU 回退探针）；多圆柱薄遮挡经 `bmesh` 合并为单网格，像素导出改为 `foreach_get` + 单路 FFmpeg `rawvideo` 管道；Blender worker 放开 `BLENDER_THREADS=8`（`-t`），`torchrun` 评分保持 `OMP_NUM_THREADS=1`；渲染临时文件落 `/dev/shm` 逐条/逐帧清理，全部缓存重定向至 `/DATA/cby/cache/*`；
  - **资产质检与防泄漏**：原生兼容 `kevinzakka/mujoco_scanned_objects`（自动跳过 `model_collision_*.obj`，缺失 `.mtl` 时自动绑定 `texture.png` 至 `Principled BSDF`，并通过 `foreach_get` + 2D 网格采样 `_compute_2d_rgb_grid_std_255` 做纹理方差质检以规避 1D 步长行对齐伪影）与 `leodriesch/open-hdri-1k` CC0 `.exr` HDRI + 内置 `Nishita Sky`，按资产 ID 与背景源视频 ID 严格隔离 `train/val`；
  - **6 类物理模板与单趟多通道几何真值**：支持 `rigid_physics` / `rolling_coupled` / `articulated_kinematic` / `occlusion_disocclusion` / `nonrigid_deform` / `camera_parallax_compound` 与可配 `WIDTH/HEIGHT/NUM_FRAMES/FPS`，4× 相位随机化、防穿模约束与 `Wan2.2_VAE` 重建体检；当关闭 Motion Blur 与 DoF 时，将 Beauty PNG（遵循 AgX/Standard 色彩管理）与 32-bit 无压缩 `OPEN_EXR_MULTILAYER`（`IndexOB` / `Depth` / 完整 4 通道 `Vector`）合并为**单趟渲染**，并在 `bpy.app.handlers.render_write` 中以纯 Python/NumPy 解析后即时删除，保证 `/dev/shm` 单帧级有界；Cycles `Vector` 通道按 `flow_fwd=(-B,+A)`、`flow_bwd=(+R,-G)` 映射至 OpenCV 顶左坐标系并在 `flow_calib` 中做反向光流光度 warp 闭环标定；
  - **吞吐基准、统一打分与桶对齐消融**：`STAGE=bench` 支持自定义 `BENCH_CONFIGS` / `EXPORT_AUX_PASSES` 并输出含真实 wall-clock、`clips_per_min` 与 6,000 片段预估小时数的 `bench_throughput_report.json`；与 2.5D 共享统一后编码 MP4 回读打分器 `score_synth_clips.py`（`240×416` `cv2.INTER_AREA` + `SEA-RAFT`）以及 `build_curated_manifest.py` 的 `source_dataset × motion_bucket` 子配额与四组桶对齐消融预设（`synth_ablation_4arm`）。

---

## 5. 输出目录结构、数据 Schema 与下游训练衔接

### 5.1 输出目录与文件清单

```text
outputs/vfi_curation/
├── pilot_5000/                             # MODE=pilot 输出根目录（MODE=full 时对应 openvidhd_full_scores/ + manifests/）
│   ├── scores/
│   │   ├── window_scores.jsonl             # 核心打分总表（8 卡合并去重后的全部干净窗口）
│   │   ├── scoring_funnel_summary.json     # Stage 0/1/2 漏斗计数、总耗时与难度桶分布
│   │   ├── pilot_candidate_pool.jsonl      # (仅 Pilot) 采样池列表，供生成同池随机对照集
│   │   ├── scores_rank00..07.jsonl         # 各卡原始打分流（支持中断合并）
│   │   ├── processed_videos_rank00..07.txt # 逐条 flush 的断点续跑完成记录
│   │   ├── decode_errors_rank00..07.jsonl  # 容器损坏/解码失败/超时跳过的视频日志
│   │   └── funnel_rank00..07.json          # 各卡 Stage 1 门控拒绝计数
│   └── manifests/
│       ├── curated_custom_2000.jsonl       # Pilot 精选窗口清单（Full 对应 main_100k / ablation_50k / anneal_20k）
│       ├── random_baseline_2000.jsonl      # 同池等大未过滤随机基线清单
│       ├── curation_summary.md             # 人类可读的质量与分布对比 Markdown 汇总表
│       └── curation_audit_report.json      # 机器可读完整审计报告（mean / p50 / p90 / 香农熵 / 拒绝数）
└── visuals/                                # visualize_curation.py 输出（01~04 SVG 图表、05~06 样本拼图、curation_report.html、diagnostics.json）
```

### 5.2 `CuratedWindowRecord` 核心字段说明
每行 JSON 记录包含四大类字段（并附带 `"video": path` 别名以兼容旧版读取器）：
- **定位与加载**：`clip_id`, `source_dataset`, `source_group` (`openvidhd`/`hfr`/`synthetic`), `source_video_id`, `path`, `media_type` (`video`/`frame_dir`), `start_frame`, `end_frame`, `sample_stride`, `num_frames` (`65`), `fps`, `caption`
- **D1/D2 质量指标**：`cut_peak_ratio`, `hist_cut_max`, `dup_ratio`, `sharpness`, `blur_ratio`, `overlay_ratio`, `letterbox_ratio`, `blockiness`
- **D3/D4/D5/D6 运动与信息指标**：`flow_mean_480p`, `flow_p95_480p`, `flow_residual_p95`, `flow_nonlinearity`, `flow_uncertainty`, `occlusion_ratio`, `linear_psnr`, `vfi_info_gain`, `aesthetic_score`, `temporal_consistency`
- **排序与分桶标签**：`vfi_quality_score`, `motion_bucket` (`easy`/`medium`/`hard`/`extreme`), `sampling_weight`, `flow_backend`

### 5.3 下游训练无缝衔接（[`OpenVidHDVFIDataset`](../dataset.py#L59-L140)）
- 训练时直接将 `DATASET_METADATA_PATH` 指向 `curated_*.jsonl`：数据集自动以紧凑 NumPy 数组（`_win_starts`, `_win_ends`, `_win_strides`）存储窗口边界，避免 8 卡多 DataLoader worker 下的 Linux `fork` Copy-on-Write 内存放大。
- 多源混合训练时传入严格来源映射字符串：`DATASET_BASE_PATH="openvidhd=/path/OpenVidHD/videos,inter4k=/DATA/cby/data/vfi_hfr/inter4k_1080p_train,x4k1000fps_train=/DATA/cby/data/vfi_hfr/x4k1000fps_train,sportsslomo=/DATA/cby/data/vfi_hfr/sportsslomo,adobe240fps=/DATA/cby/data/vfi_hfr/adobe240fps"`（启动时强校验 `source_dataset` 键完整性，运行期严禁跨库回退读取同名文件；锁定窗口越界时直接抛 `ValueError` 重试而不前移越出审核区间）。
- `MODE=curriculum` 已适配 `Wan2.2-TI2V-5B`（默认 `BACKBONE=5b`、`STAGE1_LR=6e-5`、`STAGE2_LR=1e-5`），支持通过 `MULTI_BASE_PATH` 或 `DATASET_BASE_PATH` 传入多源映射。

---

## 6. 8× A100 工程架构、关键排障总结与后续优化方向

### 6.1 8× A100 稳定高吞吐关键工程方案
1. **无 NCCL 锁自由分布式协调**：打分阶段各卡完全独立，彻底移除 `torch.distributed.init_process_group` 与 NCCL `barrier`，改用共享 `--run_id` 的原子哨兵文件 `.rank_done_{rank:02d}.json` 协调；`Remaining=0` 的卡不初始化 CUDA 并秒退。
2. **Pre-CUDA `posix_spawn` + 零 `pickle` 二进制 IPC**：在 `torch.cuda.set_device` 之前通过 `AF_UNIX` + `subprocess.Popen(..., close_fds=False, start_new_session=False)` 拉起零 PyTorch 解码进程；帧数据以原生 RGB 字节流 `recv_into` 直读进预分配 NumPy 缓冲区，且全程受 `time.monotonic()` 截止时间约束。
3. **规避 A100 1 通道 FP32 cuDNN 内核死锁**：实机看门狗栈转储定位到 `F.conv2d` 处理 `(T, 1, H, W)` FP32 Sobel 卷积会在 A100 cuDNN 上发生内核死锁；已替换为等价纯张量切片 `_sobel_3x3_valid`，同时将 `hist` 计算由高原子竞争的 `scatter_add_` 替换为分块比较求和。
4. **全链路可观测与断点续跑**：内置 `faulthandler`（含 `SIGUSR1`）、`_StageWatchdog`（`20s` 停滞心跳 + `60s` 全线程栈转储）、合成 GPU 自检以及每处理/跳过 1 条即 `flush()` 的容错记录。

### 6.2 Pilot 5,000 实测基线数据（2026-12-04 8× A100 验证通过）
- **Stage 0 漏斗**：原始 `433,509` 条 $\rightarrow$ 排除验证集 `50` 条、短帧 `4` 条 $\rightarrow$ 确定性采样 `5,000` 条 $\rightarrow$ 剔除黑名单词 `23` 条、低帧率 `2` 条 $\rightarrow$ 保留 **`4,975` 条**（耗时 `4.09s`）。
- **打分与导出产物**：8 卡最终产出 **`4,072` 个干净窗口**（`window_scores.jsonl`），并导出 `custom_2000` 精选集与同池 `random_baseline_2000.jsonl` 随机对照集。
- **实测耗时剖析**：Rank 0 自检通过耗时 `workers=0.15s, model=1.46s, stage1=0.46s, flow=1.63s`；残余 122 条视频在 `2 分 11 秒` 内完成（均速 **`1.08s/视频`**）；单条典型视频耗时：`worker_decode = 9.4~14.7s`（6 worker 并发后掩盖为 `wait = 0.09~0.30s`）、`stage1 = 1.03~2.59s`、`sea_raft = 0.48~0.84s`。

### 6.3 面向全量（`MODE=full`）与后续迭代的优化方向
1. **已落地的全量前标定与提速优化（2026-12-04）**：
   - 将默认 `DECODE_TIMEOUT_SEC` 提升至 `60s` 并暴露 `--max_decode_frames`（默认 `600`，可通过 `MAX_DECODE_FRAMES` 调整），防止长视频误超时跳过；
   - 将 `--max_windows_per_video` 放宽至 `4`，充分挖掘长视频中的高难大运动段落；
   - `extract_stage1_candidates_on_device` 改为视频级一次性预计算空间图 + 少同步早退，显著压缩 Stage 1 耗时；
   - 依据 Pilot `diagnostics.json` 分布将 `s_sharp` 标定至 `[20, 100]`、`s_occ` 标定至 `max(occ/0.04, unc/0.20)`、`s_blur` 标定至 `[0.90, 1.00]`、`min_sharpness` 设为 `15.0`，并在 `build_curated_manifest.py` 新增 `--recompute_composite_score` 支持零重解码重算评分。
2. **后续可选扩展**：结合 Caption 聚类/CLIP 相似度抑制高频同质化场景过采样，或按标定后 $Q_{\text{VFI}}$ 赋予连续 `sampling_weight` 配合 `train_vfi.py --use_manifest_weights` 使用。

---

## 7. 论文写作素材速查

### 7.1 Method 章节可直接组织的叙述主线
- **问题定义**：指出常规从互联网视频语料（如 OpenVidHD）随机采帧训练生成式 VFI 面临的四类退化（场景切变、3:2 重复帧、刚性相机平移伪运动、快门模糊与遮挡长尾缺失）。
- **四阶段漏斗方案**：描述 Stage 0 元数据清洗 $\rightarrow$ Stage 1 无切变片段定位与 10 项空间/时序缺陷硬门控 $\rightarrow$ Stage 2 基于 `SEA-RAFT` 的相机运动剥离前景残差 + 拉格朗日轨迹非线性度 + 混合拉普拉斯遮挡不确定性综合评分 $Q_{\text{VFI}}$ $\rightarrow$ Stage 3 运动难度分层采样与高帧率/2.5D 物理合成数据退火课程。
- **关键对比设计（Ablation Matrix）**：

| 实验编号 | 训练集配置 | 验证科学问题 |
| :--- | :--- | :--- |
| `Exp-D0 (Pilot)` | `random_baseline_2000.jsonl`（未过滤随机裁切） vs `curated_custom_2000.jsonl` | 等算力/等数据量下，四阶段精选与窗口锁定对收敛速度与质量的实际收益 |
| `Exp-D1` | `Random-100K`（全量随机裁切） vs `main_100k` | 大规模训练下质量过滤 + 相机剥离难度平衡对 `DAVIS` / `SNU-FILM (Hard/Extreme)` / `X-Test` 的增益 |
| `Exp-D2` | `ablation_50k`（严格嵌套子集） | 固定数据子集上验证 `repeat` / `pre_interp` / `framewise` 等模型架构消融 |
| `Exp-D3` | `main_100k` 单阶段 vs `main_100k -> anneal_20k` 两阶段退火 | 零 Easy、高锐度、高比例 HFR + 2.5D 合成遮挡退火对 PSNR 与大运动边缘锐度的提升 |
