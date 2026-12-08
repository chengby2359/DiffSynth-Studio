# VFI 公开基准评测指标详解指南（Metrics Guide）

本文档系统说明 `examples/wanvideo/vfi/benchmark/` 评测框架输出的全部质量、时序、分布、效率与审计指标，涵盖**数学定义、代码实现细节、取值范围、解读误区及调优诊断方法**。所有公式与统计口径均与当前仓库代码严格一致：

- 像素/结构/时序指标：[metrics/distortion.py](metrics/distortion.py)
- 感知/光流感知指标：[metrics/perceptual.py](metrics/perceptual.py)
- 视频分布指标：[metrics/video_realism.py](metrics/video_realism.py)
- 效率与显存剖析：[efficiency_profiler.py](efficiency_profiler.py)
- 汇总与排行榜导出：[evaluate_benchmark.py](evaluate_benchmark.py)、[export_leaderboard.py](export_leaderboard.py)

---

## 1. Leaderboard 指标全景速查表

| 排行榜列名 | `eval_summary` / `efficiency` 字段名 | 优化方向 | 统计范围 | 所属维度 | 一句话核心含义 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `Valid` | `num_valid_clips / num_manifest_clips` | 完整为佳 | 全部 clip | 审计 | 有效完成评测的片段比例，防止漏跑导致的虚高 |
| `PSNR(inter)↑` | `psnr_interpolated` | 越高越好 | 纯插值帧 | 像素保真 | 插值帧与 GT 的像素级均方误差对数比（dB） |
| `SSIM(inter)↑` | `ssim_interpolated` | 越高越好 | 纯插值帧 | 结构保真 | 插值帧局部亮度、对比度与边缘结构相似度 |
| `LPIPS↓` | `lpips_alex_interpolated` | 越低越好 | 纯插值帧 | 感知清晰度 | 基于 AlexNet 深度特征的人眼感知距离（识别模糊/重影） |
| `FloLPIPS↓` | `flolpips_interpolated` | 越低越好 | 纯插值帧 + 相邻帧 | 运动感知 | 用 PWC-Net 光流误差做空间加权的 LPIPS（对运动错位敏感） |
| `FID↓` | `fid` | 越低越好 | 全部纯插值帧集合 | 图像分布 | 预测帧与 GT 帧在 InceptionV3 2048 维特征空间的分布距离 |
| `FVD(full)↓` | `fvd_full` | 越低越好 | 整段视频（$T \ge 16$） | 视频分布 | 整段视频的 Kinetics-400 I3D 3D 时空特征分布距离 |
| `FVD(16f)↓` | `fvd_16f` | 越低越好 | 不重叠 16 帧子窗口 | 视频分布 | 16 帧窗口切分后的 I3D 分布距离（样本量放大 4×、更稳） |
| `JumpRatio↓` | `norm_boundary_jump_ratio` | **趋近 `1.0`** | 整段视频区间 | 时序连贯 | 相对 GT 归一化的帧间跳变比，诊断“卡顿-跳变”阶梯伪影 |
| `PSNR(key)↑` | `psnr_keyframes` | 越高越好 | 已知关键帧 | 关键帧保真 | 已知输入关键帧位置的重建 PSNR，诊断 VAE/条件漂移 |
| `E2E (s)↓` | `primary_steady_state.mean_e2e_s` | 越低越好 | 稳态单条 clip | 推理效率 | CUDA 同步计时的单条视频端到端平均推理耗时（秒） |
| `ms/f↓` | `primary_steady_state.mean_ms_per_output_frame` | 越低越好 | 稳态单条 clip | 推理效率 | 平均每输出 1 帧视频的耗时（毫秒） |
| `NFE` | `primary_steady_state.mean_total_nfe` | 越低越好 | 单条 clip | 计算步数 | 去噪网络前向评估总次数（Number of Function Evaluations） |
| `TFLOPs` | `task_tflops` | 越低越好 | 单条 clip | 计算量 | 开启 `--profile_flops` 测得的单任务理论浮点运算量（$10^{12}$） |
| `VRAM (GiB)` | `primary_steady_state.max_peak_allocated_gib` | 越低越好 | 跨 clip 最大值 | 显存占用 | 单条推理期间 PyTorch 分配的峰值显存（GiB） |
| `WinRate vs <ref>` | 逐 clip 配对统计 | 越高越好 | 共同有效 clip | 配对比较 | 与参考基线（默认 `linear`）逐视频对比 LPIPS 的胜/平/负比例 |

---

## 2. 评测前必须了解的两个基础口径

### 2.1 为什么严格分离 `interpolated`、`keyframes` 与 `all`？

在 `metrics/distortion.py` 的 `partition_frame_scores()` 中，所有逐帧指标都会按帧位置拆分为三组：
- **`interpolated`（纯插值帧，主指标）**：仅包含模型真正预测出的中间帧。例如 65 帧 $4\times$ 插帧中，关键帧为 `[0, 4, 8, ..., 64]`（17 帧，占 26.2%），纯插值帧为其余 **48 帧**（占 73.8%）。
- **`keyframes`（关键帧，保真诊断指标）**：仅包含作为输入给模型的已知帧位置。
- **`all`（全帧，仅存档在 JSON 中）**：全部 65 帧求平均。

**分离的原因**：光流类方法（如 RIFE）或带 `--replace_keyframes` 的方法在关键帧位置直接输出原图（PSNR 封顶 `100.00 dB`、LPIPS = `0.0`），而端到端潜空间生成模型（如 `Wan2.1-VFI`）会对整段视频经 3D VAE 编解码重建。如果直接用 `all` 混合平均，17 帧 `100 dB` 会把总 PSNR 凭空拉高 20+ dB，导致对比失真。因此**所有横向公平对比一律以 `*_interpolated` 为主指标**，而 `PSNR(key)` 单独用于监控已知关键帧是否发生偏色或重绘漂移。

### 2.2 空间分辨率协议的影响

本框架支持两种空间协议（均保证预测帧与 GT 帧在**完全相同的分辨率与像素网格**下对比）：
- **`resize_crop_480p`**：将 GT 等比中心裁剪并缩放到指定 480p 尺寸（默认 `480×832`，16 整除），与 `Wan2.1-VFI` 训练分辨率一致，适合模型迭代消融与主实验对比。
- **`native_pad`**：保持数据集原生分辨率（如 DAVIS 480p 的 `854×480`、1080p 或 4K）完全不裁剪；模型推理前内部对称 `reflect` pad 到所需倍数（16/32/64），推理后精确裁回原生尺寸再算指标，适合跨分辨率泛化评测。

---

## 3. 维度一：像素保真与结构失真指标

### 3.1 `PSNR`（Peak Signal-to-Noise Ratio，峰值信噪比）

- **代码位置**：`metrics/distortion.py` → `compute_psnr_per_frame()`
- **数学定义**：在 RGB 空间以 `float64` 精度计算单帧均方误差（MSE，像素范围 $[0, 255]$）：
  $$\text{MSE}(I_{\text{pred}}, I_{\text{gt}}) = \frac{1}{3HW} \sum_{h,w,c} \left(I_{\text{pred}}(h,w,c) - I_{\text{gt}}(h,w,c)\right)^2$$
  $$\text{PSNR} = \begin{cases} 100.0\ \text{dB}, & \text{if } \text{MSE} < 10^{-10} \\ 20 \log_{10}\!\left(\dfrac{255}{\sqrt{\text{MSE}}}\right), & \text{otherwise} \end{cases}$$
- **汇总方式**：先在单条 clip 内对 `interp_positions`（或 `keyframe_positions`）取均值，再在全部有效 clip 上取均值。
- **物理意义与局限**：
  - 衡量**逐像素绝对误差**，数值越高代表像素越接近 GT。一般经验上，提升 `0.5~1.0 dB` 属于明显改进。
  - **感知-失真权衡（Perception-Distortion Tradeoff）**：在复杂大运动场景下，生成式扩散模型（如 Wan2.1-VFI）可能生成纹理极其清晰、物理合理的中间帧，但物体边缘若与 GT 仅错开 1–2 像素，PSNR 就会显著下降；相反，产生模糊叠影的方法有时 PSNR 反而看起来没那么低。因此 **PSNR 必须结合 LPIPS / FloLPIPS / FVD 一起看**。
- **`PSNR(key)` 的专项诊断价值**：
  - `linear` 为 `100.00 dB`（原图直通）；
  - `wan_vae_oracle` 给出 Wan2.1 3D VAE 编解码本身的重建天花板（例如 DAVIS 480p 约 `29.65 dB`）；
  - 若 `wan_vfi` 的 `PSNR(key)` 明显低于 `wan_vae_oracle`（例如低了 `2+ dB`），说明 DiT 在已知关键帧位置发生了条件漂移或过度重绘。

### 3.2 `SSIM`（Structural Similarity Index Measure，结构相似性）

- **代码位置**：`metrics/distortion.py` → `compute_ssim_per_frame()`
- **数学定义**：采用标准 $11 \times 11$ 高斯滑窗（$\sigma = 1.5$，RGB 三通道分组卷积），在局部窗口内联合比较亮度均值 $\mu$、对比度方差 $\sigma^2$ 与结构协方差 $\sigma_{xy}$：
  $$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
  其中 $C_1 = (0.01 \times 255)^2,\ C_2 = (0.03 \times 255)^2$，对空间与三通道取平均得到单帧分数。
- **取值与解读**：范围通常在 $[0, 1]$（理论下限 $-1$），越接近 `1.0` 越好。相比 PSNR，SSIM 对整体亮度轻微偏移更宽容，而对**边缘模糊、结构撕裂、重影变形**更敏感。

---

## 4. 维度二：感知清晰度与运动感知保真指标

### 4.1 `LPIPS`（Learned Perceptual Image Patch Similarity）

- **代码位置**：`metrics/perceptual.py` → `OfflineLPIPSEvaluator`（调用 `diffsynth/models/lpips.py`）
- **核心原理**：将预测帧与 GT 帧归一化至 $[-1, 1]$ 后送入预训练的 **AlexNet**（主指标 `lpips_alex`，可选 `--metrics ...,lpips_vgg` 附加 VGG 版本），对各层归一化后的深度特征图做加权平方差并求空间均值：
  $$\text{LPIPS}(x, y) = \sum_{l} \frac{1}{H_l W_l} \sum_{h,w} \left\| w_l \odot \left(\hat{f}_l(x)_{h,w} - \hat{f}_l(y)_{h,w}\right) \right\|_2^2$$
- **本仓库关键实现保障**：
  1. **全分辨率计算**：直接输入完整宽高张量（如 `480×832` 或原生 1080p），**不做 512×512 中心裁剪**，确保宽屏左右边缘的运动区域同样被评估；
  2. **严格确定性**：初始化即强制 `.eval()` 关闭线性头中的 Dropout，重复评测结果逐比特一致，且完全相同图像严格等于 `0.0`。
- **取值与解读**：$\ge 0$，**越低越好**。LPIPS 与人眼主观画质（清晰度、纹理真实感、无重影）相关性远高于 PSNR，是生成式插帧最核心的单帧感知指标之一。

### 4.2 `FloLPIPS`（Flow-Weighted LPIPS，光流加权感知距离）

- **出处**：Danier et al., PCS 2022；在 LDMVFI（AAAI'24）、EDEN（CVPR'25）、LDF-VFI（CVPR'26）中被广泛作为 VFI 专属感知主指标。
- **代码位置**：`metrics/perceptual.py` → `PurePyTorchPWCNet` + `compute_flolpips_from_models()` + `OfflineFloLPIPSEvaluator`（100% 纯 PyTorch 实现 9×9 代价体相关层，无需 CuPy / NVCC 编译）。
- **为什么需要 FloLPIPS**：
  单帧 LPIPS 独立看每一张图，无法判断物体在前后帧之间是否按正确速度移动。在插帧任务中，即使一帧静态看很清晰，只要运动物体位置错位，播放成视频就会出现明显抖动或拖影。
- **数学计算步骤**：
  对每一个纯插值帧位置 $t$（要求 $0 < t < T - 1$，取相邻的 $t-1$ 和 $t+1$ 作为时间锚帧）：
  1. **计算双向光流畸变图（EPE Map）**：使用预训练 PWC-Net 分别估计预测视频与 GT 视频的后向、前向光流，并求像素级终点误差（Endpoint Error）：
     $$E_{\text{bwd}} = \left\| F(I_t^{\text{pred}} \to I_{t-1}^{\text{pred}}) - F(I_t^{\text{gt}} \to I_{t-1}^{\text{gt}}) \right\|_2$$
     $$E_{\text{fwd}} = \left\| F(I_t^{\text{pred}} \to I_{t+1}^{\text{pred}}) - F(I_t^{\text{gt}} \to I_{t+1}^{\text{gt}}) \right\|_2$$
     $$E_{\text{flow}} = \frac{1}{2}\left(E_{\text{bwd}} + E_{\text{fwd}}\right)$$
  2. **光流误差空间加权 LPIPS**：在 AlexNet 的第 $l$ 层，将 $E_{\text{flow}}$ 自适应平均池化到该层空间尺寸 $(H_l, W_l)$，加上平滑项 $\epsilon = 10^{-6}$ 后做空间归一化，得到权重图 $\tilde{W}_l$：
     $$\tilde{W}_l(h,w) = \frac{\text{Pool}_l(E_{\text{flow}})_{h,w} + \epsilon}{\sum_{h',w'}\left(\text{Pool}_l(E_{\text{flow}})_{h',w'} + \epsilon\right)}$$
     $$\text{FloLPIPS} = \sum_{l} \sum_{h,w} \tilde{W}_l(h,w) \cdot d_l(h,w)$$
     其中 $d_l(h,w)$ 是该层 LPIPS 特征差异图。当光流完全无误差（$E_{\text{flow}} \equiv 0$）时，$\tilde{W}_l$ 退化为均匀权重 $\frac{1}{H_l W_l}$，FloLPIPS 精确退化为标准 LPIPS。
- **取值与解读**：$\ge 0$，**越低越好**。
  - FloLPIPS 自动把注意力集中在**光流预测最不准的动态区域与遮挡边缘**；
  - 若某模型 `FloLPIPS` 明显大于 `LPIPS`（如 `0.1720` vs `0.1339`），说明当前失真高度集中在**运动轨迹偏差或动态边界伪影**上，而静态区域相对较好。

---

## 5. 维度三：分布真实度与视频级时空连贯性指标

### 5.1 `FID`（Fréchet Inception Distance）

- **代码位置**：`metrics/video_realism.py` → `OfflineFIDEvaluator`
- **数学定义**：收集整个基准测试集上**全部纯插值帧**的 InceptionV3（2048 维）特征向量，分别拟合预测集合与 GT 集合的多元高斯分布 $(\mu_p, \Sigma_p)$ 和 $(\mu_g, \Sigma_g)$，以 `float64` 精度计算 Fréchet 距离：
  $$\text{FID} = \|\mu_p - \mu_g\|_2^2 + \operatorname{Tr}\!\left(\Sigma_p + \Sigma_g - 2(\Sigma_p \Sigma_g)^{1/2}\right)$$
- **取值与解读**：$\ge 0$，**越低越好**。衡量生成帧整体集合与真实帧集合在外观统计分布上的接近程度（即使单帧像素未严格对齐，只要画面逼真锐利、无生成伪影，FID 就会更低）。
- **样本量说明**：本实现中当总插值帧数 $< 500$ 时会在 `eval_summary.json` 中标注 `reliable: false`（`exploratory_low_sample_count`）。例如 16 条 65 帧 $4\times$ 视频包含 $16 \times 48 = 768$ 张插值帧（$\ge 500$）。

### 5.2 `FVD(full)` 与 `FVD(16f)`（Fréchet Video Distance）

- **代码位置**：`metrics/video_realism.py` → `OfflineFVDEvaluator`
- **核心原理**：采用与 StyleGAN-V、`SpeedVFI`、`ArbInterp`、`RDVFI`、`LDF-VFI` 对齐的 **Kinetics-400 I3D TorchScript**（`i3d_torchscript.pt`）提取 400 维 3D 时空视频特征，随后用与 FID 相同的 Fréchet 距离公式衡量预测视频集合与 GT 视频集合的**时空联合分布距离**。
- **为什么同时汇报两个口径**：
  - **`FVD(full)`**：每条完整视频（要求总帧数 $T \ge 16$，如完整 65 帧）提取 1 条 400 维特征，衡量整段视频的长程运动自然度与内容一致性；
  - **`FVD(16f)`**：将每条视频按不重叠的 16 帧窗口切分（如 65 帧切为 `0:16, 16:32, 32:48, 48:64` 共 4 段），样本量直接放大 4 倍，能大幅降低小测试集上的协方差估计方差，且对短程微抖动/闪烁更敏感。
- **取值与解读**：$\ge 0$，**越低越好**。FVD 是最能区分“静态模糊叠影（如 `linear`）”与“物理合理动态生成（如扩散 VFI）”的核心视频指标。
- **注意**：FVD 对样本数量非常敏感（例如 DAVIS `val` 65f 仅 16 条视频时绝对值方差较大），**只适合在完全相同的 Manifest 上横向比较不同模型，切勿跨不同数据集或不同样本数直接比较绝对值**。

### 5.3 时序跳变诊断：`JumpRatio`、`boundary_jump_ratio` 与 `temporal_diff_mae`

- **设计动机**（受 LDF-VFI Fig. 6 启发）：传统帧级指标很难直接量化潜空间视频扩散模型特有的**“阶梯卡顿（freeze-and-jump）”**（例如因 `repeat_interleave(4)` 条件导致的“连着 3 帧变化小、到关键帧突然猛跳一下”）或**长视频滑窗接缝闪烁**。
- **代码位置**：`metrics/distortion.py` → `compute_temporal_boundary_jump()`
- **数学定义**：
  先计算整段视频的逐帧像素 L1 变化量 $D_{\text{pred}}[t] = \text{mean}|I_{t+1}^{\text{pred}} - I_t^{\text{pred}}|$ 与 $D_{\text{gt}}[t] = \text{mean}|I_{t+1}^{\text{gt}} - I_t^{\text{gt}}|$（$t = 0, \dots, T-2$）：
  1. **`temporal_diff_mae`**（保存在 `eval_summary.json`）：
     $$\text{temporal\_diff\_mae} = \frac{1}{T-1}\sum_{t=0}^{T-2} \left|D_{\text{pred}}[t] - D_{\text{gt}}[t]\right|$$
     衡量预测视频与 GT 在每一帧步长上的运动幅值吻合度，越接近 `0` 越好。
  2. **`boundary_jump_ratio`**（保存在 `eval_summary.json`）：
     对每个相邻关键帧区间 $[p_k, p_{k+1}]$ 计算区间内最大帧差与平均帧差之比，再跨区间求均值：
     $$R_{\text{pred}} = \text{mean}_{k} \left( \frac{\max_{t \in [p_k, p_{k+1})} D_{\text{pred}}[t] + \epsilon}{\text{mean}_{t \in [p_k, p_{k+1})} D_{\text{pred}}[t] + \epsilon} \right),\quad \epsilon = 10^{-3}$$
     - 匀速平滑运动：$R \approx 1.0$；
     - 若 $4\times$ 插帧出现“3 帧不动 + 1 帧瞬间跳变”（如 `nearest` 最近邻拷贝）：最大帧差约等于平均帧差的 4 倍，$R \to 4.0$。
  3. **`JumpRatio`（`norm_boundary_jump_ratio`，排行榜展示列）**：
     $$\text{JumpRatio} = \frac{R_{\text{pred}}}{\max(R_{\text{gt}}, 10^{-6})}$$
     用 GT 自身的自然加速/减速比 $R_{\text{gt}}$ 做了归一化。
- **重要解读提醒**：
  - 物理上 **`JumpRatio` 越接近 `1.0` 越自然**（`1.0` 表示运动节奏与真实视频一致；远大于 `1.0` 表示存在明显卡顿跳变或边界闪烁）。
  - 像素线性混合（`linear`）往往得到 `< 1.0`（如 `0.926`），是因为线性插值把真实物体的非线性加减速强行均匀摊平了（属于“过平滑”而非更自然）。排行榜表头 `JumpRatio(≈1)` 按与 `1.0` 的绝对偏差 $| \text{JumpRatio} - 1.0 |$ 升序高亮最优/次优，解读时仍保留原始比值并以**贴近 `1.0` 且不高于 `1.1`** 为健康区间。

---

## 6. 维度四：推理效率与资源开销指标

所有效率数据均在推理阶段独立采集（**严格不包含读图、写 PNG 与指标打分耗时**），保存在 `<method_dir>/efficiency_summary.json`，核心实现位于 [efficiency_profiler.py](efficiency_profiler.py)。

### 6.1 稳态统计（`primary_steady_state`）vs 全量统计（`all_clips`）
- 推理默认启用 `--warmup_runs 1`：每张 GPU 在处理第一条视频前先执行 1 次不计时的完整预热前向，过滤掉 CUDA Context 初始化、cuDNN 算法搜索、首次显存分配等冷启动抖动。
- `efficiency_summary.json` 同时保存 `primary_steady_state`（稳态样本汇总）和 `all_clips`（全部样本汇总）；排行榜统一读取 `primary_steady_state`。

### 6.2 各效率指标含义

| 指标 | 定义与测量方式 | 用途 |
| :--- | :--- | :--- |
| **`E2E (s)`** | 在推理起止前后均调用 `torch.cuda.synchronize()` 测得的单条 clip 平均端到端推理时间（秒） | 衡量端到端真实推理速度的核心指标 |
| **`ms/f`** | `1000 × e2e_s / num_output_frames`，平均每输出 1 帧的耗时（毫秒）；JSON 中另提供 `ms_per_interpolated_frame` 与 `effective_output_fps` | 便于跨不同 clip 长度（如 33f vs 65f）比较吞吐 |
| **分阶段耗时**（JSON 内） | `mean_encoder_s`（VAE 编码）、`mean_dit_s` & `mean_dit_per_step_s`（DiT 去噪总耗时与单步耗时）、`mean_decoder_s`（VAE 解码）及占比 `stage_share_pct` | 精准定位加速瓶颈（该减步数、换注意力算子，还是优化 VAE） |
| **`NFE`** | 单条 clip 执行去噪主干前向的总次数。`wan_vfi` 单窗下 $\text{NFE} = \text{steps} \times (2 \text{ if } \text{cfg} \neq 1 \text{ else } 1)$；`linear` / `wan_vae_oracle` 为 `0`；递归 2× 扩散模型（EDEN/LDMVFI）为全部递归调用的步数累加 | 反映采样效率与步数压缩/去 CFG 收益 |
| **`TFLOPs`** | 传入 `--profile_flops`（或 `PROFILE_FLOPS=1`）时，在 Rank 0 用 PyTorch 原生 `FlopCounterMode` 实测单条完整任务的理论总计算量（$10^{12}$ FLOPs） | 硬件无关的计算复杂度对比 |
| **`VRAM (GiB)`** | 每条 clip 推理前调用 `torch.cuda.reset_peak_memory_stats()`，推理后读取 `torch.cuda.max_memory_allocated()`，跨全部 clip 取最大值；JSON 中另记录 `max_peak_reserved_gib` 和主机内存 `max_process_rss_gib` | 评估显存上限与部署门槛（如 24GB 消费卡能否跑动） |

---

## 7. 维度五：对比与完整性审计指标

### 7.1 `Valid`（完成率审计）
- 格式为 `num_valid_clips / num_manifest_clips`（例如 `16/16`）。
- 若某个方法在部分高难度/大分辨率视频上 OOM 或崩溃缺失预测帧，评测框架不会静默跳过，而是如实降低 `Valid` 并将缺失 `clip_id` 写入 `eval_summary.json` 的 `missing_or_failed_clips`，杜绝“只算成功样本”造成的指标偏差。

### 7.2 `WinRate vs <ref> (LPIPS)`（逐视频配对胜率）
- **代码位置**：`export_leaderboard.py` → `compute_paired_win_rate()`
- **计算方式**：读取候选方法与参考方法（默认 `linear`）的 `per_clip_metrics.jsonl`，取**两者共同有效的 `clip_id` 交集**，逐条对比 `lpips_alex_interpolated`（若未开启 LPIPS 则自动回退至 `psnr_interpolated`），统计胜（`W`）、平（`T`，差值 $< 10^{-9}$）、负（`L`）数量与胜率百分比，例如 `93.8% (15W/0T/1L, N=16)`。
- **价值**：全局平均分容易被一两条极端视频拉偏，配对胜率能直观反映改进是否**普遍生效**，并直接提示存在几条输掉的 bad case 需要人工复盘。

---

## 8. 实战诊断指南：如何联立指标定位模型问题

评测时强烈建议将 `linear`（下界锚点）与 `wan_vae_oracle`（3D VAE 物理上限）和待测模型放在同一张表里对比，按以下模式快速定位瓶颈：

| 观察到的指标现象 | 典型根因定位 | 针对性排查 / 优化方向 |
| :--- | :--- | :--- |
| **`PSNR(key)` 明显低于 `wan_vae_oracle`** | 模型在已知关键帧位置发生偏色、模糊或细节重绘 | 对比 `--replace_keyframes` 效果（同时盯住 `JumpRatio`）；训练期引入关键帧保真监督或更强相位条件 |
| **`FloLPIPS` 显著高于 `LPIPS`** | 静态区域还行，但运动物体边缘错位、轨迹不准或产生局部重影 | 打开 `per_clip_metrics.jsonl` 找出最差视频查看 `previews/`；改进条件时序对齐（替换 `repeat_interleave(4)`）或优化时间步采样 |
| **`JumpRatio` 远大于 `1.0`（如 $> 1.3$）** | 存在明显“阶梯卡顿”或关键帧/滑窗边界跳变闪烁 | 检查是否因硬替换关键帧引起跳变、或低帧率条件对齐造成周期性阶跃 |
| **`PSNR(inter)` 略逊于光流法，但 `LPIPS` / `FloLPIPS` / `FVD` 明显占优** | 生成式模型的典型感知-失真权衡（纹理锐利、大运动脑补合理但像素存在亚像素偏移） | 属于生成式 VFI 的正常特征，结合 `previews/` 人工盲测确认是否无幻觉伪影即可 |
| **与 `wan_vae_oracle` 差距主要在 `LPIPS` / `FVD` 而非 `PSNR(key)`** | DiT 去噪主干对复杂运动建模尚未收敛到上限，而非 VAE 瓶颈 | 增加训练步数、优化数据分布/大运动采样、调整 Flow Matching loss 权重或模型条件注入结构 |
| **`stage_share_pct` 中 `dit_pct` 占 85%+** | 推理瓶颈在 DiT 多步去噪 | 优先探索去 CFG（`cfg_scale=1.0`）、少步数采样/一致性蒸馏、Flash/SageAttention |
| **`stage_share_pct` 中 `decoder_pct` 占比飙升** | 降步数后 3D VAE 解码成为新瓶颈 | 探索轻量化/蒸馏 VAE Decoder 或空间并行解码 |
