# Denoise LNN：Linger/Thinker 降噪训练与 PC 仿真工程

## 1. 项目介绍

本工程在 PC 上建立一套面向 LISTENAI LNN 的可复现降噪训练与部署流程，覆盖：

- PyTorch 浮点训练；
- Linger 3.0.10 约束与 8 bit 量化感知训练（QAT）；
- ARCS 平台量化 ONNX 导出；
- Thinker `tpacker` 模型打包；
- x86 `libthinker.so` 本地推理；
- WAV → DSP 特征 → Thinker → DSP 重建 → WAV 完整链路测试；
- 可直接试听的输入、输出、已知参考音频与波形/频谱对比；
- 浮点、QAT 和 Thinker 三端精度一致性验收。

它不是端到端波形降噪网络。完整系统仍采用 RNNoise 风格的 DSP 前后处理：从 PCM 中提取 42 维特征，网络估计 22 个 Bark 频带增益，再由运行时执行 Sigmoid、频带插值、Pitch Filter、频谱增益、IFFT 和 overlap-add。

## 2. 模型结构

网络为逐帧无状态 MLP：

```text
42 features
    │
Linear(42, 256, bias=False) + ReLU
    │
Linear(256, 256, bias=False) + ReLU
    │
Linear(256, 22, bias=False)
    │
22 gain logits ──运行时 Sigmoid──> 22 Bark-band gains
```

总参数量为 81,920，浮点权重约 320 KiB，int8 权重约 80 KiB。模型不包含 GRU/LSTM；有限的时序信息来自 DSP 的倒谱历史、Pitch 缓冲和输出增益平滑。

模型 `forward()` 只输出 logits。训练 loss 和运行时均在反量化后计算 Sigmoid，这样 ONNX/Thinker 输出可以保持 int8，并保证训练与部署后处理一致。

## 3. 工程结构

```text
Denoise_lnn/
├── config.yaml                 # ARCS Linger 8-bit QAT 配置
├── train.py                    # 浮点训练和 QAT 入口
├── denoise_lnn/
│   ├── data.py                 # 65-float 帧数据解析与固定划分
│   ├── model.py                # 42→256→256→22 MLP
│   ├── training.py             # 感知 loss、指标和 checkpoint
│   └── quantization.py         # QAT 恢复、ONNX scale、floor_add 量化
├── tools/
│   ├── import_data.py
│   ├── evaluate.py             # 浮点/QAT 效果与一致性验收
│   ├── export_onnx.py
│   ├── pack_thinker.py
│   ├── thinker_infer.py        # x86 Thinker 与 QAT 逐值比较
│   └── audio_e2e.py            # 完整音频链路及试听报告
├── native/                      # PC DSP/Thinker 回调桥接
├── tests/
├── data/                       # 本地训练数据，不提交 Git
├── reports/                    # 可提交的确认版基线报告
└── artifacts/                  # checkpoint/ONNX/bin/log，不提交 Git
```

## 4. 环境要求

### 4.1 已验证环境

| 项目 | 已验证版本 |
|---|---|
| 操作系统 | Ubuntu 24.04 x86_64 |
| GPU | NVIDIA GeForce RTX 3070 Ti 8 GiB |
| NVIDIA Driver | 590.44.01 |
| CUDA Driver API | 13.1 |
| Python | 3.12.0 |
| PyTorch | 2.9.1+cu130 |
| Linger | 3.0.10 |
| ONNX | 1.20.1 |
| pythinker | 3.0.10 |
| 目标平台 | `arcs` |

激活已安装 Linger/Thinker 的环境：

```bash
conda activate lnn3
python -c "import torch, linger; print(torch.__version__, linger.__version__, torch.cuda.is_available())"
```

也可以通过 `PYTHON` 指定目标环境的解释器：

```bash
PYTHON=path/to/python make test
```

Linger 和 pythinker 应使用与目标 SDK/Thinker ABI 一致的 3.0.10 版本。不要只升级其中一个组件。

### 4.2 CUDA 检查

```bash
nvidia-smi
python -c \
  "import torch; print(torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

浮点阶段可以使用 CPU，但本工程的 Linger QAT 和 ONNX 导出要求 CUDA。

## 5. 数据格式与准备

### 5.1 训练特征文件

每帧由 65 个连续 little-endian `float32` 组成：

| 索引 | 维度 | 含义 |
|---|---:|---|
| `[0:42]` | 42 | RNNoise 风格声学特征 |
| `[42:64]` | 22 | 目标 Bark 频带增益 |
| `[64]` | 1 | VAD 标签，仅用于 loss 加权 |

导入训练数据：

```bash
DENOISE_SOURCE_DATA=path/to/training.f32 make import-data
```

导入脚本会校验文件长度、有限数值、帧数和 SHA-256。数据及来源记录默认不进入 Git。

当前用于初始训练的文件只有 1,000 帧。若按 10 ms 帧移估算约为 10 秒，只适合流水线打通和初始一致性验证，不足以训练产品级降噪模型。

### 5.2 完整链路音频准备

#### 音频角色

一个标准降噪测试用例建议保留以下音频：

| 文件 | 含义 | 用途 |
|---|---|---|
| `clean.wav` | 混音前的原始纯净语音 | 降噪效果的标准答案，用于 PESQ、STOI、SI-SDR 等指标 |
| `noise.wav` | 单独录制或准备的噪声 | 按目标 SNR 与纯净语音混合 |
| `mix.wav` | `clean.wav` 与 `noise.wav` 的带噪混合结果 | 作为降噪链路的实际输入 |
| `output_denoised.wav` | 模型对 `mix.wav` 的输出 | 与 `mix.wav` 试听对比，并与 `clean.wav` 计算客观指标 |
| `reference.wav` | 实板或另一个已知运行时对同一 `mix.wav` 的输出 | 检查 PC/实板或两种运行时的一致性，**不能代替 `clean.wav`** |

`clean.wav` 必须来自混音前保留的纯净录音。不应将另一种降噪算法的输出当作 clean 真值，否则该算法的过抑制和伪影会被当作正确答案。

#### 格式要求

`make audio-e2e` 的输入及可选参考输出必须满足：

- 48,000 Hz 采样率；
- 单声道；
- 16-bit little-endian PCM WAV；
- `clean.wav`、`mix.wav` 和待比较输出必须具有相同的起点和样本数；
- 不应在某一路上单独增加静音、裁剪或重采样延迟。

可用 FFmpeg 将源音频统一为所需格式：

```bash
ffmpeg -i source_clean.wav -ar 48000 -ac 1 -c:a pcm_s16le clean.wav
ffmpeg -i source_noise.wav -ar 48000 -ac 1 -c:a pcm_s16le noise.wav
```

转换后应检查实际格式：

```bash
ffprobe -v error -show_entries \
  stream=codec_name,sample_rate,channels,sample_fmt,duration \
  -of default=noprint_wrappers=1 clean.wav
```

#### 生成带噪输入

功能链路调试可使用 FFmpeg 生成固定噪声增益的 `mix.wav`：

```bash
ffmpeg -i clean.wav -i noise.wav \
  -filter_complex \
  "[1:a]volume=0.25[noise];[0:a][noise]amix=inputs=2:duration=first:normalize=0[mix]" \
  -map "[mix]" -ar 48000 -ac 1 -c:a pcm_s16le mix.wav
```

`volume=0.25` 仅表示线性噪声增益，不等同于严格的目标 SNR。用于训练或产品效果验收时，应使用能分别计算 clean/noise 有效 RMS 的混音工具，按目标 SNR 缩放噪声，并记录：

- clean 和 noise 的来源标识；
- 目标 SNR 及实测 SNR；
- clean/noise 增益；
- 裁剪起点、样本数和随机种子；
- 是否出现削波；
- 生成脚本版本和文件 SHA-256。

混音后应确认峰值没有超过 PCM16 范围。如果出现削波，应同比降低 clean/noise 总增益后重新混音，不要只对 `mix.wav` 做限幅或归一化，否则会改变与 clean 真值的线性关系。

#### 建议目录结构

每个测试用例建议独立存放：

```text
audio_eval/
└── case_001/
    ├── clean.wav
    ├── noise.wav
    ├── mix.wav
    └── metadata.json
```

`metadata.json` 示例：

```json
{
  "case_id": "case_001",
  "sample_rate_hz": 48000,
  "samples": 480000,
  "target_snr_db": 5.0,
  "clean_gain": 0.5,
  "noise_gain": 0.12,
  "random_seed": 42
}
```

#### 验收能力边界

| 已准备音频 | 可执行的验收 |
|---|---|
| 仅 `mix.wav` | 完整链路执行、可播放性、无 NaN/Inf、削波、音量变化、频谱变化和主观试听 |
| `mix.wav` + `reference.wav` | 在上述项目上增加 PC/实板或两种运行时一致性；不能计算降噪真实质量 |
| `mix.wav` + 严格对齐的 `clean.wav` | 可增加 PESQ、STOI、SI-SDR 等客观效果评估 |
| `clean.wav` + `noise.wav` + `mix.wav` | 可回溯混音条件、按噪声类型和 SNR 分桶分析，适合作为正式验收数据 |

## 6. 训练流程

### 6.1 单元测试

```bash
make test
```

测试模型输入输出形状、81,920 参数量、loss 反向传播和训练数据布局。

### 6.2 浮点训练

```bash
make train
```

等价命令：

```bash
python train.py \
  --stage float \
  --data data/training.f32 \
  --epochs 50 \
  --batch-size 128 \
  --learning-rate 1e-3
```

训练使用 AdamW、`gamma=0.25` 感知增益 loss、VAD loss 加权以及权重约束 `[-0.125, 0.125]`。最佳模型保存为 `artifacts/float/best.pt`。

### 6.3 Linger QAT

```bash
make qat
```

QAT 从 `artifacts/float/best.pt` 恢复业务权重，调用 `linger.init(..., config.yaml)` 将 Linear/ReLU 替换为 ARCS 量化算子。默认使用 8-bit 权重和激活、32-bit bias 配置、MOM observer 和 `floor_add` 舍入。训练时同时使用冻结的浮点最佳模型作为教师，以 gain MSE 和 cosine 蒸馏约束量化输出，降低部署结果漂移；默认权重分别为 10 和 1。最佳模型写入 `artifacts/qat/best.pt`。

单次完成浮点与 QAT：

```bash
make train-all
```

可覆盖超参数：

```bash
python train.py --stage all --data path/to/training.f32 \
  --epochs 100 --qat-epochs 30 --batch-size 256 \
  --learning-rate 1e-3 --qat-learning-rate 1e-4 \
  --qat-distill-weight 10 --qat-distill-cosine-weight 1
```

### 6.4 效果及量化回归检查

```bash
make evaluate
```

该步骤在固定验证集上同时计算浮点与 QAT 的 perceptual loss、gain MAE/RMSE/cosine，并直接比较两者的 22 维增益。

## 7. 部署流程

### 7.1 导出 Linger ONNX

```bash
make export
```

产物：

- `artifacts/onnx/denoise_arcs.onnx`
- `artifacts/onnx/metadata.json`
- `artifacts/onnx/sample/features_int8.bin`
- PyTorch golden logits/gains

导出脚本会从 ONNX 的首个 `Quant` 和末个 `Dequant` 节点提取真实 `input_scale`、`output_scale`。部署时不得套用其他模型的固定 scale。

### 7.2 Thinker 打包

```bash
make pack
```

等价核心命令：

```bash
tpacker -g artifacts/onnx/denoise_arcs.onnx \
  -p arcs -d False -r 393216 --dma_prefetch false \
  -o artifacts/thinker/denoise_arcs.bin
```

产物 `denoise_arcs.bin` 是板端或 x86 Thinker 加载的模型资源。`pack.log` 记录图优化、算子支持和内存规划结果。

### 7.3 PC Thinker 仿真

设置 Thinker 工具链根目录并运行：

```bash
export THINKER_ROOT=path/to/thinker
make validate
```

执行过程为：

```text
float features
  → floor(features × input_scale + 0.5)
  → clip[-128, 127]
  → Thinker int8 input
  → Thinker int8 logits
  → logits / output_scale
  → sigmoid
  → 22 band gains
```

一键执行全部阶段：

```bash
make pipeline
```

### 7.4 完整 WAV 链路测试

准备 48 kHz、单声道、16-bit PCM WAV，并指定 DSP 源码根目录与 Thinker 工具链：

```bash
export THINKER_ROOT=path/to/thinker
export DSP_ROOT=path/to/dsp/source
export AUDIO_INPUT=path/to/mix.wav
make audio-e2e
```

如果有同一输入的已知参考输出，可额外做 PC/参考一致性验收：

```bash
export AUDIO_REFERENCE=path/to/reference.wav
make audio-e2e
```

该命令真实执行：

```text
PCM16 WAV
  → 480 样本/10 ms 分帧
  → 高通、FFT、Pitch、DCT 与倒谱历史
  → 42 维特征按 ONNX input_scale 量化
  → x86 Thinker int8 推理
  → 22 维 logits 按 output_scale 反量化并做 Sigmoid
  → Pitch Filter、增益平滑、频带插值、IFFT、overlap-add
  → PCM16 WAV
```

量化 scale 从 `artifacts/onnx/metadata.json` 动态读取，不使用 DSP 源码中的固定常量。特征量化采用与 Linger 导出一致的 `floor(x × scale + 0.5)`。

生成物位于 `artifacts/audio/`：

- `input.wav`：本次验收输入；
- `output_denoised.wav`：Thinker 量化模型完整链路输出；
- `reference.wav`：可选的已知参考输出；
- `comparison.html`：可直接播放三路音频的中文对比页；
- `input_*.png` / `output_*.png`：波形和频谱图；
- `metrics.json`：链路、性能、饱和率、削波和参考一致性指标。

可直接打开试听报告：

```bash
xdg-open artifacts/audio/comparison.html
```

## 8. 板端集成要点

板端不能假定输入 scale 为 4。每次重新训练和导出后，应从 `metadata.json` 同步以下信息：

- 输入 shape：`[1, 42]`
- 输入 dtype：Thinker resource 侧 `int8`
- `input_scale`
- 输出 shape：`[1, 22]`
- 输出 dtype：Thinker resource 侧 `int8`
- `output_scale`

伪代码：

```c
for (int i = 0; i < 42; ++i) {
    input[i] = clip_int8(floorf(features[i] * INPUT_SCALE + 0.5f));
}
thinker_forward(input, output);
for (int i = 0; i < 22; ++i) {
    gains[i] = 1.0f / (1.0f + expf(-(float)output[i] / OUTPUT_SCALE));
}
```

随后继续执行 22→FFT bin 插值、Pitch Filter、增益平滑和频谱重建。仅部署本工程的 MLP 不会直接得到降噪 PCM。

## 9. 模型效果优化方向

按投入产出比建议依次进行：

1. **扩充真实数据**：初始文件只有 1,000 帧。应覆盖不同说话人、语言、SNR、稳态/非稳态噪声、远近场和麦克风频响，并严格按录音切分训练/验证/测试，防止相邻帧泄漏。
2. **统一特征生成器**：训练特征和板端 C DSP 必须逐维对齐，包括窗函数、FFT、22 个 band 边界、DCT、Pitch、cepstral history、静音阈值和浮点精度。
3. **增加困难样本**：重点加入键盘声、敲击、风噪、音乐、人群、电视和瞬态强噪声；按 SNR 分桶采样，避免训练集被容易样本主导。
4. **QAT 数据校准**：observer warm-up 必须使用代表性真实特征。监控输入饱和率和每层激活饱和率，必要时调整 clamp、校准策略或混合精度。
5. **loss 优化**：在现有 perceptual gain loss 上评估频带加权、语音频段权重、时序平滑约束和过抑制惩罚。
6. **增加时序建模**：若资源允许，可评估小型 GRU、TDNN 或拼接多帧上下文。当前 MLP 本身没有学习到的时序状态。
7. **蒸馏**：使用更大的离线教师网络生成 soft gain target，再蒸馏到 81,920 参数学生模型。
8. **端到端听感闭环**：训练 gain 指标良好不代表听感一定良好，必须经过完整 DSP 重建后测 PESQ、STOI、SI-SDR、DNSMOS，并进行耳听 AB/ABX。

## 10. 验收规范

### 10.1 工程与数据验收

- `make test` 全部通过；
- 数据长度必须是 `65 × sizeof(float32)` 的整数倍；
- 特征、gain、VAD 不得包含 NaN/Inf；
- 训练记录必须包含数据 SHA-256、随机种子、环境版本、GPU 和超参数；
- checkpoint、ONNX 和 Thinker resource 不得手工覆盖来源不明的旧文件。

### 10.2 浮点/QAT 数值验收

`make evaluate` 默认要求：

| 指标 | 门限 |
|---|---:|
| QAT validation loss / float validation loss | `≤ 1.10` |
| float/QAT gain MAE | `≤ 0.03` |
| float/QAT gain cosine | `≥ 0.99` |

这些是量化回归门限，不是产品降噪效果门限。数据规模扩大后，应冻结独立测试集并建立版本化 baseline。

### 10.3 Thinker 一致性验收

`make validate` 默认要求：

| 指标 | 门限 |
|---|---:|
| Thinker/QAT logit MAE | `≤ 0.05` |
| Thinker/QAT logit cosine | `≥ 0.99` |
| Thinker 输出 shape/dtype | `[1, 22] / int8` |
| tpacker | 无不支持算子、无内存规划失败 |

默认从固定验证划分中抽取 16 帧运行 x86 Thinker。验收必须使用 ONNX 中导出的 scale 量化输入和反量化输出；直接输入 float 二进制或沿用其他模型 scale 会得到伪差异。

### 10.4 产品音频效果验收

`make audio-e2e` 必须满足：

- 输入/输出采样率、通道数、样本数一致；
- 至少有一个静音以外的帧真实调用 Thinker；
- 输出不含 NaN/Inf，输出 RMS 不低于 -70 dBFS，浮点重建结果不超出 PCM16 范围；
- 如提供已知参考输出，PC/参考输出余弦相似度默认不低于 0.95；
- 必须人工试听 `comparison.html` 中的输入/输出，检查语音过抑制、音量、断音、金属音和瞬态伪影。

当前 `training.f32` 不包含原始 noisy/clean PCM。完整链路可以检查可播放性、降噪趋势和 PC/参考一致性，但没有 clean 真值时仍不能据此宣称 PESQ/STOI 或产品降噪效果达标。产品验收还应增加：

- 独立 noisy/clean 测试集，录音级隔离；
- 按 SNR、噪声类型、说话人、设备分桶报告；
- PESQ、STOI、SI-SDR、DNSMOS 等客观指标；
- 静音误激活、语音过抑制、瞬态伪影检查；
- PC 与实板同一输入 PCM 的逐帧特征、22-band gain 和输出 PCM 对齐；
- 主观耳听 AB/ABX 记录。

只有工程测试、量化一致性、Thinker 仿真、完整 DSP 音频指标和实板验证全部达到约定门限，才能作为产品模型发布。

## 11. Git 管理约定

源代码、配置、测试和确认版报告进入 Git；原始训练数据、checkpoint、ONNX、Thinker bin、workspace 和日志由 `.gitignore` 排除。建议每次基线发布使用 Git tag，并在 `reports/` 中记录数据哈希、提交号、训练指标和部署一致性结果。
