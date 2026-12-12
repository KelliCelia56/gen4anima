# SM8735 Stage B 单块实测

2026-12-12，REDMI Turbo 4 Pro（onyx，Android 17 API 37）。沿用 [Stage A](SM8735_STAGE_A.md) 的本机环境。原始日志和构建产物均在 `work/sm8735/stage-b/`，以下相对路径以它为根。

**单块通过。** 在 SM8735 上，Anima Base v1.0 的 `net.blocks.0` 由 QNN HTP 执行。五个样本的最低 delta 余弦相似度 0.9993647250，高于 0.995。主测的单块中位数 53.714 ms，含 ARM 边界转换与输出复制。只导出了一个块。未进行 28 块 NPU 串联、出图、VAE 或 APK 验收，尚不能据此预测全链路时延与累积误差。

## 目标与结果

| 测量项 | 指定 v73 和 SoC 85 | 只指定 SoC 85，由 SDK 选 v73 |
|---|---:|---:|
| 设备测试目录 | `native/test.4520b9850c` | `native85/test.c961c50bb8` |
| 主进程 / 新进程 PID | 24486 / 24501 | 25602 / 25618 |
| 进程退出码 | 0 / 0 | 0 / 0 |
| 首次 graphExecute，ms | 46.900 | 47.136 |
| graphExecute min / p50 / p95，ms | 46.364 / 46.768 / 47.471 | 45.578 / 45.864 / 46.239 |
| ARM 输入量化 p50，ms | 3.872 | 1.924 |
| ARM 输出反量化 p50，ms | 1.576 | 0.692 |
| chainrun min / p50 / p95，ms | 52.269 / 53.714 / 54.168 | 48.882 / 49.176 / 49.922 |

每轮固定 `cal0`，预热 3 次后正式测 11 次。另外跑 `cal1–3` 和 `hold0`，新进程再跑一次 `cal0`。计时来自 `steady_clock`。graphExecute 包含同步 HTP 调用开销，chainrun 另计 ARM 量化、反量化、内存复制及跟踪开销，排除文件读写、首次加载和进程启动。各列分别取中位数。没有控制 CPU 频率，不能把两组 ARM 耗时差异归因于配置。

| 样本 | sigma | 最大绝对误差 | delta 相对 L2 | delta cos |
|---|---:|---:|---:|---:|
| cal0 | 1.00000000 | 1.200532 | 3.52248% | 0.9993875902 |
| cal1 | 0.85732648 | 1.138357 | 2.36701% | 0.9998542245 |
| cal2 | 0.60071942 | 1.080563 | 1.48379% | 0.9999659687 |
| cal3 | 0.00299401 | 0.745964 | 1.39428% | 0.9999338450 |
| hold0，未参与校准 | 1.00000000 | 1.312755 | 3.58101% | 0.9993647250 |

比较 `delta = y − x`，相对误差为 `‖y_HTP − y_ref‖₂ / ‖y_ref − x‖₂`。以原始 FP32 的 x 为基准，包括边界量化误差。每个样本均检查全部 3,145,728 个元素，拒绝非有限值、全零输出和无变化的残差。主测与对照五组输出逐字节一致。各轮 `cal0` 的预热、计时末次和独立进程重载也一致。`cal0` 输出 SHA-256 为 `f468926709f3465e3f577208479a364694efcbd73bf993858bf1804c0157c01d`。

### HTP 执行证据

- `native/context.log` 记录 QAIRT `v2.51.0.260929181845`、`dsp_arch=73`、`soc_model=85`、`vtcm_mb=8`、`O=3` 和 `QnnGraph_finalize done. status 0x0`。其中有 `unexpected GraphHtpSettings option 66` 及设置通用架构时默认 43 的提示。主测二进制实机回读 `native/binary-meta.log` 为 `backendId=6 socModel=85 graphs=1`。`native85/context.log` 记录 SoC 85 将架构设为 73，回读也为 85。全程未把目标设成 43。
- 各测试目录内 `logcat.log` 的 FastRPC 行显示加载 `/data/local/tmp/hexanima-sm8735/sdk/libQnnHtpV73Skel.so`，打开 CDSP domain 3。`main.log` 与 `reload.log` 记录 HTP backend、device、DCVS_V3 MAX / RPC 100、contextCreateFromBinary、graphRetrieve 和 graphExecute，均为 `0x0`。`binaries.sha256` 包含设备实际运行的库与上下文指纹。
- 主测 `native/blk0.bin` 为 75,849,728 字节，SHA-256 为 `c8b6479f64cede8bc864264aae1877cfb5ac4e3471c2c4c2fd5807ce9b107a0c`。对照 `native85/blk0.bin` 为 `8d361788bc96c9f10eb444a8fc2cf5929015e97cb59e20fefe74857e62103504`。两者使用同一份量化 DLC。`cross-check.log` 记录传输、跨配置输出及模型体积核对。
- `native/dlc-info.log` 可核对 Conv2d 投影权重为按通道量化的 `sFxp_8`，激活和四入一出为 `uFxp_16`。标准图不加载自定义 OpPackage。计算仅通过 `libQnnHtp.so` 执行，量化校准使用宿主 CPU。未尝试裸 HMX 汇编。

### 最终脚本复测

从同一 ONNX 在空目录 `repro/` 重建，三个阶段退出码均为 0。转换 45.721 s，量化 33.759 s，上下文生成 25.061 s。显式指定 v73 和 85，二进制元数据仍为 SoC 85，SHA-256 与 `native85/blk0.bin` 相同。不同次编译不保证生成文件哈希一致。最终脚本在 `repro/test.26a13a0c55` 以 PID 31261 和 31287 运行，均退出 0，五组输出与主测逐字节一致。见 `delta.log`。本次 HTP 中位数 47.896 ms，ARM 输入 3.806 ms、输出 1.328 ms，含内存复制的单块中位数 54.163 ms。

## FP32 I/O 失败与已验证处理

按原方案，ONNX 转换和量化都带 `--preserve_io_datatype`。转换 rc 0（47.822 s），量化 rc 0（24.969 s）。`run1/dlc-info.log` 显示 0 号节点为 `emb` 的 Float32 → UFixed16 Convert。生成上下文时 `QnnBackend_validateOpConfig` 报 `The SocModel doesn't support FP16`，`3110 / 0xc26`，生成器退出 14（1.601 s）。只指定 SoC 85 也退出 14（1.025 s）。`v2` 的 `--use_quantize_v2` 量化 rc 0，生成器同样在首个 Convert 返回 `0xc26`，退出 14（2.140 s）。未尝试 FP16 图。

经授权保留 ONNX 和文件协议的 FP32，只在量化步骤移除 `--preserve_io_datatype`。`native/status.log` 记录量化 rc 0（38.634 s）、上下文生成 rc 0（33.974 s）。`chainrun` 从 QNN 的每个张量读取 scale 和 offset，在 ARM 端做 `clip(round(x / scale) − offset, 0, 65535)` 及 `(code + offset) × scale`。本次使用 U16 张量，旧 FP32 输入仍可直传。`animad` 通过可选 `ANIMAD_OPPKG=library.so:provider` 保留自定义包入口。`chainrun` 支持省略该参数或传 `-`。`animad` 已编译，本阶段的真机数值测试直接启动 `chainrun`，未启动完整服务。

## 权重与校准

原始文件放在 `D:\CodeWork\Models\HexAnima\Anima-base-v1.0`。官方 [Anima 修订 1bb9a04](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/split_files) 的 DiT 和配套 TE 按模型仓库的 SHA-256 校验。分词器按上游 Git blob ID 校验。四文件合计 5,382,774,422 字节，低于 5.4 GB，剩 17,225,578 字节。未下载 harem16、VAE 或 LoRA。模型原件没有传到手机。

| 文件 | 字节 | 来源或指纹 |
|---|---:|---|
| anima-base-v1.0.safetensors | 4,182,218,328 | `bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e` |
| qwen_3_06b_base.safetensors | 1,192,135,096 | `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba` |
| qwen-tokenizer.json | 7,031,645 | [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/tokenizer.json) |
| t5-tokenizer.json | 1,389,353 | [T5](https://huggingface.co/google-t5/t5-small/blob/df1b051c49625cf57a3d0d8d3863ed4d13564fe4/tokenizer.json) |

无 Turbo LoRA。宿主 PyTorch CPU FP32 运行文本编码、适配器和必要的 28 层前向，按 Euler 四步计划取第 0 块的输入，CFG 1。只需前三步完整前向即可取得最后一步输入。这里使用 PyTorch 的噪声生成器，未核对 sd.cpp 的随机数序列。校准提示词为 `a red fox sitting under a pine tree, snow, soft sunlight, anime illustration`，种子 12345。留出首步提示词为 `a small blue sailboat on a quiet lake at sunset, watercolor illustration`，种子 24680。详见 `ref.log` 与 `samples/*/input.json`。

参考实现和独立 ONNX 图均用 split-half 轴 44/42/42、空间 theta `10000 × 4^(42/40)`、sigma 直接进入 timestep、上下文补零至 512。ONNX opset 17，125 个标准域节点。`ort.log` 记录 ONNX Runtime CPU 在五个样本上相对 PyTorch 的最大 delta 相对误差为 2.085×10⁻⁶ 以内。ONNX 与 QNN 的 FP32 外部布局均按 `x=[1,2048,48,32]`、`emb=[1,2048,1,1]`、`lora=[1,6144,1,1]`、`ctx=[1,1024,1,512]`、`y=x 的形状`。

## 在当前环境复现

PowerShell 7.3+，从仓库根目录运行。真机临时目录限定在 `/data/local/tmp/hexanima-sm8735`，沿用 Stage A 的 `sdk` 和头文件。重测已有单块只需下列两条命令，新的测试使用独立目录。

```powershell
.\tools\sm8735\build_stage_b.ps1 -Serial $env:ANDROID_SERIAL
.\tools\sm8735\test_blk0.ps1 -Serial $env:ANDROID_SERIAL -Run work/sm8735/stage-b/native
```

重新生成参考和 ONNX 时，宿主机使用已有 PyTorch 2.13.0+cpu、NumPy、safetensors、tokenizers 和 ONNX Runtime 1.31.1。Windows 导出器的 ONNX 1.19.1 和 ml_dtypes 位于独立 `winpy` 目录。

```powershell
$b = 'work/sm8735/stage-b'
$m = 'D:\CodeWork\Models\HexAnima\Anima-base-v1.0'
$env:PYTHONPATH = (Resolve-Path "$b/winpy").Path
$env:OPENBLAS_NUM_THREADS = '2'
python tools/sm8735/anima_b_ref.py $m "$b/samples" --threads 6
python tools/sm8735/export_blk0.py "$m/anima-base-v1.0.safetensors" "$b/blk0.onnx"
python tools/sm8735/check_blk0.py "$b/samples" --onnx "$b/blk0.onnx"
```

WSL2 Ubuntu 环境的转换器使用 ONNX 1.16.1，依赖版本见 `inventory/qa251-freeze.txt`。从官方 QAIRT 2.51 ZIP 按需取 Linux 工具和绑定约 48.09 MB，见 `qa-fetch.log`。当前 Python 3.12 环境未找到 onnxsim 0.4.36 对应的二进制包，改用转换器的 `--onnx_skip_simplification`，已完成转换。下列命令从仓库根目录运行。

```bash
sdk=/mnt/d/CodeWork/SDKs/HexAnima
export QNN_SDK_ROOT=$sdk/qairt/2.51.0.260929
export QAIRT_SDK_ROOT=$QNN_SDK_ROOT
export PATH=$sdk/linux/qa251/bin:$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH
export PYTHONPATH=$QNN_SDK_ROOT/lib/python
export LD_LIBRARY_PATH=$QNN_SDK_ROOT/lib/x86_64-linux-clang:$sdk/Hexagon_SDK/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/lib:$sdk/linux/usr/lib/x86_64-linux-gnu
export TMPDIR=$sdk/linux/tmp OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
b=$PWD/work/sm8735/stage-b
bash tools/sm8735/compile_blk0.sh "$b" "$b/rebuild"
# 仅当需要复现原始 0xc26 失败时，复用已保存的 FP32 I/O DLC
# mkdir -p "$b/repro-fp32"
# cp "$b/run1/"*.dlc "$b/repro-fp32/"
# bash tools/sm8735/compile_blk0.sh "$b" "$b/repro-fp32" context
```

设 `BLK0_IO=fp32` 可从 ONNX 重新生成原始的失败版本。设 `SOC_ONLY=1` 可由 SoC 自动选取架构。`test_blk0.ps1` 的 `-Run` 指向相应成功构建目录。原始权重、DLC、上下文、激活、SDK 与私钥均不进入源码和日志包。
