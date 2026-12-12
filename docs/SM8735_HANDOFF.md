# HexAnima 在 SM8735 上的移植交接

**首个验收目标**是在 REDMI Turbo 4 Pro 上用 Anima 2B 生成一张固定种子的 512×768 图片，并从日志确认 DiT 去噪确实在 NPU 上执行。文本编码器和 VAE 可以根据实测结果选用 QNN 或 CPU，验收时记录各自使用的后端。PNG 正常出图后，再评估其他模型和视频功能。

代码基线为 `ayanoby/hexanima` 1.8.3，提交 `12b51a784b78b97aae9239828a496ba5b4a2e1fa`。截至 2026-12-12，已完成 Termux 环境检查和 ARM64 辅助程序编译验证，适配改动和 NPU 出图验证待进行。按现有证据，复现 APK 构建是中等难度，Anima 2B 的 NPU 移植是高难度，全模型适配是很高难度。[上游基线](https://github.com/ayanoby/hexanima/commit/12b51a784b78b97aae9239828a496ba5b4a2e1fa) · [原构建说明](../README.md#build)

## 本机实测

| 项目 | 结果 |
| --- | --- |
| 目标设备 | REDMI Turbo 4 Pro（`onyx`），骁龙 8s Gen 4（`SM8735`），Android 17（API 37），`arm64-v8a` |
| 内存与存储 | 系统可见约 14.9 GiB RAM，12 月 12 日工作区所在分区约 382 GiB 可用。上游预计首个 Anima 模型连同公用文件约 4.8–5.4 GB |
| DSP 与设备库 | ROM 提供 `libcdsprpc.so`、`libQnnHtp.so` 和 `libQnnSystem.so`。`/vendor/lib/rfsa/adsp/libSnpeHtpV73Skel.so` 经 `readelf` 确认为 Qualcomm Hexagon ELF，flags 为 `0x73`。`/vendor/lib64/libQnnHtp.so` 含 `v2.29.0.241129103708` 版本字符串。远端 Stub 版本仍需从本机 QNN 初始化日志确认 |
| Termux 构建验证 | 用 Clang 21.1.8 编译并链接了 `phone/animad.cpp`、`phone/animaconv.cpp`。两个 ARM64 程序均可启动并输出用法。该验证只覆盖辅助程序启动 |
| Termux 工具缺口 | 当时已有 CMake、Ninja、Python、Docker 客户端和 ARM64 Alpine PRoot。缺 JDK、Android SDK、ADB、QAIRT 与 Hexagon SDK，Docker 客户端连不上守护进程 |

## 已知兼容性

原版的 `Compat.dspArch()` 只启用 SM8450、SM8475 的 V69 路径。未知芯片继续操作时，模型目录仍落到 V69 的 `common`。仓库已有 V73+ HMX 混合编译脚本，可以作为 DSP 侧的起点。上游也记录过同型号 REDMI Turbo 4 Pro 加载 Anima 2B 卡住。[芯片检测](../app/src/com/hexanima/npu/Compat.java) · [模型路由](../app/src/com/hexanima/npu/Models.java) · [混合编译脚本](../hexagon/mega/build_hyb.sh) · [同机型报告](https://github.com/ayanoby/hexanima/issues/8)

社区 V73 分支在同为 SM8735 的 **POCO F7** 上已有诊断记录。下表结果来自该机，REDMI 上的实际加载版本与返回码待采集。

| POCO F7 的测试配置 | 记录 |
| --- | --- |
| QAIRT 2.28 | 匹配该机固件报告的版本，仍因 SoC 型号未知在 `backendCreate` 阶段失败 |
| QAIRT 2.50 | 设备创建时报 `0x3f0`，日志指向本地与远端 Stub 版本不匹配。尝试指定 `socModel=85`，目标机仍报告相同错误 |
| QAIRT 2.51（diag7） | 修正了前一版 APK 中原生库 ZIP 路径的反斜杠，设备初始化和出图尚待实测 |

diag7 的 APK 链接在核查时返回 404，可以参考固定提交中的运行时选择和诊断代码来构建探针。如果从分支作者处取得该包，记录中的包名为 `com.hexanima.npu.sm8735`，版本为 `1.9.6-v73.4-sm8735-dev7`，SHA-256 为 `45adaf89519f18b8fb8dab9a04d3bf71efb722878a05ca10fb3a819317d1013d`。[诊断记录](https://github.com/GrimmDev-Glitch/hexanima/blob/8412f38002c513f157b584291e44fd94419e656b/docs/PROGRESS.md#L28-L54) · [实验分支运行时选择](https://github.com/GrimmDev-Glitch/hexanima/blob/8412f38002c513f157b584291e44fd94419e656b/phone/anima.sh#L31-L48)

运行时握手通过后，**QNN FP16 图与自定义 HMX FP16 指令需各自实测**。第三方在 SM8735 上记录过 QNN 拒绝 FP16 VAE 图。Anima 当前的文本编码器和 VAE 都按 FP16 导出，DiT 的注意力仍会用 HMX `.hf` 指令，即使部分权重使用 INT8。[第三方 FP16 记录](https://github.com/AbrahamPaulJ/npuforge/blob/main/docs/LIMITS.md) · [文本编码器导出](../export/build_te.sh) · [VAE 导出](../export/build_vae.sh) · [注意力内核](../hexagon/mega/blk.c) · [HMX 指令](../hexagon/mega/hmxacc.S)

## Windows 开发环境

以下配置按 x86_64 Windows 和可用的 WSL2 编写，需在接手电脑上验证。

| 部分 | 环境和依赖 |
| --- | --- |
| Linux 构建机 | x86_64 Windows 上用 WSL2 Ubuntu，仓库放在 WSL 的 Linux 文件系统中，例如 `~/src/hexanima`。Docker Desktop 用 Linux 容器并开启对应 WSL 发行版的集成。Windows ARM64 可用单独的 x86_64 Linux 主机复现现有工具链。 |
| Android 构建 | JDK 17、Linux 版 Android SDK Platform 34、Build Tools 34.0.0、NDK r29。原脚本用 `aapt2`、`javac`、`d8`、`aapt`、`zipalign`、`apksigner`，无需 Gradle。原生构建还用 CMake、Ninja 和 `llvm-strip`。 |
| DSP 构建 | Hexagon SDK **6.7.0.0**、Hexagon Tools **21.0.04**，含 `qaic`、QuRT、QHL HMX，以及设备的 `libcdsprpc.so`。脚本沿用 `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` 和 `linux/amd64`。 |
| QNN 构建与运行 | Qualcomm QAIRT/QNN SDK 的 Linux 主机工具和头文件，以及配套的 Android `libQnnHtp.so`、`libQnnSystem.so`、V73 Stub 和 Hexagon V73 Skel。先用 `qnn-net-run` 做小图验证。需要重做上下文时使用 `qairt-converter` 和 `qnn-context-binary-generator`。原脚本默认 QAIRT 2.28.0.241029，针对 SM8735 的版本以真机诊断为准。 |
| `sd-cli` 与模型 | 能应用 `patches/` 的 `stable-diffusion.cpp` 源码，供 `SD_SRC` 指向。准备一套 Anima 2B 权重及对应的公用上下文。重做上下文或权重包时再配置 Python 虚拟环境、PyTorch CPU、NumPy、ONNX 和 safetensors。历史 QAIRT 2.28 环境用 Python 3.10 与 ONNX 1.16.1。 |
| 手机调试 | Windows Android SDK Platform-Tools 提供 `adb.exe`。通过 USB 或无线调试连本机 REDMI，在 PowerShell 安装测试 APK 和抓取 `logcat`。 |

脚本中的 `~/anima-npu/sdk`、`~/hexsdk`、`~/anima-npu/work/env.sh` 和 `~/sd-src` 都是上游作者的本地路径。按实际 SDK 布局配置挂载或参数。专有 SDK 和运行库作为本地构建依赖管理，遵循仓库的第三方说明。[工程环境记录](PITFALLS.md) · [第三方组件](../THIRD_PARTY.md#qualcomm-components) · [WSL 文件系统](https://learn.microsoft.com/windows/wsl/filesystems) · [Docker WSL2 集成](https://docs.docker.com/desktop/features/wsl/) · [Android ADB 文档](https://developer.android.com/tools/adb)

在 WSL 仓库目录确认主机、守护进程和基线。

```sh
uname -m
docker version
java -version
git rev-parse HEAD
```

在 PowerShell 确认 WSL 版本及 ADB 目标。多设备时用 `adb.exe -s` 指定这台 REDMI。

```powershell
wsl.exe --list --verbose
adb.exe devices -l
adb.exe shell getprop ro.product.marketname
adb.exe shell getprop ro.soc.model
adb.exe shell getprop ro.build.version.sdk
```

## 接手顺序与验收

1. **先确认 Android 应用内的 QNN 握手。** 可参考 diag7 的日志代码，或用仅初始化 QNN 的小型诊断 APK。记录实际加载的 QAIRT、Stub 和 Skel 版本，以及 `backendCreate`、`deviceCreate` 的返回码。用最小探针先定位问题，节省下载模型的时间。若 QNN 初始化受阻，仍可单独验证 FastRPC/HMX 和 CPU 回退路径。
2. **用小图实测 QNN 精度。** 用确定输入分别测试整数和 FP16 图，记录上下文生成、设备加载和执行结果。若 FP16 图失败，可量化文本编码器或 VAE，或将这两个组件改走 CPU。文本编码器已有 `qh.cpu` 路径。VAE 回退还需调整启动和 `SD_VAE_MODE=extern` 的等待协议。[服务端](../phone/animad.cpp) · [文本编码器 hook](../patches/sd-te-hook.patch) · [VAE hook](../patches/sd-vae-hook.patch)
3. **实测 FastRPC/HMX。** 用 V73 混合 Skel 验证 CDSP 加载、VTCM 分配和小矩阵 FP16 计算，再对照 CPU 结果验证单个 DiT 块。现有 `bench` 有 CPU 参考，DiT 路径申请 8 MiB VTCM。若使用 `mega_test`，先核对 `mega_probe` 中 1 MiB 请求与接近 8 MiB 的 bias 写入偏移。若 HMX FP16 路径无法通过数值验证，继续保留 NPU 去噪需要调整内核。[GEMM 探针](../hexagon/mega/gemm.c) · [旧探针](../hexagon/mega/mega_imp.c) · [块输出对照](../hexagon/mega/cmp_block.py)
4. **接入 Anima 2B 和打包。** 确认 `Compat`、`phone/anima.sh`、打包的 Skel 及 `anima-common@v73` / `common_v73` 指向同一目标。验证公用包的清单和上下文版本。先用 `MEGA_STREAM=1` 的单 DiT worker 跑通。仓库原脚本会在构建后调用 ADB，适合把产物生成和 Windows 端安装拆开执行。检查 APK 内原生库条目使用 `lib/arm64-v8a/`，签名冲突时采用独立测试包保留已有数据。[构建脚本](../app/build.sh) · [原生库暂存](../tools/stage_jnilibs.sh) · [运行入口](../phone/anima.sh)
5. **固定参数出图。** 记录模型 ID 和权重版本、提示词、种子（例如 `12345`）、尺寸、步数、是否用 Turbo LoRA、各阶段耗时及后端。对同一输入核验结果和重复运行。交付测试 APK 的 SHA-256、复现参数、图片和相关日志。若仍有阻塞，交付第一个失败阶段、返回码及版本组合。

PowerShell 可用下列命令筛选最近的诊断日志。

```powershell
adb.exe logcat -d -v threadtime | Select-String -Pattern 'HexAnima|animad|QNN|FastRPC|adsprpc|cdsprpc|megarun|terun|vaerun'
```

定位本地依赖时，从 [Anima 原生构建](../hexagon/mega/build.sh)、[QNN 辅助程序构建](../chainrun/build.sh)、[`sd-cli` 构建](../android/build_sd.sh) 和 [模型上下文生成](../tools/build_ctx.sh) 开始。当前模型下载入口在 [Main.java](../app/src/com/hexanima/npu/Main.java)，打包公用文件可参考 [make_pack.py](../tools/make_pack.py)。
