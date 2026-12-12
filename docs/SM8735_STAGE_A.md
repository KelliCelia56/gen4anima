# SM8735 Stage A 实测与复现

2026-12-12，REDMI Turbo 4 Pro / onyx，Android 17 / API 37。基线 `12b51a7`，沿用 [Phase 3 的独立探针环境](SM8735_PHASE3.md)。此次仅执行整数 MatMul 和 GPU 能力查询。

**建议选择 Route 1，在得到确认后用 QNN HTP W8A16 做 Anima 单块验证。** 两轮大矩阵 W8A16 为 6.80、6.77 TOPS，W8A8 为 9.89、10.15 TOPS。两者都超过 4–5 TOPS 门槛，W8A16 对本组输入的相对误差更小。现有证据能确认 V73 HTP 执行与有效吞吐，未读取 HMX 指令计数器。单个静态权重 MatMul 无法覆盖 attention、归一化和各层数据转换，尚未测得 DiT block 耗时或验证 250 ms 目标。未下载权重、提取转换工具、运行 FP16 HMX、修改生产路由或生成图片。

## NPU 结果

工作目录为 `work/sm8735/stage-a/`。主测 `results.Nce8uy`，复测 `results.jgquHk`。表内顺序为 M×K×N，时间单位为 ms。相对误差为 `‖y−ref‖₂ / ‖ref‖₂`，最大误差为反量化后的绝对值。参考值由宿主机 NumPy FP64 对完整的原生输入和权重做矩阵乘法，不对参考输出舍入或截断。

| 精度 | M×K×N | min | p50 | p95 | 有效 TOPS | 最大误差 | 相对误差 | cos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W8A16 | 32×64×128 | 0.1221 | 0.1309 | 0.1959 | 0.0040 | 0.00024390 | 0.006325% | 0.9999999980 |
| W8A8 | 32×64×128 | 0.1078 | 0.1317 | 0.1583 | 0.0040 | 0.0625 | 1.622096% | 0.9998684331 |
| W8A16 | 512×1024×1024 | 0.2871 | 0.3959 | 0.4632 | 2.7123 | 0.00097656 | 0.006446% | 0.9999999979 |
| W8A8 | 512×1024×1024 | 0.2658 | 0.2889 | 0.3086 | 3.7166 | 0.25 | 1.650703% | 0.9998637875 |
| W8A16 | 1536×2048×2048 | 1.7249 | 1.8939 | 2.0920 | **6.8033** | 0.00122070 | 0.005716% | 0.9999999984 |
| W8A8 | 1536×2048×2048 | 1.2275 | 1.3023 | 1.4351 | **9.8936** | 0.3125 | 1.457451% | 0.9998938086 |

- 使用 QNN `MatMul`，无转置、无 bias。静态权重为 `SFIXED_POINT_8`，scale 1/128。W8A16 输入和输出为 `UFIXED_POINT_16`，零点 32768。W8A8 输入和输出为 `SFIXED_POINT_8`，零点 0。xorshift32 种子 12345。两种精度使用相同权重，各自的输入码值和输出量化步长不同。此误差只衡量量化后的输入和权重经一次算子执行的偏差，不含真实模型量化损失。
- 与 `chainrun` 默认值一致，`DCVS_V3` 关闭动态调频，core 和 bus 的 min/target/max 请求 MAX，sleepLatency 40、sleepDisable 1、rpc_control_latency 100。`deviceGetInfrastructure/createPowerConfigId/setPowerConfig/destroyPowerConfigId` 均为 `0x0`。这是请求成功的证据，未观测实际时钟。
- 每组先预热 8 次，再计 41 次同步 `graphExecute`。用 `CLOCK_MONOTONIC` 计主机调用墙钟时间，含 I/O 和 RPC。有效 TOPS 为 `2×M×K×N / (p50_ms×10⁹)`。不计编图、保存、读盘或进程启动。主测大图 W8A16 / W8A8 的 `graphFinalize` 分别为 233.863 / 53.412 ms，首次执行 3.642292 / 2.676458 ms。
- 主测 W8A16 大图非零 3,145,475 / 3,145,728，W8A8 为 3,082,434 / 3,145,728。全部 6 组输出有限且无饱和，均通过原生字节比较。每组直接执行后另开两个独立 `qnn-net-run` 进程重载 `mm.bin`，使用 native I/O 和 burst。两轮共 24 次重载退出码均为 0，逐字节等于对应的直接输出。两轮的直接输出也全部一致。主测大图重载 PID 和含启动的总耗时分别为 W8A16 12486 / 308 ms、12503 / 290 ms，W8A8 12540 / 326 ms、12568 / 258 ms。
- 单独保留 `results.fSFjGh` 初测。大图量程 ±64 时，FP64 参考有 2 个 W8A16、1 个 W8A8 输出超过可表示范围，最大误差分别为 5.346119 和 0.436951。保持输入与权重 SHA-256 不变，改为 ±80 后超界数均为 0，最大误差在半个量化步长以内。初测用 `-Range64` 复现。

## 加载路径和日志

`/data/local/tmp/hexanima-sm8735/sdk/` 下的 `libQnnSystem.so`、`libQnnHtp.so`、`libQnnHtpV73Stub.so`、`libQnnHtpPrepare.so` 由 ARM 进程映射。`/vendor/lib64/libcdsprpc.so` 打开 CDSP domain 3，同一 SDK 目录下的 `libQnnHtpV73Skel.so` 加载成功。HTP provider id 6，core 2.40.0，backend 5.51.0，host 与 Skel 均为 `v2.51.0.260929181845`。主测两个大图的直接执行 PID 为 12460 和 12520。

`create.log` 中出现 `unexpected GraphHtpSettings option 66` 和 `setInferenceBufferForHtpExtensionSkel not supported`。本次使用默认图配置，保留原始诊断，未确定其原因。实测 `graphCreate`、`graphAddNode`、`graphFinalize`、`contextGetBinary`、每次 `graphExecute` 和资源释放均返回 `0x0`，且重载和数值校验成功。

每个 `results.*` 中的 `htp-logcat.log` 收录按进程过滤的 V73 Skel 打开、版本和计时日志，`binaries.sha256` 为运行库及探针指纹。各子目录中 `create.log` 包含完整采样，`status.log`、`reload1.log`、`reload2.log` 和 `hashes.sha256` 可复核两次重载。`check.log` 为完整 CPU 比较。跨轮核对见 `cross-check.log`。

## Adreno 825

| 检查 | root CLI | 独立 App JNI |
|---|---|---|
| 进程 PID / UID | 14209 / 0 | 14835 / 10488 |
| Vulkan 查询、创建设备、取计算队列、释放 | rc 0，210.908 ms | rc 0，27.727 ms |
| OpenCL 查询、创建上下文和命令队列、释放 | rc 0，103.525 ms | rc 0，25.482 ms |

两边均使用库名执行 `dlopen`。App manifest 将 `libOpenCL.so` 声明为可选原生库。两边的特性一致，时间仅代表本次设备查询和初始化，未做 GPU 算力测试。

- `/system/lib64/libvulkan.so` loader 1.4.0，实例请求 1.3，物理设备 API **1.3.284**，驱动 `0x8032004b`。`shaderFloat16=1`、`shaderInt8=1`、`storageBuffer16BitAccess=1`。`uniformAndStorageBuffer16BitAccess`、`storagePushConstant16`、`storageInputOutput16` 均为 0。171 项设备扩展中没有 `VK_KHR_cooperative_matrix` 和 `VK_NV_cooperative_matrix`。计算队列族 0。
- `/vendor/lib64/libOpenCL.so` 报告 OpenCL 3.0，OpenCL C 3.0，驱动 0800.75.1。`cl_khr_fp16`、`cl_khr_subgroups`、图像及编译器可用，8 CU、最大工作组 1024。
- 日志在 `gpu-cli.log`、`gpu-app.log`、`installed.log`、`build-apk.log` 和 `apk-verify.log`。只更新了 `com.hexanima.npu.sm8735.probe`。签名证书与原探针一致，7 个原生库均位于 `lib/arm64-v8a/`，全部条目无反斜杠。探针 APK `work/sm8735/stage-a/sm8735-stage-a.apk` 的 SHA-256 为 `b700190dc100efa702f52e8eaa77784abf0072d4124979c964f35e36a4538975`，与手机安装文件一致。

## 复现

在仓库根目录用 PowerShell 7.3+，需要 ADB、设备现有 Termux clang、Python 及 NumPy。当前设备已准备好 Phase 1 的 QNN 头文件和六个 SDK 文件，仅在缺失时执行注释中的暂存命令。GPU 头文件已放在本机 `work/sm8735/stage-a/include`，来自 Khronos Vulkan-Headers v1.3.296 的 `vulkan/vulkan_core.h`、`vulkan/vk_platform.h` 和依赖的 `vk_video`，以及 OpenCL-Headers v2024.10.24 的 `CL/cl.h`、`cl_platform.h` 和 `cl_version.h`。

```powershell
$serial = $env:ANDROID_SERIAL
$sdk = 'D:\CodeWork\SDKs\HexAnima'
$a = 'work/sm8735/stage-a'
# .\tools\sm8735\stage_probes.ps1 -Serial $serial -SdkDir $sdk -Stage Qnn
$env:OPENBLAS_NUM_THREADS = '4'
.\tools\sm8735\run_stage_a.ps1 -Serial $serial -GpuHeaders "$a/include"
# 省略 -GpuHeaders 则仅测 NPU。离线核对已有结果
python tools/sm8735/check_matmul.py "$a/results.Nce8uy"
python tools/sm8735/check_matmul.py "$a/results.jgquHk"
python tools/sm8735/check_matmul.py "$a/results.fSFjGh" --range64
```

最短真机复现使用已编译的探针。只运行下列命令即可，无需再次安装。

```powershell
adb.exe -s $env:ANDROID_SERIAL shell "su -c 'sh /data/local/tmp/hexanima-sm8735/stage-a/replay_matmul.sh'"
adb.exe -s $env:ANDROID_SERIAL shell "su -c 'cd /data/local/tmp/hexanima-sm8735/stage-a && ./gpu'"
adb.exe -s $env:ANDROID_SERIAL shell am start -W -n com.hexanima.npu.sm8735.probe/.Main --ez gpu true
adb.exe -s $env:ANDROID_SERIAL logcat -d -v threadtime 'HexAnimaGPU:I' '*:S'
```

需要重建探针 APK 时，先运行带 `-GpuHeaders` 的命令，再分别构建和安装。构建脚本会核对签名与 ZIP 条目。沿用已有探针密钥，签名不一致时停止安装。

```powershell
.\tools\sm8735\build_probe.ps1 -Gpu -Qairt "$sdk\qairt\2.51.0.260929" -Jdk 'C:\Program Files\Eclipse Adoptium\jdk-17.0.16.8-hotspot'
adb.exe -s $env:ANDROID_SERIAL install --streaming -r work/sm8735/stage-a/sm8735-stage-a.apk
```
