# SM8735 移植实测与复现记录

2026-12-12，REDMI Turbo 4 Pro / onyx，Android 17 API 37，arm64-v8a，ROM OS4.0.4.0.XOLCNXM。基线 `12b51a784b78b97aae9239828a496ba5b4a2e1fa`。原交接文档见 [SM8735_HANDOFF.md](SM8735_HANDOFF.md)。

**按用户决定停在 Phase 3。** 第一个不能继续走原路线的结果是 Phase 2 的 QNN FP16 数值错误。TE/VAE 可另行回退。阻断原版 DiT 的是 Phase 3 的 HMX FP16 全零。没有运行单块 `cmp_block.py`、没有下载模型权重、没有进入 Phase 4/5。尚无出图 APK、PNG、DiT 去噪或生成耗时证据。以下毫秒数仅来自探针。

## 在已连接手机上最小复现

在 Windows PowerShell 中运行。每条命令各自启动新进程。二进制保留在 `/data/local/tmp/hexanima-sm8735`。只连接这一台手机时可省略 `-s`。

```powershell
adb.exe -s $env:ANDROID_SERIAL shell "su -c 'cd /data/local/tmp/hexanima-sm8735/hmx && LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 ADSP_LIBRARY_PATH=/data/local/tmp/hexanima-sm8735/hmx ./hfcheck'"
$LASTEXITCODE
adb.exe -s $env:ANDROID_SERIAL shell "su -c 'cd /data/local/tmp/hexanima-sm8735/hmx && LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 ADSP_LIBRARY_PATH=/data/local/tmp/hexanima-sm8735/hmx ./bench_main 32 32 32'"
$LASTEXITCODE
adb.exe -s $env:ANDROID_SERIAL shell "su -c 'sh /data/local/tmp/hexanima-sm8735/replay_graph.sh fp16'"
$LASTEXITCODE
```

本机实际退出码依次为 `3`、`1`、`23`。`hfcheck` 用 3 表示输出校验失败。`bench_main` 的 `inner=-7` 是本次给测试程序添加的全零判据，FastRPC 本身返回 `0x0`。`replay_graph.sh` 的 23 表示与 CPU 对照不一致，两个独立进程重新加载时 `qnn-net-run` 均成功退出。换成 `int8` 或 `uint8` 可做数值对照。

[关键日志](../work/sm8735/logs/key.log)包含实际加载路径、原始返回码和测试输出。下文日志名相对于 `work/sm8735/logs/`。本地离线核验用 `python tools/sm8735/check_graphs.py`，预期退出 1，原因是 FP16 与 CPU 不符。

## Phase 0 · 宿主与设备

- 本地 HEAD 与 [fork](https://github.com/KelliCelia56/hexanima) 的 HEAD 相同。`origin` 仍指向 `ayanoby/hexanima`。没有提交或推送。交接文档手机与本地 SHA-256 都是 `bd9eb96a17d6384406c296563f6a2a1512ded1bc92ac80c191437bac587056f3`。
- WSL2 Ubuntu 24.04.4 x86_64 可用。初始检查未找到可用的 Docker/守护进程、Linux JDK 17、Android SDK/NDK、CMake、Ninja、QAIRT、Hexagon SDK 或可用的 `SD_SRC`。Windows 有 Temurin 17.0.16、Android Platform 36、Build Tools 36.0.0、ADB 37.0.0、另一路径的 CMake 3.30.2 和 Ninja 1.12.1。探针用 Termux 的 Clang 21.1.8 在手机临时目录编译 ARM64，用 Windows 打包，用 WSL 编译 DSP。完整上游构建环境仍未搭齐。
- 获授权后从高通官方 [QAIRT 2.51.0.260929](https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/v2.51.0.260929.zip) 与 [Hexagon SDK 6.7.0.0](https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.7.0.0/Hexagon_SDK_Linux_6.7.0.zip) 按 ZIP 范围提取所需文件，核对 ETag、文件长度及解压后 CRC。路径为 `D:\CodeWork\SDKs\HexAnima` 下的 `qairt\2.51.0.260929`、`Hexagon_SDK\6.7.0.0`。这是按需提取的子集，未安装完整转换环境。工具实测为 Hexagon Clang 21.0.04、qaic 01.00.51、QNN 主机工具 v2.51.0.260929181845。`libunwind-18` 经 Ubuntu 软件源下载并解包到同一 D 盘目录的 `linux` 子目录。未向仓库添加高通 SDK 或可分发库。
- 设备 root 可用，SELinux Enforcing，`soc_id=655`。`/dev/fastrpc-cdsp` 为 `0664 system:system`，secure 节点为 `0644`。App 直接只读打开 CDSP 返回 `errno=13`，App 经公开的 `libcdsprpc.so` 能成功使用配套 SDK。`/vendor/etc/public.libraries.txt` 未列出 QNN。未修改系统分区、SELinux 或正式包。
- [上游目录固定版本](https://huggingface.co/ayanoby/anima-npu-packs/resolve/556e400670821ba5c8427c48e20a7387e2c215b7/catalog10.json) 只列 `anima-common@v69` 和 `anima-common@v79`，同版本 `common_v73/manifest.json` 的 HEAD 返回 404。`harem16` 仅为候选，清单标注 2,640,910,483 字节。用户限定在探针通过、公用文件方案明确后，合计不超过 5.4 GB。本轮只核查清单。
- 证据见 `host.txt`、`phase0-device.log`、`sdk-libs.txt`、`catalog.txt`、`phone-sha256.txt`。

## Phase 1 · HTP 握手

独立包 `com.hexanima.npu.sm8735.probe`，targetSdk 34。已安装在本机。`work/sm8735/sm8735-probe.apk` 为握手专用 APK。签名 v3 验证通过，6 个 SO 全部位于 `lib/arm64-v8a/`，无反斜杠条目。本地与已安装的 base.apk 的 SHA-256 都是 `f816b8a83d85224cf03147f0da4233e3d0a35b7939816bb5a8d9e84e0b93f69e`。见 `apk-build.txt`、`installed.txt`。

| 进程与库 | backendCreate | deviceCreate | 观测 |
| --- | --- | --- | --- |
| root CLI，ROM | 0x0，0.964 ms | 0x0，96.269 ms | 打开 vendor V73 Skel |
| root CLI，SDK | 0x0，0.716 ms | 0x0，111.506 ms | 本地与远端 build ID 相同 |
| App JNI，ROM | 未调用 | 未调用 | `clns-10` 拒绝 HTP/System，探针退出 10 |
| App JNI，SDK | 0x0，0.097 ms | 0x0，171.717 ms | 载入 APK 所带库 |
| App 子进程，ROM | 0x0，0.261 ms | 0x36b1，0.137 ms | `libQnnHtpV73Stub.so` 找不到，日志 4000 / 14001，未成功加载 Skel |
| App 子进程，SDK | 0x0，0.151 ms | 0x0，121.479 ms | 载入 APK 所带库，主机与 Skel 匹配 |

ROM 的 HTP、Stub、Skel 字符串均为 `v2.29.0.241129103708_105762`，接口报告 core 2.22.0、backend 5.29.0。HTP 与 Stub 分别在 `/vendor/lib64/libQnnHtp.so`、`/vendor/lib64/libQnnHtpV73Stub.so`，FastRPC 成功打开 `/vendor/lib/rfsa/adsp/libQnnHtpV73Skel.so`。ROM 版本依据文件字符串、已映射路径及 HTP build ID，日志未单独报告远端 Stub 版本。

SDK 的 HTP、Stub、Skel 字符串均为 `v2.51.0.260929181845`，core 2.40.0、backend 5.51.0。root 用 `/data/local/tmp/hexanima-sm8735/sdk/`，App 用 `nativeLibraryDir` 下的 `libQnnHtp.so`、`libQnnHtpV73Stub.so`、`libQnnHtpV73Skel.so`。两者的 `verifySkelVersion` 均报告相同 hostBuildId 和 skelBuildId。两套的 `libcdsprpc.so` 均来自 `/vendor/lib64`。完整随机安装路径见 `app-jni-sdk.log`、`app-child-sdk.log`，另见 `app-jni-vendor.txt`、`app-child-vendor.log`、`root-*.log`。没有在本机测试 2.28 或 2.50。

## Phase 2 · 确定性小图

使用打包同版的 SDK HTP，在 root CLI 上调用 `graphFinalize`、`contextGetBinary`、`graphExecute`，再用两个独立的 Android `qnn-net-run` 进程加载上下文。输入为两个 `1×4×8×32` 张量，运算为 `ElementWiseAdd`，实数取 1/16 的整数倍。输出已用独立 Python 参考逐元素复核。

| 数据类型 | 编译 / 直接执行 | 两次重载退出码 | 对 CPU 错误数 | 最大绝对误差 |
| --- | --- | --- | --- | --- |
| INT8 | 35.730 / 4.031 ms | 0 / 0 | 0 / 1024 | 0 |
| UINT8 | 60.143 / 5.191 ms | 0 / 0 | 0 / 1024 | 0 |
| FP16 | 30.025 / 3.804 ms | 0 / 0 | 1018 / 1024 | 6.9375 |

三个图的 QNN API 均返回 `0x0`，直接执行与两次重载输出分别逐字节一致。FP16 的 1,024 个输出全部为零。日志出现 `SocModel doesn't support FP16`，三种图还都记录了 `unexpected GraphHtpSettings option 66`。没有证据可把后者单独归因为 FP16 失败。见 `phase2.txt`、`phase2-audit.txt`、`replay-fp16.txt` 及 `work/sm8735/graph-*/`。

`phone/anima.sh` 和 `phone/animad.cpp` 已增加 CPU 回退选择。`ANIMA_CPU_LLM` 接收完整 TE 权重的绝对路径，头部占位文件无法用于 CPU 推理。`V=0` 使服务端跳过 vaerun，持久模式沿用 `sd-serve.patch` 的 `v=0`，单次模式清除 `SD_VAE_DIR` 和 `SD_VAE_MODE`，可用 `VAEARG` 指定 CPU 解码器。真机协议测试使用空权重头和仅响应 ready 的测试 worker，验证了 `qh.cpu` 和不启动 TE/VAE worker。刻意不提供第一步输入，3 秒超时退出 124。仅有协议证据 `cpu-protocol.txt`，尚未验证真实 TE 或 VAE 推理。

## Phase 3 · 单独定位 HMX

- `build_hyb.sh` 生成 RPC 代码，主体按 V69 编译，`hmxacc.S`、`hmxv73.c` 按 V73 编译，最终混合 ELF flags 为 `0x69`。反汇编确认有 `activation.hf`、`weight.hf`、`bias = mxmem2` 和 `cvt.hf`。`mega_probe` 原来只申请 1 MiB 却向 8 MiB 末尾写 bias。已改成申请 8 MiB，检查空指针后再写。
- `mega_test 32 1 0` 和 `mega_test 32 1 1` 的 open 与 RPC 均为 `0x0`。阶段 0 的 `vtcm=11` 表示完成搬运。阶段 1 的 `vtcm=100` 表示 `100 + HAP_power_set 返回值 0`，`hmxlock=0`。这两个值是代码标记。FastRPC 报告 `ARCH_VER=0x8073`、`VTCM_PAGE=8388608`、`VTCM_COUNT=1`、`HVX_SUPPORT_128B=4`，`HMX_SUPPORT_DEPTH` 与 `HMX_SUPPORT_SPATIAL` 的查询返回码均为 0，能力值均为 0。
- 混合 Skel 的随机 GEMM 采用确定性输入。`32×32×32`、`32×64×32` 最大误差分别为 1.50746、3.03342，和独立 CPU 计算的最大绝对值相符。原先仅看 RPC 会报成功。新增全零检查后分别为 `rpc=0x0 inner=-7`，进程退出 1。相同 Skel 的 HVX 归一化及残差测试返回 `0x0`，误差指标分别是 0.000976324 和 1.19193e-7。`final-hvx0.log` 另有一条 `0x8000040d` 的模块表日志，未将它当成 ktest 的返回值。
- 另建纯 V73 控制 Skel，ELF flags 为 `0x73`，不依赖 QNN。两次独立进程的 VTCM 回传均为 1,024/1,024 正确。全 1 点积应为 32，纯偏置应为 1。HexAnima 与 SDK 原生 QHL 两套路径的四项输出各有 1,024 个零，预填哨兵残留为 0。RPC 返回 `0x0`，`hfcheck` 退出 3。日志确认通过 CDSP domain 3 打开了测试目录中的 Skel。
- 问题已收窄到本机当前环境的 HMX FP16 计算或结果转换路径。仅凭这些实验无法区分硬件实现、固件限制或其他底层原因。没有证据能把单一算子、HVX 测试或 CDSP 加载成功当作 DiT 去噪成功。现有 INT8 块权重在 `gemm2.c` 仍走 `hmx_acc`，`blk.c` 的注意力也使用该路径。
- 最终证据见 `hyb-build.txt`、`hfcheck-build.txt`、`final-*.txt`、`hfcheck-final*.txt` 和对应的 `.log`。早期 `hmx32.txt`、`hmx64.txt` 尚未增加全零判据，保留用于对照。未在错误输出上继续跑单个 DiT 块。

## 从基线重建探针

交付 ZIP 解压到独立目录后，`changes.patch` 对应上述基线，包含所有跟踪文件改动与新增文件。已修改的当前工作区无需再次应用。SDK、签名私钥、模型均不在 ZIP 内。

在仓库根目录的 WSL Bash 中构建 DSP 侧。使用完整 SDK 时按实际目录设置 `HEXAGON_SDK_ROOT`，可另设 `HEXAGON_TOOLS_ROOT`、`QHL_HMX_ROOT`、`QAIC`。

```bash
export HEXAGON_SDK_ROOT=/mnt/d/CodeWork/SDKs/HexAnima/Hexagon_SDK/6.7.0.0
bash hexagon/mega/build_hyb.sh
bash tools/sm8735/build_hfcheck.sh
```

在 Windows PowerShell 7.3+ 中编译 ARM64 探针并单独打包。依赖这台设备现有的 Termux clang。`stage_probes.ps1` 写入专用临时目录。`build_probe.ps1` 不调用 ADB。

```powershell
$serial = $env:ANDROID_SERIAL
$sdk = 'D:\CodeWork\SDKs\HexAnima'
.\tools\sm8735\stage_probes.ps1 -Serial $serial -SdkDir $sdk -Stage Hmx
.\tools\sm8735\stage_probes.ps1 -Serial $serial -SdkDir $sdk -Stage Qnn
adb.exe -s $serial push tools/sm8735/replay_graph.sh /data/local/tmp/hexanima-sm8735/
.\tools\sm8735\build_probe.ps1 -Qairt "$sdk\qairt\2.51.0.260929" -Jdk 'C:\Program Files\Eclipse Adoptium\jdk-17.0.16.8-hotspot'
```

已安装时直接运行。仅首次安装独立测试包时使用 `adb.exe -s $serial install work/sm8735/sm8735-probe.apk`。App 用 `vendor` 选择 ROM 或 SDK，用 `child` 选择 JNI 或独立进程。每次等待日志出现 `app done` 再切换组合。

```powershell
adb.exe -s $serial shell "su -c 'cd /data/local/tmp/hexanima-sm8735 && LD_LIBRARY_PATH=/system/lib64:/vendor/lib64 ./libprobecli.so /vendor/lib64'"
adb.exe -s $serial shell "su -c 'cd /data/local/tmp/hexanima-sm8735 && LD_LIBRARY_PATH=/data/local/tmp/hexanima-sm8735/sdk:/system/lib64:/vendor/lib64 ./libprobecli.so /data/local/tmp/hexanima-sm8735/sdk'"
adb.exe -s $serial shell am start -n com.hexanima.npu.sm8735.probe/.Main --ez vendor false --ez child true
adb.exe -s $serial logcat -d -v threadtime | Select-String 'HexAnimaProbe|libQnnHtpV73Skel|libmega_skel|libhfcheck_skel'
```
