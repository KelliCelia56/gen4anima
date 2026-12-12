# SM8735 上的 Anima 2B 全链路

本机记录日期为 2026-12-12。目标机是 REDMI Turbo 4 Pro（onyx，Android 17 API 37）。所有宿主日志的相对路径均从 `work/sm8735/stage-c` 起算。前置环境见 [Stage A](SM8735_STAGE_A.md) 和 [Stage B](SM8735_STAGE_B.md)。

## 真机验收

**两次 root CLI 和一次非 root App 独立启动通过。** 三轮分别重新加载 28 个不同的图，全部 40 份速度输出、PNG 解码像素、编码文件均逐字节一致。原图为雪地松树下的红狐，底边有一小段类似文字的生成痕迹，未做裁切或后处理。`result.png` 为 807,375 字节，SHA-256 为 `13c3d445be353b9886487cc8783c7c159709bae8559abc54c25bf1c9d6ffaa7b`。

| 运行目录 | 加载 s | TE CPU s | 采样 s | 其中 HTP s | ARM 入 / 出 s | VAE CPU s | 总计 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cli-13356b31` | 2.927 | 7.35 | 73.66 | 53.976 | 5.062 / 1.881 | 12.98 | 98.632 |
| `cli-d4b918a1` | 2.683 | 3.07 | 77.32 | 57.173 | 4.984 / 1.920 | 13.75 | 97.957 |
| `app-run-1797050765684` | 2.613 | 2.93 | 80.82 | 57.720 | 6.315 / 2.578 | 12.13 | 99.873 |

`HexAnima-SM8735.apk` 为 24,917,089 字节，SHA-256 为 `1f19eb74551b2f593d25442b18007332a58b521a52a4707c13b9dd224c58389f`。`app-install.log` 记录 Windows 端独立流式安装成功。`app-import.log` 记录 32 项逐一校验。本机运行包保留在 `/data/user/0/com.hexanima.npu.sm8735/files/common_v73`。独立测试界面只提供固定样本，未发布远端模型包、更新正式应用或启用其他模型。

App 的 `system.log` 记录运行中的 `/proc` 映射。三个 worker 12605、12606、12607 及 animad 12563、sd-cli 13088 的 UID 都是 10520，安全上下文是 `untrusted_app_34`。HTP、V73 Stub 和 System 库均位于该 APK 的 `lib/arm64` 解压目录。`workers.log` 记录从同一目录加载 V73 Skel 和打开 CDSP 的证据。三轮共 3,360 次执行成功，`check-three.log` 记录逐项复核结果。`key.log` 摘录关键行。没有修改 SELinux、vendor 或 system。

加载列为启动 animad 到三进程就绪。TE、采样、VAE 分别取 `sdcli.log` 的 `get_learned_condition`、`sampling` 和 `decode_first_stage`。采样包括 40 次 DiT 前向，包含 HTP 执行、ARM 转换、CPU 适配器和首尾层、I/O、Euler 更新等。HTP 与 ARM 列不能再加到采样时间上。总计包含 CLI 启停及图片写入，不含传输和编译。这里的冷启动指重新建进程，未清空系统文件缓存。

每轮 `animad.log` 均有三组 `backendCreate`、`deviceCreate`、`setPowerConfig` 返回 0，`DCVS_V3 MAX rpc=100`，28 组 `backendId=6 socModel=85` 和 `graphRetrieve rc=0x0`。每轮 1,120 次 `graphExecute` 均为 `0x0`，3 个 worker、animad 和 sd-cli 退出码均为 0。每个 worker 的 PID 均能在 `workers.log` 中匹配 `libQnnHtpV73Skel.so?qnn_2_51_0_skel_handle_invoke` 和 `_dom=cdsp on domain 3`。首轮进程 26716、26717、26718 分别执行块 0–9、10–19、20–27。FastRPC 在 cdsp 子路径查找时会先返回 `0x2`，随后在实际库目录打开 Skel 成功。每轮 `report.json` 包含完整计时及 SHA-256。

### 独立数值核对

| 校准轨迹 / 累计块数 | 增量 cos | 增量相对 L2 | 日志目录 |
|---|---:|---:|---|
| cal0，7 | 0.999733 | 2.337% | `replay7-0-37fa2e7d` |
| cal2，15 | 0.974831 | 22.343% | `replay15-2-94d3b8d5` |
| cal2，23 | 0.999327 | 3.815% | `replay23-2-6b1c9f23` |
| cal2，28 | 0.999847 | 1.916% | `replay28-2-617c1c30` |
| cal0，28 | 0.999953 | 1.172% | `replay28-0-20ab0250` |

重放时每段单独加载，比较末端与初始 x 的差值。cal2 第 15 块后的误差集中在少数位置，平方误差最高的 16 个位置占总量 97.61%。将 CPU 参考激活单独输入 `blk12`，增量 cos 为 0.999973，见 `blk12-check/accuracy.log`。该处的中间误差不能外推到所有提示词和种子。

使用手机 sd-cli 的真实首步噪声和 sigma 重新计算 PyTorch FP32 文本、适配器、28 块及末投影。第一条正向速度的 98,304 个值对照 FP32，cos 为 0.999762，相对 L2 为 2.430%。两轮初始噪声与参考逐字节一致。`te-check.log` 保存 CPU TE 和适配器的余弦 0.999968、0.999993，以及 T5 token 对照结果。`te-smoke.log` 中的 143 是采集首步输入后主动终止的 TE 独立测试，两次完整 CLI 均正常退出。

## 测试配置

- 采用 [circlestone-labs/Anima，修订 1bb9a04](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/split_files) 中的 `anima-base-v1.0`、`qwen_3_06b_base`。权重与两份分词文件的大小和来源见 Stage B。无 Turbo LoRA 或其他 LoRA。
- CPU VAE 使用 [taew2_1.safetensors](https://huggingface.co/ayanoby/anima-npu-packs/blob/556e400670821ba5c8427c48e20a7387e2c215b7/common/taew2_1.safetensors)，22,642,902 字节，SHA-256 为 `04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f`。合计下载 5,405,417,324 字节，等于追加授权后的上限。见 `vae.log`。主机模型根目录为 `D:\CodeWork\Models\HexAnima\Anima-base-v1.0`。
- 提示词为 `a red fox sitting under a pine tree, snow, soft sunlight, anime illustration`。负面提示词为 `blurry, low quality, low resolution`。种子 12345，512×768，Euler，20 步，CFG 3.5。使用 sd.cpp 自身的随机数生成器。一次正向与一次负向条件推理组成一个采样步。
- `sd-cli` 以 CPU 执行 Qwen3、Euler 和 TAEW。`ANIMA_CPU_LLM` 指向真实权重，通过 `qh.cpu` 回退。`V=0` 对应 `ANIMAD_CPU_VAE=1` 并取消 `SD_VAE_MODE`。CPU 还承担适配器、首尾投影及 ARM 张量边界量化。`ANIMAD_NOHMX=1`，`ANIMA_BACKEND=qnn_w8a16`，`chainrun` 只使用 QNN HTP。每个块的 `graphExecute` 时间包含同步调用开销，不能直接当作设备内部核函数耗时。
- `small.bin` 由 `phone/extract_small.py` 将原始 BF16 的非块权重转成 ARM 所需的 FP16。`anima.hdr` 为原始模型前 80,472 字节。sd.cpp 通过稀疏文件读取网络结构，实际去噪时 `SD_NPU_MODE=extern` 在构建本地 DiT 图之前交给 `animad`。手机不需要第二份 4.18 GB 的原始 DiT 权重。
- 先以同一个 `blk0` 的 28 个别名做容量检查。`shards.log` 中三个进程在 4,958 ms 内同时就绪，全部退出码为 0。这组结果只用于验证分片容量。

## 编译和校准

`calibrate_chain.py` 在 CPU 上重放 Stage B 的四个真实 Euler 状态，更新每层的 x，保留同一状态下的 emb、lora 和 ctx。原始校准使用 4 步 CFG 1，和 20 步 CFG 3.5 的实际运行有分布差异。`cal/28` 保存完整 PyTorch 参考输出。`blk0` 直接使用通过 Stage B 独立复测的二进制。其余各块使用不同的原始权重和输入校准，各自导出 125 个标准 ONNX 节点。Linux 工作区内临时生成的 DLC 在记录哈希后回收。

QAIRT 2.51.0.260929 配置为 `dsp_arch=v73`、`soc_model=85`、`vtcm_mb=8`、`O=3.0`。转换时保留 FP32 I/O，量化时使用原生 U16 边界。权重按通道 W8、激活 A16、偏置 32 位。未注册自定义算子。与 Stage B 一样，编译日志在解析架构时会先显示默认 43，并有 `unexpected GraphHtpSettings option 66`，应同时检查实际图的 SoC 元数据、finalize 状态和手机加载结果。未设置目标 43。`build/blk*/` 分别保存命令、分阶段返回码与时间、配置、校准清单和散列。`odd.log`、`even.log` 为并行构建记录。

### 从当前模型原件重新构建

PowerShell 7 从仓库根目录运行。依赖 Stage B 生成的 `samples`、真实模型文件、Windows 独立 ONNX 环境以及 Linux 侧 QAIRT 绑定。重新生成时用新目录，避免把旧上下文和新的校准输入混在一起。命令中的 `$c` 展示本次实际使用的目录。

```powershell
$serial = $env:ANDROID_SERIAL
$b = 'work/sm8735/stage-b'
$c = 'work/sm8735/stage-c'
$m = 'D:\CodeWork\Models\HexAnima\Anima-base-v1.0'
$ct = '/data/local/tmp/hexanima-sm8735/stage-c'
$env:PYTHONPATH = (Resolve-Path "$b/winpy").Path
$env:OPENBLAS_NUM_THREADS = '2'
New-Item -ItemType Directory -Force "$c/blocks","$c/onnx" | Out-Null
python tools/sm8735/calibrate_chain.py $m "$b/samples" "$c/cal"
Copy-Item "$b/repro/blk0.bin" "$c/blocks/"
foreach ($i in 1..27) {
    python tools/sm8735/export_blk0.py "$m/anima-base-v1.0.safetensors" "$c/onnx/blk$i.onnx" --index $i
    if ($LASTEXITCODE) { throw "blk$i" }
}
```

在 WSL2 Ubuntu 中先按 Stage B 配置 `QNN_SDK_ROOT`、`PATH`、`PYTHONPATH`、`LD_LIBRARY_PATH` 等变量，再从仓库根目录运行。使用两个独立的临时目录，Linux 侧可以串行调用一次 `compile_chain.sh "$b" "$c" 1 27 1`。

```bash
b=$PWD/work/sm8735/stage-b
c=$PWD/work/sm8735/stage-c
bash tools/sm8735/compile_chain.sh "$b" "$c" 1 27 2 >"$c/odd.log" 2>&1 & odd=$!
bash tools/sm8735/compile_chain.sh "$b" "$c" 2 26 2 >"$c/even.log" 2>&1 & even=$!
wait "$odd" && wait "$even"
```

### 构建手机端运行程序

本次使用 [stable-diffusion.cpp 984eb06](https://github.com/leejet/stable-diffusion.cpp/tree/984eb0686cbf5b7fc4f0063d9e0b1fb38d5c4f82) 及其固定的 [ggml ccb88f8](https://github.com/leejet/ggml/tree/ccb88f810be05bccc9621e706354611ccc2462c7)。`sdfetch.log` 记录官方源码归档的 URL、大小和哈希，两个归档位于 `$c`。`prepare_sd.sh` 校验源码哈希，更新 AnimaRunner 补丁的两行上下文，应用 NPU 和 TE 钩子。上游常驻 CLI 补丁依赖旧版生成接口，所以每张图片启动一次 sd-cli，使用 `animad --serve` 维持该图片的 28 个常驻上下文。

```bash
bash tools/sm8735/prepare_sd.sh "$c"
```

下列编译命令复用手机已有的 Termux 工具链和此前暂存的 QNN 头文件。构建目录、临时目录和 HOME 均在测试目录下。若更改 sd.cpp 源码归档，使用干净的 sd-src 和 sd-build 工作目录。本次首次配置因 Termux 的 PREFIX 为空而返回 1，见 `sd-prefix-missing.log`。补齐 PREFIX 后完成构建，见 `sd-build.log` 和 `arm-build.log`。

```powershell
.\tools\sm8735\build_stage_b.ps1 -Serial $serial -StageC
adb.exe -s $serial push "$c/sd-arm.tar.gz" tools/sm8735/build_sd_phone.sh "$ct/"
adb.exe -s $serial shell "su -c 'cd $ct && sh build_sd_phone.sh >sd-build.log 2>&1'"
.\tools\sm8735\stage_models.ps1 -Models $m -Serial $serial -Deploy
```

单独部署 CLI 运行包时才使用 `-Deploy`。已转入 App 的设备可直接复用沙箱内同一组文件，无需再上传。

### 独立测试 APK

独立包名为 `com.hexanima.npu.sm8735`，不使用正式包的签名、数据或下载目录。调试包仅供本机测试，加载本地 `common_v73`。`Compat` 区分架构和后端，`Models` 识别 `anima-common@v73` 并排除不匹配的 FP16 包。`gpu_vulkan`、`gpu_opencl` 和 `qnn_gpu` 为预留选项，未启用时返回 64。`android/build_sd.sh` 的 Vulkan 和 OpenCL 编译开关默认关闭。未移植其他模型。

```powershell
New-Item -ItemType Directory -Force "$c/bin" | Out-Null
foreach ($lib in 'libanimad.so','libchainrun.so','libsdcli.so','libc++_shared.so') {
    adb.exe -s $serial pull "$ct/bin/$lib" "$c/bin/"
}
```

```bash
# WSL2，QNN_SDK_ROOT 指向 QAIRT 2.51，仓库根目录
HEXARCH=v73 bash tools/stage_jnilibs.sh
```

```powershell
$jdk = 'C:\Program Files\Eclipse Adoptium\jdk-17.0.16.8-hotspot'
.\tools\sm8735\build_stage_c.ps1 -Jdk $jdk
```

构建脚本独立校验签名、包名、对齐、所有条目的路径分隔符、8 个原生库的位置及其内容哈希。构建不调用 ADB。详见 `apk-build.log`。

### 复测现有安装

本机模型已放入独立测试包的 `files/common_v73`。包内没有权重。再次运行无需联网。App 打开后点击“生成固定样本”，也可用下面的脚本启动和收集日志。脚本仅在有需要时重启独立包。root CLI 可通过 `-FromApp` 只读复用同一份运行包。每次启动均创建新的结果目录。测试目录中的稀疏模型头无需拉回电脑。

```powershell
$serial = $env:ANDROID_SERIAL
$c = 'work/sm8735/stage-c'
.\tools\sm8735\test_stage_c_app.ps1 -Serial $serial
.\tools\sm8735\run_stage_c.ps1 -Serial $serial -FromApp
python tools/sm8735/check_build.py "$c"
python tools/sm8735/check_stage_c.py "$c/cli-13356b31" "$c/cli-d4b918a1" "$c/app-run-1797050765684" --ref "$c/te"
python tools/sm8735/stage_c_evidence.py "$c/cli-13356b31" "$c/cli-d4b918a1" "$c/app-run-1797050765684"
```

### 从新部署的 CLI 运行包复现

以下命令适用于还未将运行包转入 App 的设备。运行包由 28 个上下文（2,123,767,808 字节）、small.bin、模型头、Qwen3 和 TAEW 组成，占 3,645,206,113 字节。`pack.sha256` 和 `verified.log` 逐项核对 32 个文件。重放命令中的 `-Blocks` 可改为 7、15 或 23。

```powershell
.\tools\sm8735\check_chain.ps1 -Serial $serial -Blocks 28 -Sample 2
.\tools\sm8735\check_chain.ps1 -Serial $serial -Blocks 28 -Sample 0
.\tools\sm8735\run_stage_c.ps1 -Serial $serial
.\tools\sm8735\run_stage_c.ps1 -Serial $serial
# 从实际第一轮的 req/r0 生成独立 FP32 参考
python tools/sm8735/check_velocity.py $m "$c/cli-13356b31/req/r0"
```

新一轮的目录名由脚本输出，替换上面示例的 `cli-13356b31` 即可。APK 由 Windows ADB 独立安装，只在确认目标包名与签名后运行安装步骤。导入脚本以 App 身份写入文件，在确认目标哈希与主机和源文件一致后移除对应的暂存副本。D 盘原件全部保留。

```powershell
adb.exe -s $env:ANDROID_SERIAL install --streaming work/sm8735/stage-c/HexAnima-SM8735.apk
adb.exe -s $serial push "$c/pack.sha256" tools/sm8735/import_stage_c.sh "$ct/"
adb.exe -s $serial shell "su -c 'sh $ct/import_stage_c.sh'"
.\tools\sm8735\test_stage_c_app.ps1 -Serial $serial
```
