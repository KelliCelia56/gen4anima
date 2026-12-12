# SM8735 · Anima 2B 性能与四步推理

**2026-12-12 实测**  独立 App 的四步 Turbo 生成耗时 **12.168 秒**，Stage C Base 为 99.873 秒，Stage D 同参数 Base 为 73.567 秒。两轮 CLI 和一轮 App 的四步输出完全相同，336 次 DiT 和 3 次 VAE 图执行均返回 0x0。三轮均超过 10.000 秒。真机与融合 FP32 参考存在肉眼可辨的细节差异，见下图。

最终测试包位于 `work/sm8735/stage-d/d3/HexAnima-SM8735.apk`，SHA-256 为 `5daa20e0fe60827f3d4f7acb16e00bf624c99fc7fa5c08ee05e3222bf6fa1b77`。版本 1.0-d3，targetSdk 34，APK v3 签名、zipalign、包名、9 个原生库的内容哈希和路径校验通过。全部原生库使用 `lib/arm64-v8a/`，无反斜杠条目。使用 Windows ADB 单独安装到测试包，未对正式包操作。

测试设备为 REDMI Turbo 4 Pro，`onyx`，Android 17 / API 37。CLI 使用 root，独立测试 App 为 `com.hexanima.npu.sm8735`。全程 SELinux Enforcing。仅使用 `/data/local/tmp/hexanima-sm8735` 和独立包的沙箱。原始 [Stage C](SM8735_STAGE_C.md) 的 `files/common_v73` 保持只读。预留的 Adreno 后端未启用。

固定参数为 Anima Base v1.0、512×768、seed 12345、Euler discrete。Qwen3 0.6B 和文本适配器在 CPU，28 个 DiT 块分给 3 个进程（10 + 10 + 8），均运行在 Hexagon HTP。QAIRT 2.51.0.260929，V73，soc_model 85，VTCM 8 MiB，O=3.0，DCVS_V3 MAX，rpc_control_latency=100。DiT 与 D 版默认 VAE 均为 W8A16，ARM 负责边界编码。日志中的 `libQnnHtpV73Skel.so?qnn_2_51_0_skel_handle_invoke` 指向 CDSP domain 3。

- 正向提示词为 `a red fox sitting under a pine tree, snow, soft sunlight, anime illustration`
- Base 负向提示词为 `blurry, low quality, low resolution`，CFG 3.5，20 步，每步两次去噪。
- Turbo v5 使用 CFG 1.0，4 步，flow shift 3，不执行负向分支。

## 同设备非 root App 对照

| 指标 | Base · Stage C | Base · Stage D（D1 + D2） | Turbo v5 · Stage D |
|---|---:|---:|---:|
| 步数 / CFG | 20 / 3.5 | 20 / 3.5 | 4 / 1.0 |
| LoRA | 无 | 无 | 离线融合，1.0 |
| **生成总计，秒** | **99.873** | **73.567** | **12.168** |
| App 日志 start 至 sha256，秒 | 100.180 | 73.796 | 12.471 |
| animad 加载，秒 | 2.613 | 3.632 | 3.224，与编码重叠 |
| Qwen3 CPU，秒 | 2.93 | 3.31 | 3.62 |
| 文本适配器 CPU，秒 | 0.42 | 0.35 | 0.28 |
| 采样，秒 | 80.82 | 65.21 | 6.91 |
| DiT HTP W8A16，秒 | 57.720 | 54.183 | 5.568 |
| DiT 成功 / 预期 | 1120 / 1120 | 1120 / 1120 | 112 / 112 |
| DiT 单块中位，毫秒 | 51.509 | 48.234 | 48.999 |
| 采样非 HTP，秒 | 23.100 | 11.027 | 1.342 |
| 其中 ARM 输入 + 输出，秒 | 6.315 + 2.578 | 5.023 + 0.135 | 0.530 + 0.041 |
| TAEW 后端 | CPU | HTP W8A16 | HTP W8A16 |
| VAE 完整解码，秒 | 12.13 | 0.04 | 0.04 |
| VAE 图执行，毫秒 | — | 27.459 | 25.373 |
| 首步速度对各自 FP32 的余弦 | 0.999762 | 0.999762 | 0.999487 |
| 首步速度相对 L2 | 2.430% | 2.430% | 3.415% |
| 成图，点击查看原始 PNG | [![Base C](sm8735/stage-d/base-c.png)](sm8735/stage-d/base-c.png) | [![Base D](sm8735/stage-d/base-d.png)](sm8735/stage-d/base-d.png) | [![Turbo v5](sm8735/stage-d/turbo-v5.png)](sm8735/stage-d/turbo-v5.png) |

同参数 Base 的 ARM 边界计时合计从 8.893 秒降至 5.158 秒，减少 42.0%。Turbo 对原 Stage C 的总耗时减少 87.8%，约 8.21 倍加速，其中包含步数和引导方式改变，去噪次数从 40 降到 4。

总计取脚本启动 animad 到三个 DiT worker 与解码器退出的墙钟时间。包含加载、编码、采样、解码、PNG 写出与进程收尾，不含 Activity 启动和 ADB 传输。采样非 HTP 是 sd-cli 采样秒数减去 DiT graphExecute 之和，ARM 输入、输出计时已包括在内。TE 的适配器另计于运行日志，不能把表中各行重复相加。单次冷进程对照会受调频和文件缓存影响。

## D1 · 解码器

复用 `export/export_vae.py` 的静态 Dec 和 `export/taehv_torch.py` 的逐层实现。输入 [1,16,96,64]，输出 [1,3,768,512]。使用原 Stage C 第一次 CLI 的 40 份速度回放，逐份核对中间潜变量和最终 PNG。静态 PyTorch 与原解码器完全一致，ORT CPU 对 PyTorch 相对 L2 为 2.1140×10⁻⁷，最大绝对误差 4.29×10⁻⁶。手机 CPU 对 PyTorch 相对 L2 为 0.000564。

校准使用前三个不同主题的真实末端潜变量，最后一组只参与验证。转换阶段保留浮点 ONNX 接口，量化命令不传 `--preserve_io_datatype`。转换、量化、上下文生成返回码均为 0，分别耗时 25.236、15.069、4.975 秒。`vae.bin` 共 8,916,992 字节，SHA-256 为 `be59c44141c98b618c2f000486b6d229890513f24e2fd8242bb4cab96d600dd2`。

| 样本 | CPU 秒 | 两次独立加载 HTP 毫秒 | PSNR dB | MAE | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| 雪地红狐，12345 | 13.46 | 23.940 / 24.396 | 43.61 | 0.004466 | 0.10966 |
| 湖上帆船，24680 | 15.60 | 23.783 / 24.462 | 44.04 | 0.004772 | 0.05982 |
| 城市夜景，8877 | 15.61 | 24.312 / 24.445 | 40.33 | 0.005353 | 0.17442 |
| 向日葵，455，留出 | 16.36 | 24.677 / 24.486 | 45.25 | 0.003485 | 0.08619 |

对照手机 CPU `taew2_1` 的未裁剪浮点输出，PSNR 峰值取 1。8 次图执行中位数 24.4205 ms，含 ARM 转换 25.2365 ms。同一输入的两轮浮点输出字节一致，均无明显新增色偏或条纹。最大局部误差在夜景。NPU 版与 Stage C 版红狐成图的 8 位 RGB PSNR 为 43.49 dB，MAE 1.08 灰阶，最大差 28 灰阶。

## D2 · 数据通路

- `neon_boundary.h` 将量化、反量化与 U16 重缩放向量化。保留原算法两次 FP32 乘法的舍入点，先就近取偶，再减零点并饱和。对 27 组真机相邻编码及 3 组边界值检查全部 U16、半整数、饱和和尾部，共 1,966,170 次，rc=0。
- 同一请求缓存正负两个 ctx 槽。emb 和 lora 对比实际输入后复用。每次 Base 运行记录 1,064 个 ctx 命中，emb、lora 各 60 个 worker 命中，1,080 个 U16 连接。每次调用包含 25 条进程内连接与 2 条跨进程连接。
- `transport.h` 在私有目录创建后立即 unlink 的 23,101,504 字节文件上建立 MAP_SHARED，管道串行协调单写者。中间激活以 U16 码值及 scale、offset 传递，不再逐块写回完整的 FP32 张量。可用 `ANIMA_TRANSPORT=files` 切回文件协议。
- D2 App 的 animad、sd-cli、三个 chainrun 及 vaerun 都是 UID 10520，域为 `untrusted_app_34`。每个 HTP 进程都保留了 CDSP 打开记录。

| CLI 同参数对照，秒 | 总计 | 加载 | TE | 采样 | DiT HTP | 非 HTP | ARM 输入 + 输出 | VAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage C 第一轮 | 98.632 | 2.927 | 7.35 | 73.66 | 53.976 | 19.684 | 6.943 | 12.98 |
| D1 原 chainrun + NPU VAE | 80.681 | 2.531 | 3.95 | 73.10 | 54.109 | 18.991 | 6.435 | 0.05 |
| D2 新 chainrun + NPU VAE | 74.916 | 3.086 | 6.99 | 63.50 | 53.512 | 9.988 | 4.394 | 0.06 |
| D2 新 chainrun + CPU VAE | 86.519 | 2.584 | 2.74 | 66.55 | 54.876 | 11.674 | 5.240 | 13.46 |

额外运行的 D2 `V=0` 产生与 Stage C 完全相同的 40 个速度文件及 PNG。CPU 回退保留在启动参数与界面中。

D1 CLI、D2 CLI 与 D2 App 的 40 个速度输出逐字节一致，且与 Stage C 相同，解码后的三张 PNG 也逐字节一致。D2 App 的采样非 HTP 时间比 Stage C 降低 52.3%，总计减少 26.306 秒。HTP 本身也有约 3.54 秒的实测波动，不能全部算作传输优化收益。

D2 独立 APK 位于 `work/sm8735/stage-d/d2/HexAnima-SM8735.apk`，SHA-256 为 `96c13f7c677ec33d11a81b48b3dac4decf3c4042239e1b50236ceeb06288cad4`。

## D3 · 四步融合与校准

使用 [sorryhyun/anima-turbo-4step 的 v5 模型卡](https://huggingface.co/sorryhyun/anima-turbo-4step/blob/98596547a42978a7a4572d1bdecc2e57c26e05bb/README.md) 指定的原版 Anima Base v1.0，离线融合强度严格为 1.0。遵循 [CircleStone Labs Non-Commercial License](https://huggingface.co/sorryhyun/anima-turbo-4step/blob/98596547a42978a7a4572d1bdecc2e57c26e05bb/LICENSE.md) 的非商业测试范围。未下载 v3、其他模型或作者提供的预融合权重。LoRA 文件为 `anima_turbo_4step_v5.safetensors`，1,287,698,730 字节，SHA-256 为 `5b9964b41d313ff9c627d7a20df5342bb60b6f049cbcd0267de699884367119c`。

- 核对文件头后匹配 1,347 / 1,347 张量。每个块 16 组，含 6 组 AdaLN，28 块共 448 组。第 449 组 `final_layer.linear.weight` 同步写入 `small.bin`。逐项对比 Base 的 125 项后仅该矩阵变化，共改变 130,892 个 FP16 元素。相对独立 FP64 重算的 L2 误差为 0.00020418，最大绝对误差为 2.95×10⁻⁵。
- `lora_merge.py` 同时识别 Kohya 的 down/up/alpha 和 Diffusers 的 A/B。矩阵增量为 `strength × (alpha / rank) × B @ A`，缺省 alpha 等于 rank。未知键、重复键、缺少配对、维数不符或本导出范围未实际使用的目标都会使任务失败。PyTorch 参考用 addmm，导出用 NumPy，额外检查输出层。
- 先用未融合的 Base 在手机上执行 4 步调度探针，实测 σ 为 `[1, 0.8573263884, 0.6007193923, 0.0029940121, 0]`，与 `3t/(1+2t)` 的最大差为 8.98×10⁻⁸，t 为 1 到 0.001 的 4 点等距序列。核对 Euler 逐步更新至解码器输入，最大相对 L2 误差 7.11×10⁻⁸。Turbo 显式传递 `--scheduler discrete --flow-shift 3`。
- PyTorch FP32 以手机 seed 12345 的初始噪声运行红狐完整 4 步并解码，耗时 173.08 秒。再采集帆船和夜景各 4 步，向日葵仅用于留出测试。其余参考任务耗时 338.19 秒。每个块独立使用同一批轨迹在该块入口的 12 组激活。完整提示词、seed 与 σ 见 `d3/samples/*/input.json`。
- 对照的是 `y − x` 增量以排除残差主导余弦的情况。ORT CPU 对 PyTorch 的五组增量相对 L2 均不超过 1.12×10⁻⁶。第 0 块转换、量化、上下文生成用时 12.658、50.993、17.545 秒，均 rc=0。

| blk0 输入 | W8A16 增量余弦 | 相对 L2 |
|---|---:|---:|
| 红狐第 1 步 | 0.99944007 | 0.0338594 |
| 红狐第 2 步 | 0.99987186 | 0.0228025 |
| 红狐第 3 步 | 0.99996373 | 0.0150355 |
| 红狐第 4 步 | 0.99994339 | 0.0115061 |
| 向日葵第 1 步，留出 | 0.99942463 | 0.0343790 |

真机首块冷执行 47.311 ms，预热 3 次后统计 11 次，HTP 中位 46.574 ms、P95 47.387 ms，含 ARM 边界转换的中位为 49.540 ms。两个进程分别 rc=0，预热、主测及重新加载的输出一致。确认最低增量余弦超过 0.995 后才开始其余 27 块。

### 批量构建核验

28 份 ONNX、校准列表、上下文与 SHA-256 均已核对。28 块共 84 道编译工序，进程返回码均为 0。累计转换、量化、生成上下文分别为 457.242、1742.254 和 473.906 秒，两个编译进程并行，累计值不是墙钟时间。单块 `75,849,728` 字节，全部上下文 `2,123,792,384` 字节。另有 `306,579,835` 字节的融合 `small.bin`，SHA-256 为 `985fb9196e26bd2ce25022c25e7dd3f762c7f2fc4d86f39c0c0b69cc05808804`。每份 Turbo 包 2,430,372,219 字节。

28 份 QAIRT 生成日志均包含 `applying default SoC 43` 警告和 `unexpected GraphHtpSettings option 66` 错误行。保留原始日志。配置解析显示 `soc_model=85`、`dsp_arch=73`、8 MiB，`QnnGraph_finalize` 均返回 0x0，真机读取的二进制元数据另行校验。没有把 43 写入配置，也没有将这两条消息解释为已定位的 SDK 缺陷。

### 并行启动对照

CPU 文本编码的 `qh.cpu` 标记可提前写入私有请求目录，让 sd-cli 与 animad 加载上下文并行。等待首个去噪响应仍由原有握手协议约束。用未融合的 4 步 Base 专门测启动顺序，串行为 13.155 秒，前后两次并行为 10.794、10.269 秒。三个结果的全部速度文件和 PNG 字节一致。此处只测启动开销。最终 Base 保持串行，Turbo 默认并行，可用 `ANIMA_OVERLAP=0` 回退。启用后加载与 TE 的耗时存在重叠。

最终 APK 另跑了 Base 20 步，耗时 69.417 秒，TE 3.52 秒，采样 61.98 秒，DiT HTP 53.128 秒，VAE 0.06 秒。速度和 PNG 与 D2 一致。

### Turbo v5 真机验收

| 冷进程运行 | 加载，秒 | TE，秒 | 采样，秒 | DiT HTP，秒 | VAE 总计，秒 | VAE HTP，毫秒 | 生成总计，秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| root CLI 第一次 | 3.380 | 4.88 | 7.15 | 5.477 | 0.04 | 25.037 | 13.335 |
| root CLI 第二次 | 2.914 | 2.70 | 7.02 | 5.487 | 0.05 | 24.987 | 10.950 |
| App，UID 10520 | 3.224 | 3.62 | 6.91 | 5.568 | 0.04 | 25.373 | 12.168 |

三轮都读取 28 个 `backendId=6 socModel=85 graphs=1` 上下文。每轮 112 次 DiT、1 次 VAE 的 graphExecute 均为 0x0，sd-cli、animad、三个 chainrun 和 vaerun 均正常退出。终端 App 的链路为 UID 10520、域 `untrusted_app_34`，chainrun PID 25707、25708、25709，vaerun PID 26039 均有打开 V73 Skel 到 CDSP domain 3 的记录。每轮有 84 次 ctx 命中、108 条 U16 连接。CFG 1 只算正向分支，四步的 emb 和 lora 都不同，缓存命中均为 0。

两轮 CLI 和 App 的每步速度文件、解码像素及 PNG 字节逐一比对一致。最后一次部署后再次从沙箱读取原 `common_v73` 的 32 个文件，均与 Stage C 清单匹配。新增的 `decoder_v73/vae.bin` 和 `turbo_v5` 的 29 个文件也逐个校验通过。

| 成图 | SHA-256 |
|---|---|
| Stage C，D2 回退 CPU VAE 同值 | `13c3d445be353b9886487cc8783c7c159709bae8559abc54c25bf1c9d6ffaa7b` |
| D1、D2 和最终包 Base 模式 | `0815fd845dd3674e17551fe4a3c19bbe9b1ae1b0d2cb0454e7f62f6bd55d9c35` |
| Turbo v5 三轮 | `dc22f3522710930cd3e50323f55299377d5e35bf98f664d5f3845a264f9f842c` |

### 画质限制

| PyTorch FP32 融合参考 | SM8735 W8A16 App |
|---|---|
| ![四步 FP32](sm8735/stage-d/turbo-fp32.png) | ![四步 HTP](sm8735/stage-d/turbo-v5.png) |

种子和初始噪声相同，红狐、雪地和松林均清晰，未见发灰、条纹或全图噪声。真机图增加了红围巾，姿势、尾巴和光影也有不同。两张完整 RGB 图的 PSNR 为 14.28 dB，MAE 为 27.61 灰阶，最大差 255。仅首步速度在完全相同的潜变量上比较。各自沿 Euler 轨迹更新后的潜变量相对 L2 依次为 0.630%、13.555%、52.113%、52.124%。第 2 和第 3 步出现明显分歧，尚未归因到具体层。

另把真机最终潜变量送入 PyTorch FP32 TAEW，对同一输入的真机 W8A16 解码结果计算未裁剪 PSNR 为 46.48 dB，MAE 为 0.002844，最大绝对误差为 0.37728。该测试与 D1 的 32 dB 解码门禁使用相同峰值。整图差异在解码前已出现。所有数据限于本机与这些样本，不能据此断言不同提示词均能复现 FP32 构图。

## 复现 D1 和 D2

在仓库根目录使用 PowerShell 7。前置条件为已部署的 Stage C 独立包、手机上保留的 C 编译树、CLI 轨迹、QNN 头文件及本地已授权 SDK。使用独立新目录复现资产准备，已有产物可跳过对应步骤。Stage C 已有的测试 APK 可以单独保留；包管理器中同一个测试包名只能运行一个版本。

```powershell
$s = $env:ANDROID_SERIAL
$c = 'work/sm8735/stage-c'
$d = 'work/sm8735/stage-d'
$z = "$d/d3"
$m = 'D:\CodeWork\Models\HexAnima\Anima-base-v1.0'
$env:PYTHONPATH = (Resolve-Path 'work/sm8735/stage-b/winpy').Path
$env:OPENBLAS_NUM_THREADS = 4
$dt = '/data/local/tmp/hexanima-sm8735/stage-d'
$jdk = 'C:\Program Files\Eclipse Adoptium\jdk-17.0.16.8-hotspot'
$null = New-Item -Force -ItemType Directory "$d/d1","$d/d2","$z"
adb -s $s shell "mkdir -p $dt && chmod 700 $dt"
adb -s $s push tools/sm8735/build_sd_d.sh patches/sd-vae-hook.patch tools/sm8735/capture_vae.sh tools/sm8735/test_vae_d.sh "$dt/"
adb -s $s shell "su -c 'cd $dt && sh build_sd_d.sh'"
.\tools\sm8735\build_stage_d.ps1 -Serial $s -D1
adb -s $s shell "su -c 'cd $dt && ANIMA_TRANSPORT=files sh capture_vae.sh'"
foreach ($sample in 'fox','boat','city','flower') {
    $null = New-Item -ItemType Directory -Force "$d/d1/$sample"
    foreach ($f in 'z.bin','vae_ref.bin','result.png','sdcli.log') {
        adb -s $s pull "$dt/d1/$sample/$f" "$d/d1/$sample/"
    }
}
python tools/sm8735/export_vae_d.py "$m" "$d/d1"
```

WSL2 Ubuntu 按 [Stage B](SM8735_STAGE_B.md) 设置 QAIRT 2.51、Python 虚拟环境及共享库搜索路径。下面的 Linux 命令均在仓库根目录执行。

```bash
bash tools/sm8735/compile_vae.sh work/sm8735/stage-d/d1
```

```powershell
adb -s $s push "$d/d1/vae.bin" "$d/d1/hashes.sha256" "$dt/d1/"
adb -s $s shell "su -c 'cd $dt && sh test_vae_d.sh'"
adb -s $s pull "$dt/d1/vae1.log" "$dt/d1/vae2.log" "$d/d1/"
foreach ($sample in 'fox','boat','city','flower') {
    adb -s $s pull "$dt/d1/$sample/y1.raw" "$dt/d1/$sample/y2.raw" "$d/d1/$sample/"
}
python tools/sm8735/check_vae_d.py "$d/d1"
.\tools\sm8735\run_stage_d.ps1 -Serial $s -Stage d1
.\tools\sm8735\build_stage_d.ps1 -Serial $s
.\tools\sm8735\test_boundary.ps1 -Serial $s
.\tools\sm8735\run_stage_d.ps1 -Serial $s -Stage d2
.\tools\sm8735\run_stage_d.ps1 -Serial $s -Stage d2 -CpuVae
.\tools\sm8735\package_stage_d.ps1 -Serial $s -Jdk $jdk -Stage d2
```

单独安装前确认已校验签名、包名和 ZIP 中全部原生库路径。只对独立测试包执行更新，不运行上游强制安装脚本。D2 首次部署时导入新增的解码器。

```powershell
adb -s $s install --streaming -r "$d/d2/HexAnima-SM8735.apk"
adb -s $s push tools/sm8735/import_stage_d.sh "$dt/"
adb -s $s shell "su -c 'cd $dt && sh import_stage_d.sh decoder'"
.\tools\sm8735\test_stage_c_app.ps1 -Serial $s -Stage d2
python tools/sm8735/check_stage_c.py "$d/d1-cli-ee93ec69" "$d/d2-cli-b7d49351" "$d/d2-app-run-1797055737169" --ref "$c/te"
python tools/sm8735/check_stage_c.py "$d/d2-cli-fbe7fd12" --ref "$c/te"
```

上面校验命令使用本次实测目录。复跑时替换为脚本打印的新目录。

## 复现 D3

使用 D2 的路径变量与脚本。模型位置为本机已获授权的只读文件。先验证 SHA-256。采集调度样本后用脚本输出的实际目录替换例子中的目录名。已有的 `d3/schedule/r0` 可以直接复用。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$base = "$m/anima-base-v1.0.safetensors"
$lora = 'D:\CodeWork\Models\HexAnima\LoRAs\anima_turbo_4step_v5.safetensors'
if ((Get-FileHash $lora).Hash -ne '5b9964b41d313ff9c627d7a20df5342bb60b6f049cbcd0267de699884367119c') {throw 'LoRA'}
if ((Get-FileHash $base).Hash -ne 'bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e') {throw 'Base'}
python tools/sm8735/test_lora_merge.py
if (!(Test-Path "$z/schedule/r0")) {
    .\tools\sm8735\run_stage_d.ps1 -Serial $s -Stage d2 -Schedule -Overlap 0
    $run = Get-ChildItem "$d/schedule-d2-cli-*" | Sort-Object CreationTime -Descending | Select-Object -First 1
    $null = New-Item -Force -ItemType Directory "$z/schedule"
    Copy-Item -Recurse "$run/req/r0" "$z/schedule/r0"
}
python -u tools/sm8735/turbo_ref.py "$m" "$z" --lora "$lora" --stop 1 | Tee-Object "$z/ref0.log"
```

先检查 `ref0.png`，再采集另外两条校准轨迹和留出样本。LoRA 参数也可写成 PowerShell 的 `"$($lora):1.0"`。

```powershell
python -u phone/extract_small.py "$base" "$z/small.bin" --lora "$lora" | Tee-Object "$z/extract.log"
python tools/sm8735/check_turbo_small.py "$base" "$lora" "$c/small.bin" "$z/small.bin"
python -u tools/sm8735/turbo_ref.py "$m" "$z" --lora "$lora" --start 1 --threads 7 | Tee-Object "$z/ref123.log"
python -u tools/sm8735/export_blk0.py "$base" "$z/onnx/blk0.onnx" --lora "$lora" | Tee-Object "$z/export0.log"
python tools/sm8735/check_blk0.py "$z/samples" --onnx "$z/onnx/blk0.onnx"
```

```bash
z=work/sm8735/stage-d/d3
bash tools/sm8735/compile_chain.sh "$z" "$z" 0 0
```

```powershell
.\tools\sm8735\test_blk0.ps1 -Serial $s -Run "$z/blocks" -Samples "$z/samples" -Turbo | Tee-Object "$z/test0.log"
```

校验脚本要求五个样本的增量余弦均达到 0.995。通过后执行下一组命令。编译器复用已存在且有哈希记录的上下文，只对相同输入复用。若更换模型、融合器或校准集，应使用新的工作目录。

```powershell
foreach ($i in 1..27) {
    python -u tools/sm8735/export_blk0.py "$base" "$z/onnx/blk$i.onnx" --index $i --lora "$lora" | Tee-Object "$z/export$i.log"
}
```

本机用两个 WSL 任务分别编译奇偶块。也可串行执行 `bash tools/sm8735/compile_chain.sh "$z" "$z" 1 27`。

```bash
set -euo pipefail
z=work/sm8735/stage-d/d3
bash tools/sm8735/compile_chain.sh "$z" "$z" 1 27 2 >"$z/odd.log" 2>&1 &
odd=$!
bash tools/sm8735/compile_chain.sh "$z" "$z" 2 26 2 >"$z/even.log" 2>&1 &
even=$!
wait "$odd"
wait "$even"
```

独立包构建和安装分别执行，模型不内嵌在 APK。下列命令要求原测试包的调试签名仍可用。手机 CLI 和 App 各有一个 `turbo_v5` 目录，公共的 Qwen、模型头和 CPU VAE 只从原 Base 目录读取。

```powershell
adb -s $s push phone/anima.sh phone/anima_v73.sh "$dt/"
.\tools\sm8735\package_stage_d.ps1 -Serial $s -Jdk $jdk -Stage d3
```

```powershell
adb -s $s install --streaming -r "$z/HexAnima-SM8735.apk"
.\tools\sm8735\test_stage_c_app.ps1 -Serial $s -Stage d3 -Base
.\tools\sm8735\stage_turbo.ps1 -Serial $s
.\tools\sm8735\run_stage_d.ps1 -Serial $s -Stage d3
.\tools\sm8735\run_stage_d.ps1 -Serial $s -Stage d3
adb -s $s shell "su -c 'cd $dt && sh import_stage_d.sh turbo_v5'"
.\tools\sm8735\test_stage_c_app.ps1 -Serial $s -Stage d3
```

不使用测试脚本时打开独立 App，选择 Base 20 步或 Turbo v5 4 步，再点生成。取消勾选 TAEW 的 NPU 选项即可使用 CPU VAE。CLI 可用 `-CpuVae`，也可通过 `-LegacyIO` 回退到文件传输。

## 结果复核与证据

原始数据位于仓库下的 `work/sm8735/stage-d`，按下列目录可在本机离线重做验收。单次运行下的 `system.log`、`job.log`、`animad.log`、`sdcli.log`、`workers.log`、`report.json` 分别记录进程身份、参数及返回码、逐图时延、采样器阶段时间、按 PID 筛选的 FastRPC 日志和汇总。App 通过一次性标记选择模式再由 Activity 自己启动子进程，外部 root 只用于部署、采集及读取进程状态。

```powershell
$turboRuns = @("$d/d3-cli-fe05922c", "$d/d3-cli-11438735", "$d/d3-app-run-1797058404256")
python tools/sm8735/check_stage_c.py @turboRuns --ref "$z"
python tools/sm8735/check_stage_c.py "$d/d2-app-run-1797055737169" "$d/d3-base-app-run-1797057074153" --ref "$c/te"
python -u tools/sm8735/stage_d_evidence.py "$d" d1-cli-ee93ec69 d2-cli-b7d49351 d2-cli-fbe7fd12 d2-app-run-1797055737169 d3-base-app-run-1797057074153 d3-cli-fe05922c d3-cli-11438735 d3-app-run-1797058404256 --models "$m"
```

- 关键摘录在 `key.log`，数值比较在 `comparison.json`，构建清单在 `d3/contexts.csv`，完整部署清单在 `d3/turbo_v5.sha256`。单块数据在 `d3/blocks/test.831c2c6d9d`。
- 单独的 `SM8735-Stage-D-evidence.zip` 收录可核验的运行日志、构建日志、提示词、哈希、报告和 PNG。归档工具按本次实验的文件命名收集证据，重建归档须保留对应的原始记录。模型、LoRA、原生库、密钥、编译中间件及 APK 均不打入该压缩包。
- 复核提示词与颜色差异时，可直接查看本报告所附的原尺寸 PNG。
