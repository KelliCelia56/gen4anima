# SM8735 Stage G · 换词、超分和后台实测

2026-12-12，REDMI Turbo 4 Pro（onyx），Android 17 / API 37，SELinux Enforcing。APK 包名 `com.hexanima.npu.sm8735`，versionCode 3，targetSdk 34。以下 HTTP 数据来自 `untrusted_app_34` 中的 App 和其子进程。独立算子验证使用 ADB 测试目录。

**结论**　394 token 新词两轮分别用时 9.94 / 9.66 秒。文本走常驻 ARM CPU，DiT、VAE 与超分走 Hexagon HTP。**四片 NPU 文本编码未通过精度门禁，已停用。** 手动开启 HyperOS 自启动后，三轮切换与 63 秒静置均未观察到冻结。智绘姬页面实测五张高清图全部返回，热态平均 9.58 秒。

- APK 位于 `work/sm8735/stage-g/HexAnima-SM8735.apk`，SHA-256 为 `f7c66da0307bde2c86ce1c584298b1bad684c7b74c99730e899ad4acd3a88567`。v3 签名，证书与 Stage E 相同。12 个 so 全在 `lib/arm64-v8a/`，无反斜杠条目，九个沿用库逐项对照 Stage E。模型、SDK 和签名材料不随源码分发。
- 同目录提供 `key.log`、`SM8735-Stage-G-evidence.zip`。PNG、HTTP 响应摘要、内存、日志与校验清单保留在本地。校准与独立 API 验证使用[独立编写的标签](../tools/sm8735/stage_g_prompts.py)。页面测试单独记录，未读取酒馆聊天和设置正文。
- [远端基线](https://github.com/KelliCelia56/gen4anima/commits/main)保留初始提交 `8cdf71b`，追加 `13a3c59`（Phase 3 到 E）和 `0a31486`（F、A1111、CORS）。上游 `12b51a7` 含五个预览权重，使用剔除这些二进制的源码快照，保留许可、归属和只读 upstream。未强推。

## G2 · 文本编码

QAIRT 2.51.0.260929，SM=512，4×7 层，W8A16，U16 原生边界，`v73 / soc_model=85 / vtcm_mb=8 / O=3.0`。DCVS_V3 MAX、RPC latency 100，切片间 NEON 直接重缩放。校准为 16、16、388、262、345 个 Qwen token。长词测试留出 394 个 Qwen / 427 个 T5 token，红狐是校准内样本，另留出 17 token 短词。按有效前缀对比同一份 BF16 参数的 PyTorch FP32 参考。

| 实测路径 | 红狐 cos / 相对 L2 | 394 token cos / 相对 L2 | 结果 |
|---|---|---|---|
| 仅 te0 | 0.999799 / 2.01% | 0.999697 / 2.47% | 40.39–41.20 ms，先过 0.995 才编后三片 |
| te0 到 te3 | 0.975219 / 22.14% | 0.989108 / 14.72% | 167–168 ms，执行 rc=0x0，精度检查退出 1 |
| 常驻 CPU 混合精度 | 0.999999999997 / 0.000233% | 0.999304 / 3.74% | 独立 235 / 1,010 ms，返回 0 |

编译器报告前三片各溢出 72,876,032 B，末片 44,564,480 B。单片速度足够，完整编码精度已低于 0.99，依止损条件没有再跑劣化路径的整图或改成双桶。首片输出 U16 的 scale 为 0.108544，末片为 0.002535。中间激活量化误差可能累积，现有证据不足以判定具体层。未将这四个上下文装入 App。

**实际后端**　`files/te_v73/` 仅含外部 FP16 嵌入表、GGUF v3 Q8_0 编码权重、BF16 偏移表和就绪标记。常驻 `libterun.so --q8` 在 S≤64 时读取原 BF16 矩阵，65–512 使用 ARM i8mm Q8_0。使用八线程，输出未加权隐状态。长词与真机原版 CPU 输出的 cos 为 0.999305，相对 L2 为 3.735%。超长词通过 `qh.cpu` 回退，515 token 压力样本的 `qids.bin` 为 2,060 B，文本用了 54.81 秒，整图 65.04 秒，112 次 DiT 成功。双分支 CFG、GPU 和显式 `cpu_te:true` 使用原版编码。没有声明超长词已提速。

每个 daemon 分开缓存至多 16 条未加权隐状态，原版和快速路径使用不同键。适配器按隐状态、T5 ID、权重和算法区分 16 条缓存。切换模型、卸载时清空。缓存不会复用 PNG 或采样结果。新长词适配器将矩阵按 8 列重排、动态分派 8×8 NEON 计算，并行计算 GELU。原 CPU 入口保留原累加顺序。

| 新长词诊断 | 文本阶段 | 适配器，已计入采样 | 采样 | 总计 |
|---|---:|---:|---:|---:|
| 原版 CLI，-t 4，冷 | 53.96 s | 3.21 s | 9.71 s | 65.00 s |
| 原版 CLI，-t 6，冷 | 45.58 s | 3.24 s | 9.72 s | 56.40 s |
| 常驻 HTTP 首轮，-t 6 | 1.36 s | 1.73 s | 7.84 s | 9.94 s |
| 常驻 HTTP 复测，-t 6 | 1.23 s | 1.31 s | 7.59 s | 9.66 s |

`-t` 控制 sd-cli，不控制独立的 animad。原版采样减去适配器后分别约 6.50 / 6.48 秒。此次无需用未经许可的历史提示词复现。按 /proc/smaps 采样，两轮长词的 sd-cli 都映射了 1,164,196 KiB 的原 Qwen 文件，采样时该文件映射 RSS 峰值为 0 KiB。显式原版峰值 861,196 / 861,220 KiB。常驻 terun 有自己的权重开销，不能把采样结果解读为全进程零读取。

## 手机 HTTP 验收

Anima Base v1.0 + 离线 Turbo v5 1.0，512×768，种子 12345，Euler 4 步、CFG 1、shift 3。请求模拟客户端传 20 步与 CFG 7，由 Turbo 锁修正。HTTP 用手机本地计时，含 Base64 响应接收及 JSON 解析。每轮先用不同提示词完成冷加载，后续同一 PID，0 次 DiT 重载，逐张核对 112/112 DiT、1/1 TAEW W8A16。两轮九项 PNG 的 SHA-256 逐项相同。

| 请求 | 首轮 HTTP | 复测 HTTP | 说明 |
|---|---:|---:|---|
| 冷加载，17 token | 11.72 s | 11.29 s | 各加载 28 个上下文 |
| 红狐，16 token | 7.48 s | 7.66 s | 缓存未命中 |
| 雪村红狐，394 token | 9.94 s | 9.66 s | 缓存未命中，worker 用时 1.283 / 1.156 s |
| 切回红狐 | 6.79 s | 7.08 s | LRU 命中 |
| 原版 CPU 红狐 | 11.46 s | 9.20 s | 与 Stage D 逐字节一致 |
| 红狐 ×2 | 8.32 s | 8.67 s | 1024×1536 |
| 红狐 ×4 | 10.03 s | 9.97 s | 2048×3072 |
| 自定义 ×1.5 | 8.84 s | 8.56 s | 先 ×2，滤波缩到 768×1152 |
| 酒馆代理红狐 | 7.63 s | 7.08 s | 实例 /api/sd/generate 返回 200 |

- 红狐提示词为 `a red fox sitting under a pine tree, snow, soft sunlight, anime illustration`，负向为 `blurry, low quality, low resolution`。默认图 SHA-256 为 `15c300dae57f118d19b456e91c9bba33845b7a41f4f6c7cc8043da55e13a94b1`，复现旧图时传 `"cpu_te":true`，得到 `dc22f3522710930cd3e50323f55299377d5e35bf98f664d5f3845a264f9f842c`。
- 默认红狐与 Stage D、Stage E OpenCL 512 和 FP32 参考的整图 RGB PSNR / cos 分别为 13.22 dB / 0.93230、12.97 dB / 0.92879、13.21 dB / 0.93234。长词对原版 CPU 整图为 14.28 dB / 0.91259。文本隐状态接近仍会改变构图，默认红狐变为偏全身构图。固定种子只保证同一路径的本次复测一致。
- 直连预检含 Authorization、Cache-Control、Pragma、Content-Type，204。实际请求带 no-cache 头。对运行中的酒馆通过内存会话分别测 IPv4 与 localhost 的 ping、upscalers 和 localhost 代理出图。没有写入连接配置。

## G3 · NPU 超分

使用 [Real-ESRGAN 官方发布的 anime 6B](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4)，原始权重 17,938,799 B，SHA-256 为 `f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da`。PyTorch 严格加载 params_ema。用另三张图的九个裁块校准，Stage D 红狐留作检验。静态 RGB NHWC 128→512，U16 输入输出，V73 W8A16 上下文 7,057,408 B。每张 512×768 共 5×7 块，最少重叠 16 输入像素，羽化拼接，×2 使用 2×2 均值。参考用 104 像素上下文覆盖感受野。

| 输出 | 单次分块循环 | CPU FP32 PSNR | MAE / 255 | 接缝带 / 内部 MAE | RGB 平均有符号偏差 |
|---|---:|---:|---:|---:|---|
| 1024×1536 | 620 ms | 45.02 dB | 0.951 | 0.997 / 0.945 | +0.19 / +0.50 / +1.25 |
| 2048×3072 | 596 ms | 43.86 dB | 1.002 | 1.069 / 0.993 | +0.19 / +0.50 / +1.25 |

独立计时从切块至分块累积完成，不含最终归一化、编码、写盘和初始化。两种倍率均 35/35 返回 0x0。×2 目视未见明显网格或条纹，蓝通道有轻微正偏。以相同的 Stage D PNG 从 extra-single-image 重跑，两个尺寸与独立 HTP 输出的 RGB 最大差均为零。

| 场景 | 生成 | 超分（含进程和 PNG） | HTTP | App 进程树 RSS 峰值 / kup，KiB |
|---|---:|---:|---:|---:|
| 首轮 LRU ×2 | 6.749 s | 1.522 s | 8.320 s | 1,771,032 / 123,552 |
| 首轮 LRU ×4 | 6.997 s | 2.941 s | 10.034 s | 1,688,424 / 125,208 |
| 复测 LRU ×2 | 7.069 s | 1.501 s | 8.666 s | 2,519,172 / 124,184 |
| 复测 LRU ×4 | 7.012 s | 2.881 s | 9.970 s | 2,535,132 / 142,720 |
| 额外 394 token 新词 ×2 | 10.274 s | 1.809 s | 12.205 s | 此轮未采样 |

同 UID 的 RSS 采样求和，可能重复计算共享页或漏掉瞬时峰值，不含单独的 DSP 物理内存。两轮直接长词峰值为 2,394,200 / 2,515,996 KiB。额外长词超分后同一 daemon 复用 28 个图，下一次命中缓存为 7.385 秒。无 OOM 或 CDSP 会话冲突记录。

- GET `/sdapi/v1/upscalers` 返回 None、Real-ESRGAN anime x2 [NPU] 和 Real-ESRGAN anime x4 [NPU]。
- POST `/sdapi/v1/txt2img` 用 `enable_hr:true` 加上述名字或 `hr_scale>=1.5`。显式倍率优先，最高 4。info 返回最终宽高、upscaler、upscale_ms、upscale_graphs、base_elapsed_ms 和最终 PNG 哈希。面板默认 ×2 初始关闭，实测打开后未勾 HR 时 9.27 秒出 1024×1536，随后恢复关闭。
- POST `/sdapi/v1/extra-single-image` 传 image、upscaler_1、upscaling_resize，返回纯 Base64 PNG 和 html_info。单图上传限 7 MiB 请求体、输入至多 1.5 Mi 像素、原生输出至多 12 Mi 像素。无效图实测 HTTP 400。面板支持勾选和重新放大当前预览。处理使用同一 FIFO 和独立 kup 子进程，完成后保留 DiT。

## 智绘姬 3.2.5 页面实测

保留手机上已打开的插件页面和用户选择的默认 ×2，按从下往上的顺序点击五个「生成图片」按钮。每次等前一张完成，并重新核对按钮位置。通过可访问性控件确认插件展开图片区域。以下只统计服务日志，未采集提示词正文、页面截图或用户图片。耗时从 API 收到 POST 到返回响应，不含 WebView 绘制。

| 点击顺序 | Qwen token | CPU Q8_0 | 基础图 | HTP 超分阶段 | HTTP |
|---|---:|---:|---:|---:|---:|
| 1，冷加载 | 167 | 683 ms | 11.531 s | 1.407 s | 12.979 s |
| 2 | 153 | 485 ms | 8.175 s | 1.240 s | 9.449 s |
| 3 | 160 | 415 ms | 8.116 s | 1.408 s | 9.562 s |
| 4 | 161 | 474 ms | 8.238 s | 1.331 s | 9.604 s |
| 5，后台测试后 | 166 | 458 ms | 8.317 s | 1.365 s | 9.715 s |

全部五次 Qwen 缓存未命中，均返回 HTTP 200、1024×1536。首轮加载 28 个上下文耗时 3.454 秒。后四轮共用原进程，平均 9.583 秒，重载 0 次。合计 560 次 DiT、5 次 VAE、175 个超分分块成功。原始 API 测试的 394 token 指标与这些较短的页面样本分别统计。

## G4 · 手动开启自启动后通过本轮后台测试

服务声明 [specialUse 和用途](https://developer.android.com/develop/background-work/services/fgs/service-types#special-use)，实测类型 0x40000000，通知含两项快捷操作。独立 `HexAnima:api` 唤醒锁默认随 API 开启，UI 关闭与重取有日志。停服后持锁数为 0，五个 worker 退出码均为 0，进程组为空。START_STICKY 保存非密码偏好，需要认证时进程重建不自动开放端口。没有自动点击系统授权或通过 root 改策略。原 APK target 34，[Android 的 dataSync 超时说明](https://developer.android.com/develop/background-work/services/fgs/timeout)不能证明此次冻结由六小时超时导致。

| 本机时间 | 观察 |
|---|---|
| 19:24:34 | 通知已授权、电池优化已忽略、自启动 ignore，Termux 为 allow。HexAnima 在后台，服务锁已取得。IPv4 与 localhost 均 200 |
| 19:24:35 | 切到计算器，GreezeManager 的 LM FZ 将测试 UID 列为冻结对象，随后 cgroup.events 为 frozen 1，服务锁显示 DISABLED |
| 19:24:38–19:24:59 | 计算器、设置、计算器与酒馆之间共三轮切换。前台服务仍存在，端口仍在 LISTEN |
| 19:24:59–19:26:02 | 无 HTTP 访问静置 63 秒，六次采样均 frozen 1。随后 IPv4 /health 在 4.002 秒无响应，curl 退出 28 |
| 19:26:20 | 正常打开测试 App，系统记录 THAW / activity_start。回到酒馆后原 PID、28 个图均保留，frozen 0，HTTP 恢复 |

用户手动开启自启动后，实测 MIUIOP(10008) 从 ignore 变为 allow。同一 APK 下按相同顺序复测。

| 本机时间 | 观察 |
|---|---|
| 19:50:30–19:50:55 | 从酒馆分别切到计算器、设置和计算器，每次均回到酒馆。开始和六次切换后共七次采样，均为 frozen 0 |
| 19:50:55–19:51:58 | 不发送 HTTP 请求，静置 63 秒。六次采样均 frozen 0。全程 13/13 次 HexAnima:api 有效 |
| 19:51:58 | IPv4 /health 2.968 ms，localhost 2.715 ms，均为 200。服务与模型 PID 均未变化，28 个上下文、448 次已完成的 DiT 调用保持不变 |
| 19:52:17–19:52:27 | 直接点击酒馆页面上最后一个按钮，原进程正常完成，累计 560 次 DiT |

这是当前系统条件下的短时实测。未覆盖长时间锁屏、重启和低内存回收，无法由此保证永不冻结。操作入口为「后台运行 → 自启动 / 应用详情」。测试脚本只读取系统策略，没有写入白名单、appops、freezer 或 SELinux。

## 数据保护

现网端口 8000 的 Node PID 未变，64 个模型文件和 config.yaml 初末哈希相同。**初次 18:49:13 和 19:30:55 之间 settings.json 的哈希发生变化**。文件系统给出的修改时间为 18:58:12，早于 19:20 APK 更新及其后的 HTTP 验收。只核查了哈希与元数据，无法认定写入者，未回写或恢复个人配置。另建 19:32:16–19:34:18 复测窗口，含直连、活体代理和全部图像回归，该窗口 64/64 模型、2/2 配置和服务器 PID 均未变化。保留原始失败记录。各窗口分开判断。

**页面操作有保存行为。** 智绘姬页面测试窗口（19:47:53–19:52:56）中，settings.json 哈希发生变化，修改时间 19:52:29.200，距最后的 HTTP 响应约 1.6 秒。config.yaml、服务器 PID 和 64 个原有模型文件未变。只读检查本机公开程序代码，st-chatu8 3.2.5 的 `index.js` 中 `sdGenerate` 成功后调用 `recordImageGeneration("sd", true)`，统计更新后由 `scheduleSettingsSave("stats")` 调用酒馆防抖保存。酒馆 `script.js` 调用 `/api/settings/save`，服务端 `src/endpoints/settings.js` 使用原子写入。这条路径与实测时间吻合。没有比对配置正文，无法确认变化仅限统计项。只要求无状态验收时请使用下面的独立 API 测试，不点击插件按钮。

**独立保护复测通过。** 19:57:03–19:58:19 单独核验两份配置和 64 个模型文件 SHA-256，均未变化，Node PID 未变。保留当时的默认 ×2 与服务唤醒锁。自编红狐直连冷启动 12.312 秒，394 token 长词加 ×2 用时 11.502 秒，原红狐走酒馆代理 8.461 秒，三张均为 1024×1536。直连和代理的红狐 SHA-256 相同。保护门禁以独立复测为准，保留手动点击窗口的差异记录。

## 复现

使用独立测试机，沿用 [B](SM8735_STAGE_B.md) 的 QAIRT Linux 环境、[C](SM8735_STAGE_C.md) 的 Termux 编译器及 QNN 头文件、[E](SM8735_STAGE_E.md) 的已验证 APK 与 jnilibs 和 [F](SM8735_STAGE_F.md) 的测试签名。需要本地模型、分词器、Python 环境和部署好的四个原有模型包。ANDROID_SERIAL、JAVA_HOME、HEXANIMA_SIGN_PASS 在外部设置。新测试先在空白的 stage-g 日志目录记录基线，保留已有证据时使用另一个工作副本。

~~~powershell
$s=$env:ANDROID_SERIAL
$g="work/sm8735/stage-g"
$t="tools/sm8735"
$env:ANIMA_MODELS="D:/CodeWork/Models/HexAnima/Anima-base-v1.0"
$sr="D:/CodeWork/Models/HexAnima/RealESRGAN/RealESRGAN_x4plus_anime_6B.pth"
$env:PYTHONPATH=(Resolve-Path "work/sm8735/stage-b/winpy").Path
New-Item -Force -ItemType Directory $g
& "$t/verify_stage_g.ps1" -Serial $s -When before
& "$t/build_stage_g.ps1" -Serial $s
python "$t/export_stage_g_te.py" $env:ANIMA_MODELS "$g/te" --slices 0
~~~

在 WSL 的仓库根目录执行 `bash tools/sm8735/compile_stage_g.sh work/sm8735/stage-g/te/te0 te0`。随后回到 PowerShell 执行 `& "$t/probe_stage_g.ps1" -Serial $s -Probe te0`。只有单片通过才执行下列步骤。

~~~powershell
python "$t/export_stage_g_te.py" $env:ANIMA_MODELS "$g/te" --slices 1 2 3
~~~

~~~bash
g=work/sm8735/stage-g
for i in 1 2 3; do bash tools/sm8735/compile_stage_g.sh "$g/te/te$i" "te$i" || exit 1; done
~~~

`& "$t/probe_stage_g.ps1" -Serial $s -Probe te3` 能复现完整精度门禁退出 1。保留结果，停止 NPU 文本实验，以下使用 Plan B。

~~~powershell
python "$t/export_q8_te.py" $env:ANIMA_MODELS "$g/te"
& "$t/probe_stage_g.ps1" -Serial $s -Probe q8
python "$t/export_stage_g_sr.py" $sr "$g/sr"
python "$t/export_stage_g_sr.py" $sr "$g/sr" --reference
~~~

在 WSL 执行 `bash tools/sm8735/compile_stage_g.sh work/sm8735/stage-g/sr kup_anime_v73_t128`。下列命令仅对同证书的独立包使用。部署脚本拒绝覆盖现有模型文件。

~~~powershell
& "$t/probe_stage_g.ps1" -Serial $s -Probe sr
& "$t/deploy_stage_g.ps1" -Serial $s
& "$t/build_stage_c.ps1" -Jdk $env:JAVA_HOME -Stage g
Get-FileHash "$g/HexAnima-SM8735.apk"
~~~

确认包名、签名、库清单且没有正在处理的请求后，单独执行安装。

~~~powershell
adb.exe -s $s install --streaming -r "$g/HexAnima-SM8735.apk"
~~~

在 App 启动仅回环地址、无认证的测试服务，保留 Turbo 锁、启用服务锁、关闭默认超分。让酒馆位于前台，使用无旧缓存的 daemon。仅在确认空闲后从 App 停服并重启服务即可清空本次模型缓存。手机上已有的终端程序只用于运行独立测试脚本。后台测试会打开计算器和系统设置，并切回酒馆。

~~~powershell
$d="/data/local/tmp/hexanima-sm8735/stage-g"
adb.exe -s $s push "$t/test_stage_g.py" "$t/test_stage_f_api.py" "$t/stage_g_prompts.py" "$t/bench_stage_g.sh" "$t/background_stage_g.sh" "$d/"
adb.exe -s $s shell "sh $d/bench_stage_g.sh" | Tee-Object "$g/http.jsonl"
adb.exe -s $s pull "$d/rss.log" "$g/"
$procId=adb.exe -s $s shell pidof com.hexanima.npu.sm8735
adb.exe -s $s logcat -d --pid=$procId -s HexAnimaF:I | Set-Content "$g/service.log"
python "$t/metrics_stage_g.py" $g
adb.exe -s $s shell "sh $d/bench_stage_g.sh reference"
adb.exe -s $s shell "sh $d/bench_stage_g.sh overflow"
adb.exe -s $s shell "sh $d/background_stage_g.sh" | Tee-Object "$g/background.log"
& "$t/verify_stage_g.ps1" -Serial $s -When after
~~~

如需在保留默认超分设置的情况下单独验证保护门禁，在已上传测试脚本、仅回环无认证、选中 NPU Turbo、服务空闲的前提下执行下面三条命令。此窗口保留自己的基线，不覆盖上一次记录。

~~~powershell
& "$t/verify_stage_g.ps1" -Serial $s -When before -Window isolated
adb.exe -s $s shell "sh $d/bench_stage_g.sh isolated" | Tee-Object "$g/isolated/http.jsonl"
& "$t/verify_stage_g.ps1" -Serial $s -When after -Window isolated
~~~

`long-hr` 需要另一轮空缓存测试，`auto` 需先开启默认 ×2。保留第一次记录后，可给校验脚本的 before 和 after 同时加 `-Window retest`。遇到冻结只通过用户正常打开测试 App 恢复。证据中的 `http.jsonl`、`retest/http.jsonl` 末行记录 shell 退出码，`service.log` 只含本包标签，不记录提示词、认证或用户会话。
