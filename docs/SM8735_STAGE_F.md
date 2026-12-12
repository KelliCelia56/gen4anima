# SM8735 Stage F · HexAnima 常驻推理与 SillyTavern

2026-12-12，REDMI Turbo 4 Pro（onyx），Android 17 / API 37，SELinux Enforcing。独立包 `com.hexanima.npu.sm8735`，版本 1.0-f。测试使用已安装的 [Stage D](SM8735_STAGE_D.md) 和 [Stage E](SM8735_STAGE_E.md) 数据，未下载新模型。

**交付版实测**　512×768 Turbo v5 连续两轮 HTTP 用时 **11.857 → 7.636 秒**。酒馆在前台并静置 25 秒后，真实代理冷启动 **10.111 秒**，随后直连热态 **7.933 秒**。四张 PNG 均与 [Stage D 红狐](sm8735/stage-d/turbo-v5.png) 逐字节一致。

**现网校验有一项差异**　全程首尾的 `settings.json` 哈希不同。首次盘点为 16:57:32，文件最后修改时间为 16:58:32，早于 17:10 的首次 APK 更新及 17:20:51 的首次代理请求。无法从时间戳确定写入来源。没有向酒馆提交设置、读取聊天内容或回滚文件。代理调用前后哈希和修改时间相同，详见下文。功能验收与此项分别记录。

## 直接使用

1. 手机酒馆打开 st-chatu8 v3.2.5 的 SD 接口设置。保留浏览器直连，地址填 `http://localhost:7860`，留空认证，点击「测试连接」。也可用 `http://127.0.0.1:7860`。地址不加 `/sdapi/v1`。
2. 选 `anima-2b-turbo-v5 [NPU 512x768]`，VAE 选 Automatic，采样器选 Euler，调度选 Automatic 或 Discrete。固定 512×768 可走最快路径。Turbo 锁定默认把 20 步、CFG 7 等输入改成 4 步、CFG 1、flow shift 3。
3. 保留 AI 自主分辨率时，合法的非固定尺寸会自动卸载 NPU 再走 Adreno OpenCL，耗时更长。若只要 NPU，可在 App 停服后关闭自动回退再启动。切换酒馆代理模式时仍用相同地址，酒馆端口 8000 保持原样。
4. App 面板可复制地址、查看请求记录、调整端口与空闲时间，或直接输入正负提示词及种子生图。默认值为下文红狐。停止服务或通过通知停止会释放模型、关闭监听。通知已通过系统弹窗授权，电池优化保持原状态。App 从未要求豁免电池优化。在 HyperOS 上切换应用时，若未把 `HexAnima · SM8735` 省电策略设为「无限制」，系统 `GreezeManager`（`LM FZ`）可能冻结后台进程导致端口无响应；可通过面板「电池设置」按钮或系统应用设置设为「无限制」（与 Termux、酒馆浏览器一致）。服务停止或设备重启后需在面板重新开启。

默认只绑定 IPv4 和 IPv6 回环。Android 的 `ss` 将 IPv4 显示为 `[::ffff:127.0.0.1]:7860`。局域网开关会改绑 `0.0.0.0`，只在可信网络使用。服务允许任意来源的 CORS 访问，空密码下有权访问本机端口的网页也可能发起推理。Basic 通过明文 HTTP 传输，密码只在本次服务中使用。st-chatu8 的浏览器直连切模型请求漏发认证头，配置密码时建议切酒馆代理。该版本酒馆的生成路由会调试打印请求体，请先评估其日志环境。本次实际酒馆测试未发送任何凭据。

## HTTP 性能与执行证据

正向提示词 `a red fox sitting under a pine tree, snow, soft sunlight, anime illustration`，负向词 `blurry, low quality, low resolution`，seed 12345，Euler discrete，Turbo v5 强度 1.0。CFG 1 无负向推理分支。PNG SHA-256 为 `dc22f3522710930cd3e50323f55299377d5e35bf98f664d5f3845a264f9f842c`。

手机 Python 客户端用单调时钟从构造请求计至收完整响应并解析 JSON，不计 PNG 解码及本地写盘。服务内部 `elapsed_ms` 不含队列等待和响应序列化。各项为单轮观测，冷态指本次重新建立服务端 28 个上下文，文件页缓存未清空。加载与 CPU 编码有重叠，不能直接加总。

| 链路 / 状态 | animad PID | 新增上下文 | 加载 s | CPU TE s | 采样 s | NPU VAE s | HTTP s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 127.0.0.1 冷 | 24663 | 28 | 4.633 | 3.53 | 7.29 | 0.04 | 11.857 |
| localhost 同词热 | 24663 | 0 | 0 | 0.00 | 6.57 | 0.04 | 7.636 |
| 换橘猫提示词热 | 24663 | 0 | 0 | 1.49 | 6.79 | 0.04 | 9.354 |
| 换回红狐热 | 24663 | 0 | 0 | 1.98 | 6.55 | 0.04 | 9.636 |
| 酒馆 → 127.0.0.1 冷 | 29055 | 28 | 2.184 | 1.99 | 7.28 | 0.04 | 10.290 |
| 酒馆 → localhost 冷 | 29954 | 28 | 2.082 | 1.91 | 7.32 | 0.05 | 10.358 |
| 后台静置 25 秒 → 酒馆冷 | 31006 | 28 | 2.220 | 1.96 | 7.19 | 0.04 | 10.111 |
| 同一后台服务 → 直连热 | 31006 | 0 | 0 | 0.00 | 6.97 | 0.05 | 7.933 |

每轮 NPU 均要求 112 次 `chainrun graphExecute block=… rc=0x0`、一次 `vaerun graphExecute rc=0x0`、完整 `finished` 和 sd-cli 返回 0。首轮和热轮的 `/health` 累计 224 次。换橘猫使用 `an orange cat in a sunlit garden, anime illustration`，无需重新加载 28 块，也没有命中文本缓存。精确数据见 `gate.jsonl`、`vary.jsonl`、`runtime.log`、`proxy.jsonl` 和 `background.jsonl`。

- App 的 dataSync 前台服务进程为 PID 21026，UID 10520。前台始终为 `酒馆容器` 的后台验收窗口内，两个 sd-cli PID 分别为 31009 和 31922，animad 与 3 个 chainrun、1 个 vaerun 保持同组。应用和推理进程均运行于 `untrusted_app_34`。见 `background-process.log`。ADB 仅做启动、观测和运行手机侧测试客户端。未操作实际酒馆页面，直连测试在手机端复现浏览器的 HTTP 请求和预检，未验证 WebView 自身的页面权限弹窗。
- 同词热态复用当前 daemon 内一条未加权 Qwen 隐状态。单分支冷态经 SD_TE_MODE=dump 缓存 `qh_ref.bin`，比对长度与 token 数，下次同提示词用 extern 输入。CFG 双分支不用此缓存。换模型、切 GPU 或卸载即丢弃，未缓存成图或 DiT 输出。
- 28 个上下文由原 `libanimad.so --serve` 的 10+10+8 分片常驻。每次新建沙箱 `files/api-work/req/r<id>`，原子发布 start，完成后先删除 start 再清理请求。App 直接用参数数组启动 sd-cli，提示词不拼进 shell。不改一次性回归脚本或 E 版二进制。

## 浏览器与酒馆契约

手机侧 `test_stage_f_api.py` 在 127.0.0.1、localhost 和显式 ::1 上发送 Origin `http://127.0.0.1:8000`，同时请求 8 个发现端点。该客户端的 localhost 解析使用 IPv4，单独的 ::1 请求验证了 IPv6。`OPTIONS` 返回 204，所有响应均核对以下值，包括 400 类错误。详细逐次耗时见 `smoke.jsonl`。

| 响应头 | 值 |
|---|---|
| Access-Control-Allow-Origin | * |
| Access-Control-Allow-Methods | GET, POST, OPTIONS |
| Access-Control-Allow-Headers | `Content-Type, Authorization, Cache-Control, Pragma, Accept, Accept-Language, X-Requested-With`（`OPTIONS` 预检另安全回显合法 `Access-Control-Request-Headers`，并附 `Access-Control-Max-Age: 600`、`Vary: Access-Control-Request-Headers`） |
| Access-Control-Allow-Private-Network | true |
| Cross-Origin-Resource-Policy | cross-origin |

| 直连方法与路径，除 health 外均加 /sdapi/v1/ | 实际结果 |
|---|---|
| GET /health | 200，地址、选中模型、实际后端、队列、常驻 PID、计数及设置 |
| GET sd-models | 200，3 项，title、model_name、hash、sha256、filename 均有值 |
| GET samplers / schedulers | 200，Euler、Automatic / Discrete |
| GET sd-vae / sd-modules | 200，相同 3 项，Automatic、taew2_1-npu-w8a16、taew2_1-cpu |
| GET upscalers / latent-upscale-modes | 200，None 和空数组 |
| GET loras | 200，已校验的 anima_turbo_4step_v5，提供 name、alias 和相对路径 |
| GET / POST options | 200，无认证头完成 Base + CPU 与 Turbo + Automatic 切换。无 forge_preset，未知项 400 |
| GET progress | 200，空闲 progress 和 job_count 都为 0，执行中采样步数可见。切模型后恢复空闲 |
| POST txt2img | 200，纯 Base64，校验 PNG 头、大小、逐块 CRC、IDAT 解压、SHA-256。parameters 与字符串 info 仅回显有效参数和执行信息 |
| POST interrupt | 200 与空对象，当前 POST txt2img 收到 409 Interrupted |

模型目录以既有部署的 `.ready` 和文件完整性检查为准，decoder_v73 检查已知大小。手机验收另做全量 SHA-256 校验。模型 API 的哈希对应 filename 所指入口文件，NPU 为各自 small.bin，GPU 为原始 Base。额外脚本、修脸、高清、保存及代理字段均被忽略。只接受已校验的 v5、强度 1.0，Turbo 的同名标签去重，Base 显式使用该标签转到 GPU。未知 LoRA 报 400。512×768 以外会检查每边为 16 倍数、256 到 1536 像素、总像素不超过 786432。这是本测试包的内存保护范围，未声称其内所有尺寸均已逐一实测。

### 活体 SillyTavern 1.17.0

仅调用 `GET /csrf-token` 和下表的 `POST /api/sd/…`。两轮独立获取 CSRF 与 Cookie，内存内使用。各列给出真实 8000 端口请求耗时，单位毫秒。两列所有请求均为 HTTP 200。代理选择 Base 再切回 Turbo，每次读取模型核对并验证空闲轮询结束。

| /api/sd/ 路由 | url 为 127.0.0.1:7860 | url 为 localhost:7860 |
|---|---:|---:|
| ping | 70.8 | 37.8 |
| models | 28.8 | 26.1 |
| samplers | 16.0 | 15.9 |
| vaes | 21.2 | 14.2 |
| schedulers | 10.0 | 14.2 |
| upscalers | 10.8 | 14.2 |
| get-model 三次 | 8.0 / 6.4 / 9.5 | 10.4 / 17.4 / 7.3 |
| set-model 两次 | 224.0 / 14.2 | 221.6 / 26.0 |
| generate，收到完整响应 | 10284.8 | 10352.7 |

## 队列与资源互斥

- 推理执行器单线程 FIFO，最多 4 个排队位置，超限 503。切换模型也串行，健康检查、进度和中断独立。两个并发请求分别为 id 5、6，实测 queue=1。seed=-1 得到 1896825139，第一轮 7.402 秒，第二轮含排队 14.807 秒，服务内部 7.513 秒。后者仍是基准图。
- 第 7 轮完成至少一步后调用 interrupt，HTTP 248.3 ms。只终止自己的 sd-cli 和独立推理进程组。旧 PID 24663 返回 143，109 ms 确认组内无进程。第 8 轮重载 PID 28070 并在 9.932 秒返回基准图。常规换模型通过 quit 等待所有 worker 正常退出。
- 单独以 8 秒空闲、关闭自动回退和参数锁进行验证。512×512 收到 400，2 步 CFG 1.25、seed 0 实际执行 112 次 DiT。8.66 秒后检测到卸载，4 个子进程和 daemon 均 rc=0。交付服务默认 300 秒，超时只卸载模型，监听仍在。
- 默认值也做了完整计时。本机 id 16 于 17:27:03.185 完成，17:32:04.169 日志确认 PID 3108 和 4 个子进程退出，历时 300.984 秒，卸载本身耗时 308 ms。客户端按秒轮询，在 301.86 秒观察到模型已释放。随即经同一服务发起 id 17，PID 9398 重载 28 块，10.004 秒返回同一红狐。17:32:40 的交付快照中队列为空，双回环可用，前台为酒馆。见 `residency.log`、`resume.jsonl` 和 `ready.log`。
- 用临时凭据直连测试，缺失、空白、错误分别为 401，正确为 200，日志中未检出凭据。已恢复空认证。API 控制面板保留停服、手动出图、日志和只读电池状态，局域网未开启或对外测试。

## GPU 回退与本机入口

NPU PID 31006 卸载用时 202 ms。17:22:12.209 日志显示 4 个子进程全部退出，组已清空，17:22:12.213 才启动方图。两轮 GPU 请求均在 `untrusted_app_34`，映射 `libOpenCL_adreno.so` 和 `/dev/kgsl-3d0`。两轮都检测到 1347/1347 个 v5 张量和 final_layer.linear 的 3 个键。服务对照每步的 OpenCL 矩阵形状与实际 VAE 分块计数，未检出其它后端的 DiT 图。详见 `gpu.jsonl`、`gpu-watch.log`、`runtime.log` 与两份 gpu 进程快照。

| 场景 | CPU TE s | 采样 s | VAE s | HTTP s | 实际执行 |
|---|---:|---:|---:|---:|---|
| NPU 选中，512×512 自动回退 | 1.24 | 61.38 | 20.37 | 110.932 | OpenCL 4 次，VAE 6 块 |
| 显式 GPU 512×768 | 1.26 | 85.83 | 30.36 | 125.234 | OpenCL 4 次，VAE 9 块 |
| 切回 NPU 512×768 | 2.30 | 7.17 | 0.04 | 10.429 | QNN DiT 112 次，VAE 1 次 |

- `png/square.png` 的 SHA-256 为 `b96b903cd832136ad895c1eaeaebfe02fb5f50e050152f4d522eaeb036714230`。方图主体和背景可辨，前腿比例不自然。
- `png/explicit-opencl.png` 的 SHA-256 为 `4a449791ea1156ffc0edb4313db7982142fb0e22c2926e6423c3fe6bc700506c`，与 Stage E 512×768 OpenCL App 成图一致。切回 NPU 后的 `png/back-npu.png` 为 D/E 基准字节。GPU 显存优化及其它模型不在本阶段范围内。
- API 在线时在独立 App 点「生成图片」，id 16 使用相同的串行执行器，PID 3108，热态 7809 ms，112 次 HTP，沙箱 `files/local-f.png` 与红狐基准相同。面板截图见证据包内的 `panel.png`、`controls.png`、`local.png`。

## 现网保护与文件校验

出于隐私考虑，配置文件指纹、设备标识及现场日志仅保留在本机。首次盘点至代理验收前发生过一次配置指纹变化，原因未确定。代理验收前后两项配置的指纹均无变化，原进程持续监听。

`common_v73` 32 项、`decoder_v73` 1 项、`turbo_v5` 29 项与 `gpu_anima` 2 项的 SHA-256 前后相同。两份清单文件的 SHA-256 均为 `79ca9d22cdbece62f9ac01f391a12c90916353d17612166397c6e27a5ad795b1`。

## 交付与复现

输出目录为 `work/sm8735/stage-f/`。

- 独立 APK `HexAnima-SM8735.apk`，设备已安装文件与本地 SHA-256 同为 `f68446f6c36ff1238e007bf806b09bd09065e8a67093d8a10ebe9aa2ba2f308f`（补充修复 `st-chatu8` 浏览器直连 `txt2img` 发送 `Cache-Control`/`Pragma` 等请求头的 CORS `OPTIONS` 预检兼容、`null`/`None` 安全解析与 `OPTIONS` 缓存头；复测 `smoke`、`gate` 冷 13.148 s / 热 7.583 s 逐字节一致、`direct_browser_headers` 7.411 s 均通过）。v3 签名通过，证书 SHA-256 为 `fd5346e6a80f154b133d4536a12b09d50b48a248c3b2756a8b6e37fa8df0f2a4`，与 E 相同。10 个库均在 `lib/arm64-v8a/`，全包无反斜杠条目，与 E 对应路径逐库比对一致。APK 不含模型。
- `SM8735-Stage-F-evidence.zip` 含测试客户端、关键源码、实测日志、截图与原图。入口为 `key.log`，文件校验清单为 `SHA256SUMS`。未装入 APK、SDK、私钥、权重、用户配置或会话凭据。
- 修改入口为 `tools/sm8735/app/StageF*.java`、`AndroidManifest.xml` 和 `tools/sm8735/build_stage_c.ps1`。旧阶段构建仍使用 `LegacyManifest.xml`。构建要求本机原有 E 包、其 jnilibs、同一测试签名、JDK 17、Android platform 36 和 Build Tools 36.0.0。

### 构建与安装分开执行

在仓库根目录的 PowerShell 7 运行。重复验收前，先在独立测试 App 内停止现有服务并等待它退出。不要清除应用数据或卸载。

```powershell
$serial=$env:ANDROID_SERIAL
$pkg='com.hexanima.npu.sm8735'
$f='work/sm8735/stage-f'
$jdk='C:\Program Files\Eclipse Adoptium\jdk-17.0.16.8-hotspot'
& tools/sm8735/build_stage_c.ps1 -Jdk $jdk -Stage f
Get-FileHash "$f/HexAnima-SM8735.apk"
```

确认命令输出签名、包名、校验过的 10 个条目后，单独更新测试包。

```powershell
adb.exe -s $serial install --streaming -r "$f/HexAnima-SM8735.apk"
& tools/sm8735/verify_stage_e_packs.ps1 -Serial $serial
adb.exe -s $serial shell "run-as $pkg sha256sum files/gpu_anima/anima-base-v1.0.safetensors files/gpu_anima/anima_turbo_4step_v5.safetensors"
```

### 真机回归

下例复用原手机已安装的 Termux Python，客户端在测试临时目录执行。推理始终由 App 进程完成。先让酒馆位于前台。可手工在面板启动 API 再切回酒馆，或在服务关闭时使用以下私有一次性标记启动。标记必须由持有该独立包沙箱权限的调试端写入。

```powershell
$dir='/data/local/tmp/hexanima-sm8735/stage-f'
$st=$env:ST_ROOT  # Set to the installation directory on the test device
$py='/data/data/com.termux/files/usr/bin/python'
adb.exe -s $serial shell "mkdir -p $dir"
adb.exe -s $serial push tools/sm8735/test_stage_f_api.py "$dir/test_stage_f_api.py"
adb.exe -s $serial shell "run-as $pkg touch files/api-once"
adb.exe -s $serial shell "am start -W -n $pkg/com.hexanima.npu.StageFActivity"
Start-Sleep -Seconds 3
adb.exe -s $serial shell "dumpsys window |grep mCurrentFocus; ss -ltnp |grep -E ':7860|:8000'; curl -sS http://localhost:7860/health"
adb.exe -s $serial shell "sha256sum $st/data/default-user/settings.json $st/config.yaml"
foreach ($case in 'smoke','gate','vary','robust','proxy','background','gpu','resume') {
    adb.exe -s $serial shell "cd $dir && export HOME=$dir TMPDIR=$dir && $py -B -S test_stage_f_api.py $case"
    if ($LASTEXITCODE -ne 0) { throw "Failed $case" }
}
adb.exe -s $serial shell "sha256sum $st/data/default-user/settings.json $st/config.yaml"
adb.exe -s $serial shell "dumpsys activity services $pkg |grep isForeground; ps -A -o USER,PID,PPID,PGID,STAT,LABEL,NAME |grep -E 'sm8735|animad|chainrun|vaerun|sdcli'"
adb.exe -s $serial logcat -d -s HexAnimaF:I
adb.exe -s $serial pull "$dir/hot.png" "$f/hot-check.png"
Get-FileHash "$f/hot-check.png"
```

`gate` 应在没有驻留模型时运行，`vary` 紧随其后。`resume` 需要已驻留的空闲模型，等待满 300 秒后会自动再生图。为复现本次顺序，可在 GPU 测试后从 App 面板手动生一张默认红狐、返回酒馆，然后运行 `resume`。单独复现缩短计时和解锁测试时，先停止服务，把一次性标记改为 `files/api-short-once`，只运行 `short`。完成后停服，用 `files/api-once` 恢复默认模式。启动标记不会启用局域网或改动酒馆。测试代码使用 Python 标准库，请勿开启会移除断言的优化选项。
