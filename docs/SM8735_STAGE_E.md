# SM8735 · Stage E · Anima 的 NPU 与 Adreno 双后端

**默认使用 Hexagon NPU 512×768。** 最终安装包在非 root App 生成四步 Turbo 图片用时 **12.499 秒**，与 [Stage D](SM8735_STAGE_D.md) 的 PNG 逐字节一致。Adreno 825 OpenCL 支持运行时挂载 v5 与 **768×1024** 直出。高清 App 实测 **341.861 秒**，KGSL 峰值 **9.57 GiB**。

**高清的复现限制**　同种子下，GPU 512×768 的 CLI 和 App 输出逐字节一致。高清两端仍有像素差异。交付版关闭高清 DiT 的 Flash Attention，使 CLI 与 App 间的 MAE 从 21.03 降到 1.96。代价是本次 App 比 Flash 版多用 16.158 秒、KGSL 峰值多约 0.38 GiB。单次对照无法确认差异根因。

2026-12-12，REDMI Turbo 4 Pro，SM8735 / `onyx`，Android 17 API 37，SELinux Enforcing。CLI 在 root 下执行，App 为 `com.hexanima.npu.sm8735`，UID 10520，targetSdk 34，域为 `untrusted_app_34`。测试写入仅限 `/data/local/tmp/hexanima-sm8735` 和独立测试包沙箱，未修改系统分区、SELinux 或电源设置。

## 同一提示词的设备实测

Anima Base v1.0 与 `sorryhyun/anima-turbo-4step` v5，strength 1.0，4 步，CFG 1.0，Euler，discrete，flow shift 3，seed 12345。TE 为 Qwen3 0.6B，VAE 为 `taew2_1`。提示词为 `a red fox sitting under a pine tree, snow, soft sunlight, anime illustration`，负面词为 `blurry, low quality, low resolution`。CFG 1.0 没有负向采样分支。

| 路径 | 尺寸 | 加载¹ s | TE s | 采样 s | VAE s | 总耗时 s | RSS GiB² | KGSL GiB² |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stage D · NPU App | 512×768 | 3.224 | 3.62 | 6.91 | 0.04 | **12.168** | 未采集 | — |
| NPU CLI 回归 | 512×768 | 2.938 | 2.42 | 7.14 | 0.05 | **10.909** | 1.76 | — |
| NPU App 初版 | 512×768 | 3.322 | 3.63 | 6.62 | 0.04 | **11.650** | 1.79 | — |
| NPU App 交付版 | 512×768 | 3.291 | 3.88 | 6.91 | 0.04 | **12.499** | 1.79 | — |
| GPU CLI · 离线融合对照 | 512×768 | 5.637 | 1.32 | 61.36 | 35.58 | **104.985** | 7.84 | 6.84 |
| GPU CLI · 运行时 LoRA | 512×768 | 5.480 | 1.22 | 90.52 | 35.54 | **134.605** | 6.86 | 7.77 |
| GPU App · 运行时 LoRA（初版） | 512×768 | 27.088 | 1.34 | 100.36 | 35.62 | **167.176** | 6.07 | 7.78 |
| NPU W8A16 | 768×1024 | — | — | — | — | 静态图不支持 | — | — |
| GPU CLI · Flash | 768×1024 | 0.408 | 1.28 | 228.85 | 120.41 | **352.589** | 6.72 | 9.19 |
| GPU App · Flash | 768×1024 | 0.661 | 1.01 | 209.16 | 112.70 | **325.703** | 6.51 | 9.19 |
| GPU CLI · 普通注意力 | 768×1024 | 0.425 | 1.02 | 235.19 | 118.54 | **356.784** | 6.18 | 9.56 |
| GPU App · 普通注意力 | 768×1024 | 0.537 | 1.38 | 218.10 | 120.13 | **341.861** | 5.57 | 9.57 |

![各次生成的总时长和内存峰值](sm8735/stage-e/profile.svg)

1. 每行对应一次实际运行。总耗时取 `job.log` 的生成子进程外层计时，包含初始化、生成和退出，不含 ADB 部署及外部验收。NPU 加载是 animad 初始化，与 CPU TE 重叠。GPU 加载是 `new_sd_ctx` 耗时，包含在该阶段发生的 OpenCL 初始化与内核编译。CLI 和 App 缓存独立，App 先测 512 再测高清。512 使用 `--flash-attn auto`（本次 GPU 探测选择 off），高清两种设置见下文，部分内核编译移入首步。各列不直接相加，也不应把上下文耗时视为完整模型的读取耗时。
2. GPU RSS 取 `getrusage(RUSAGE_SELF).ru_maxrss`，与外部读取的 VmHWM 对照。KGSL 使用 `/sys/class/kgsl/kgsl/proc/<pid>/kernel_max`，本次对应的 `user_max` 为 0。两者均为进程峰值，统一内存可能重叠，不能相加或视为独占物理显存。NPU RSS 为 sd-cli、animad、3 个 chainrun 和 vaerun 的同期 VmRSS 采样和的最大值，会重复统计共享页，未覆盖 DSP 分配。手机进程之外的耗时和内存未计入图表。

| GPU 的延迟加载明细，秒 | 上下文之后的 LoRA 准备 | TE 张量 | DiT 主权重 | VAE 张量 | generate_image |
|---|---:|---:|---:|---:|---:|
| 512 CLI 离线 | — | 1.01 | 2.61 | 0.21 | 98.29 |
| 512 CLI 运行时 | 0.52 | 1.00 | 3.77 | 0.20 | 127.83 |
| 512 App 运行时 | 0.48 | 1.09 | 8.56 | 0.21 | 137.81 |
| 768 CLI Flash | 0.41 | 1.00 | 3.88 | 0.22 | 351.00 |
| 768 App Flash | 0.56 | 0.81 | 4.09 | 0.20 | 323.49 |
| 768 CLI 普通注意力 | 0.41 | 0.80 | 6.21 | 0.25 | 355.20 |
| 768 App 普通注意力 | 0.40 | 1.20 | 5.93 | 0.21 | 340.05 |

张量加载时间来自 `loading tensors completed`，已包含在各阶段及总时长内。LoRA 准备来自 `apply_loras`，不含每步上下投影计算。NPU 的文本适配器由 CPU 在采样阶段运行，本次 CLI / 初版 App / 交付 App 分别为 0.27 / 0.30 / 0.16 秒。GPU 路径把适配器留在 Anima 图内。Stage D 的融合模型 PyTorch FP32 参考含轨迹采集约 173.08 秒，属于宿主机校准任务，仅作画质参照。

| NPU 512×768 | GPU 512×768 | GPU 768×1024 |
|---|---|---|
| [![NPU](sm8735/stage-d/turbo-v5.png)](sm8735/stage-d/turbo-v5.png) | [![GPU](sm8735/stage-e/opencl-512.png)](sm8735/stage-e/opencl-512.png) | [![GPU 高清](sm8735/stage-e/regular-app.png)](sm8735/stage-e/regular-app.png) |
| 对 FP32 为 14.28 dB，MAE 27.61 | 对 FP32 为 19.41 dB，MAE 12.08 | 无同尺寸参考 |

NPU 样图有红围巾，OpenCL 的主体姿态和树干位置更接近 FP32 参考。高清图构图变化，狐狸更靠近正面，雪地与针叶细节完整。人工检查未见黑图、严重花屏或明显拼块，验收日志没有 OOM 或崩溃。两张 GPU 图的灰度标准差分别为 73.25 和 75.63。高清 CLI 运行期间观测到 763 MHz 和 510 MHz 等不同频率，耗时受缓存、频率及内存压力影响，不能按像素数简单线性外推。

| 样本 | PNG SHA-256 |
|---|---|
| NPU 512，Stage D、CLI、App | `dc22f3522710930cd3e50323f55299377d5e35bf98f664d5f3845a264f9f842c` |
| OpenCL 512，CLI、App | `4a449791ea1156ffc0edb4313db7982142fb0e22c2926e6423c3fe6bc700506c` |
| OpenCL 768，Flash CLI | `fd87f8ca4ca7d516f4f12b8a050260d470c28ea393cbb2c90d96ec4ccbe25495` |
| OpenCL 768，Flash App | `e33e93e4cc2e9d8e1df7e2de2fcbbab562207c0e1f2a8e7052383b69583f2d3f` |
| OpenCL 768，普通 CLI | `9799f914c94e95f41e672bd77cfb43ec9e474b400847650cbeb2b80f86f50b09` |
| OpenCL 768，普通 App | `5e2d0e231c30f6bfad9a8f4eaead7edde2591723232213e654eb079ee72d8772` |
| 离线 F16 对照 | `b5797dd215a76bb1a6d1e397769b0a7ee7d5e891a5d36b3d7621b8a1f922f33b` |

## E1 · 构建与后端选择

[Stage A](SM8735_STAGE_A.md) 给出的两个入口在本机均可用。Windows 有 ADB 和 Android 构建工具，未配置 Vulkan SDK 或 NDK，WSL Ubuntu 24.04.4 的 PATH 未找到 glslc、clang、CMake、Ninja。Termux 已有 clang 21.1.8（Android API 24）、CMake 4.5.1、Ninja。只在 D 盘取得 6 个与本机 Termux 索引 SHA-256 一致的包，共 9,960,656 字节。包含 shaderc 2026.5、glslang 16.7.0、SPIR-V Headers/Tools 1.4.363.0、Vulkan Headers 1.4.370 和 OpenCL Headers 2026.05.29。在真机测试目录解包，未执行包安装，未下载模型。

从 Stage C 的 sd.cpp `984eb06` 和 ggml `ccb88f8` 压缩包另建源码树。两个后端分别开启 `SD_VULKAN/GGML_VULKAN` 或 `SD_OPENCL/GGML_OPENCL`，编译 ARM64 Release，独立于 Stage D 的 extern 版本。首轮 Vulkan 构建在 `ggml-vulkan-buffers.cpp:13` 的 `std::aligned_alloc` 失败（rc=1），私有源码改用 `posix_memalign`，保留原有 free。跳过本机不使用的 cooperative matrix 等可选变体。两个版本最终链接均 rc=0，分别动态链接系统 Vulkan 和厂商 OpenCL。

| 结束编译后单独复测 | Vulkan0 | GPUOpenCL |
|---|---:|---:|
| `sd-cli --list-devices` | Adreno 825，rc=0 | Adreno 825，rc=0 |
| 直接 ggml backend 执行 | 8/8 rc=0 | 8/8 rc=0 |
| 64×128×128，全部 8,192 个值最大误差 | 0 | 0 |
| 1536×2048×2048，抽样 256 个值最大误差 | 0 | 0 |
| 大矩阵有限 / 非零 | 3,145,728 / 3,131,748 | 3,145,728 / 3,131,748 |
| 大矩阵后三次中位数 | 189.6935 ms | 37.9917 ms |
| 按 2MNK 换算 | 67.92 GFLOP/s | 339.15 GFLOP/s |

`gpu_smoke.cpp` 用固定种子和可精确表示的离散小值做 F16 权重 × F32 输入，CPU double 累加对照。两条路径均直接提交给指定设备。Vulkan 在本次 shader 编译与探针执行中没有因 `uniformAndStorageBuffer16BitAccess=0` 报错。本次只验证 Vulkan 枚举与矩阵乘。OpenCL 的该矩阵约快 5 倍，因此后续全模型验收与安装包使用 OpenCL。详见 `clean-vulkan.log`、`clean-opencl.log`。

## E2 · 运行时挂载与独立对照

### 首次失败与修复

第一轮 `gpu-opencl-512-d7fac8be` 生成了一张外观正常的图，`sd-cli` 返回 0，但验证脚本返回 **73**。原生代码只使用了 840/1,347 个张量。`skipped=0` 只表示没有命中“不兼容”的分支，无法排除找不到键。原始日志留下了 507 条未使用记录。漏挂版相对 FP32 为 11.96 dB、MAE 45.07，修复后为 19.41 dB、MAE 12.08，独立离线融合为 19.97 dB、MAE 11.16。

| 组别 | 原生转换后的片段 | Anima 需要的片段 | 遗漏 |
|---|---|---|---:|
| 每块 3 组 AdaLN，每组 2 层 | `adaln.modulation.{self_attn,cross_attn,mlp}` | `adaln_modulation_{self_attn,cross_attn,mlp}` | 28 × 3 × 2 × 3 = 504 |
| 最终投影 | `final.layer.linear` | `final_layer.linear` | 3 |

`tools/sm8735/prepare_gpu.py` 在 Anima 的名称转换函数里修复以上四种拼写。原始权重文件、LoRA 文件和 Stage D 的加载器均未修改。`--lora-apply-mode at_runtime` 结合提示词末尾的 `<lora:anima_turbo_4step_v5:1.0>`。采样结束后记录 `applied_lora_tensors` 的实际键集合。`check_stage_e.py` 用独立的 Stage D 权重映射逐项检查 449 个目标各自的 alpha、down、up，覆盖 28 个块及最后一层，每轮 1,347/1,347。OpenCL 的 512 图每步从 1,211 个矩阵乘增至 1,549 个，恰好多出 169 × 2 个投影。

首轮整帧 TAEW 需要 2,717,908,992 B 图缓冲，单次申请 1,728 MiB 超过驱动报告的 1,024 MiB 限制，返回 `-61`。sd.cpp 自动缩小解码块后恢复。验收版显式传入 `--vae-tiling --vae-tile-size 256x384`，每块 OpenCL 计算缓冲 648 MiB。分块只发生在解码端，高清的去噪直接使用 3,072 个图像 token。运行的 `--mmap` 用于文件 I/O，日志中另有权重转换、复制和设备分配，不能按零拷贝计。

### 512×768 的运行时与离线对照

用 `fuse_gpu_reference.py` 流式读取本地 BF16 Base，逐层按 FP32 计算 `W + (alpha/rank) × up × down`，strength=1.0，合并所有 449 层，再写成 F16。离线文件 SHA-256 为 `626a88428fd47764a73ed23c0e19e85c21a66ff9abccba38d8f7f14cd359ac6c`，仅作 root CLI 对照。两次使用相同的 OpenCL 可执行文件、TE、采样设置和解码分块。离线图每步为 651 个矩阵乘，运行时版多 898 个。前者总耗时 104.985 s，后者多 29.620 s。运行时相对离线图 RGB PSNR 为 24.43 dB、MAE 为 5.84。可见细节有差别，不能断言二者数值等价。

| 原生漏挂，拒收 | 修复后运行时 LoRA | 离线 F16 融合 | Stage D PyTorch FP32 |
|---|---|---|---|
| ![缺 507 个键](sm8735/stage-e/partial-840.png) | ![运行时](sm8735/stage-e/opencl-512.png) | ![离线](sm8735/stage-e/fused-512.png) | ![CPU 参考](sm8735/stage-d/turbo-fp32.png) |

RGB 指标使用同尺寸 PNG 的 8 位通道，峰值 255，比较整张图。红狐轮廓、树干及光斑的位置变化都会影响分数。这里衡量的是固定输入下最终像素接近程度，无法独立归因于某层精度，也不代表主观偏好。高清图没有同尺寸 FP32 参照，未做缩放打分。

### 高清一致性对照

第一版在高清使用 `--flash-attn on`。CLI 与 App 的红狐位置相近，毛发、树干纹理和光影有明显差异，像素 MAE 为 21.03，PSNR 为 17.74 dB。去除路径差别后实际命令参数一致。两次日志均为每步 1,413 个矩阵乘及 68 个 Flash Attention 算子。对照版仅将高清的参数改为 `--flash-attn on,diffusion=off`，保留 CPU TE 的 Flash Attention。普通注意力 App 对 CLI 的结果为 **PSNR 32.95 dB，MAE 1.96，最大通道差 215**。本次切换未恢复逐字节一致性。两种模式的缓存、分段及频率会变动，当前证据不能将差异归因到某条驱动指令。

| Flash CLI | Flash App | 普通 CLI | 普通 App |
|---|---|---|---|
| ![Flash CLI](sm8735/stage-e/opencl-768.png) | ![Flash App](sm8735/stage-e/flash-app.png) | ![普通 CLI](sm8735/stage-e/regular-768.png) | ![普通 App](sm8735/stage-e/regular-app.png) |

普通注意力 CLI 四步各提交 30、1、1、1 个 OpenCL 图，App 为 30、1、1、1 个。30 段的输入图含 88 个矩阵乘，随后 28 块各 52 个，输出投影图 5 个，共 1,549 个。首个 CLI 实验的 sd-cli 返回 0，原验证脚本只认每步一个整图，因此返回 72。修订后的检查器按实际顺序验证输入、28 块及输出，回放同一份完整日志返回 0，原始错误和 recheck.log 均保留。分段主权重加载按各段日志求和。

高清 Flash App 的进程在最后一次外部 RSS 采样时退出，主机脚本因无法再读取 /proc/26527/status 返回 1。此前已收集完整的 515 条样本，VmHWM 和进程自报均为 6,828,380 KiB，App 与 sd-cli 均返回 0，PNG、图执行及全部 LoRA 键复核通过。观察脚本现仅在确认进程已结束时忽略这一竞争条件。

## E3 · 分发、非 root 验证与回归

- `Compat.animaBackend()` 在 SM8735 保持返回 `QNN_W8A16`。`HEXARCH=v73` 且未指定后端时，`phone/anima.sh` 仍转给 `anima_v73.sh`。NPU 的 Base 20 步、Turbo v5 四步和 `V=0` CPU VAE 分支保留。本次 NPU 复验使用 Turbo 和 `V=1`，未重跑 Base 和 CPU VAE。
- `ANIMA_BACKEND=gpu_opencl` 时分发到 `phone/anima_gpu.sh`，单独执行 `libsdcli_gpu.so`。清除三个 extern 模式的环境变量，固定 TE 为 CPU、DiT 与 TAEW 为 GPUOpenCL。启动脚本在正式采样段检查与图像 token 数对应的每一步 GPU 大矩阵以及解码图，缺图返回 72，漏挂返回 73。Vulkan 入口需要配套 Vulkan 版 BIN，测试 APK 仅带 OpenCL。其他模型没有移植或测试。
- App 首选 NPU 512×768。GPU 有 512×768、768×1024 两个预设，使用四步 Turbo v5，分别保存上次图片和校验值。App 同时检查 `files/gpu_anima/.ready` 和 GPU 可执行文件，再启用 GPU 选项。原始 Base 和 LoRA 在 `files/gpu_anima`，目录权限 0700，文件 0600。TE 和 TAEW 从 `files/common_v73` 只读复用。内核缓存是 App 私有的 `cache/ggml-opencl/OpenCL`，Manifest 保留可选原生依赖 `libOpenCL.so`。
- `E_GRAPH` 记录在 ggml 各后端的实际 graph_compute 入口。核验时排除 `E_SETUP` 前的微基准。每次通过验收的运行都能定位四步完整计算，VAE 也有逐块 OpenCL dispatch。部分 q1 内核在初始化时因为工作组限制跳过注册，正式提交的 DiT 和解码图未出现 CPU 分段。App 的驱动日志另有厂商调试属性访问被拒的警告，未更改属性或权限。下列片段来自不同轮次，完整顺序、采样记录及每个匹配键在证据包中。

```text
# pid=15388 date=2026-12-12_15:56:35 selinux=Enforcing
# domain=u:r:untrusted_app_34:s0:c8,c258,c512,c768
# map /dev/kgsl-3d0
# map /vendor/lib64/libOpenCL_adreno.so
ggml_opencl: default device: 'QUALCOMM Adreno(TM) 825 (OpenCL 3.0 Adreno(TM) 825)'
E_GRAPH backend=CPU nodes=1042 matmul=196 flash=28 max_mnk=16,3072,1024
E_GRAPH backend=OpenCL nodes=6598 matmul=1549 flash=0 max_mnk=1536,8192,2048
E_GRAPH backend=OpenCL nodes=6326 matmul=1413 flash=68 max_mnk=3072,8192,2048
E_GRAPH backend=OpenCL nodes=377 matmul=35 flash=0 max_mnk=64,393216,576
E_COVERAGE total=1347 used=1347 skipped=0 multiplier=1
E_APPLIED lora.model.diffusion_model.net.final_layer.linear.weight.alpha
E_APPLIED lora.model.diffusion_model.net.final_layer.linear.weight.lora_down
E_APPLIED lora.model.diffusion_model.net.final_layer.linear.weight.lora_up
animad rc=0 graphExecute_ok=112 expected=112 elapsed_ms=12499
```

独立测试包位于 `work/sm8735/stage-e/HexAnima-SM8735.apk`，版本 1.0-e。SHA-256 为 `a8e9793dd62b72509009c9811d6ab0561d7963073b368a87d48fece73b10ba8f`。签名 v3 与 zipalign 通过，10 个原生库全部在 `lib/arm64-v8a/`，ZIP 无反斜杠。9 个 Stage D 库逐一从原 APK 提取，签名后比对哈希，原 NPU `libsdcli.so` 和 `libc++_shared.so` 未变。新增 GPU 程序 SHA-256 为 `9239aa184588aa42c839bba7bf64150e8d26fc488024586cd1cac296f30722df`。安装前核对旧测试包，安装后从设备读取 APK 复核 SHA-256。测试包依赖本地导入的文件，APK 内无模型。

`common_v73` 32 个文件、`decoder_v73/vae.bin`、`turbo_v5` 29 个文件，安装前后总计 62 个文件 SHA-256 一致。NPU 三轮均为 3 个 worker 的 10+10+8，CDSP domain 3，112/112 次 DiT 和 1/1 次 TAEW 的 graphExecute 均返回 `0x0`。CLI / 初版 App / 最终 App 的 DiT HTP 分别为 5.836 / 5.609 / 5.836 秒，VAE 图为 29.481 / 26.908 / 28.492 毫秒。最终 App 总耗时比 Stage D 的单轮多 0.331 秒，初版则少 0.518 秒，样本不足以判定速度变化。三轮的速度张量及 PNG 全部相同，首步速度对融合 FP32 的 cos 0.999487、相对 L2 3.415%。

### 测试包版本与结果归属

| 安装版本 | SHA-256 | 验证内容 |
|---|---|---|
| Flash | `26fa8239b7a1f7746e7924334eeca7a306673c2e95acb41912b2c33749c33545` | App 512、高清 Flash 和 512 NPU 回归 |
| 普通注意力 | `a8e9793dd62b72509009c9811d6ab0561d7963073b368a87d48fece73b10ba8f` | App 高清普通注意力、分段图校验和最终 NPU 回归 |

两个版本均为 1.0-e，存放在 `work/sm8735/stage-e/{flash,regular}`。逐 ZIP 条目比较，差异仅限 `assets/anima_gpu.sh` 和重新签名产生的 META-INF 文件。两个版本的 Activity、10 个原生库、入口、NPU 脚本和 Manifest 完全相同。最终交付目录根部是普通注意力版。512 与高清计时都标明了所用配置。可在两份 APK 上分别复现两个高清预设。三组原有 NPU 文件均通过最终核验。分段门禁另用删减单块及模拟 CPU 后端的日志作负例，两个负例均被拒收，见 gate.log。

## 复现

从仓库根目录使用 PowerShell 7 和带 NumPy、Pillow 的 Python 3.11 或更新版。命令只面向本机的 `onyx` 和独立测试包，保留 Stage D 的 APK、密钥及本地模型目录。已有的 Stage D 包是安装基础。工具按预先下载的六个小包及两份源码压缩包校验 SHA-256，重建过程无需联网。

```powershell
$s=$env:ANDROID_SERIAL
$m='D:\CodeWork\Models\HexAnima'
$j='C:\Program Files\Eclipse Adoptium\jdk-17.0.16.8-hotspot'
$e='work/sm8735/stage-e'
$remote='/data/local/tmp/hexanima-sm8735/stage-e'
$env:PYTHONUTF8='1'
$env:PYTHONPATH=(Resolve-Path work/sm8735/stage-b/winpy).Path
.\tools\sm8735\build_stage_e.ps1 -Serial $s -Driver vulkan -Prepare
.\tools\sm8735\build_stage_e.ps1 -Serial $s -Driver opencl
python tools/sm8735/stage_gpu.py $s $m
.\tools\sm8735\verify_stage_e_packs.ps1 -Serial $s
.\tools\sm8735\run_stage_e.ps1 -Serial $s -Width 512
.\tools\sm8735\run_stage_e.ps1 -Serial $s -Width 768 -HdAttention flash
.\tools\sm8735\run_stage_e.ps1 -Serial $s -Width 768 -HdAttention regular
.\tools\sm8735\run_stage_d.ps1 -Serial $s -Stage d3
```

可选的离线对照需要宿主和手机各暂存约 4.18 GB，脚本以独占创建模式写新文件。保留同名对照文件时可核对上文哈希后复用它。运行时路径不加载此文件。测试后已删除两端的临时离线权重。

```powershell
python tools/sm8735/fuse_gpu_reference.py $m "$e/anima-v5-control.safetensors"
adb.exe -s $s push "$e/anima-v5-control.safetensors" "$remote/"
adb.exe -s $s shell "sha256sum $remote/anima-v5-control.safetensors"
.\tools\sm8735\run_stage_e.ps1 -Serial $s -OfflineReference
```

分别执行原生库整理、APK 构建校验和测试包安装。安装前核实签名、包名与原生库输出。构建脚本不会调用 ADB 安装。

```powershell
.\tools\sm8735\package_stage_e.ps1 -Serial $s
.\tools\sm8735\build_stage_c.ps1 -Stage e -Jdk $j
adb.exe -s $s install --streaming -r "$e/HexAnima-SM8735.apk"
.\tools\sm8735\test_stage_c_app.ps1 -Serial $s -Stage e -GpuWidth 512
.\tools\sm8735\test_stage_c_app.ps1 -Serial $s -Stage e -GpuWidth 768
.\tools\sm8735\test_stage_c_app.ps1 -Serial $s -Stage e
.\tools\sm8735\verify_stage_e_packs.ps1 -Serial $s
```

App 测试使用 `run-as` 在沙箱中放置一次性预设标记，启动 Activity 的同一条界面执行路径。两种 GPU 尺寸通过 `-GpuWidth` 指定。子进程继承普通 App UID，外部只读观察器采集进程信息。每轮生成新的目录。下面的名称对应本次记录，新一轮需使用各脚本打印的实际目录。

```powershell
python tools/sm8735/check_stage_e.py $m "$e/gpu-opencl-512-b8d50d8d" "$e/gpu-opencl-768-eee2c426" "$e/gpu-512-app-run-1797062195053" "$e/gpu-768-app-run-1797062486753" "$e/gpu-reg-768-0b8298e5" "$e/gpu-768-app-run-1797063833297" --offline "$e/gpu-fused-512-5e8b22ad"
python tools/sm8735/check_stage_c.py work/sm8735/stage-d/d3-cli-1a25b513 "$e/npu-app-run-1797062403960" "$e/npu-app-run-1797064217516" --ref work/sm8735/stage-d/d3
```

原始证据保留在 `work/sm8735/stage-e`。查看 `key.log`、`metrics.json` 和 `SM8735-Stage-E-evidence.zip`。GPU 每轮的 `args.txt` 以一行一个参数记录绝对路径和完整命令。CLI 首轮使用同目录实验脚本，之后将通过验证的参数整理到 `phone/anima_gpu.sh`，独立 App 直接走发布的 shell 路由。证据 ZIP 只收集脚本白名单内的日志、统计、原图与说明，含 `SHA256SUMS`。截图见证据包的 app-ui.png。安装包另存，SDK、签名材料和模型不进入证据包或 git。
