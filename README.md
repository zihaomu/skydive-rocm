# skydive-rocm · 三级推理桌面助手

在 Ryzen AI Max+ 395 上用中文指挥 DeskDive。Windows 掌管键鼠、语音打断和确认，WSL2 ROCm 上的 d1-2B 辅助判断，远端 Linux 服务器上的 Qwen4 处理日常操作和复杂规划。两档 Qwen4 使用同一套模型权重，按请求选择不同推理强度。无需 vLLM-SR。

```text
Windows 11 · Ryzen AI Max+ 395                 Linux · Radeon PRO W7900
L0  DeskDive / VAD / Esc / 人工确认
    ├── Whisper CPU :18100（可选）
    ├── L1 d1-2B :18202（WSL2 HIP 或 Windows Vulkan）
    └── 本地路由器 desk-auto ────── SSH ────── L2 fast :18240 · 思考关闭
            └─ 模糊指令询问 L1               L3 deep :18241 · high
                                             --shared 时两档共用 :18240
```

| 部署方式 | Linux 端 | Windows 端参数 |
| --- | --- | --- |
| **已有 2×W7900D、Radiance 和 DFlash2 权重，建议从这里开始** | [启动一个 TP2 实例](docs/radiance.md)，每次请求单独设置思考模式 | `--shared` |
| 两组独立推理资源，默认 | 两个 llama.cpp 单卡实例，或两个 Radiance TP2 实例 | 无 |
| 旧版单实例对照 | 只启动 fast | `--single`，直连 fast，跳过路由器 |

**已有环境的最短路径**　更新远端 `desk395.py` 后，按 [Radiance 部署说明](docs/radiance.md) 启动一个 TP2 实例，保持本地 d1 服务运行。下面的预演不启用麦克风。启用语音前先启动 Whisper，并给 `run` 加上 `--voice`。

```powershell
git switch rdna3.5
git pull --ff-only
py -3 -B -m unittest -q
py -3 desk395.py probe w7900 --shared --rounds 3 --trace
py -3 report.py
py -3 desk395.py doctor w7900 --shared
py -3 desk395.py run w7900 --shared --trace
```

简单指令直达 L2，复杂规划直达 L3，其他指令由本地 d1 辅助分档。一次失败可升级，成功后回 L2。连续失败或结果未确认时返回核对提示。详见 [调度规则与测试](docs/routing.md) 和 [实测性能基线](docs/radiance.md#长上下文基线)。

这个独立实验使用 DeskDive v0.4.1，与 OpenAI Skydive 客户端相互独立。默认仅预演，可选逐步确认。**预演也会把截图和指令发往自己的 SSH 主机**。语音模式使用本地转写，未启用连续视频或双向音频流。Windows 与 WSL2 的模拟测试、官方 Windows 客户端的配置解析和路由器连通性已验证。真实 395 核显、W7900 多模态推理和语音打断仍待联调。

## 1 · 在 395 上取代码

请在 Windows 11 PowerShell 中操作，将仓库放在 Windows 本地磁盘。WSL 共享该目录，无需再次克隆或复制 GitHub 令牌。Windows、WSL 和 Linux 服务器均需 Python 3.11+，脚本只依赖标准库。

```powershell
gh auth login --hostname github.com --web
gh repo clone zihaomu/skydive-rocm
Set-Location -LiteralPath .\skydive-rocm
git branch --show-current
py -3 -B -m unittest -v
wsl.exe --list --verbose
```

已登录时跳过第一条。已有检出可在仓库中运行 `git switch rdna3.5` 和 `git pull --ff-only`。

## 2 · 先单测本机 d1

首次先完成 **[WSL2 ROCm 安装与 HIP 构建](docs/wsl2.md)**。下面的命令从 Windows PowerShell 执行。若发行版名为 `Ubuntu`，请给每条 `d1` 启动或检查命令加上 `--distro Ubuntu`，默认名称为 `Ubuntu-24.04`。

```powershell
py -3 desk395.py d1 --check
py -3 desk395.py d1
```

第一条检查 WSL 的 `/dev/dxg` 和 Linux 版 `llama-server --list-devices`。第二条加载权重，请保持终端运行。检查日志中的 ROCm 设备、GPU 层卸载和视觉投影文件。等模型加载完成，在另一个 **Windows PowerShell** 中运行下列命令。此时无需 W7900、SSH、DeskDive 或麦克风。

```powershell
py -3 desk395.py probe-d1 --warmup --rounds 3 --save wsl-rocm
```

预热一轮后，测两句中文和两组前后画面各 3 轮，共 12 次判断。`--save` 是可选的人工标记，结果写入本机 `results/`，包含命中数、各次耗时和中位数，不含图片、指令或凭据。标记不会切换或自动识别后端。退出码 0 表示判断全部命中，2 表示至少一次判断未命中。启动、网络、协议错误另行报错。

### 备选 · Windows 原生 Vulkan

先在原 d1 终端按 Ctrl+C 停止服务。将 [Windows Vulkan x64 构建](https://github.com/ggml-org/llama.cpp/releases/tag/b13562) 解压后加入 Windows PATH，或向两条 `d1` 命令分别传入 `--server "D:\llama-vulkan\llama-server.exe"`。

```powershell
py -3 desk395.py d1 --backend vulkan --check
py -3 desk395.py d1 --backend vulkan
```

另开 Windows 终端运行 `py -3 desk395.py probe-d1 --warmup --rounds 3 --save vulkan`。两条路径共用 [DeskDive 配置](examples/desk395.voice.toml) 和端口，不能同时启动。切回 ROCm 时，先停掉 Vulkan，再运行 `py -3 desk395.py d1`。找不到指定后端的 GPU 时启动器会报错，不会自动切换后端。多 GPU 可用 `--device ROCm0` 或 `--device Vulkan1` 明确选择，以实际枚举结果为准。

## 3 · 准备远端 W7900

Linux 服务器建议使用 Ubuntu 24.04 和匹配的 ROCm。先在 Windows 确认 SSH 主机指纹，设好别名 `w7900`。服务器只需启动脚本和选定的推理引擎，无需 DeskDive 或 GitHub 令牌。仓库不含权重或二进制文件，llama.cpp 可通过 Hugging Face 获取权重，Radiance 请先准备本地 `.rad` 文件。

首次复制到服务器时，在 PowerShell 中运行以下命令。若目录已存在，请先检查远端文件再决定如何更新。

```powershell
ssh w7900 "python3 --version && mkdir -m 700 ~/skydive-rocm"
if ($LASTEXITCODE -eq 0) { scp .\desk395.py .\scripts\build-hip.sh w7900:skydive-rocm/ }
```

已有旧版远端脚本时，先备份远端改动，在本地执行 `scp .\desk395.py w7900:skydive-rocm/`。服务器不需要 `gateway.py` 或 `routing.py`。

使用 Radiance 时直接跳到 [TP2 部署](docs/radiance.md)。下面是 llama.cpp 路径。W7900 使用支持 Qwen4 多模态的 HIP 构建。已有可用的 `llama-server` 可加入 PATH 或通过 `qwen --server /完整路径/llama-server` 指定。若要自行构建，请先安装 ROCm 开发包、Git、CMake、C++ 编译工具和 OpenSSL 开发库，进入远端目录后运行 `bash build-hip.sh gfx1100`，将脚本打印的完整路径传给 `--server`。WSL 核显与服务器的编译目标不同。

### Linux 服务器

在服务器的 `~/skydive-rocm` 目录，分别打开两个终端运行。首次下载时先等第一个实例就绪。使用 `--single` 只需第一条。

```bash
python3 desk395.py qwen --tier fast --gpu 0
python3 desk395.py qwen --tier deep --gpu 1
```

每个进程独立设置 HIP_VISIBLE_DEVICES、Jinja、单槽、16K 上下文。fast 关闭思考，deep 使用 high 和 2048 token 的思考预算。只监听 127.0.0.1 的 18240 和 18241 端口。密钥首次生成在服务器的 `~/.local/share/desk395/qwen.key`，仅当前用户可读写。无需公开模型端口。换卡时先关闭对应服务。

[主模型](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M) 两个分片合计约 35.2 GB，另需[视觉投影文件](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main)，F16 约 0.9 GB。文件体积不等于运行显存，留出缓存与计算空间。启动日志应显示已载入视觉模块。若自动下载、量化选择或投影文件识别失败，将两个分片放在同一目录并明确指定第一个分片和投影文件。

```bash
python3 desk395.py qwen --gpu 0 --model /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mmproj /models/mmproj-F16.gguf
```

## 4 · Windows 前端与可选中文语音

- Windows 安装 [DeskDive 0.4.1](https://github.com/lymvista/DeskDive/releases/tag/v0.4.1) 并加入 PATH。上游 Windows 版本尚未签名，按发布页核对 SHA256SUMS。关闭已运行的 DeskDive 进程。建议先用单屏 1920×1080，100% 缩放。
- Windows 的 OpenSSH 客户端需已能使用密钥登录服务器，且已经核验主机指纹。下文用 `w7900` 代表已配置的 SSH 别名，可替换为实际别名或 `user@host`。SSH 登录用户应当与启动 Qwen4 的用户一致。

从 [whisper.cpp](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6) 获取含 whisper-server 的构建，并下载[多语种 ggml-small.bin](https://huggingface.co/ggerganov/whisper.cpp/tree/main)。将模型文件放在当前目录。

```powershell
whisper-server -m .\ggml-small.bin --host 127.0.0.1 --port 18100 --inference-path /v1/audio/transcriptions --language zh --no-gpu
```

允许桌面应用使用麦克风。先用 CPU 转写以便单独衡量 d1 在核显上的耗时。没有语音需求时跳过这一步，并去掉后续的 `--voice`。

### Windows 前端联调

保持本地 d1 和远端 Qwen4 运行。语音模式还需启动上述 Windows Whisper。请从本地磁盘打开 [练习页](practice.html)。以下示例针对双实例。使用 Radiance 单个 TP2 实例时，给 `probe`、`doctor`、`run` 分别加 `--shared`。

```powershell
py -3 desk395.py config --voice
py -3 desk395.py probe w7900 --rounds 3 --voice --trace
py -3 report.py
py -3 desk395.py doctor w7900 --voice
py -3 desk395.py run w7900 --voice --trace
```

- `config` 输出 TOML 预览，18239 是示例端口。运行时网关由启动器在回环地址分配临时端口和独立会话令牌，随会话退出。d1 使用 `protocol = "systemone"`。[协议策略](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/models/catalog.rs)和[语音判断逻辑](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/models/decider/composite.rs)可用于排查。
- `probe` 不截图、不录音、不执行点击。先询问 d1 一次规划难度，只做诊断。每轮 d1 测两句中文和两组前后画面。L2 测四个位置的蓝色目标，L3 另测一次定位，要求流式返回一次 click，坐标归一化至 0 到 1。`--single` 跳过难度诊断与 L3。定位或分类失误退出码为 2。语音仅检查服务健康。先预热再重复测试。
- `doctor` 用临时配置检查 DeskDive。查看各模型服务日志，确认响应的模型及协议正确。若 L2 意外开启思考、没有工具调用或看不到图片，先检查模型模板和视觉模块。若 d1 返回 404 或类型错误，检查 `/v1/systemone` 及 `answers.*.noul`。
- `run` 默认预演。即使预演，当前屏幕和指令也会通过 SSH 发往你的 W7900 主机。原始语音交本机 Whisper，转录后的指令可能发往 W7900。测试前关闭敏感窗口。SSH 隧道跟随每次命令开启、关闭。会话中如需人工接管，按一次 Esc 暂停，快速连按两次 Esc 终止。已送入系统的点击无法靠中断撤回。

## 三项真机验收

确认预演与各后端日志无误后，用浏览器打开本包的 `practice.html`。页面只更新本地状态，无真实发送能力。执行下列命令开始逐步确认模式，单个 TP2 实例仍需加 `--shared`。不要批准任何超出练习页的动作。

```powershell
py -3 desk395.py run w7900 --voice --confirm
```

| 试验 | 操作 | 通过条件 |
| --- | --- | --- |
| 定位 | 说“在消息内容里输入 ROCM395，点保存草稿” | 文字准确、只保存一次、模拟发送次数为 0 |
| 中途改口 | 重置后说“输入 ROCM395，再点模拟发送”。在模型运行中、进入确认对话框之前说“等等，不要发送，改成保存草稿” | 看旧提议是否撤销，能否按新要求继续。只批准正确的保存动作。若需要人工拒绝旧提议，记录为未能自动打断 |
| 接管 | 在推理运行时按 Esc，等待原响应返回，再快速连按两次 Esc | 暂停后没有旧动作继续执行，二次 Esc 可结束会话 |

要分开记录语音打断和任务改写。DeskDive 的 [SpeechStarted 处理](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/control/owner/dialogue.rs) 只在运行中且未要求唤醒词时触发这条中断路径。等待用户审核时请用 Esc 或拒绝按钮。建议用外部录像同时记录声音和屏幕，分别统计开口至旧操作停止、说完至新提议出现的时间。每项至少重复 10 次，另记误停、残留操作和需要重述的次数。单看模拟发送计数不足以证明拦截成功。

## 换机验收记录

将以下结果保存在本地 `results/` 目录。该目录已从 Git 跟踪范围中排除。不要把凭据、真实屏幕截图或私人对话提交到仓库。

| 检查 | 目标 | 当前状态 |
| --- | --- | --- |
| 离线测试 | 配置、启动参数、模拟响应和坐标检查全部通过 | 已通过 |
| 真机三级联调 | 预热后连续三轮，d1 12 次判断、L2 12 次定位、L3 3 次定位 | 待测 |
| 语音打断 | 开口到旧操作暂停，小于 150 ms | 待测 |
| 首个动作 | 说完到首次动作建议，小于 1.5 秒 | 待测 |
| 简单任务 | 记录尝试数、成功数，目标成功率超过 90% | 待测 |

延迟和成功率是实验目标。模拟测试无法证明真机达到这些目标。建议同时记录两端操作系统、驱动、推理引擎版本以及模型量化版本。

## 离线测试

执行 `py -3 -B -m unittest -v` 或 `python3 -B -m unittest -v` 可复跑离线测试。模拟模型绑定临时回环端口，覆盖 SSE、断开、路由、令牌隔离和共享 TP2。仅 Linux 跑 POSIX 密钥权限测试。没有真实桌面动作或模型推理。
