# skydive-rocm · 本地桌面助手实验

默认分支 `rdna3.5` 面向 Ryzen AI Max+ 395 的 Radeon 8060S 核显。远端推理使用 Radeon PRO W7900（RDNA 3，gfx1100）。

在 Ryzen AI Max+ 395 上通过中文语音控制 Windows 桌面，用自己的 8 × Radeon PRO W7900 服务器做视觉推理。这个独立实验使用 DeskDive v0.4.1，目标是验证屏幕定位、键鼠操作、人工接管和中途改口。它与 OpenAI 的 Skydive 客户端相互独立。

**当前进度**　离线单元测试已通过。目标机器上的双模型联调、语音打断和操作延迟尚待实测。优先用一张 W7900 跑通单用户场景，395 直接连接 Qwen4，不引入语义路由服务。

## 换电脑后从这里开始

在 395 的 Windows 11 PowerShell 上使用自己的 GitHub 账号登录 GitHub CLI，已登录时跳过第一条。仓库为私有，令牌保留在本机凭据管理器中即可。两端都需要 Python 3.11 或更高版本，脚本仅依赖标准库。

```powershell
gh auth login --hostname github.com --web
gh repo clone zihaomu/skydive-rocm
Set-Location -LiteralPath .\skydive-rocm
git branch --show-current
py -3 -B -m unittest -v test_desk395
py -3 desk395.py config --voice
```

1. 核对 [语音模式配置示例](examples/desk395.voice.toml)。脚本运行时临时生成配置，修改默认值请编辑 [desk395.py](desk395.py) 中的 `config()`。示例不包含密钥。
2. 按下方准备步骤配置两台机器。Linux 服务器建议使用 Ubuntu 24.04 和与该系统匹配的 ROCm。先在 Windows 确认 SSH 主机指纹，设好别名 `w7900`。服务器只需要启动脚本，可以从 Windows 复制到自己新建的目录，无需在服务器上登录 GitHub。
3. 按顺序启动服务器 Qwen4、395 上的 d1、可选的 Whisper。运行 `probe`、`doctor`，最后到 [离线练习页](practice.html) 试用逐步确认模式。练习页请从本地磁盘打开。

首次复制到服务器时可在 PowerShell 中执行以下命令。如果服务器已有同名目录，请先检查其内容，避免覆盖已有脚本。

```powershell
ssh w7900 "python3 --version && mkdir -m 700 ~/skydive-rocm"
if ($LASTEXITCODE -eq 0) { scp .\desk395.py w7900:skydive-rocm/desk395.py }
```

## 分工

| 位置 | 组件 | 工作 |
| --- | --- | --- |
| 395 | DeskDive | 截图、执行、确认、键鼠接管、语音起始检测 |
| 395 | whisper.cpp 多语种 small | 本地中文转写。启动时可选 |
| 395 | LiquidAI d1-2B Q8_0 | 模糊语音指令判断，操作系统无法确认时辅助对比前后画面 |
| W7900 一张卡 | Qwen4-35B-A3B UD-Q4_K_M | 接收截图和指令，返回下一步工具调用 |

本包先走单用户、单屏和单卡。默认只预演。开启逐步确认后，观察并批准每次动作。语音模式只有语音输入，回复以文字和屏幕反馈为主。尚未实现连续桌面视频和双向音频流，也没有自动恢复被打断任务的保证。

## 准备

- 两台机器分别安装近期 [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) 的 `llama-server`，并加入 PATH。Linux 端需要含 Qwen4 多模态支持的 HIP 版本，W7900 的目标为 gfx1100。Windows 端建议先试 Vulkan 版本，d1 需要支持 SystemOne 的 b13377 或更新版本。用 `llama-server --list-devices` 和加载日志确认真实的 GPU 分配。仅有可执行文件并不能证明已启用加速。
- Windows 安装 [DeskDive 0.4.1](https://github.com/lymvista/DeskDive/releases/tag/v0.4.1) 并加入 PATH。上游 Windows 版本尚未签名，按发布页核对 SHA256SUMS。关闭已运行的 DeskDive 进程。建议先用单屏 1920×1080，100% 缩放。
- Windows 的 OpenSSH 客户端需已能使用密钥登录服务器，且已经核验主机指纹。下文用 `w7900` 代表已配置的 SSH 别名，可替换为实际别名或 `user@host`。SSH 登录用户应当与启动 Qwen4 的用户一致。
- 两台机器各放一份 `desk395.py`。在文件所在目录执行命令。仓库不含权重或可执行程序。模型服务首次启动通过 Hugging Face 拉取权重，隔离网络可事先准备文件。推理时只连接这两台机器上的指定模型服务。

## 启动

### Linux 服务器

在服务器的 `~/skydive-rocm` 目录中运行。

```bash
python3 desk395.py qwen --gpu 0
```

保持进程运行。脚本设置 HIP_VISIBLE_DEVICES，启用 Jinja，关闭长推理，单槽、16K 上下文，监听 127.0.0.1 的 18240 端口。密钥首次生成在服务器的 `~/.local/share/desk395/qwen.key`，文件只允许当前用户访问。无需公开模型端口。换卡时先关闭已有的此服务。

[主模型](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M) 两个分片合计约 35.2 GB，另需[视觉投影文件](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main)，F16 约 0.9 GB。文件体积不等于运行显存，留出缓存与计算空间。启动日志应显示已载入视觉模块。若自动下载、量化选择或投影文件识别失败，将两个分片放在同一目录并明确指定第一个分片和投影文件。

```bash
python3 desk395.py qwen --gpu 0 --model /models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mmproj /models/mmproj-F16.gguf
```

### Windows 终端一

```powershell
py -3 desk395.py d1
```

[d1-2B Q8_0](https://huggingface.co/LiquidAI/d1-2B-GGUF) 监听 127.0.0.1 的 18202 端口，使用 `/v1/systemone`。也可以用 `--model` 与 `--mmproj` 指定一对本地 d1 模型和投影文件。两个模型的视觉文件不能混用。脚本设置 `-b 8192 -ub 8192`，优先检查双图输入。若 Vulkan 报不支持的算子，可先用 CPU 版 llama-server 单独验证 d1 协议，记录实际后端。

### Windows 终端二，可选中文语音

从 [whisper.cpp](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.6) 获取含 whisper-server 的构建，并下载[多语种 ggml-small.bin](https://huggingface.co/ggerganov/whisper.cpp/tree/main)。将模型文件放在当前目录。

```powershell
whisper-server -m .\ggml-small.bin --host 127.0.0.1 --port 18100 --inference-path /v1/audio/transcriptions --language zh --no-gpu
```

允许桌面应用使用麦克风。先用 CPU 转写以便单独衡量 d1 在核显上的耗时。没有语音需求时跳过这一步，并去掉后续的 `--voice`。

### Windows 终端三

```powershell
py -3 desk395.py config --voice
py -3 desk395.py probe w7900 --rounds 3 --voice
py -3 desk395.py doctor w7900 --voice
py -3 desk395.py run w7900 --voice
```

- `config` 只输出 TOML。d1 必须显式写 `protocol = "systemone"`。在 v0.4.1 使用同一 llama.cpp 提供者作为 decide 和 verify，先走本地判定和系统验证，只有需要时才补充模型判断。[协议选择与验证策略](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/models/catalog.rs)和[语音判断逻辑](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/models/decider/composite.rs)可用于排查。
- `probe` 全程不截图、不录音、不执行点击。每轮 d1 测两句中文和两组前后画面。Qwen4 测四个位置的蓝色目标，要求流式返回一次 click，坐标按屏幕宽高分别归一化至 0 到 1。任一分项失误退出码为 2。d1 的 0.5 分界只用于此测试。语音仅检查服务健康。单项耗时含传输和读取完整响应，不代表声控打断耗时。先预热再重复测试。
- `doctor` 用临时配置检查 DeskDive。查看两个模型服务日志，确认响应的模型及协议正确。若 Qwen4 输出思考文本、没有工具调用或看不到图片，先检查模型模板、量化分片、mmproj 和 llama.cpp 版本。若 d1 返回 404 或类型错误，检查 `/v1/systemone` 及 `answers.*.noul`。
- `run` 默认预演。即使预演，当前屏幕和指令也会通过 SSH 发往你的 W7900 主机。原始语音交本机 Whisper，转录后的指令可能发往 W7900。测试前关闭敏感窗口。SSH 隧道跟随每次命令开启、关闭。会话中如需人工接管，按一次 Esc 暂停，快速连按两次 Esc 终止。已送入系统的点击无法靠中断撤回。

## 三项真机验收

确认预演与两个后端的日志无误后，用浏览器打开本包的 `practice.html`。页面只更新本地状态，无真实发送能力。执行下列命令开始逐步确认模式，不要批准任何超出练习页的动作。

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
| 真机双模型 | 预热后连续三轮，d1 与 Qwen4 各 12 次判断或定位 | 待测 |
| 语音打断 | 开口到旧操作暂停，小于 150 ms | 待测 |
| 首个动作 | 说完到首次动作建议，小于 1.5 秒 | 待测 |
| 简单任务 | 记录尝试数、成功数，目标成功率超过 90% | 待测 |

延迟和成功率是实验目标。模拟测试无法证明真机达到这些目标。建议同时记录两端操作系统、驱动、推理引擎版本以及模型量化版本。

## 离线测试

执行 `py -3 -B -m unittest -v test_desk395` 可复跑离线单元测试。它们使用模拟响应，检查脚本逻辑。未在 395、W7900 和实际 DeskDive 进程上完成端到端测试。
