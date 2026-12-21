# 395 首次配置 · WSL2 ROCm

本页只准备 d1 的运行环境。DeskDive、键鼠、录音和 SSH 仍然留在 Windows。已经有能在 WSL 识别 8060S 的 HIP 版 `llama-server`，可以直接跳到第 3 步的检查命令，使用 `--server /实际路径/llama-server`。

## 1 · Windows 宿主机

安装适用于 395 的 AMD Windows 显卡驱动。AMD 的 [ROCDXG 兼容列表](https://github.com/ROCm/librocdxg#-wsl-compatibility-matrix) 包含 Ryzen AI Max+ 395。WSL 使用 Windows 驱动，通过 `/dev/dxg` 访问 GPU，WSL 内无需安装 Linux 显卡内核驱动或 DKMS。

在 Windows PowerShell 核对发行版名称及 VERSION 列。没有发行版时，按 [Microsoft WSL 安装说明](https://learn.microsoft.com/windows/wsl/install) 在管理员 PowerShell 执行 `wsl.exe --install -d Ubuntu-24.04`，按提示重启并完成首次 Linux 用户设置。已有 WSL2 Ubuntu 24.04 可复用，实际名称可能是 `Ubuntu`。

```powershell
wsl.exe --list --verbose
wsl.exe --distribution Ubuntu-24.04 --exec uname -r
wsl.exe --distribution Ubuntu-24.04 --exec ls -l /dev/dxg
```

下文统一以 `Ubuntu-24.04` 为例。若使用其他名称，请同步修改 `--distribution` 并在 Windows 的 `desk395.py d1` 命令末尾添加 `--distro 实际名称`。发行版必须运行于 WSL2。

## 2 · Ubuntu 24.04 x86_64 的 ROCm 开发包

先用 **ROCm 10.1.0** 作为实验基线。AMD 在 [10.1 发行说明](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html) 中说明 TheRock 内置了 ROCDXG，WSL2 属技术预览。[10.2 安装说明](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html) 记录了 Ryzen APU 上 llama.cpp 可能出现非法内存访问的问题。已有稳定环境可先试用，无需强制降级。

在 Windows 项目目录执行 `wsl.exe --distribution Ubuntu-24.04`，进入 **WSL Bash**。请先核实 `pwd` 是包含 `desk395.py` 的项目目录。

```bash
cat /etc/os-release
uname -m
python3 --version
test -e /dev/dxg && echo "WSL GPU bridge present"
sudo apt update
sudo apt install ca-certificates wget gpg git build-essential cmake libssl-dev python3
```

已配置 AMD 的 Ubuntu 24.04 stable 软件源时跳过下一段。新环境使用 [AMD 10.1 安装指南](https://rocm.docs.amd.com/en/docs-10.1.0/install/rocm.html) 中对应 Ubuntu 24.04 的 APT 源。下面的命令只适用于这个发行版。

```bash
(
  set -euo pipefail
  . /etc/os-release
  [[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(uname -m)" == x86_64 && -e /dev/dxg ]] || exit 1
  key=/etc/apt/keyrings/amdrocm.gpg
  source_file=/etc/apt/sources.list.d/amdrocm-stable.sources
  if [[ -e "$key" || -e "$source_file" ]]; then
    echo "Existing AMD setup found. Check the repository and key before proceeding." >&2
    exit 1
  fi
  sudo install -d -m 0755 /etc/apt/keyrings
  wget -qO- https://stable.repo.amd.com/rocm/gpg/packages.gpg | gpg --dearmor | sudo tee "$key" >/dev/null
  sudo tee "$source_file" >/dev/null <<'EOF'
Types: deb
URIs: https://stable.repo.amd.com/rocm/core/packages/ubuntu2404/
Suites: stable
Components: main
Architectures: amd64
Signed-By: /etc/apt/keyrings/amdrocm.gpg
EOF
  sudo apt update
)
```

使用开发包以获得编译器、头文件和 CMake 配置。若 APT 显示没有候选版本，先核对 AMD 软件源和版本，避免在同一发行版里混装多个 ROCm 版本。

```bash
apt-cache policy amdrocm-core-dev10.1-gfx1151
sudo apt install amdrocm-core-dev10.1-gfx1151
hipconfig -R
rocminfo | grep -Ei 'gfx1151|8060S'
```

若找不到工具，先重新进入发行版。也可以用 `dpkg-query -S '*/bin/hipconfig' '*/bin/rocminfo'` 查出安装目录，将相应的 bin 目录加入 WSL 的 PATH。Windows 通过 `wsl.exe --exec` 启动的是非交互进程，不能依赖交互式 Bash 的别名或临时导出的变量。

## 3 · 在 WSL 中构建，回到 Windows 启动

在项目根目录的 WSL Bash 中运行下列命令。脚本使用 [llama.cpp b13562](https://github.com/ggml-org/llama.cpp/releases/tag/b13562) 并校验 Git 提交，按 [HIP 构建参数](https://github.com/ggml-org/llama.cpp/blob/b13562/docs/build.md#hip) 编译 gfx1151 版本。它只写入当前 Linux 用户的 `~/.local/share/skydive-rocm/`，不修改全局 PATH。可用 `JOBS=2 bash scripts/build-hip.sh gfx1151` 降低并行度。

```bash
bash scripts/build-hip.sh gfx1151
```

构建成功后回到 Windows PowerShell，执行以下两条命令。启动器优先使用上述构建，其次搜索 Linux PATH。`--server` 指定的可执行文件优先级最高。

```powershell
py -3 desk395.py d1 --check
py -3 desk395.py d1
```

确认列表里有 `ROCm0` 或 `HIP0` 等设备，名称与 8060S 相符。若有多张卡，用 `--device ROCm0` 指定实际设备名。预检不会下载模型或启动 HTTP 服务。推理时还应检查日志中的 offload 和 mmproj。仅枚举设备无法确认模型已使用 GPU。

第一次启动默认下载 [LiquidAI d1-2B-GGUF Q8_0](https://huggingface.co/LiquidAI/d1-2B-GGUF)，使用 `-b 8192 -ub 8192`。已有权重时，`--model` 和 `--mmproj` 需要成对指定。在 WSL 模式请使用 Linux 路径，在 Vulkan 模式请使用 Windows 路径。下列命令可在两次实验间复用同一份模型，启动前确认上一次已结束。

```powershell
# Windows D:\models 位于 WSL 的 /mnt/d/models（默认挂载）
py -3 desk395.py d1 --model /mnt/d/models/d1-2B-Q8_0.gguf --mmproj /mnt/d/models/mmproj-d1-2B-F16.gguf
```

```powershell
# 可选对照，先在前一个终端按 Ctrl+C
py -3 desk395.py d1 --backend vulkan --model D:\models\d1-2B-Q8_0.gguf --mmproj D:\models\mmproj-d1-2B-F16.gguf
```

## 4 · 分层排查

在另一个 **Windows PowerShell** 中执行。第一个命令从 Windows 检查服务，第二个命令从 WSL 内部检查同一服务，仅适用于正在运行的 WSL 后端。

```powershell
Invoke-RestMethod http://127.0.0.1:18202/health
wsl.exe --distribution Ubuntu-24.04 --exec wget -qO- http://127.0.0.1:18202/health
py -3 desk395.py probe-d1 --warmup --rounds 3 --save wsl-rocm
```

| 现象 | 检查方法 |
| --- | --- |
| Windows 报发行版不存在 | 用 `wsl.exe --list --verbose` 找到实际名称，例如 `py -3 desk395.py d1 --distro Ubuntu --check` |
| 缺少 `/dev/dxg` | 检查 WSL2 版本与 Windows 显卡驱动。必要时先用 README 的 Vulkan 方案 |
| 仅列出 CPU 或 Vulkan | 检查 HIP 版可执行文件的完整路径、ROCm 动态库及目标架构。核显用 gfx1151，远端 W7900 用 gfx1100 |
| Linux 成功但 Windows 不通 | 检查端口冲突和 [WSL 网络设置](https://learn.microsoft.com/windows/wsl/wsl-config)。默认 NAT 模式下 `localhostForwarding` 默认开启。保持服务绑定在 `127.0.0.1` |
| 两端都不通 | 检查启动日志、权重下载、端口占用、内存和运行时错误。等待模型加载完成再测 |
| `/health` 正常但文本请求失败 | 检查 `/v1/systemone`、d1 权重及 llama.cpp 版本。LiquidAI 标注最低版本 b13377 |
| 文本能跑但双图失败 | 确认 d1 配套视觉投影文件已加载，未混用 Qwen4 的 mmproj。检查批次大小、显存和 WSL 内存限制 |

本机测试不截屏、不录音。比对时保持模型、mmproj、测试轮数与电源模式一致，先看命中数，再比较 command 和 effect 的中位耗时。通过后按 [主文档](../README.md) 连接 W7900。
