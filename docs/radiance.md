# Radiance 2.11.0 · TP2 接入和对照实验

第一轮建议用一组 2×W7900D 共享 Qwen4 服务。Windows 端保留 L1 本地 d1，L2 和 L3 通过同一个服务的请求参数分别选择关闭思考和 high。两个请求可能排队，适合验证同一权重下的分档行为。有第二组卡时再做独立实例对照。

## Linux 服务器

需要 Python 3.11+、已安装的 [Radiance v2.11.0](https://codeberg.org/StillDeadcode/radiance/commit/127f164786e107d2c93c7021d9711db1c06a4a43) 和包含视觉编码器与 DFlash2 草稿模型的本地 Qwen4-35B-A3B `.rad` 文件。保留实际测得性能的权重版本。仅有文本权重时，先按 [Qwen4 构建说明](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.11.0/docs/QWEN4-35B.md) 核对视觉模块。启动器只检查文件和后缀，无法根据文件名判断其内部结构。

首次部署参照 [主文档第 3 节](../README.md#3--准备远端-w7900) 配好 SSH 并复制最新版 `desk395.py`。先确认 GPU 和回环端口空闲，避免与已有推理进程争用资源。以下路径替换为自己的文件。已有服务继续保留，切换前先核对配置。

```bash
cd ~/skydive-rocm
MODEL=/models/qwen4-35b-a3b-vision-dflash2.rad
python3 desk395.py qwen --engine radiance --tier fast --gpu 0 --model "$MODEL" --check
python3 desk395.py qwen --engine radiance --tier fast --gpu 0 --model "$MODEL"
```

- `--check` 调用 Radiance 的 YAML 检查，随后退出。第二条才加载模型。可用 `--server /path/to/radiance` 指定二进制文件。
- `--gpu 0` 给子进程设置 `HIP_VISIBLE_DEVICES=0,1`，每组固定使用相邻两张卡。核实启动日志中的物理卡映射、TP2、DFlash2、草稿深度和视觉能力。已有的 ROCR 设备掩码可能影响编号。
- 配置使用 `tp: 2`、`kv-cache-dtype: i4r`、`num-speculative-tokens: 3`、`max-num-seqs: 2`、`checkpoint-slots: 32`，high 思考上限 2048。前三项按用户实测条件设置，其他参数是本实验的起点。默认总上下文 16384。可选 `--context 32768` 等。复测 131072 输入还需要为输出、模板和工具保留空间，可用 `--context 147456`，先检查显存余量。这些设置参考 [官方配置指南](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.11.0/docs/GUIDE.md)。
- 监听 `127.0.0.1:18240`，模型别名 `desk-qwen4`。通过临时 YAML 的 `api-key-env` 引用进程环境变量，凭据保存在远端用户专属的 `~/.local/share/desk395/qwen.key`。网关通过 SSH 读取，禁止把密钥写进仓库、命令行或报告。远端服务自身的历史与日志设置需单独检查。

## Windows 395

保持本机 d1 和上述服务开启。首次只测合成图片，测试不启用语音。`w7900` 为已验证的 SSH 别名。

```powershell
py -3 desk395.py probe w7900 --shared
py -3 desk395.py probe w7900 --shared --rounds 3 --trace
py -3 report.py
py -3 desk395.py doctor w7900 --shared
py -3 desk395.py run w7900 --shared --trace
```

最后一条会把实际桌面截图发送给自己的服务器，模式为预演。开启 Whisper 后可在 `run` 加 `--voice`。需要逐步执行练习时才加 `--confirm`。`--shared` 使用单条端口转发，保留实际分档。`--single` 跳过路由器，全部使用 fast。不要对启动时强制禁用思考的 llama.cpp 实例使用 `--shared`。

## 两组独立 TP2

保留第一组，在另一个终端使用两张空闲卡。这时共占用四张 GPU。八卡主机可以保留剩余卡给其他工作负载。

```bash
cd ~/skydive-rocm
python3 desk395.py qwen --engine radiance --tier deep --gpu 2 --model /models/qwen4-35b-a3b-vision-dflash2.rad
```

第二组监听 `127.0.0.1:18241`，别名 `desk-qwen4-deep`。Windows 端从上面的命令中去掉 `--shared`。默认启动检查会分别核对两个模型的 `/v1/models`，任一缺失都会给出错误。独立实例分别维护缓存。比较两种配置时保持同一套量化、输入、预热轮次和工具模板，记录两个端点的排队与缓存差异。

## 长上下文基线

以下为项目所有者提供的原始数据。环境为 2×W7900D、RDNA3、TP2、Qwen4-35B-A3B、DFlash2-3、主干 I4R KV，输出 256 tokens。每格按 2.10.1 → 2.11.0（`127f1647`）排列。未在本仓库环境复跑，未提供截图、工具集或缓存命中条件。

| 实际输入 tokens | Prefill tok/s | Decode tok/s | 解码变化 | 首 token 秒 | 完整请求秒 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 6,207 → 6,364 | 145.04 → 132.38 | −8.73% | 5.29 → 5.18 | 7.05 → 7.09 |
| 131,072 | 6,042 → 6,204 | 131.47 → 146.22 | +11.22% | 21.72 → 21.15 | 23.66 → 22.90 |

128K 首 token 提前 0.57 秒，整次请求缩短 0.76 秒。32K 首 token 提前 0.11 秒，整次请求反而增加 0.04 秒。桌面助手优先观察未复用的输入量和首个工具片段延迟。以 6204 tok/s 简单估算，纯文本预填充 500 ms 只能处理约 3100 个新 token，还没有扣除视觉编码、排队或网络开销。不要把该估算当作多模态性能指标。

**实机验收**　`probe` 只验证合成图定位与工具协议。先检查 L2 和 L3 是否各自返回有效点击，核对服务实际使用的模板和推理模式。使用 `report.py` 观察 `reasoning_tokens`、`cached_tokens` 和 `uncached_tokens`。部分简单问题即使设为 high 也可能直接返回。随后用 [练习页](../practice.html) 测试打断，并按 [调度与测量说明](routing.md) 做 A/B 对照。
