# 路由、打断与测量

## 谁决定下一步

DeskDive v0.4.1 负责截图、工具结果、用户会话和操作授权。`desk395.py` 启动的 [本机网关](../gateway.py) 只在回环地址接收当前会话的流式 Chat Completions 请求。远端只接收选中档位的一次推理请求。网关没有桌面执行接口，也不需要持久化对话。

| 层次 | 位置 | 任务 |
| --- | --- | --- |
| L0 | Windows · DeskDive | 键鼠接管、语音起始事件、确认、停止。无需模型同意 |
| L1 | 395 · WSL2 ROCm，或原生 Vulkan | d1-2B 辅助语音意图判定、画面验证、模糊请求的难度判断 |
| L2 | W7900 · Qwen4 | 普通操作和有明确进展的后续步骤，`enable_thinking=false` |
| L3 | W7900 · Qwen4 | 复杂规划或一次失败后的恢复，`enable_thinking=true`、`reasoning_effort=high` |

L2、L3 是两种推理强度。使用 `--shared` 时共享同一实例，默认模式使用两个实例。L1 只输出结构化判断，不生成 GUI 动作。没有顶层调度器就能运行的旧配置保留在 `--single`。

### 请求级规则

[策略代码](../routing.py) 从最新一条用户文字往后看，识别 DeskDive 的 [工具结果格式](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/control/mod.rs#L307-L338)。只有截图的用户消息和被裁掉的旧截图占位符不会被误判为新指令。每次传给远端的是 DeskDive 这次提交的对话、屏幕和工具定义。两档不交换 KV 缓存。

| 输入或状态 | 选择 | 日志原因 |
| --- | --- | --- |
| “点击保存”一类单步操作 | L2 | `simple` |
| “深度规划”“深入分析”“重新规划”等 | L3 | `plan` |
| 其他用户指令 | 本地 d1 评估是否需要规划，分数 ≥ 0.8 选 L3，其余 L2 | `d1_plan` 或 `d1_routine` |
| 仅画面、没有有效文字 | L2 | `observation` |
| 分档用的 d1 调用失败或读写超时 | L2，保留 DeskDive 自己的验证与确认 | `classifier_unavailable` |
| 当前批次执行、验证成功或预演后需要继续 | L2 | `progress` |
| 失败、调用格式被拒或验证发现结果相反 | 下一次请求用 L3 | `recover` |
| 连续两批失败 | 本地返回纯文本核对提示 | `repeated_failure` |
| 已执行但未确认、结果不确定、nack、禁止重试或未知状态 | 本地返回纯文本核对提示 | `check_effect` |

0.8 属于实验阈值，需根据真实指令标注校准。分档只向 d1 送最多 2048 个字符，socket 读写超时为 350 ms。它不改变语音识别和系统验证流程。若启动时 d1 健康检查失败，整个会话不会启动。触发本地核对时不调用远端，也不伪造成功的工具结果。

**升级发生在下一次请求**。L3 可以直接提出下一步操作。DeskDive 如果判定任务已经完成，就不会再调用 L2。切换档位复用已有消息，网关不会自行重放上一条动作。单次 HTTP 失败、中途流断开和桌面执行失败分别处理，前两者不会由网关换模型自动重发。

## 打断边界

- 启动 `--voice` 后，在运行状态且 `wake_enabled=false` 时，[DeskDive 收到 SpeechStarted 即中断当前轮次](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/control/owner/dialogue.rs#L1675-L1684)。键鼠接管和 Esc 也由本地前端处理。等待确认时请拒绝或按 Esc。已落到操作系统的输入无法回滚。
- 从客户端断开开始，网关每约 25 ms 检查连接，并尝试关闭本次上游 socket，包括还在等响应头的请求。25 ms 是检查周期。服务端何时停算、用户开口到桌面停止的时间要单独测。每次请求使用独立连接，不把旧请求的流转发给新指令。
- 仅有分层调度无法解决扬声器回声和全双工语音问题。当前使用独立 Whisper 转写，[播放期间的采音策略](https://github.com/lymvista/DeskDive/blob/v0.4.1/src/control/owner/dialogue.rs#L1418-L1433)仍由上游决定。

## 怎样读报告

```powershell
py -3 desk395.py probe w7900 --shared --rounds 3 --trace
py -3 report.py
py -3 desk395.py run w7900 --shared --voice --trace
py -3 report.py
```

`--trace` 在 `results/` 生成本地 JSONL，只记录档位、原因、状态、耗时和数值计数。网关不记录提示词、密钥、屏幕或模型输出。默认不写文件。`report.py` 默认读取最新文件，也接受指定路径。按档位分别列出状态计数、成功流的中位数和最近秩 P95。小样本的 P95 通常接近最大值。

| 指标 | 含义 |
| --- | --- |
| `route_ms` | 网关收到完整请求体到选定档位，包括可选的 d1 判断 |
| `first_output_ms` | 到首次非空文字、思考或工具片段，包括路由和网络时间 |
| `first_tool_ms` | 到第一个工具调用片段，此时可能还缺参数 |
| `total_ms` | 到流结束、取消或失败。本地提示也单独计时 |
| `prompt_tokens`、`cached_tokens`、`uncached_tokens` | 服务端返回的输入量、缓存量及两者之差 |
| `completion_tokens`、`reasoning_tokens` | 服务端返回的总输出与其中的思考用量 |

各项耗时都从同一时刻计，不要相加。缺失计数不补零。`ok` 代表流完成，工具定位是否准确以 `probe` 的命中数为准。网关计时不含前端采音、截图、人工确认、实际鼠标移动、后验验证。打断体验要按 [Windows 练习页流程](../README.md#三项真机验收) 分别记录开口至停手、说完至新动作提议以及残留操作数。

### 无硬件回归

```powershell
py -3 -B -m unittest -v test_routing test_gateway test_radiance
```

测试使用真实回环 HTTP 和合成模型响应。`test_cancel_while_waiting_for_first_token` 在深度请求未返回响应头时断开客户端，确认远端模拟连接释放，下一条指令可以得到快档响应。Linux 还会检查新建密钥权限和 GPU 掩码。真实客户端和真机推理流程按主文档另行验收。
