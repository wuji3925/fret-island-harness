# 接入多模态模型

运行一次 `fret demo runs/demo`。以下命令均从仓库根目录执行。如已分析自己的录音，将 `runs/demo/take` 换成相应目录。

## 1　导出文件给任意模型

```sh
fret pack runs/demo/take --bar 1
```

终端会打印带版本摘要的目录。其中 `prompt.txt` 已包含事件数据。能看图的模型可附上 `evidence.png`，支持音频时可再附上 `clip.wav`。只用文字时模型只能比较候选表。每段首尾最多多留 180 毫秒供核对。音频是两轨的单声道试听混合，频谱按声部分开。

模型需返回与 `template.json` 结构一致的 JSON。保留实际 `binding` 和 `bar`，将 `edits` 改为如下形式。下例只展示数组。

```json
[{"id":"e00001","pick":"A"}]
```

`A` 是基线。精修模式下 `A=[]` 表示未采纳的弱起音，可用非空候选补入。其他字母仅在该事件的 `choices` 中存在时可选。`X` 提议忽略该次起音。没有把握则返回空数组。完整约束见 [JSON Schema](../fretisland/patch.schema.json) 和 [运行时校验](../fretisland/session.py)。将完整 JSON 对象保存为 `answer.json`。离线页可直接试听候选并导出相同格式。多模型投票和盲测见[逐音精修](refinement.md)。

```sh
fret check runs/demo/take answer.json
fret check runs/demo/take answer.json --preview runs/proposed --reference runs/demo/fixture/reference.json
fret apply runs/demo/take answer.json
fret undo runs/demo/take
```

复听后确认要忽略误报，再对 `apply` 追加 `--allow-removal`。多个文件可一次传入，所有建议校验通过才记录。每次 `undo` 撤销最后一个非空小节建议。旧小节被复核后需要重新打包。其他小节可继续使用之前的材料。默认使用单写入者，请勿同时向同一任务运行多次 `apply`。

## 2　配置 MCP

使用 `python -m pip install ".[mcp]"`。将 [配置示例](../examples/mcp.json) 中的命令换成已安装的 `fret` 可执行文件绝对路径，参数中填入任务目录的绝对路径。例如 Windows 虚拟环境下命令以 `.venv/Scripts/fret.exe` 结尾。客户端启动进程并通过标准输入输出通信。

可直接给智能体这段指令。

> 调用 overview 列出待复核小节。先检查第一个小节，用 inspect_bar 阅读起音表、频谱和可用的音频。只判断 editable 为真的事件。区分别的弦开始发声和旧音的泛音。证据不足就跳过。用 propose 暂存候选，保持 binding、bar 和 id 原样。汇报改动前后音高、仍有疑问的事件和建议文件名。

MCP 服务限定一个任务，只提供上述三个工具。默认不返回音频。如需 WAV，在配置的 args 末尾加 `--include-audio`。客户端可能把工具输出发送给它使用的模型，请先核对客户端的数据处理设置。文件建议写入任务的 `proposals/`，后续使用相同的 `check` 与 `apply`。

## 3　连接 HTTP 接口

```sh
fret review runs/demo/take --bar 1 --protocol chat --endpoint http://127.0.0.1:8000/v1/chat/completions --model local-vision --mode image
```

将地址和模型名换成自己的服务。默认仅请求一次指定小节，`--bar` 可重复。用 `--uncertain` 处理所有未解决小节时，每小节分别发送请求，可能产生费用。结果写入 `proposals/`，不会直接更改谱面。

| 协议 | 完整 URL 末段示例 | 可选模式 | 鉴权请求头 |
| --- | --- | --- | --- |
| `chat` | `/v1/chat/completions` | text、image、audio、both | Authorization Bearer |
| `messages` | `/v1/messages` | text、image | x-api-key |
| `generate` | `/v1beta/models/MODEL:generateContent` | text、image、audio、both | x-goog-api-key |

`generate` 使用 URL 中的模型标识。各服务实际支持的模态以所选模型为准。接口需要密钥时通过环境变量 `FRET_API_KEY` 提供，调用前确认目标地址。本地请求也会携带已设置的密钥。远程需使用 HTTPS 并显式添加 `--allow-remote`。所有模式都发送候选表和时间，只有 audio 或 both 模式会发送短音频。请求按小节生成，批量选择时可能覆盖整段录音。不会发送原始路径或标签。重定向会被拒绝。

## 4　小型本地视觉模型

[local_vlm.py](../examples/local_vlm.py) 演示如何让不擅长输出长 JSON 的模型只选一个字母，再由本地程序补上版本和事件编号。请在单独环境安装 torch、torchvision、transformers 4.57.1 和 Pillow，并准备本地 SmolVLM-256M-Instruct 目录。使用 `python examples/local_vlm.py PACKET_DIR MODEL_DIR`，可用 `--event e00001` 指定待复核点。输出为同目录的 `proposal.json`。候选的下一词元分数差小于 0.20 时放弃修改。这是示例启发式阈值，不能当作准确率或置信区间。
