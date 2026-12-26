# 弦岛 · FretIsland Harness

**把录音变成可跟练的吉他谱，让不同多模态模型逐小节参与复核。** 本地算法负责测量起音、估计音高、生成可弹的弦品组合。模型接收短音频、频谱图和候选表，选出更可信的组合，或留给人复听。

[English quick start](docs/english.md) · [逐音精修与盲测](docs/refinement.md) · [模型接入](docs/review.md) · [本地分轨和算法](docs/models.md) · [评测方法](docs/evaluation.md) · [MIT](LICENSE)

![合成校准信号第一小节的频谱，上方是主音，下方是节奏。橙色线标记复听点。](docs/calibration.png)

图中每条竖线都是实测起音。左下角 `e00001` 对应四音和弦。模型可以选择保留四音、改用候选中的三音或提出去掉误检。它无法将这一拍移到别处。

## 先试一次

安装 Python 3.10 或更新版本，建议用 3.12。在新虚拟环境运行以下命令。基础示例不需要 GPU、密钥或模型权重。

```sh
git clone https://github.com/wuji3925/fret-island-harness.git
cd fret-island-harness
python -m pip install .
fret demo runs/demo
fret pack runs/demo/take --uncertain
```

双击 **`runs/demo/take/review.html`**。切换「听录音」「听谱」「录音 + 谱」，点击橙色数字后循环本小节。示例音频为程序生成的双轨校准信号，方便对照已知的起音和音高。

## 处理自己的录音

| 输入 | 命令 |
| --- | --- |
| 单音吉他 | `fret analyze guitar.wav runs/solo --mono --bpm 96` |
| 含和弦的吉他 | `fret analyze guitar.flac runs/chords --capo 2` |
| 已对齐的两条分轨 | `fret analyze lead.wav runs/duo --rhythm rhythm.wav --beats beats.json` |
| 完整混音 | [准备五个权重](docs/models.md) 后运行 `fret studio mix.flac runs/band --models models` |
| 双吉他精修 | `fret studio mix.flac runs/refined --models models --refine --device cuda` |
| 两把吉他频繁同时起音 | `fret studio mix.flac runs/context --models models --refine --decoder context --device cuda` |
| 失真较重或希望保留独立分轨 | `fret studio mix.flac runs/timbre --models models --refine --decoder timbre --device cuda` |
| 主音与扫弦的泛音容易混淆 | `fret studio mix.flac runs/intervals --models models --refine --decoder intervals --device cuda` |

`analyze` 直接将结果写进指定目录。`studio` 在该目录下生成 `stems/` 和 `take/`，后续复核针对 `take/`。使用空输出目录以保留已有记录。基础分析更适合清晰吉他录音，直接分析乐队混音时，人声和鼓容易造成误检。

| 文件 | 用途 |
| --- | --- |
| `review.html` | 内嵌试听音频的离线双轨六线谱 |
| `score.json` | 起音、时值、候选、弦品、声部和复核状态 |
| `island.json` | 弦岛前端 Score 格式，保存独立轨道的毫秒偏移 |
| `take.mid` | 按声部和琴弦分配的 MIDI，包含速度变化 |
| `session.json`、`history.json` | 原始测量和采纳记录，支持重放与撤销 |
| `calibration.json`、`resynthesis.wav` | 精修模式下的证据与合成回听，左声道主音、右声道节奏 |

## 精修两把吉他

双吉他混在一起时，建议先试 [音程模式](docs/intervals.md)。它在每个候选音附近寻找谐波关系，从本次录音中估计常见音色，再判断哪些音真正起音。在同一批 48 段合成留出练习里，音符 F1 均值从 `timbre` 的 91.89% 提高到 93.59%，也有 5 段降低。实际混音还受分轨和跟拍质量影响。

如果两路里经常能听见同一次扫弦，可以试试 [上下文模式](docs/context.md)。它结合相邻起音和两种时间窗的谐波变化，分别估计拨弦与扫弦。小型网络的推理仅需基础依赖，预置权重只用程序生成的练习训练。完整混音的前置分轨仍使用独立的外部模型。

主音和扫弦节奏相同、音色不同，或拨弦的基频很弱时，可试[分轨保护和音色模式](docs/timbre.md)。它还检查波形相关和频谱重合，减少对清晰分轨的误替换。两种模式在不同音箱和房间条件下各有得失。

`--refine` 会判断两轨串音程度，找漏掉的起音，比较相似乐句，最后合成试听并联合选择两轨候选。默认的 `strings` 模式把按弦形状和实际拨到的弦分开判断，能在同一和弦内提出不同范围的轻扫。若没有 GPU 和分轨权重，可直接用上面生成的练习验证流程。

```sh
fret analyze runs/demo/fixture/lead.wav runs/paired --rhythm runs/demo/fixture/rhythm.wav --refine --bpm 120
fret pack runs/paired --uncertain
fret audit runs/paired runs/demo/fixture/reference.json runs/report --against runs/demo/take --ceiling
```

用离线页的「逐音复核」试听候选和导出小节建议。`A` 为空的点可选择已有候选补音。用 `fret triage runs/paired --top 12` 排出优先复听的小节，用 `fret combine` 生成单个模型的谱或多数意见版，用 `fret seal` 和 `fret verify` 核对盲测交卷前后的文件。详见[完整命令、模型配置和实验边界](docs/refinement.md)。

## 让其他模型复核

用 [多模型盲测命令](docs/experiment.md) 一次运行多位评审，封存初稿、单模型和多数表决结果，再用独立命令逐小节对照参考谱。支持断点续跑、外部答卷、原顺序对照和一键导出试听页。

- **能调用工具的模型**　安装 `python -m pip install ".[mcp]"`，在客户端注册 [stdio 配置](examples/mcp.json)。调用 `overview`、`inspect_bar`、`propose` 即可。默认提供 JSON 和图像，可选音频。
- **有 HTTP 接口的模型**　`fret review` 支持 Chat Completions、Messages 和 generateContent 三种请求格式。图像、音频或文本可选，默认只连接本地服务。
- **只有对话界面的模型**　把 `pack` 生成的提示词、频谱图和可选 WAV 交给模型，把 JSON 回复保存到本地。无需 SDK。
- **有本地权重的模型**　[本地复核脚本](examples/local_panel.py) 支持 SmolVLM、Qwen3-VL 和 Qwen2.5-Omni Thinker。交换候选顺序后再次提问，检查回答是否一致。
- **比较模型与声学算法的贡献**　[单音复核实验](docs/probes.md) 把分歧拆成有无某一个音的问题，分别对照模型直接回答、冻结模型后的读取层、纯声学特征和采纳筛选。

[接入教程](docs/review.md) 包含命令、JSON 约束和可直接交给智能体的说明。模型建议只会暂存。先用 `fret check runs/demo/take answer.json --preview runs/preview` 生成独立试听页，再用 `fret apply` 采纳，使用 `fret undo` 撤回。复核机制会检查录音绑定、小节、事件、候选和实际弦品，无法保证听辨一定正确。

## 验证与限制

```sh
python -m pip install -e ".[test,mcp]"
python -m pytest -q
ruff check .
fret eval runs/demo/take runs/demo/fixture/reference.json
```

合成样例覆盖 12 次起音、24 个音。这个测试衡量确定性回归。真实混音中，分轨串音、强失真、弱起、推弦和声部交叉都可能造成偏差。详见[评测记录](docs/evaluation.md)。

本项目抽取了弦岛的转谱与复核流程，提供独立试听页。原工程的私人曲库、录音、专辑封面、逐曲校订、第三方权重和完整练习站点均未随仓库分发。**导出的 HTML 包含音频，分享前请检查内容。**
