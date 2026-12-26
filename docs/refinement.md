# 从分轨到逐音复核

对完整混音，先按[分轨指南](models.md)准备五个权重。以下操作全在本机进行。每个实验使用空目录。

```sh
fret studio mix.flac runs/duo --models models --device cuda --refine
fret pack runs/duo/take --uncertain
```

若已经有两条对齐的吉他分轨，基础安装就能运行。可以用 `--beats beats.json` 传入实际拍点，或用 `--bpm` 给出固定速度。两份音频需从同一时刻开始，末尾长度差最多 20 ms。

```sh
fret analyze lead.wav runs/separated --rhythm rhythm.wav --refine --bpm 110
fret pack runs/separated --uncertain
```

## 一个小节怎样被修正

1. **判断声部。** 从原始吉他合轨、分轨和立体声中寻找可信的观测角度。用起音共现和音高相似度估计串音。声部清楚时分别跟踪拨弦，两路都能听见同一乐器时，在同一时间窗内联合估计。强弱拍与细分从实际演奏中估计，保留起音的毫秒位置。
2. **找漏音。** 对齐局部能量增长、泛音和其他声部的起音。即使先前检测漏掉了弱音，也能保留测得的补音点。`A=[]` 表示当前静音，选择该事件中非空的 `B` 或 `C` 可以补入。模型不能随意添加起音、音高或指法。
3. **查重复乐句。** 比较节拍归一化后的邻近音高变化，检索非相邻的相似乐句。相似片段只会提高本地已有信号的权重。和弦形状在指板上搜索，形状与实际扫到的弦分别估计。`grip` 和 `string_support` 记录形状内由低到高的候选实音及其接触证据。
4. **合成回听。** 用衰减的拨弦波形计算谱峰，比较候选、原始观测和前一次起音的余响。共享场景下枚举同一格内两位乐手的可行组合，用动态规划最小化整段的频谱残差与先验代价。精确最优只针对给定的有限状态和这个代价函数。恢复不到候选集外的音，误差下降也未必能提高与人工编配的一致性。

默认基础转谱仍可单独使用。`--refine` 开启以上流程，可通过 `--decoder` 分别复现以下五种算法。`calibration.json` 的 `views.decoder` 记录实际采用的路径。

| 模式 | 适用情形与差异 |
| --- | --- |
| `local` | 不依赖稳定细分。两条分轨各自回听，用相邻起音的频谱误差迭代修正 |
| `phrases` | 对串音严重且有稳定节奏的混音使用共同时间窗，否则回到局部解码 |
| `adaptive` | 随声部清晰度调整声学权重。使用合成练习训练的起音和逐音判断，以及录音内估计的音色特征 |
| `strings` | 精修默认模式。加上不同音箱、低音串入、闷弦和轻扫的训练条件，比较按弦形状内不同范围的扫弦 |
| [`context`](context.md) | 在相邻起音与两个时长的谐波窗中联合判断声部。按串音程度混合独立分轨证据，搜索可弹的局部弦组 |
| [`timbre`](timbre.md) | 识别同节奏但频谱独立的分轨，使用包含基频削弱和饱和的练习训练的网络 |
| [`intervals`](intervals.md) | 检查相对音程和本次录音的音色概貌，减少将泛音写成另一次拨弦的情况 |

音频太短、自由速度或乐器证据不足时，会退回 `local`。单轨的 `--mono` 请使用基础分析。所有神经网络权重均为可选的独立外部文件。仓库内的小型回归系数只用随机技术练习训练。

## 人工与多模态模型使用同一套候选

直接打开 `review.html`，选一个小节，在「逐音复核」中点击候选试听，暂存后导出本小节建议。重新载入页面会清空未导出的修改。用 `fret check` 先检查并试听，再选择是否采纳。图像、音频、模型工具和 HTTP 方式见[接入说明](review.md)。

要从本地模型目录读取选项分数，可使用仓库中的 `examples/local_panel.py`。需要与设备匹配的 PyTorch 和 torchvision。测试环境使用 Python 3.12、PyTorch 2.8、torchvision 0.23、Transformers 4.57.1、Accelerate 1.16 和 bitsandbytes 0.50。Omni 还需要 librosa。请自行准备兼容的本地模型、处理器和 tokenizer，遵守各自许可。

```sh
python -m pip install "transformers==4.57.1" accelerate bitsandbytes librosa
python examples/local_panel.py runs/duo/take models/smol runs/votes/smol --family smol --single
python examples/local_panel.py runs/duo/take models/q3 runs/votes/q3 --family q3 --single
python examples/local_panel.py runs/duo/take models/omni runs/votes/omni --family omni --single
```

| 参数 | 本地模型示例 | 输入与 CUDA 配置 |
| --- | --- | --- |
| `smol` | HuggingFaceTB/SmolVLM-256M-Instruct | 局部频谱图与候选文字，BF16 |
| `q3` | Qwen/Qwen3-VL-2B-Instruct | 局部频谱图与候选文字，语言层 NF4 |
| `omni` | Qwen/Qwen2.5-Omni-3B | Thinker 读取同样的图文及 1.4 秒的 16 kHz 音频，NF4 |

如使用 CPU，追加 `--device cpu`，模型按 FP32 加载。脚本不下载权重。默认运行两次候选次序不同的试验，结果放入 `balanced/`。`--single` **额外**运行一次保留原始顺序、去掉精修提示的对照，结果放入 `single/`。`details/` 保留每次字母映射与原始分数。分数只在有限选项和弃权符号内归一化，不能解释为真实的听辨正确率。双次试验在映射回同一候选后，要求两次都选择这一项、两次首选与次选的分差都至少为 0.20。否则弃权。脚本支持从已完整保存的小节继续，换模型或证据时请使用新目录。

```sh
fret combine runs/duo/take runs/q3-only runs/votes/q3/balanced
fret combine runs/duo/take runs/majority runs/votes/smol/balanced runs/votes/q3/balanced runs/votes/omni/balanced
```

每个输入目录代表一位复核者，每小节最多一份 JSON。一个目录会单独导出这位复核者的版本。多个目录要求**严格多数**，缺席与不确定都计作弃权，票数不足则维持原选项。确认各目录确实来自独立复核者。程序会拒绝重复路径、跨小节提议和旧版本绑定，无法识别由人复制到另一目录的同一张票。输出为可单独播放、重放和撤回的副本，含投票统计 `votes.json`，允许出现模型建议的删音。原始底稿保持不变。

还可以让模型只判断[有争议的音高](probes.md)。这一实验支持和原始回答、纯声学模型以及底稿证据分别对照。训练与测试按完整练习分开。

## 只听最值得检查的小节

```sh
fret triage runs/duo/take --top 12
fret pack runs/duo/take --top 12
python examples/local_panel.py runs/duo/take models/q3 runs/priority-q3 --family q3 --top 12
fret combine runs/duo/take runs/lower-loss runs/priority-q3/balanced --lower-loss
```

`triage` 读取未复核的候选，返回起止时间、建议先听的事件、与当前选择竞争的候选和播放器内的链接。排序综合候选代价差、可能改变的音符数及当前合成残差，限制密集小节中参与求和的事件数。优先级只安排复听次序，不能解读成错误概率。离线播放器中点击「优先复听」按这个顺序跳转。链接支持 `review.html#bar=3` 与 `review.html#event=e00001`。

`pack` 和 `review` 支持用 `--top` 代替 `--uncertain`。本地模型脚本也可用相同的上限，建议每种预算使用单独的输出目录，避免混入早先保存的提议。不指定预算时，脚本仍处理全部有效的打包小节。

`combine` 可选的 `--lower-loss` 只用于尚未修改的精修底稿。通过投票的改动还必须在原始邻音保持不变时降低该处频谱残差。多个改动同时应用后，整段误差与人工谱的匹配度都可能变化。使用单独的输出目录与普通投票版对照。

## 怎样做一次盲测

把参考标注放在复核程序无法访问的目录。只给它当次的音频、图像与候选。固定所有模型和选择规则，完整保存未修改底稿、各模型建议与共识版。参考标注只供封存后的评分程序读取。以下示例假设 `runs/` 只有当前实验的数据。

```sh
fret seal runs blind-lock.json
fret verify runs blind-lock.json
fret audit runs/majority labels.json audit-output --against runs/duo/take --ceiling
fret verify runs blind-lock.json
```

封存清单应放在运行目录之外。另存终端打印的清单 SHA-256，便于发现后续改动。该清单验证文件集合与内容一致性，不提供访问隔离、签名或可信时间戳。评测格式、对照组和局限见[评测方法](evaluation.md)。

请将录音、带音频的 HTML、模型输出、清单和评分文件保留在自己的工作目录。`runs/` 在默认忽略列表中。
