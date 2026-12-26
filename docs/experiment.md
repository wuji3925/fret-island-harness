# 一次运行多个复核模型

从仓库根目录运行。先用 `fret demo`、`fret analyze` 或 `fret studio` 生成无人工编辑的初稿。所有模型复核同一份候选表。分轨、起音检测、补音、乐句匹配和逐音回听都应在此之前完成。这项实验衡量模型在这些候选之上带来的变化。

## 先用合成信号检查流程

以下例子把每个小节的空白答卷当作弃权，不运行模型。保留初稿的结果应与初稿完全一致。

```sh
fret demo runs/sample
fret pack runs/sample/take --uncertain
python -c "from pathlib import Path as P; import shutil; d=P('runs/blank'); d.mkdir(); [shutil.copyfile(f,d/(f.parent.name+'.json')) for f in P('runs/sample/take/packets').glob('*/template.json')]"
python -m examples.experiment run runs/sample/take runs/check --ballot blank=runs/blank
python -m examples.experiment score runs/check runs/sample/fixture/reference.json runs/results
python -m examples.experiment export runs/check primary/ext-blank runs/preview
```

打开 `runs/preview/review.html` 可试听。真实测试中应将人工谱、其他轮次的答案、校订记录和曲目信息放在模型无法读取的位置，直到所有待评方案都已封存。样例在同一工作区内运行，仅用于检查命令。

## 本地模型

按[离线推理说明](refinement.md)准备依赖与权重。下面的命令只传入录音初稿、本地权重和输出目录。可选择其中一个或多个模型。程序会重建证据包，在独立子进程中依次加载各模型，避免同时占用显存。

```sh
python -m examples.experiment run runs/duo/take runs/blind --smol models/smol --q3 models/q3 --omni models/omni --device cuda
```

- `--top 12` 只复核优先级最高的 12 小节。评分仍覆盖整首。
- `--lower-loss` 对精修初稿另存一组只允许合成回听残差降低的结果。邻近音保持初稿的选择。该条件衡量局部频谱拟合，音高正确率仍需实测。
- `--resume` 用于异常退出后按原参数继续。程序检查初稿、权重、答卷、选项映射、代码和参数。已封存的目录不可继续写入。请在独立的空目录中运行，勿将别的文件放到运行目录里。
- `--device cpu` 采用 CPU 模型推理，可能较慢。具体模型的输入见[本地模型配置](refinement.md)。SmolVLM 和 Qwen3-VL 读图文，Omni Thinker 同时收听目标附近 1.4 秒音频。

每个本地模型都输出两组选择。主结果 `primary` 交换候选位置，要求两次回答指向同一选项，且各自的前两项概率至少相差 0.20。对照 `single` 按原顺序问一次。两者的提示信息也有区别，不能把差异完全归因于候选顺序。

## 接入其他模型

用 `fret pack TAKE --uncertain` 生成证据包，或与运行命令采用同一个 `--top N`。通过 [MCP、HTTP 或聊天界面](review.md)收集每个模型的答卷。每个目录只放一个模型的一批 JSON，每个入选小节恰好一个文件。无法判断时提交对应的 `template.json`，其中 `edits` 为空。重复的小节、错配的录音和未提供的音高会导致实验终止。

```sh
python -m examples.experiment run runs/duo/take runs/panel --ballot a=runs/model-a --ballot b=runs/model-b --ballot c=runs/model-c
```

可将外部答卷同本地权重放在一条命令里。外部答卷只参与主结果，记作 `primary/ext-a` 等。请自行保证外部模型独立作答，脚本无法核实它们是否使用了同一模型或见过答案。

## 对照与导出

终端会打印 `sealed.json` 的 SHA-256。建议把这串数字保存到独立的位置，再通过 `--expect` 提供给 `score` 和 `export`。清单包含 `blind` 子目录的所有文件哈希。这是完整性检查，不提供模型隔离、签名或可信时间戳。

```sh
python -m examples.experiment score runs/blind labels/notes.json runs/audit --cuts labels/boundaries.json --tolerance 50
python -m examples.experiment export runs/blind primary/majority runs/listen
```

评分程序先验证清单，再读取[参考音符列表](evaluation.md)。`--cuts` 是从 0 到录音时长的递增整数毫秒列表，默认按这次检测的拍网划分小节。比较不同拍网时应给各轮指定同一组人工边界。可选 `--ceiling` 会对初稿的候选求可达上限，长录音计算量较大。

- `metrics.json` 记录每份结果的票数、改动数、全曲及分声部的准确率、召回率与 F1，也记录参考数据和封存文件的摘要。
- `bars.csv` 按小节和声部列出匹配、漏音和多音。主指标要求音高和声部相同，起音误差不超出指定容差，一个参考音只匹配一次。全曲 F1 根据总计数计算。
- `baseline` 为未复核初稿。单模型用 `primary/q3` 或 `single/omni` 等名称。每组至少两位评审才会生成 `majority`，须取得全部评审过半票数。弃权也计入分母。启用残差筛选后在名称末尾加 `/lower-loss` 可导出筛选结果。
- 运行目录只保存一套试听音频和可重放的选择记录。导出时重建谱面并核对摘要，再写入单独的目录。运行和导出目录包含音频，请留在本地。
