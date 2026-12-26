# 让多模态模型判断一个具体音高

常规[换序复核](refinement.md)把候选表交给模型。另一种实验方法先找两个相近候选的差异，针对有争议的音高提问。画面以这一音高和当前起音为中心，模型看到声部、频谱和标记，支持音频时还会听到 1.4 秒局部片段。提问不包含小节号、文件名、候选字母或参考答案。

每个可改点最多取一个竞争候选，只能增加一个音、删去一个音或交换一个音。默认候选差距上限为 0.30。交换时，模型要同时支持新音存在和旧音缺席，两个方向都达到 0.80 才提出更改。候选不足时允许整段不改。

## 两个独立问题

- **能否识别一个音**　保留模型的直接回答。同时冻结模型，提取回答前的最后一层表示，在程序生成的练习上分别拟合主音和扫弦的逻辑回归。模型只编码问题，标签留在训练步骤。按练习分组，默认 64 段训练、16 段选正则强度、16 段测试，每段 64 个正负均衡的问题。
- **改谱有没有好处**　用另一组练习跑完整的 `context` 底稿，再判断是否采纳候选。32 段训练、12 段选阈值、16 段测试。它允许在开发集上选择全部保留原谱。单题正确率和最终音符 F1 需要分开报告。

## 从源码运行

使用新目录，从仓库根目录运行。模型与依赖的准备方法见[本地模型](refinement.md)。下列示例使用 SmolVLM 的 CPU 路径。也可将模型家族、目录与设备同步替换为 `q3` 或 `omni` 及其本地权重和 `cuda`。编码练习会对每个问题做一次前向计算，耗时取决于设备。相同配置中断后可用原命令继续。

```sh
python -m examples.probe_data runs/reading --workers 4
python -m examples.probe_cases runs/cases --workers 4
python -m examples.encode_probes runs/reading/questions runs/reading/smol --family smol --checkpoint models/smol --device cpu
python -m examples.encode_probes runs/cases/questions runs/cases/smol --family smol --checkpoint models/smol --device cpu
python -m examples.train_probes runs/reading/smol runs/reading/targets runs/reading/smol.json
python -m examples.select_probes train runs/cases/targets runs/cases/smol.json --inputs runs/cases/smol --reader runs/reading/smol.json
```

对自己尚未修改的精修底稿运行以下命令。这里用 `runs/duo/take` 表示 `studio --refine` 产生的任务目录。最后三行分别导出直接回答、拟合后的回答和带采纳筛选的谱。

```sh
python -m examples.review_probes runs/duo/take runs/duo/stems/guitar.wav runs/reading/smol.json runs/answers --family smol --checkpoint models/smol --device cpu
python -m examples.select_probes apply runs/duo/take runs/cases/smol.json runs/selected --answers runs/answers
fret combine runs/duo/take runs/direct runs/answers/direct
fret combine runs/duo/take runs/fitted runs/answers/fitted
fret combine runs/duo/take runs/gated runs/selected
```

`direct.json` 和 `fitted.json` 保存每个分歧点的概率和决定，旁边的同名目录只放按小节分组的建议。编码缓存与权重、设备、提问程序和题目绑定。切换模型或修改取证程序后使用新目录，重新训练读取层。输出文件可能包含私人证据，请按本地数据保管。

## 检查多模态模型的实际贡献

1. 在两个编码命令和复核命令中改用 `--family control`，省去 `--checkpoint` 和 `--device`，全部输出改用新名称。该对照只读取画图所用的声学特征，不加载多模态模型。保留 `train_probes` 训练出的读取层路径。跳过 `direct` 合并命令，声学对照只产生拟合及筛选结果。
2. 还可以用 `python -m examples.select_probes train runs/cases/targets runs/cases/base.json` 只拟合底稿证据。应用时省去 `--answers`。这个条件衡量不用外部回答时，候选选择本身能带来多少变化。
3. 固定一份底稿。将直接回答、拟合、采纳筛选、两个对照及所有弃权一起封存，再打开独立校准标签。按全曲报告净增的命中、丢掉的原有命中、额外误写和音符 F1。若两个方案选择了相同的谱，也要保留各自的名字与相同的分数。

这些读取层使用合成练习的标签。它们与完全零样本的直接回答有不同的训练条件。相近候选本身可能都错，两个选项里都没有的音高无法通过复核找回。

以默认种子为例，纯声学读取层在 1,024 个留出问题上答对 87.01%，其中 754 个置信度至少为 0.80 的回答准确率为 94.43%。在另一批 16 段练习上，采纳筛选共改 20 处，整谱音符 F1 均值从 94.26% 变为 94.29%，6 段提高、3 段降低、7 段不变。问答集正负样本均衡，而精修底稿本身已包含很多正确音符。两种场景的数字不能互相替代。
