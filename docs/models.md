# 本地模型与信号处理

基础安装直接分析单轨或两条对齐的吉他录音。完整混音推荐用 `studio`，需要自己在本机准备以下权重。下表是适配器使用的来源和文件名，下载前请查看各自的说明与授权条件。仓库的 MIT 许可仅适用于本项目代码。

| 用途 | 上游文件 | 本地文件名 |
| --- | --- | --- |
| 从混音提取吉他 | [Mega53](https://huggingface.co/lumabeat/mvsep-mega53-guitar/blob/main/mvsep_mega53_guitar.safetensors) | `mega.safetensors` |
| 前景吉他估计 | [Mel-Band RoFormer](https://huggingface.co/dshdaaf/separation-models/tree/main/GUITAR/GUITAR-Mel-Roformer_lead_rhythm_by_Dry_Paint_Dealer_Undr) 目录下的 `model_mel_band_roformer_ep_72_sdr_3.2232.ckpt` | `parts.ckpt` |
| 弦品与起音分布 | [GuITab](https://huggingface.co/danmor/guitab/blob/main/guitab_e25.onnx) | `e25.onnx` |
| 逐音起音与持续 | [Kroma](https://huggingface.co/xavriley/midi-transcription-models/blob/main/guitar_kroma.safetensors) | `kroma.safetensors` |
| 拍点与强拍 | [Beat This!](https://github.com/CPJKU/beat_this) 的 [final0](https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt) | `final0.ckpt` |

把五个文件放在同一个 `models/`，也支持旧工程的 `models/takes/` 子目录。启动前会按 [studio.py](../fretisland/studio.py) 的 SHA-256 核验。权重不匹配时会中止，不自动下载或替换。仅加载可信来源的模型。

```sh
python -m pip install ".[studio]"
fret studio mix.flac runs/session --models models
fret pack runs/session/take --uncertain
```

有匹配的 CUDA 版 PyTorch 可追加 `--device cuda`。默认使用 CPU，长音频会消耗较多内存和时间。需要指定节拍、变调夹或三拍子时可追加 `--bpm 96 --capo 2 --meter 3`。只想运行部分阶段可用以下命令。

```sh
fret separate mix.wav runs/stems --guitar-model models/mega.safetensors --parts-model models/parts.ckpt
fret analyze runs/stems/lead.wav runs/chart --rhythm runs/stems/rhythm.wav --onsets models/kroma.safetensors --model models/e25.onnx --bpm 96
```

## 算法边界

1. 分离器在 44.1 kHz 立体声上用半窗重叠与 Hann 加权重建。伴奏为混音减吉他，节奏为吉他减前景。同一乐器可能泄漏到两个声部。相加能还原输入仅验证时间和增益。
2. 基础分析在 22.05 kHz 上计算频谱通量，用新旧频谱差抑制衰减期间的假起音。由峰值插值和圆均值估计整轨调音偏差，比较起音前后基频和泛音。可选的 Kroma 在 16 kHz 上给出约 10 ms 一帧的证据，GuITab 使用 432 帧 CQT 窗。两者按各自采样时钟回到录音秒数。
3. 每次起音只保留最多三个可按的候选组合。标准调弦 1 弦至 6 弦对应 MIDI 64、59、55、50、45、40。弦品搜索考虑按弦跨度、横按、空弦、跨弦、位置移动和相邻起音间隔。每个声部独立求最短路径。演奏者实际指法无法从音高唯一确定。
4. 拍点用于小节和谱面位置。原始起音始终以毫秒保存。基础模式从录音零点起算固定拍速，自动估速可能出现倍频。Studio 以强拍相位为参考，保留局部拍速并插补较大的间隙，首段按完整小节近似分配。非等速或带弱起的素材应复核拍点。手工拍点用 `analyze --beats beats.json`，传从 0 开始且覆盖结尾的整数毫秒数组，间隔 100 至 4000 毫秒。
5. 模型可以选择或放弃候选。漏检的起音、没有进入候选的音高、真实扫弦方向、推弦曲线、特殊调弦和第三把吉他当前需要另行处理。试听合成与 MIDI 表达的是练习近似。导出弦岛格式时，节奏列多音使用默认下扫标记。
