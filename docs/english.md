# FretIsland Harness

Local guitar transcription with constrained multimodal review. Start with Python 3.12 inside a virtual environment.

```sh
python -m pip install ".[mcp]"
fret demo runs/demo
fret pack runs/demo/take --bar 1
```

Open `runs/demo/take/review.html` locally. The standalone player includes audio, a waveform, variable speed, bar looping and clickable guitar tabs. The calibration signals are generated locally. Do not publish run directories with private recordings.

## Bring your own recording

Use `fret analyze guitar.wav runs/take --bpm 100`. Add `--rhythm rhythm.wav` for an aligned second track, `--mono` to limit lead attacks to one pitch, or `--capo 2` for a capo. For a changing tempo, replace BPM with `--beats beats.json`, an array of integer millisecond boundaries starting at zero and covering the whole recording.

For a full mix, install `python -m pip install ".[studio]"`, prepare the five [local models](models.md) and use `fret studio mix.wav runs/band --models models`. The output run is `runs/band/take`. The optional separators estimate foreground guitar and residual accompaniment. Leakage, expressive pitch changes and missing candidates require human review.

## Connect a model

1. **Files**. Give the reviewer the exported prompt, PNG and optionally WAV. Request one [patch](../fretisland/patch.schema.json) for the bar. The editor may select only offered choices for editable events. A retains the baseline, X proposes suppression, and an empty edit list abstains.
2. **MCP**. Register `fret mcp /absolute/path/to/run` in the host's stdio configuration. The tools are `overview`, `inspect_bar` and `propose`. Short audio is opt-in with `--include-audio`.
3. **HTTP**. Use `fret review runs/demo/take --bar 1 --endpoint http://127.0.0.1:8000/v1/chat/completions --model local-vision`. Replace the URL and model. Protocols are chat, messages and generate. The default is image plus text. Remote requests require HTTPS and `--allow-remote`. The endpoint receives the key if FRET_API_KEY is set.

Run `fret check runs/demo/take answer.json --preview runs/preview` to audition the proposal separately. Add `--reference runs/demo/fixture/reference.json` to compare scores against labels. Use `fret apply runs/demo/take answer.json` to accept the proposal. Suppression requires `--allow-removal`. Use `fret undo runs/demo/take` to revert the last accepted proposal. The CLI exports event JSON, MIDI, a FretIsland score bridge and the local player. The schema checks structural validity. Pitch accuracy needs independent reference labels and listening tests.

## Two-player refinement

Add `--refine` to `studio` or to `analyze` with two aligned stems. The default `strings` decoder measures cross-talk, searches for weak attacks, compares recurring phrases, and scores playable strokes against a joint synthetic spectrum. Empty A choices are possible additions. The browser can preview individual choices and download a bar proposal. Use `--decoder local`, `phrases` or `adaptive` to reproduce earlier algorithms. Irregular passages can fall back to local analysis.

```sh
fret analyze lead.wav runs/take --rhythm rhythm.wav --bpm 110 --refine
fret pack runs/take --uncertain
python examples/local_panel.py runs/take models/q3 runs/votes/q3 --family q3 --single
fret combine runs/take runs/reviewed runs/votes/q3/balanced
fret seal runs blind-lock.json
fret audit runs/reviewed labels.json audit-output --against runs/take --ceiling
fret verify runs blind-lock.json
```

The optional panel needs a local model checkpoint and its processor, PyTorch, torchvision, Transformers 4.57.1, Accelerate, bitsandbytes on CUDA, and librosa for Omni. Use `--device cpu` for FP32 on CPU. `--single` adds the original prompt as a control. The balanced trial permutes the options and requires agreement under both orders. Give `combine` one proposal directory per reviewer for a strict majority. It writes a fresh take and leaves the input untouched. Keep the labels and manifest outside the sealed folder. A hash list can detect file changes but cannot restrict access to an answer key.

Use `fret triage runs/take --top 12` to see priority bars and player links. The same budget works with `pack`, `review` and the local panel. Keep each budget in a fresh proposal directory. The optional `combine --lower-loss` filter requires lower conditional spectral error for each edit on an unmodified refined take. It cannot guarantee better transcription accuracy.

From a source checkout, run `python -m examples.benchmark runs/synthetic --expanded` to reproduce the exercise-only comparison. Each algorithm receives the same timing and capo. Real recordings can be substantially harder. External model weights and private music are excluded from this repository.

For overlapping guitar parts, try `--refine --decoder context`. A small, pitch-shared network uses harmonic changes at two time scales and neighbouring attacks. NumPy runs the included coefficients. To compare it with `strings`, run `python -m examples.benchmark_context runs/comparison.json` in a checkout with an existing `runs/` folder. On 48 held-out synthesized exercises, the mean lane-aware note F1 within 50 ms rose from 89.94% to 95.37%. The tests use known timing and capo, with no external separator or multimodal review.

Try `--refine --decoder timbre` for weak fundamentals or independent stems with synchronous attacks. On a separate test of 40 generated exercises, mean note F1 rose from 90.39% with `context` to 93.00% with `timbre`. Strong gains on saturated sounds outweighed smaller losses on many other examples. See the [breakdown](timbre.md) and run `python -m examples.benchmark_context runs/timbre.json --timbre` to reproduce it.

The [note-level review experiment](probes.md) asks one evidence question per disputed pitch. It compares direct answers, frozen-model readouts trained on synthetic exercises, and purely acoustic controls. Evaluate the resulting takes after sealing them all.

For dense parts, `--refine --decoder intervals` checks relative pitch relationships and estimates timbre profiles inside each recording. A [separate comparison](intervals.md) on 48 generated exercises yielded 93.59% mean note F1, compared with 91.89% for `timbre`. Run `python -m examples.benchmark_intervals runs/intervals.json` to reproduce all 48 exercises, 32 mono variants and eight clean-stem variants.

[Refinement](refinement.md) · [Context decoder](context.md) · [Detailed review guide](review.md) · [Evaluation](evaluation.md) · [Code license](../LICENSE)
