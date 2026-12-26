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

[Detailed review guide](review.md) · [Evaluation](evaluation.md) · [Code license](../LICENSE)
