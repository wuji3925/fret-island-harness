import mido
import numpy as np
import pytest
import soundfile as sf

from fretisland.audio import SR, analyze, attacks, read
from fretisland.export import export, island, midi_file
from fretisland.fixture import demo
from fretisland.fretboard import OPEN, chord, positions
from fretisland.metrics import evaluate
from fretisland.session import clock, load, start, state, validate


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "signals"
    demo(d)
    return start(d / "lead.wav", tmp_path / "take", rhythm=d / "rhythm.wav", bpm=120)


def test_regression(run, tmp_path):
    reference = load(tmp_path / "signals/reference.json")
    report = evaluate(run, reference)
    assert report["matched"] == 24 and report["f1"] == 1
    assert report["median_abs_ms"] < 12
    assert len(run["events"]) == 12  # no extra triggers from decaying chords
    assert all(200 < e["duration"] < 350 for e in run["events"])
    assert sum(e["midi"] == [64] for e in run["events"]) == 2
    assert evaluate(run, reference * 2)["recall"] == 0.5
    assert evaluate(run, reference[:1], 0)["matched"] <= 1
    validate(run)


def test_silence_and_short_input(tmp_path):
    path = tmp_path / "silence.flac"
    sf.write(path, np.zeros(11025), 44100)
    score = start(path, tmp_path / "out")
    assert not score["events"]
    export(tmp_path / "out", score)
    sf.write(path, np.zeros(400), 44100)
    with pytest.raises(ValueError):
        read(path)


def test_reject_changed_source(run, tmp_path):
    root = tmp_path / "take"
    with pytest.raises(ValueError, match="empty"):
        start(root / "lead.wav", root)
    (root / "lead.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        state(root)


def test_meter_and_free_clock():
    assert clock(1400, 120, 3) == [0, 500, 1000, 1500]
    assert clock(1200, 100, 4, [0, 491, 960, 1423])[-1] == 1423
    for bad in [[0, 0], [500, 1000], [0, 250], [0, False, 2000], [0, 50, 1500]]:
        with pytest.raises(ValueError):
            clock(1200, 120, 4, bad)


def test_tuning_capo_and_guitar():
    for capo in (0, 3, 7, 12):
        for pitch in range(40 + capo, 87):
            opts = positions((pitch,), capo)
            assert opts
            assert all(OPEN[s - 1] + capo + f == pitch for pos in opts for s, f in pos)
    assert not positions((39,), 0)
    assert not positions((40, 41, 42, 43), 0)
    assert chord([45, 52, 57, 60]) == "Am"
    assert chord([40, 47, 52, 56]) == "E"


def test_noise_and_detune():
    rng = np.random.default_rng(391)
    y = rng.normal(0, 0.0004, SR * 3).astype("f")
    for at in (0.1, 0.6, 1.1, 1.6, 2.1):
        t = np.arange(int(0.38 * SR)) / SR
        i = round(at * SR)
        y[i : i + len(t)] += 0.4 * np.sin(2 * np.pi * 220 * 2 ** (0.22 / 12) * t) * np.exp(-6 * t)
    events, cents, bpm = analyze(y, "lead")
    assert 18 < cents < 26
    assert len(events) == 5 and bpm == 120
    assert all(e["choices"]["A"] == [57] for e in events)


def test_onset_at_zero():
    t = np.arange(SR) / SR
    times, _ = attacks(np.sin(2 * np.pi * 440 * t) * np.exp(-6 * t))
    assert len(times) == 1 and times[0] < 0.02


def test_island_round_trip(run):
    data = island(run, [])
    count = 0
    for b in data["bars"]:
        take = b["take"]
        for i in range(len(b["n"])):
            j, sub = divmod(i, take["div"])
            grid = b["t"][j] + (b["t"][j + 1] - b["t"][j]) * sub / take["div"]
            for lane in ["lead", "rhythm"]:
                if lane == "lead" and b["n"][i]:
                    tab = take["double"].get(str(i), []) + [b["n"][i]]
                elif lane == "rhythm" and b["r"] & (1 << i):
                    tab = take["voicing"][str(i)]
                else:
                    continue
                at = grid * 1000 + take[lane][i]
                assert any(
                    e["tab"] == tab and e["lane"] == lane and abs(e["ms"] - at) <= 0.5
                    for e in run["events"]
                )
                count += 1
    assert count == 12


def test_midi_and_player(run, tmp_path):
    tmp_path = tmp_path / "take"
    assert export(tmp_path, run) is None
    midi = mido.MidiFile(tmp_path / "take.mid")
    assert len(midi.tracks) == 3
    assert sum(m.type == "note_on" for m in midi) == 24
    assert sum(m.type == "note_off" for m in midi) == 24
    doc = (tmp_path / "review.html").read_text(encoding="utf8")
    assert "__SESSION__" not in doc and "__WAV__" not in doc and "https://" not in doc
    assert "data:audio/wav;base64,UklGR" in doc
    assert load(tmp_path / "score.json") == run


def test_irregular_beats_midi(run):
    run["beats"] = [0, 550, 1018, 1514, 2019, 2540, 3001, 3502, 4000]
    midi = midi_file(run)
    now = 0
    starts = []
    for msg in midi:
        now += msg.time
        if msg.type == "note_on":
            starts.append(round(now * 1000))
    assert (
        max(
            abs(x - y)
            for x, y in zip(
                starts, [e["ms"] for e in run["events"] for _ in e["midi"]], strict=False
            )
        )
        <= 1
    )


@pytest.mark.parametrize("noise", [0.001, 0.005, 0.02])
def test_shuffled_range_with_noise(noise):
    rng = np.random.default_rng(1997)
    pitches = rng.permutation(np.arange(40, 87))
    y = rng.normal(0, noise, len(pitches) * SR // 3 + SR // 2).astype("f")
    reference = []
    for j, m in enumerate(pitches):
        t = np.arange(int(0.25 * SR)) / SR
        ms = round(j * 1000 / 3) + 90
        i = round(ms * SR / 1000)
        reference.append(dict(ms=ms, midi=int(m), lane="lead"))
        f = 440 * 2 ** ((m - 69) / 12)
        v = sum(
            a * np.sin(2 * np.pi * k * f * t + rng.random())
            for k, a in enumerate([0, 1, 0.48, 0.33, 0.15, 0.12, 0.08])
            if k * f < 10000
        )
        y[i : i + len(t)] += rng.uniform(0.06, 0.27) * v * np.exp(-10 * t) * (1 - np.exp(-650 * t))
    events, _, _ = analyze(y, "lead", polyphony=1)
    for e in events:
        e["midi"] = e["choices"]["A"]
    report = evaluate(dict(events=events, sources=["lead"]), reference)
    assert report["f1"] >= 0.95 and report["median_abs_ms"] <= 10
