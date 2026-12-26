"""Controlled effects and incomplete sweeps on random, unrecorded guitar exercises."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

from fretisland.audio import SR
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.session import load, save

DEVELOPMENT = [(89, 95, 3, 0), (135, 112, 4, 3), (452, 126, 5, 1), (911, 138, 4, 2)]


def emit(length, rng, pitch, pickup, mute, ringing):
    """Damped vibrating string with a variable pickup response and a noisy attack."""
    time = np.arange(length) / SR
    f = 440 * 2 ** ((pitch - 69 + rng.uniform(-0.06, 0.06)) / 12)
    x = np.zeros(length)
    p = rng.uniform(0.07, 0.26)
    for k in range(1, min(17, int(9600 / f) + 1)):
        color = np.sin(np.pi * k * p) * np.sin(np.pi * k * pickup) / k**1.23
        envelope = np.exp(-(ringing + 0.74 * k + mute) * time)
        phase = k * f * (1 + 0.000019 * k**2) * time
        x += color * envelope * np.sin(2 * np.pi * phase + rng.uniform(-0.7, 0.7))
    x /= max(0.02, np.std(x[: min(len(x), 1000)]))
    x *= 1 - np.exp(-1000 * time)
    x += rng.normal(0, 0.35, len(x)) * np.exp(-time * 165)
    return x


def exercise(folder, seed, bpm, meter, capo, bars=12):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    beat = 60000 / bpm
    length = round(SR * (bars + 1) * meter * beat / 1000)
    y = np.zeros((3, length))
    labels = []
    patterns = [
        (43, 47, 50, 55, 62, 67),
        (45, 52, 57, 61, 64),
        (45, 52, 55, 60, 64),
        (40, 47, 52, 56, 59, 64),
        (50, 57, 62, 66),
        (48, 55, 60, 64, 67),
        (41, 48, 53, 57, 60, 65),
        (45, 52, 57, 60, 64),
        (46, 53, 58, 62, 65),
        (47, 54, 59, 62, 66),
        (42, 49, 54, 57, 61, 66),
        (43, 50, 55, 59, 62, 67),
    ]
    groups = [np.array(patterns[k]) + capo for k in rng.choice(len(patterns), 5, replace=False)]
    pick = rng.uniform(0.13, 0.41, 3)
    gain = rng.uniform(0.8, 1.2, 3)
    rate = rng.uniform(2.3, 5.0, 3)
    steps = meter * 2
    motif = rng.integers(50 + capo, 76 + capo, (5, steps))
    density = rng.uniform(0.44, 0.85)
    pattern = rng.random((5, steps)) < density
    pattern[:, 0] = True
    palette = rng.uniform(0.5, 2.2)

    def hit(lane, at, note, volume, mute=0, delay=0):
        start = round((at + delay) * SR / 1000)
        count = min(length - start, int(SR * 0.59))
        x = emit(count, rng, note, pick[lane], mute, rate[lane])
        y[lane, start : start + count] += x * gain[lane] * volume
        if lane != 2:
            labels.append(dict(ms=at, lane="lead" if lane == 0 else "rhythm", midi=int(note)))

    for bar in range(bars):
        j = (bar + bar // 5) % 5
        shape = groups[j]
        for i in range(steps):
            t = (1 + bar * meter + i * 0.5) * beat
            if not i % 2:
                hit(2, round(t), int(shape[0] - 12), 0.16)
            if rng.random() > 0.12 and not (bar % 7 == 3 and i >= 3):
                m = int(motif[j, i]) if i % 3 else int(shape[rng.integers(2, len(shape))])
                hit(0, round(t + rng.uniform(-21, 23)), m, 0.09 * palette)
            if bool(pattern[j, i]) != (rng.random() < 0.08):
                # Real brushes frequently omit strings on either side of the grip.
                if i % 2 == 1 and rng.random() < 0.85:
                    played = shape[::-1][: int(rng.integers(2, 5))]
                elif i and rng.random() < 0.35:
                    played = shape[: int(rng.integers(2, len(shape) + 1))]
                else:
                    played = shape
                mute = 23 if rng.random() < 0.19 else 0
                period = rng.uniform(2.5, 7.5)
                start = round(t + rng.uniform(-31, 11))
                for q, m in enumerate(played):
                    hit(1, start, int(m), rng.uniform(0.036, 0.067), mute, round(period * q))
    # Cabinet, mild drive, early reflections, and low-register leakage.
    scene = np.zeros((length, 2))
    for lane in [0, 1]:
        cutoff = rng.uniform(1500, 7200)
        z = sosfilt(butter(3, cutoff, fs=SR, output="sos"), y[lane])
        z = np.tanh(z * rng.uniform(1.1, 4.2))
        for side in [0, 1]:
            lag = int(rng.uniform(0.036, 0.13) * SR)
            ir = np.zeros(round(0.33 * SR))
            ir[0] = rng.uniform(0.7, 1.0)
            ir[lag] = rng.uniform(0.08, 0.28)
            ir[80:] += rng.normal(0, 0.008, len(ir) - 80) * np.exp(
                -np.arange(len(ir) - 80) / (0.12 * SR)
            )
            scene[:, side] += fftconvolve(z, ir)[:length]
    scene += rng.normal(0, 0.0008, scene.shape)
    clean = np.tanh(scene * 1.2)
    mixture = clean + y[2, :, None] * 0.95
    scene = clean + y[2, :, None] * rng.uniform(0.08, 0.50)
    channel = scene.mean(1)
    low = sosfilt(butter(2, 350, fs=SR, output="sos"), channel)
    for name, samples in [
        ("lead", 0.42 * channel - 0.23 * low),
        ("rhythm", 0.58 * channel + 0.23 * low),
        ("guitar", scene),
        ("mix", mixture),
    ]:
        sf.write(folder / (name + ".wav"), samples, SR, subtype="FLOAT")
    save(folder / "reference.json", labels)
    return labels


def case(root, spec, modes, **kwargs):
    seed, bpm, meter, capo = spec
    d = root / str(seed)
    signal = d / "signals"
    if not signal.exists():
        exercise(signal, *spec)
    rows = {}
    for mode in modes:
        score = calibrate(
            signal / "lead.wav",
            signal / "rhythm.wav",
            d / mode,
            guitar=signal / "guitar.wav",
            mix=signal / "mix.wav",
            bpm=bpm,
            meter=meter,
            capo=capo,
            decoder=mode,
            **kwargs,
        )
        labels = load(signal / "reference.json")
        result = dict(all=evaluate(score, labels))
        for lane in ("lead", "rhythm"):
            events = [e for e in score["events"] if e["lane"] == lane and e["midi"]]
            truth = [r for r in labels if r["lane"] == lane]
            result[lane] = evaluate(dict(sources=score["sources"], events=events), truth)
            if lane == "rhythm":
                result["width"] = [
                    len(truth) / len({r["ms"] for r in truth}),
                    sum(len(e["midi"]) for e in events) / max(1, len(events)),
                ]
        rows[mode] = result
        print(
            seed,
            mode,
            *(round(v, 2) for v in result["width"]),
            {k: v["f1"] for k, v in result.items() if k != "width"},
            flush=True,
        )
    save(d / "report.json", rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for spec in DEVELOPMENT:
        case(args.folder, spec, ["phrases", "adaptive"])


if __name__ == "__main__":
    main()
