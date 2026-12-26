"""Random picking and brush exercise for testing a shared stereo scene.

The music here is a collection of short technical exercises generated from
a PRNG, with timing jitter and pick noise. There is no recorded music.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

from fretisland.audio import SR
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.session import save


def exercise(folder, seed, bpm=115, meter=4, div=2, bars=12, capo=0):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=False)
    beat = 60000 / bpm
    slot = beat / div
    length = round((bars + 1) * meter * beat * SR / 1000)
    layers = np.zeros((2, length))
    labels = []
    # Rotate shapes without privileging one key. Lead drills share some chord tones.
    shapes = [
        (40, 47, 52, 55, 59, 64),
        (45, 52, 57, 60, 64),
        (50, 57, 62, 66),
        (48, 52, 55, 60, 64),
        (43, 47, 50, 55, 59, 67),
        (45, 52, 57, 61, 64),
        (46, 53, 58, 62, 65),
        (42, 49, 54, 57, 61, 66),
        (47, 54, 59, 62, 66),
    ]
    seq = rng.choice(len(shapes), 4, replace=False)
    motif = rng.integers(0, 8, (4, meter * div))
    brush = rng.random((4, meter * div)) < np.tile(np.linspace(0.80, 0.38, div), meter)
    brush[:, 0] = True
    balance = rng.uniform(0.85, 1.6)

    def hit(track, t, m, volume):
        start = round(t * SR / 1000)
        dur = min(length - start, round(SR * slot / 1000 * rng.uniform(1.22, 2.8)))
        x = np.arange(dur) / SR
        y = np.zeros(dur)
        f = 440 * 2 ** ((m - 69 + rng.uniform(-0.03, 0.03)) / 12)
        for i in range(1, 13):
            if i * f > 10000:
                break
            phase = x * 2 * np.pi * f * i * (1 + 0.000012 * i**2)
            y += (
                i ** (-1.45 if track == 0 else -1.10)
                * np.sin(phase + rng.random() * 6.28)
                * np.exp(-(i + 3) * x)
            )
        noise = rng.normal(size=dur)
        y += lfilter([1, -0.85], [1], noise) * np.exp(-180 * x) * (0.065 if track == 0 else 0.22)
        layers[track, start : start + dur] += volume * y * (1 - np.exp(-1200 * x))

    for j in range(bars):
        k = j % 4
        pitches = np.array(shapes[seq[k]]) + capo
        choices = [*pitches[1:], *rng.integers(58 + capo, 76 + capo, 5)]
        for i in range(meter * div):
            center = beat + (j * meter * div + i) * slot
            lt = round(center + rng.uniform(-23, 14))
            rt = round(center + rng.uniform(-38, 6))
            if not (j % 5 == 3 and i >= meter * div - 2):
                m = int(choices[motif[k, i]])
                hit(0, lt, m, balance * (0.052 if rng.random() < 0.15 else 0.122))
                labels.append(dict(ms=lt, midi=m, lane="lead"))
            if bool(brush[k, i]) != (rng.random() < 0.07):
                run = pitches if i % div == 0 else pitches[::-1][: rng.integers(3, 5)]
                for q, m in enumerate(run):
                    hit(1, rt + 6 * q, int(m), rng.uniform(0.034, 0.079))
                    labels.append(dict(ms=rt, midi=int(m), lane="rhythm"))
    # Dual mono with early reflections and stereo decorrelation, so neither
    # channel can be relied on to carry a single instrument.
    spread = np.zeros((2, length))
    for y in layers:
        lag = round(SR * rng.uniform(0.09, 0.22))
        y[lag:] += 0.18 * y[:-lag]
        for z in spread:
            z += y
            for _ in range(9):
                m = rng.integers(7, 1300)
                z[m:] += rng.uniform(-0.16, 0.16) * y[:-m]
    spread += rng.normal(0, 0.0006, spread.shape)
    spread = 0.48 * np.tanh(2.6 * spread)
    # Intentionally poor initial separator. Most tones co-occur in both views.
    pre = spread.mean(0)
    first = lfilter([0.12, -0.08], [1, -0.72], pre)
    outputs = {}
    for name, data in (("lead", first), ("rhythm", pre - first), ("guitar", spread.T)):
        outputs[name] = folder / (name + ".wav")
        sf.write(outputs[name], data, SR, subtype="FLOAT")
    save(folder / "labels.json", labels)
    return outputs, labels


def run_case(root, seed, bpm, meter, div, capo=0, **kwargs):
    paths, truth = exercise(root / "signals", seed, bpm, meter, div, capo=capo)
    report = {}
    for decoder in ("local", "phrases"):
        sc = calibrate(
            paths["lead"],
            paths["rhythm"],
            root / decoder,
            guitar=paths["guitar"],
            bpm=bpm,
            meter=meter,
            capo=capo,
            decoder=decoder,
            **kwargs,
        )
        report[decoder] = {"all": evaluate(sc, truth)}
        for lane in ["lead", "rhythm"]:
            report[decoder][lane] = evaluate(
                dict(sources=sc["sources"], events=[e for e in sc["events"] if e["lane"] == lane]),
                [r for r in truth if r["lane"] == lane],
            )
    save(root / "metrics.json", report)
    print(
        seed,
        bpm,
        meter,
        div,
        capo,
        {d: {k: m["f1"] for k, m in values.items()} for d, values in report.items()},
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--holdout", action="store_true", help="Use six additional fixed validation seeds"
    )
    args = parser.parse_args()
    development = [(17, 96, 3, 2, 0), (31, 118, 4, 2, 2), (6, 107, 4, 3, 0), (73, 134, 5, 2, 1)]
    validation = [
        (3049, 82, 3, 2, 3),
        (7591, 136, 4, 2, 1),
        (4603, 99, 5, 2, 4),
        (9757, 111, 4, 3, 0),
        (2371, 152, 3, 2, 0),
        (8765, 105, 5, 3, 2),
    ]
    for case in validation if args.holdout else development:
        run_case(args.folder / str(case[0]), *case)


if __name__ == "__main__":
    main()
