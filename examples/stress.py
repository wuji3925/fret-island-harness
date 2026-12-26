"""Deterministic calibration exercise with stereo bleed, light brushes and rests.

No model, sample library or internet connection is used. Run from a checkout
with an installed package: python examples/stress.py runs/check
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from fretisland.audio import SR
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.session import load, save, start


def exercise(folder, seed=21, bpm=103, meter=3, repeats=4, swap=False, leak=0.72):
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    period = 60000 / bpm
    count = 3 * meter * 2
    duration = round(period * (1 + count * repeats / 2))
    lead, rhythm = np.zeros((2, round(duration * SR / 1000)))
    # A random string exercise. Generate the phrase once, then vary timing, dynamics and rests.
    pitches = rng.integers(51, 78, count)
    chords = [
        (45, 52, 57, 61, 64),
        (41, 48, 53, 57, 60, 65),
        (50, 57, 62, 65),
        (40, 47, 52, 56, 59, 64),
        (48, 52, 55, 60, 64),
    ]
    points = rng.choice(len(chords), size=3, replace=False)
    labels = []
    drops = []

    def hit(y, ms, m, amp):
        i = round(ms * SR / 1000)
        x = np.arange(min(len(y) - i, int(SR * 0.48))) / SR
        f = 440 * 2 ** ((m - 69 + rng.uniform(-0.04, 0.04)) / 12)
        tone = np.zeros(len(x))
        for p in range(1, 9):
            if f * p > 9200:
                continue
            phase = 2 * np.pi * f * p * x * (1 + 0.00002 * p**2) + rng.uniform(0, 6.28)
            tone += (1 / p) ** rng.uniform(0.85, 1.45) * np.sin(phase) * np.exp(-x * (p + 4))
        tone += rng.normal(size=len(x)) * 0.19 * np.exp(-175 * x)
        y[i : i + len(x)] += amp * (1 - np.exp(-990 * x)) * tone

    for n in range(count * repeats):
        p, j = divmod(n, count)
        at = 0.45 * period + n * period / 2
        a = round(at + rng.uniform(-22, 17))
        b = round(at + rng.uniform(-32, 14))
        soft = (j + p * 3) % 7 == 1
        if p == 1 and j in (1, count - 3):
            drops.append(a)
        elif j != count - 1:
            hit(lead, a, pitches[j], rng.uniform(0.095, 0.185) * (0.42 if soft else 1))
            labels.append(dict(ms=a, midi=int(pitches[j]), lane="lead"))
        if j % 2 == 0 or (j + p) % 5 == 1:
            chord = chords[points[j // (2 * meter)]]
            run = chord if j % 2 == 0 else chord[::-1][:3]
            for k, m in enumerate(run):
                hit(rhythm, b + k * 5, m, rng.uniform(0.04, 0.08) * (0.7 if j % 2 else 1))
                labels.append(dict(ms=b, midi=m, lane="rhythm"))
    # A delayed copy is not a new pick. The first estimated part misses a fraction
    # of the melody, exactly compensated in the second. Panning is independently flipped.
    lag = round(0.18 * SR)
    lead[lag:] += lead[:-lag] * 0.12
    pair = np.stack([lead + 0.27 * rhythm, 0.29 * lead + rhythm])
    pair += rng.normal(0, 0.001, pair.shape)
    if swap:
        pair = pair[::-1]
    paths = {}
    for name, y in [
        ("lead", (1 - leak) * lead + 0.11 * rhythm),
        ("rhythm", 0.89 * rhythm + leak * lead),
        ("stereo", pair.T),
    ]:
        paths[name] = folder / (name + ".wav")
        sf.write(paths[name], y, SR, subtype="FLOAT")
    save(folder / "labels.json", labels)
    return paths, labels, drops


def check(root, seed, bpm, meter, swap, leak=0.72, onsets=None, model=None, device="cpu"):
    paths, labels, rests = exercise(root / "signals", seed, bpm, meter, swap=swap, leak=leak)
    classic = start(
        paths["lead"],
        root / "classic",
        rhythm=paths["rhythm"],
        bpm=bpm,
        meter=meter,
        onsets=onsets,
        model=model,
        device=device,
    )
    score = calibrate(
        paths["lead"],
        paths["rhythm"],
        root / "refined",
        guitar=paths["stereo"],
        bpm=bpm,
        meter=meter,
        onsets=onsets,
        model=model,
        device=device,
    )
    audit = load(root / "refined/calibration.json")
    stats = {
        k: evaluate(s, labels)
        for k, s in {
            "classic": classic,
            **{
                key: dict(events=events, sources=score["sources"])
                for key, events in audit["stages"].items()
            },
        }.items()
    }
    print(
        seed,
        bpm,
        meter,
        swap,
        audit["views"]["selected"],
        {k: v["f1"] for k, v in stats.items()},
        flush=True,
    )
    assert stats["rendered"] == evaluate(score, labels)
    false = sum(
        any(e["lane"] == "lead" and abs(e["ms"] - t) < 60 and e["midi"] for e in score["events"])
        for t in rests
    )
    save(root / "metrics.json", {"scores": stats, "false_in_rests": false})
    return stats, false


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for seed, bpm, meter, swap in [(21, 103, 3, False), (17, 91, 5, True), (101, 144, 4, False)]:
        check(args.folder / str(seed), seed, bpm, meter, swap)


if __name__ == "__main__":
    main()
