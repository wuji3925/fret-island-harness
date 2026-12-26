"""Independent string-model regression scenes for two-player transcription.

Random technical exercises only. The voices use a filtered feedback delay,
pick-position comb, and separate time-varying gains. The pickup, timing,
string order and rests do not come from the detector's shape library.
"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

from fretisland.audio import SR
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.session import load, save

DEV = [(103, 4, 2, 0), (204, 3, 3, 2), (305, 5, 2, 1), (406, 4, 2, 4)]


def string(rng, m, length, pick, drive, attack):
    """Short plucked string excitation, linear fractional delay, damped loop."""
    freq = 440 * 2 ** ((m - 69 + rng.uniform(-0.045, 0.045)) / 12)
    delay = SR / freq - 0.5
    n = int(delay)
    frac = delay - n
    period = rng.normal(size=n + 1)
    period = period - np.roll(period, max(1, int(pick * n)))
    period = lfilter([0.48], [1.0, -0.52], period)
    period -= period.mean()
    x = np.zeros(length)
    x[: len(period)] = period
    # Near-rigid reflection with high-frequency damping at the bridge.
    feedback = np.zeros(n + 3)
    feedback[0] = 1
    feedback[n:] = -0.985 * np.array([(1 - frac) * 0.5, 0.5, frac * 0.5])
    x = lfilter([1.0], feedback, x)
    t = np.arange(length) / SR
    x *= (1 - np.exp(-420 * t)) * np.exp(-2.2 * t)
    x = np.tanh(x * drive)
    x += rng.normal(0, attack, len(x)) * np.exp(-170 * t)
    return x / max(1e-4, np.sqrt(np.mean(x[: int(0.07 * SR)] ** 2)))


def generate(folder, seed, meter, div, capo, bars=12):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    bpm = int(rng.integers(83, 147))
    # Ground truth beat times are used for both decoders in this isolation test.
    intervals = (60000 / bpm) * (1 + 0.033 * np.sin(np.arange(bars * meter + meter) / 5))
    beats = np.r_[0, np.cumsum(intervals)].round().astype(int).tolist()
    y = np.zeros((2, int(beats[-1] * SR / 1000)))
    specs = [
        (rng.uniform(0.11, 0.35), rng.uniform(0.8, 3.6), rng.uniform(0.03, 0.17)),
        (rng.uniform(0.08, 0.28), rng.uniform(0.8, 1.65), rng.uniform(0.09, 0.46)),
    ]
    grips = [
        (45, 52, 55, 60, 64),
        (47, 54, 57, 62, 66),
        (48, 52, 55, 60, 64),
        (50, 57, 62, 65),
        (43, 47, 50, 55, 62, 67),
        (40, 47, 50, 55, 59, 64),
        (41, 48, 53, 57, 60, 65),
        (45, 52, 57, 59, 64),
        (50, 57, 60, 66),
        (42, 49, 54, 57, 61, 66),
    ]
    plan = rng.choice(len(grips), 5, replace=False)
    chords = [np.array(grips[i]) + capo for i in plan]
    notes = rng.integers(54 + capo, 74 + capo, (5, meter * div))
    lift = rng.uniform(0, 0.12) if div == 2 else 0
    lead_gain = rng.uniform(0.68, 1.42)
    labels = []

    def add(track, t, m, amp, position=0):
        ms = t + 5 * position
        start = round(ms * SR / 1000)
        n = min(round(SR * rng.uniform(0.30, 0.56)), y.shape[-1] - start)
        y[track, start : start + n] += 0.047 * amp * string(rng, m, n, *specs[track])
        labels.append(dict(ms=t, midi=int(m), lane="rhythm" if track else "lead"))

    for bar in range(bars):
        k = (bar + bar // 6) % len(chords)
        group = chords[k]
        for p in range(meter * div):
            b = 1 + bar * meter + p // div
            off = p % div
            t = beats[b] + (off / div + (lift if off else 0.0)) * intervals[b]
            if bar % 6 != 3 and rng.random() > (0.25 if bar % 3 else 0.10):
                m = int(notes[k, p]) if p % 4 else int(group[-1])
                add(0, round(t + rng.uniform(-20, 23)), m, lead_gain * rng.uniform(0.6, 1.32))
            if bar % 7 != 5 and (p == 0 or rng.random() < (0.35 if off else 0.81)):
                stroke = group if not off else group[::-1][: int(rng.integers(2, 6))]
                start = round(t + rng.uniform(-30, 22))
                for j, m in enumerate(stroke):
                    add(1, start, int(m), rng.uniform(0.32, 0.81), j)
    scene = np.zeros((2, y.shape[1]))
    for side, channel in enumerate(scene):
        for i, source in enumerate(y):
            channel += source * (1 if side == i else 0.91)
            for _ in range(5):
                lag = int(rng.integers(10, SR // 8))
                channel[lag:] += rng.uniform(-0.13, 0.13) * source[:-lag]
        channel += rng.normal(0, 0.00035, len(channel))
    scene = 0.6 * np.tanh(1.6 * scene)
    mono = scene.mean(0)
    first = 0.30 * mono + 0.17 * y[0]
    for name, data in [("lead", first), ("rhythm", mono - first), ("guitar", scene.T)]:
        sf.write(folder / (name + ".wav"), data, SR, subtype="FLOAT")
    save(folder / "beats.json", beats)
    save(folder / "reference.json", labels)
    return bpm


def case(folder, spec, decoders, **kwargs):
    seed, meter, div, capo = spec
    folder = folder / str(seed)
    d = folder / "signal"
    generate(d, *spec)
    results = {}
    for decoder in decoders:
        take = folder / decoder
        score = calibrate(
            d / "lead.wav",
            d / "rhythm.wav",
            take,
            guitar=d / "guitar.wav",
            beats=load(d / "beats.json"),
            meter=meter,
            capo=capo,
            decoder=decoder,
            **kwargs,
        )
        truth = load(d / "reference.json")
        r = results[decoder] = dict(all=evaluate(score, truth))
        for lane in ["lead", "rhythm"]:
            r[lane] = evaluate(
                dict(
                    sources=score["sources"],
                    events=[e for e in score["events"] if e["lane"] == lane],
                ),
                [e for e in truth if e["lane"] == lane],
            )
        v = load(take / "calibration.json")["views"]
        print(seed, decoder, v["decoder"], {k: m["f1"] for k, m in r.items()}, flush=True)
    save(folder / "metrics.json", results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    for spec in DEV:
        case(args.folder, spec, ["local", "phrases"])


if __name__ == "__main__":
    main()
