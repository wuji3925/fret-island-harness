"""Generate short, random guitar *exercises* with overlapping timbres and leakage.

Independent of the inference chord dictionary. No recording or tablature is read.
Only the two guitar attack lists are labels. Bass, percussion, room and amplifier
effects are irregular nuisance sources, not reasons to insert guitar notes.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from fretisland.audio import SR
from fretisland.session import save


def _pickup(rng, note, size, position, stretch, vibrato, mute):
    time = np.arange(size, dtype=np.float32) / SR
    freq = 440 * 2 ** ((note - 69 + rng.normal(0, 0.039)) / 12)
    phase = (
        time
        + 0.00037 * (1 - np.exp(-35 * time))
        + vibrato * rng.uniform(0.00007, 0.00026) * np.sin(2 * np.pi * rng.uniform(4, 7) * time)
    ) * (freq * 2 * np.pi)
    pick = rng.uniform(0.06, 0.40)
    order = np.arange(1, min(21, int(9800 / freq) + 1))
    weight = np.sin(np.pi * position * order) * np.sin(np.pi * pick * order)
    weight /= order ** rng.uniform(1.25, 1.82)
    y = np.zeros(size, dtype=np.float32)
    base = rng.uniform(2.3, 6.9) + mute
    for i, w in zip(order, weight, strict=True):
        mult = float(i * (1.0 + i * i * stretch))
        y += (
            float(w)
            * np.sin(phase * mult + rng.uniform(-0.7, 0.7))
            * np.exp(-float(base + 0.55 * i) * time)
        )
    y /= max(0.018, np.std(y[:900]))
    y *= 1.0 - np.exp(-rng.uniform(580, 1700) * time)
    return y + rng.normal(0, rng.uniform(0.1, 0.5), size) * np.exp(-rng.uniform(110, 240) * time)


def _speaker(signal, gain, rng):
    cut = rng.uniform(1450, 7400)
    band = butter(2, [rng.uniform(65, 165), cut], btype="bandpass", fs=SR, output="sos")
    bias = rng.uniform(-0.18, 0.18)
    dry = lfilter([1.0, -rng.uniform(-0.12, 0.76)], [1.0], signal)
    drive = np.tanh(dry * gain + bias) - np.tanh(bias)
    y = sosfilt(band, drive)
    return y / max(0.025, np.std(y))


def _room(x, rng):
    kernel = np.zeros(int(0.31 * SR))
    kernel[0] = 1.0
    for _ in range(6):
        kernel[int(SR * rng.uniform(0.005, 0.18))] += rng.uniform(-0.16, 0.19)
    kernel[80:] += rng.normal(0, 0.007, len(kernel) - 80) * np.exp(
        -np.arange(len(kernel) - 80) / (0.14 * SR)
    )
    return fftconvolve(x, kernel)[: len(x)]


def exercise(folder, seed, bpm, meter, div, capo, bars=10):
    """Choose a new tempo, hand position, gain and stroke vocabulary per scene."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    slot = 60000 / (bpm * div)
    steps = meter * div
    length = round((bars + 1) * steps * slot * SR / 1000)
    # Lowest to highest, in physical string order. Include power chords and add9s.
    tuning = np.array([40, 45, 50, 55, 59, 64]) + capo
    vocabulary = [
        [0, 2, 2, 1, 0, 0],
        [0, 2, 2, 0, 0, 0],
        [0, 2, 0, 1, 0, 0],
        [0, 2, 2, -1, -1, -1],
        [-1, 0, 2, 2, 2, 0],
        [-1, 0, 2, 2, 1, 0],
        [-1, 0, 2, 0, 1, 0],
        [-1, 0, 2, 2, 0, 0],
        [-1, 3, 2, 0, 1, 0],
        [-1, 3, 2, 0, 3, 3],
        [3, 2, 0, 0, 0, 3],
        [3, 2, 0, 0, 3, 3],
        [-1, -1, 0, 2, 3, 2],
        [-1, -1, 0, 2, 3, 1],
        [-1, 0, 2, 2, 3, 0],
        [0, 2, 2, 2, 0, 0],
    ]
    shapes = []
    for i in rng.choice(len(vocabulary), 6, replace=False):
        frets = np.array(vocabulary[i])
        move = int(rng.integers(0, 6)) if i < 8 and rng.random() < 0.62 else 0
        shapes.append((tuning + frets + move)[frets >= 0])
    y = np.zeros((4, length))
    labels = []
    positions = rng.uniform(0.09, 0.31, 3)
    stiffness = rng.uniform(0.000001, 0.000056, 3)
    riff = rng.integers(51 + capo, 75 + capo, (6, steps))
    density = rng.uniform([0.43, 0.35], [1.0, 0.93])
    hit = rng.random((6, steps, 2)) < density
    hit[:, 0, 1] = True
    half = rng.uniform(0.09, 0.72)
    swing = rng.uniform(-0.04, 0.11) if div == 2 else 0
    short = rng.uniform(0.04, 0.29)
    width = rng.uniform(2, 8)
    offset = rng.uniform(-19, 11, 2)
    level_lead = rng.uniform(0.56, 1.55)

    def note(k, ms, pitch, delay, vol, mute=0.0):
        start = round((ms + delay) * SR / 1000)
        n = min(length - start, round(SR * rng.uniform(0.26, 0.63)))
        x = _pickup(rng, pitch, n, positions[k], stiffness[k], k == 0, mute)
        fade = min(n, round(0.022 * SR))
        x[-fade:] *= np.linspace(1, 0, fade)
        y[k, start : start + n] += vol * x
        if k < 2:
            labels.append(dict(ms=ms, midi=int(pitch), lane="rhythm" if k else "lead"))

    def click(t, low):
        start = round(t * SR / 1000)
        n = min(length - start, round(0.22 * SR))
        x = np.arange(n) / SR
        noise = rng.normal(0, 0.38, n)
        if low:
            noise += np.sin(2 * np.pi * (53 * x + 2.3 * (1 - np.exp(-32 * x))))
        y[3, start : start + n] += noise * np.exp(-rng.uniform(20, 85) * x)

    for bar in range(bars):
        j = (bar + bar // 7) % 6
        group = shapes[j]
        silent = rng.choice([-1, -1, -1, -1, 0, 1])
        for z in range(steps):
            up = z % div != 0
            t = (div + bar * steps + z + (swing if up else 0.0)) * slot
            if not up:
                note(2, round(t), group[0] - 12, 0, 0.19)
            if rng.random() < 0.72:
                click(t + float(rng.uniform(-9, 9)), not up)
            if silent != 0 and hit[j, z, 0] != (rng.random() < 0.09):
                p = rng.choice(group[1:]) if rng.random() < 0.27 else riff[j, z]
                at = round(t + offset[0] + rng.uniform(-16, 19))
                note(
                    0, at, p, 0, rng.uniform(0.078, 0.165), 14 if rng.random() < short * 0.5 else 0
                )
            if silent != 1 and hit[j, z, 1] != (rng.random() < 0.07):
                high_first = bool(up) != (rng.random() < 0.2)
                stroke = group[::-1] if high_first else group
                if rng.random() < (0.72 if high_first else half):
                    stroke = stroke[: int(rng.integers(2, len(group) + 1))]
                mute = rng.uniform(13.0, 27.0) if rng.random() < short else 0
                at = round(t + offset[1] + rng.uniform(-20, 12))
                period = width * rng.uniform(0.78, 1.21)
                for i, p in enumerate(stroke):
                    note(1, at, p, round(i * period), rng.uniform(0.034, 0.091), mute)
    lead = _speaker(y[0], rng.uniform(1.4, 16), rng) * level_lead
    rhythm = _speaker(y[1], rng.uniform(1.1, 15), rng)
    pan = rng.uniform(-0.55, 0.55, 2)
    scene = np.zeros((length, 2))
    for i, stem in enumerate([lead, rhythm]):
        for side in (0, 1):
            scene[:, side] += _room(stem, rng) * (1 + (2 * side - 1) * pan[i])
    guitar = np.tanh(0.16 * scene)
    full = guitar + (0.88 * y[2] + 0.24 * y[3])[:, None]
    guitar += (rng.uniform(0.00, 0.34) * y[2] + rng.uniform(0.00, 0.13) * y[3])[:, None]
    guitar += rng.normal(0, 0.0008, guitar.shape)
    shared = guitar.mean(1)
    a = 0.36 * shared + rng.uniform(0.0, 0.055) * lead
    for name, data in [("lead", a), ("rhythm", shared - a), ("guitar", guitar), ("mix", full)]:
        sf.write(folder / (name + ".wav"), data, SR, subtype="FLOAT")
    save(folder / "reference.json", labels)
    return labels
