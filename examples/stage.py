"""Fresh stress test for doubled guitars, timing drift and pitch overlap.

Each exercise uses moving barre shapes, hand offsets and a short delay loop.
Both players can play the same note. All input signals are synthesized here.
No output of the decoder is used to generate the exercise.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, sosfilt

from examples.amplified import _room
from examples.strings import string
from fretisland.audio import SR
from fretisland.session import save


def _rig(rng):
    """Finite pick bank, with different bodies and local pitch envelopes."""
    pick = rng.uniform(0.09, 0.41)
    bright = rng.uniform(0.67, 2.75)
    cutoff = rng.uniform(1900, 7300)
    colour = butter(2, [rng.uniform(66, 220), cutoff], btype="bandpass", fs=SR, output="sos")
    tilt = rng.uniform(-0.14, 0.76)
    power = rng.uniform(0.43, 2.64)
    waves = {}
    offset = rng.uniform(-0.13, 0.13)
    bend = rng.uniform(0.003, 0.041)

    def play(m):
        if m not in waves:
            w = string(rng, m + offset, int(SR * 0.93), pick, bright, 0.12)
            t = np.arange(len(w))
            # A short scoop into the note and a slight vibrato.
            rate = 1 - bend * np.exp(-33 * t / SR) + rng.uniform(0, 0.005) * np.sin(33 * t / SR)
            q = np.cumsum(rate) - rate[0]
            waves[m] = np.interp(q, t, w, right=0.0)
        return waves[m]

    def amp(raw):
        y = np.tanh(lfilter([1, -tilt], [1], raw) * power)
        y = sosfilt(colour, y)
        return y / max(0.01, np.std(y))

    return play, amp


def _shape(rng, capo):
    # Movable barre, suspended or three-string grip. A partial brush can
    # start on a middle string or reverse its direction.
    shapes = [
        (40, 47, 52, 56, 59, 64),
        (40, 47, 52, 55, 59, 64),
        (40, 47, 52, 57, 59, 64),
        (40, 47, 50, 56, 59, 64),
        (45, 52, 57, 61, 64),
        (45, 52, 57, 60, 64),
        (45, 52, 57, 59, 64),
        (45, 52, 55, 61, 64),
        (40, 47, 52),
        (45, 52, 57),
    ]
    shape = shapes[int(rng.integers(len(shapes)))]
    return np.array(shape) + capo + int(rng.integers(0, 8))


def exercise(folder, seed, bpm, meter, div, capo, bars=12):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    length = meter * (bars + 1)
    phase = np.arange(length) * rng.uniform(0.2, 0.5)
    duration = 60000 / bpm * (1 + np.sin(phase) * rng.uniform(0.01, 0.065))
    beats = np.r_[0, np.cumsum(duration)].round().astype(int)
    # The supplied clock is a noisy measurement, not the generation clock.
    detected = beats.copy()
    detected[1:-1] += rng.integers(-21, 22, len(beats) - 2)
    n = round(beats[-1] * SR / 1000)
    tracks = np.zeros((5, n))
    rigs = [_rig(rng) for _ in range(3)]
    shapes = [_shape(rng, capo) for _ in range(6)]
    motif = rng.integers(50 + capo, 75 + capo, (6, meter * div))
    density = rng.uniform([0.58, 0.46], [1.0, 0.91])
    flags = rng.random((6, meter * div, 2)) < density
    flags[:, 0, :] = True
    common = rng.uniform(0.18, 0.66)
    displacement = rng.uniform(-17, 14, 2)
    accent = rng.uniform(-9, 13)
    spacing = rng.uniform(2.2, 8.1)
    swing = rng.uniform(0, 0.13) if div == 2 else 0
    ref = []

    def strike(lane, time, mid, volume, ms):
        wave = rigs[lane][0](mid)
        a = round(time * SR / 1000)
        k = min(len(wave), round(ms * SR / 1000), n - a)
        chunk = wave[:k].copy()
        fade = min(430, k // 3)
        chunk[-fade:] *= np.linspace(1, 0, fade)
        tracks[lane, a : a + k] += volume * chunk

    for bar in range(bars):
        pat = (bar + bar // 6) % 6
        for i in range(meter * div):
            j = 1 + bar * meter + i // div
            step = duration[j] / div
            frac = i % div
            t = beats[j] + (frac + swing * int(frac != 0)) * step
            chord = shapes[(pat + int(bar % 3 == 1 and i >= meter * div // 2)) % 6]
            if not frac:
                a = round(t * SR / 1000)
                clock = np.arange(round(duration[j] * SR / 1000)) / SR
                bass = 2 * np.pi * 440 * 2 ** ((chord[0] - 12 - 69) / 12)
                tracks[3, a : a + len(clock)] += np.tanh(2.5 * np.sin(bass * clock)) * np.exp(
                    -4 * clock
                )
                kick = np.sin(2 * np.pi * (55 * clock + 1 - np.exp(-62 * clock)))
                tracks[4, a : a + len(clock)] += kick * np.exp(-38 * clock)
            a = round(t * SR / 1000)
            hat = rng.normal(0, 0.43, round(SR * 0.065))
            tracks[4, a : a + len(hat)] += hat * np.exp(-np.arange(len(hat)) * 95 / SR)
            if flags[pat, i, 0] and not (bar == 3 and i > 0):
                pitch = int(rng.choice(chord)) if rng.random() < common else int(motif[pat, i])
                onset = round(t + displacement[0] + rng.uniform(-16, 16))
                strike(0, onset, pitch, rng.uniform(0.56, 1.35), step * rng.uniform(0.7, 1.45))
                ref.append(dict(ms=onset, midi=pitch, lane="lead"))
            if flags[pat, i, 1] and not (bar == 5 and i > 0):
                played = chord[::-1] if (frac > 0) != (rng.random() < 0.14) else chord
                if len(played) > 3 and rng.random() < (0.68 if frac else 0.38):
                    first = int(rng.integers(0, min(3, len(played) - 2)))
                    played = played[first : int(rng.integers(first + 2, len(played) + 1))]
                onset = round(t + displacement[1] + accent + rng.uniform(-18, 18))
                twin = rng.uniform(-12, 21)
                ring = step * rng.uniform(0.72, 1.63)
                for h, note in enumerate(played):
                    stamp = onset + spacing * h
                    gain = rng.uniform(0.21, 0.52)
                    strike(1, stamp, int(note), gain, ring)
                    strike(2, stamp + twin + rng.uniform(-2, 4), int(note), gain, ring)
                    ref.append(dict(ms=onset, midi=int(note), lane="rhythm"))
    sounds = [amp(tracks[i]) for i, (_, amp) in enumerate(rigs)]
    scene = np.zeros((n, 2))
    parts = np.zeros((n, 2))
    strength = [rng.uniform(0.54, 1.35), 1.0, rng.uniform(0.12, 0.76)]
    pan = [rng.uniform(-0.5, 0.5), rng.uniform(-0.8, -0.1), rng.uniform(0.08, 0.78)]
    for i, raw in enumerate(sounds):
        y = raw * strength[i]
        parts[:, int(i > 0)] += y
        for k in (0, 1):
            wet = _room(y, rng)
            scene[:, k] += wet * (1 + (2 * k - 1) * pan[i])
    band = np.tanh(scene * 0.17 + (0.25 * tracks[3] + 0.29 * tracks[4])[:, None])
    scene = np.tanh(
        scene * 0.17
        + (rng.uniform(0, 0.095) * tracks[3] + rng.uniform(0.028, 0.099) * tracks[4])[:, None]
    )
    mid = scene.mean(1)
    first = mid * 0.45 + rng.uniform(0.005, 0.044) * parts[:, 0]
    for name, y in [("guitar", scene), ("mix", band), ("lead", first), ("rhythm", mid - first)]:
        sf.write(folder / (name + ".wav"), y, SR, subtype="FLOAT")
    save(folder / "beats.json", detected.tolist())
    save(folder / "reference.json", ref)
    return ref
