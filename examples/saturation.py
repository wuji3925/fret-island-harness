"""Out-of-distribution exercises with missing fundamentals and saturation.

The two players have different pickups and finger positions. Each string may
saturate on its own or be summed before the amplifier. No sampled instruments,
recordings or fret assignments from the decoder are used.
"""

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, sosfilt

from examples.amplified import _room
from fretisland.audio import SR
from fretisland.session import save


def _instrument(rng, high_gain):
    """One timbre for a run, with correlated partial strength across frets."""
    pickup = rng.uniform(0.047, 0.32)
    pick = rng.uniform(0.08, 0.46)
    brightness = rng.uniform(0.43, 1.41)
    missing = rng.uniform(0.008, 0.21) if rng.random() < 0.55 else rng.uniform(0.42, 1.5)
    partials = np.arange(1, 25)
    phase = rng.uniform(-0.86, 0.86, len(partials))
    stretch = rng.uniform(0.000002, 0.000071)
    per_string = rng.random() < 0.71
    cabinet = rng.uniform(2300, 7700)
    drive = rng.uniform(2.5, 14) if high_gain else rng.uniform(0.24, 2)
    detune = rng.uniform(-0.095, 0.095)
    noise = rng.uniform(0.08, 0.8)
    short = rng.uniform(3.2, 9)
    gain = rng.normal(0, 0.45, len(partials))
    hp = rng.uniform(60, 260)
    color = butter(2, [hp, cabinet], btype="bandpass", fs=SR, output="sos")
    impulse = butter(1, 1300, fs=SR, btype="highpass", output="sos")
    bank = {}

    def tone(m):
        if m in bank:
            return bank[m]
        t = np.arange(round(SR * 0.85), dtype="f") / SR
        f = 440 * 2 ** ((m - 69 + detune + rng.uniform(-0.05, 0.05)) / 12)
        y = np.zeros_like(t)
        # Pluck-to-pickup geometry and a different colour in each register.
        slope = pickup * 2 ** ((m - 54) / 36)
        level = (
            np.sin(slope * np.pi * partials)
            * np.sin(pick * np.pi * partials)
            * np.exp(gain)
            * partials ** (-brightness)
        )
        level[0] *= missing
        level[1:] *= rng.lognormal(0, 0.21, len(partials) - 1)
        time = (
            t
            + 0.00023 * (1 - np.exp(-45 * t))
            + rng.uniform(0, 0.00017) * np.sin(2 * np.pi * 5.2 * t)
        )
        for k, w, angle in zip(partials, level, phase, strict=True):
            if f * k >= 9800:
                break
            a = float(k)
            arg = (2 * np.pi * a * f * (1 + stretch * a * a)) * time + float(angle)
            y += float(w) * np.sin(arg) * np.exp(-(short + 0.64 * a) * t)
        y /= max(0.012, np.std(y[:1500]))
        y *= 1 - np.exp(-rng.uniform(450, 1800) * t)
        if per_string:
            y = np.tanh(y * drive)
        y = sosfilt(color, y)
        y /= max(0.01, np.std(y[:1800]))
        scrape = sosfilt(impulse, rng.normal(0, noise, len(t)))
        y += scrape * np.exp(-135 * t)
        bank[m] = y
        return y

    def amp(y):
        x = lfilter([1, -rng.uniform(-0.1, 0.52)], [1, -rng.uniform(0, 0.60)], y)
        if not per_string:
            x = sosfilt(color, np.tanh(x * drive * 4))
        return x / max(0.007, np.std(x))

    return tone, amp


def exercise(folder, seed, bpm, meter, div, capo, bars=10, *, clean=False):
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    beat = 60000 / bpm
    count = div * meter
    n = round((bars + 1) * meter * beat * SR / 1000)
    tracks = np.zeros((4, n))
    labels = []
    parts = [_instrument(rng, rng.random() < 0.68) for _ in (0, 1)]
    shapes = [
        (40, 47, 52, 56, 59, 64),
        (40, 47, 50, 55, 59, 64),
        (45, 52, 55, 61, 64),
        (45, 52, 57, 60, 64),
        (43, 47, 50, 55, 59, 67),
        (43, 50, 55, 59, 62, 67),
        (48, 52, 55, 62, 67),
        (48, 52, 55, 60, 64),
        (47, 54, 59, 62, 66),
        (50, 57, 62, 66),
        (50, 57, 62, 65),
        (50, 57, 62, 67),
        (40, 47, 52),
        (43, 50, 55),
        (45, 52, 57),
        (48, 55, 60),
    ]
    power = 16 if rng.random() < 0.25 else 12
    palette = [np.array(shapes[k]) + capo for k in rng.choice(power, 6, replace=False)]
    motif = rng.integers(49 + capo, 77 + capo, (6, count))
    density = rng.uniform([0.46, 0.4], [1.0, 0.95])
    pattern = rng.random((6, count, 2)) < density
    pattern[:, 0, 1] = True
    displacement = rng.uniform(-12, 11, 2)
    spacing = rng.uniform(1.6, 9.3)
    strum_delay = rng.uniform(-12, 5)
    drop = rng.uniform(0, 0.27)
    mute = rng.uniform(0.02, 0.44)

    def strike(lane, ts, midi, delay, vol, length):
        start = round((ts + delay) * SR / 1000)
        tone = parts[lane][0](int(midi))
        length = min(n - start, len(tone), round(length * SR / 1000))
        wave = tone[:length].copy()
        fade = min(length // 2, 600)
        wave[-fade:] *= np.linspace(1, 0, fade)
        tracks[lane, start : start + length] += vol * wave
        labels.append(dict(ms=ts, midi=int(midi), lane="lead" if not lane else "rhythm"))

    for bar in range(bars):
        s = (bar + bar // 6) % 6
        for i in range(count):
            phase = i % div
            chord = palette[(s + int(s % 3 == 2 and i >= count // 2)) % 6]
            t = beat * (1 + bar * meter + i / div)
            start = round(t * SR / 1000)
            if not phase:
                x = np.arange(min(n - start, round(SR * beat / 1000))) / SR
                body = 2 * np.pi * 440 * 2 ** ((chord[0] - 12 - 69) / 12) * x
                tracks[2, start : start + len(x)] += np.tanh(2 * np.sin(body)) * np.exp(-4 * x)
            if rng.random() < 0.66:
                x = np.arange(min(n - start, 4900)) / SR
                tracks[3, start : start + len(x)] += (
                    rng.normal(0, 0.45, len(x)) + np.sin(2 * np.pi * 67 * x)
                ) * np.exp(-rng.uniform(24, 85) * x)
            if bool(pattern[s, i, 0]) != (rng.random() < 0.06) and not (bar % 6 == 3 and i >= 2):
                m = motif[s, i] if rng.random() > 0.31 else rng.choice(chord[1:])
                length = (
                    rng.uniform(87, 160)
                    if rng.random() < drop
                    else beat / div * rng.uniform(0.8, 1.56)
                )
                strike(
                    0,
                    round(t + displacement[0] + rng.uniform(-18, 17)),
                    m,
                    0,
                    rng.uniform(0.065, 0.15),
                    length,
                )
            if bool(pattern[s, i, 1]) != (rng.random() < 0.08) and not (bar % 8 == 6 and i > 0):
                played = chord[::-1] if bool(phase) != (rng.random() < 0.16) else chord
                if rng.random() < (0.68 if phase else 0.32):
                    played = played[: int(rng.integers(2, len(chord) + 1))]
                rhythm = round(t + displacement[1] + strum_delay + rng.uniform(-18, 16))
                length = (
                    rng.uniform(84, 145)
                    if rng.random() < mute
                    else beat / div * rng.uniform(0.78, 2.18)
                )
                for j, m in enumerate(played):
                    strike(1, rhythm, m, round(spacing * j), rng.uniform(0.02, 0.074), length)
    lead = parts[0][1](tracks[0]) * rng.uniform(0.48, 1.55)
    brush = parts[1][1](tracks[1])
    scene = np.zeros((n, 2))
    for signal in [lead, brush]:
        pan = rng.uniform(-0.54, 0.54)
        for k in (0, 1):
            scene[:, k] += _room(signal, rng) * (1 + pan * (2 * k - 1))
    scene = np.tanh(scene * rng.uniform(0.075, 0.24))
    band = scene + (0.21 * tracks[2] + 0.135 * tracks[3])[:, None]
    scene += (rng.uniform(0, 0.067) * tracks[2] + rng.uniform(0, 0.047) * tracks[3])[:, None]
    shared = scene.mean(1)
    first = 0.41 * shared + rng.uniform(0.006, 0.079) * lead
    for name, y in [("guitar", scene), ("mix", band), ("lead", first), ("rhythm", shared - first)]:
        sf.write(folder / (name + ".wav"), y, SR, subtype="FLOAT")
    if clean:
        for name, y in [("lead_dry", lead), ("rhythm_dry", brush)]:
            sf.write(folder / (name + ".wav"), y * 0.1, SR, subtype="FLOAT")
    save(folder / "reference.json", labels)
    return labels
