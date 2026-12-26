"""Synthetic calibration signals with exact labels. No song or recording is embedded."""

import numpy as np
import soundfile as sf

from .audio import SR
from .session import save


def demo(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    labels = []
    for lane, shapes in (
        ("lead", [(40,), (45,), (50,), (55,), (59,), (64,), (64,), (52,)]),
        ("rhythm", [(45, 52, 57, 60), (50, 57, 62, 66), (40, 47, 52, 56), (45, 52, 57, 60)]),
    ):
        signal = np.zeros(4 * SR)
        for j, shape in enumerate(shapes):
            ms = (
                (165 if lane == "lead" else 40)
                + j * 4000 // len(shapes)
                + int(rng.integers(-12, 13))
            )
            t = np.arange(int(0.305 * SR)) / SR
            start = round(ms * SR / 1000)
            for pitch in shape:
                f = 440 * 2 ** ((pitch - 69) / 12)
                blip = sum(
                    a * np.sin(2 * np.pi * k * f * t)
                    for k, a in enumerate([0, 1, 0.43, 0.19, 0.12, 0.07])
                )
                signal[start : start + len(t)] += (
                    0.17 * blip * np.exp(-8 * t) * (1 - np.exp(-1200 * t))
                )
                labels.append(dict(ms=ms, midi=pitch, lane=lane))
        sf.write(folder / (lane + ".wav"), signal, SR)
    save(folder / "reference.json", labels)
