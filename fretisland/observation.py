"""Pitch evidence on a shared 10 ms clock, before assigning notes to players."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks

from .audio import FREQ, HOP, SR, attacks


def amplitudes(y, cents):
    """Harmonic peak energy on the playable fretboard, centred at each frame."""
    nfft = 8192
    width = round(SR * 0.14) // 2
    win = np.hanning(2 * width).astype("f")
    samples = np.arange(0, len(y) * 100 // SR + 1) * (SR / 100)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (width, width + 1)), len(win))
    bins = FREQ[:, None] * np.arange(1, 4) * 2 ** (cents / 1200) * nfft / SR
    k = bins.astype(int)
    frac = (bins - k).astype("f")
    result = []
    for i in range(0, len(samples), 192):
        block = frames[np.rint(samples[i : i + 192]).astype(int)]
        fft = abs(rfft(block * win, nfft)) / width
        x = fft[:, k] * (1 - frac) + fft[:, k + 1] * frac
        fundamental = x[:, :, 0]
        peak = maximum_filter1d(fundamental, 3, axis=1)
        sharpen = np.clip((fundamental / (1e-8 + peak) - 0.48) * 2, 0.025, 1)
        value = fundamental + np.minimum(fundamental, x[:, :, 1]) * 0.4
        value += np.minimum(fundamental, x[:, :, 2]) * 0.3
        strength = value * sharpen
        for shift, weight in ((12, 0.62), (19, 0.39), (24, 0.28), (28, 0.18)):
            strength[:, shift:] -= weight * (fundamental * sharpen)[:, :-shift]
        result.append(np.maximum(strength, value * sharpen * 0.08))
    return np.concatenate(result).astype("f")


def clip(x):
    return np.clip(x, 0.0, 1.0)


def scale(x, floor=1e-7):
    return x / np.maximum(np.max(x, axis=-1, keepdims=True), floor)


def _shift(x, frames):
    return x[np.clip(np.arange(len(x)) + frames, 0, len(x) - 1)]


@dataclass
class Sample:
    evidence: np.ndarray
    onset: np.ndarray
    profile: np.ndarray
    strength: float
    time: int
    flux: float
    level: float


@dataclass
class Trace:
    energy: np.ndarray
    pitch: np.ndarray
    onset: np.ndarray
    pulse: np.ndarray
    flux: np.ndarray
    level: np.ndarray
    neural: object = None

    def at(self, t, radius=5, tab=True):
        """Return independent timing, pitch and level estimates near a position."""
        frame = np.clip(round(t / 10), 0, len(self.pulse) - 1)
        lo, hi = max(0, frame - radius), min(len(self.pulse), frame + 1 + radius)
        i = lo + np.argmax(self.pulse[lo:hi] - 0.009 * abs(np.arange(lo, hi) - frame))
        j = min(len(self.pulse), i + 8)
        profile = self.pitch[i:j].max(0)
        start = self.onset[max(0, i - 3) : min(len(self.onset), i + 5)].max(0)
        evidence = 0.58 * start + 0.42 * profile
        if tab and self.neural is not None:
            evidence = 0.83 * evidence + 0.17 * self.neural(i / 100)
        return Sample(
            evidence,
            start,
            profile,
            float(self.pulse[i]),
            int(i * 10),
            float(self.flux[lo:hi].max()),
            float(self.level[i:j].max()),
        )

    def peaks(self, minimum=0.19):
        loc = (
            find_peaks(
                np.r_[0, self.pulse, 0], height=minimum, distance=7, prominence=minimum * 0.35
            )[0]
            - 1
        )
        return loc * 10


def observe(y, cents, detector=None, model=None):
    """Blend acoustic growth with optional Kroma and GuITab. Never quantize to a beat."""
    energy = amplitudes(y, cents)
    n = len(energy)
    strength = energy.max(1)
    typical = max(np.percentile(strength, 88), strength.max() * 0.048, 1e-5)
    level = clip(strength / typical).astype("f")
    profile = scale(energy, typical * 0.045)
    before, after = _shift(energy, -5), _shift(energy, 6)
    advance = np.maximum(after - before * 0.95, 0)
    onset = scale(advance, typical * 0.13) * clip(advance / (after + typical * 0.045) * 1.3)
    times, flux = attacks(y)
    flux = np.interp(np.arange(n) * 0.01, np.arange(len(flux)) * HOP / SR, flux)
    high = max(float(np.percentile(flux, 96)), float(max(flux)) * 0.12, 1e-5)
    flux = clip(flux / high)
    # Short-time flux refines timing. Pitched growth rejects percussion with no tonal tail.
    acoustic = np.zeros(n)
    acoustic[np.clip(np.rint(times * 100).astype(int), 0, n - 1)] = 1
    acoustic = maximum_filter1d(acoustic, 3)
    prominence = clip(np.maximum(_shift(level, 5), _shift(level, 9)) * 4.5)
    pulse = (0.43 * acoustic + 0.57 * flux) * (0.24 + 0.76 * onset.max(1)) * prominence
    neural = None
    if abs(y).max() > 1e-6:
        if detector is not None:
            pred, rate = detector.roll(y, cents)
            idx = np.minimum(len(pred) - 1, np.rint(np.arange(n) * rate / 100).astype(int))
            hits = pred[idx, :, 0]
            profile = 0.46 * profile + 0.54 * clip(pred[idx, :, 1] * 1.35)
            onset = 0.33 * onset + 0.67 * clip(hits * 1.55)
            pulse = (0.42 * pulse + 0.58 * clip(hits.max(1) * 1.65)) * (0.45 + 0.55 * prominence)
        if model is not None:
            from .neural import guitab

            neural = guitab(model, y, cents)
    pulse = gaussian_filter1d(pulse, 0.64)
    return Trace(
        energy,
        profile.astype("f"),
        onset.astype("f"),
        pulse.astype("f"),
        flux.astype("f"),
        level,
        neural,
    )


def pitch_focus(trace):
    """Monophonic playing tends to add a smaller set of distinct notes at once."""
    time = trace.peaks(0.26) // 10
    if len(time) == 0:
        return 0.0
    growth = maximum_filter1d(trace.onset, 7, axis=0)[time]
    held = trace.pitch[np.minimum(time + 6, len(trace.pitch) - 1)]
    x = scale(0.58 * growth + 0.42 * held)
    concentration = np.max(x**2, axis=1) / (np.sum(x**2, axis=1) + 1e-6)
    return float(np.median(concentration) * 0.65 + np.mean(concentration) * 0.35)


def orient(a, b):
    """Determine global roles from content, with no channel order prior."""
    scores = pitch_focus(a), pitch_focus(b)
    if scores[0] == scores[1]:
        # Content-derived tie break. A silent view need not be a melody.
        return (0, 1) if a.pulse.sum() >= b.pulse.sum() else (1, 0)
    return (0, 1) if scores[0] > scores[1] else (1, 0)
