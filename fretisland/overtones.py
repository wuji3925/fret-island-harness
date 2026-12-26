"""Reinforce fundamentals with coincident partials in noisy and bright guitars."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from .audio import FREQ, SR
from .observation import clip, scale
from .partials import _windows


def comb(audio, times, width, cents):
    """Measure harmonics over local noise, allowing slight tuning/stretch offsets."""
    size = 16384
    order = np.arange(1, 10)
    center = FREQ[:, None] * 2 ** (cents / 1200) * order * (1 + 0.000024 * order**2)
    spread = np.maximum(1, center * 0.004)
    floor = np.minimum(FREQ[:, None] * 0.32, 2200 / width + spread * 1.7)
    offsets = np.stack([-floor, -spread, np.zeros_like(center), spread, floor], axis=-1)
    bins = np.rint((center[:, :, None] + offsets) * size / SR).astype(int)
    bins = np.clip(bins, 0, size // 2)

    def energy(bias):
        result = []
        for x in _windows(audio, times, width, bias):
            power = abs(rfft(x, size, axis=-1))
            freq = np.sqrt(np.mean(power[..., bins] ** 2, axis=1)) / x.shape[-1]
            peak = freq[:, :, :, 1:-1].max(3)
            base = np.minimum(freq[:, :, :, 0], freq[:, :, :, -1])
            result.append(np.maximum(peak - base, 0.075 * peak))
        return np.concatenate(result) * (center < 0.47 * SR)

    post = energy(round(width * 0.51))
    pre = energy(-round(width * 0.55))
    return post, np.maximum(post - 0.94 * pre, 0.065 * post)


def roots(power):
    """Distinguish overtone stacks from overlapping octave and fifth notes."""
    # An octave error explains even harmonics but leaves odd partials unexplained.
    a = power**0.60
    peak = maximum_filter1d(a, 3, axis=1)
    z = a * (0.11 + 0.89 * clip((a / (peak + 1e-8) - 0.55) * 2.4))
    odd = z[:, :, 2::2].mean(2)
    even = z[:, :, 1::2].mean(2)
    both = np.minimum(odd, even)
    base = z[:, :, 0]
    score = 0.34 * base + 0.16 * even + 0.25 * odd + 0.42 * both
    score *= 0.26 + 0.74 * clip((base + 1.7 * odd) / (score + 1e-7))
    for h, penalty in [(2, 0.39), (3, 0.26), (4, 0.14), (5, 0.10)]:
        shift = round(12 * np.log2(h))
        overlap = np.minimum(z[:, :-shift, h - 1], base[:, shift:])
        support = clip((base[:, :-shift] + odd[:, :-shift]) / (overlap + 1e-6))
        score[:, shift:] -= penalty * overlap * support
    return scale(np.maximum(score, 0.10 * base), 1e-6)


def measure(audio, times, width, cents):
    current, fresh = comb(audio, times, width, cents)
    return 0.40 * roots(current) + 0.60 * roots(fresh)


def resolve(parts, audio, records, cells, cents, shared, overlap, known_separation=0.0):
    separation = float(clip((0.90 - overlap) * 4) * clip((0.81 - np.median(shared)) * 3))
    separation = max(separation, known_separation)
    times = np.array([c.time for c in cells])
    width = int(np.clip(np.median(np.diff(times)) * 0.76, 95, 182))
    if separation < 0.025:
        spectra = comb(audio, times, width, cents)
        a = 0.40 * roots(spectra[0]) + 0.60 * roots(spectra[1])
        return 0.0, a, a, spectra
    sides = []
    for y, samples in zip(parts, records[:2], strict=True):
        timing = np.array([s.time for s in samples])
        sides.append(measure(y, timing, width, cents))
    return separation, *sides, None
