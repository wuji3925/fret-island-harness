"""Groove estimation from acoustic transients. No input tempo table is required."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks

from .audio import SR


def robust(values, low=10, high=90):
    a, b = np.percentile(values, [low, high])
    return np.clip((values - a) / max(b - a, 1e-7), 0, 1)


def transient_bands(samples):
    """5 ms sampled slopes and energies, summing amplitude rather than phase."""
    n = round(SR * 0.024)
    pad = n // 2
    ticks = np.rint(np.arange(len(samples) * 200 // SR + 1) * SR / 200).astype(int)
    if samples.ndim == 1:
        samples = samples[:, None]
    win = np.hanning(n).astype("f")
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, ((pad, pad + 1), (0, 0))), n, axis=0
    )
    regions = np.rint(np.array([65, 350, 1000, 2400, 5000, 9600]) * 1024 / SR).astype(int)
    power = np.zeros((len(ticks), 5), "f")
    flux = np.zeros_like(power)
    last = None
    for lo in range(0, len(ticks), 512):
        size = min(512, len(ticks) - lo)
        z = abs(rfft(frames[ticks[lo : lo + size]] * win, n=1024))
        if last is None:
            last = np.zeros_like(z[:1])
        slope = np.maximum(0, np.diff(z, axis=0, prepend=last))
        last = z[-1:]
        for i, (a, b) in enumerate(zip(regions, regions[1:], strict=False)):
            power[lo : lo + size, i] = np.linalg.norm(z[:, :, a:b], axis=(1, 2))
            flux[lo : lo + size, i] = np.linalg.norm(slope[:, :, a:b], axis=(1, 2))
    return gaussian_filter1d(flux, 0.95, axis=0), power


def envelope(track):
    flux, level = transient_bands(track)
    # Learn the usable bands from their dynamic range and their energy. Prevent
    # tiny codec/separation artefacts in an empty band from driving the clock.
    high = np.maximum(np.quantile(flux, 0.965, axis=0), 0.075 * flux.max(0))
    active = np.clip(high / (high.max() * 0.0015 + 1e-8), 0, 1)
    scaled = flux / np.maximum(high, 1e-6)
    broad = (np.minimum(scaled, 3) * active).sum(1) / max(1.0, active.sum())
    return broad, flux, level


@dataclass
class Pulse:
    beat: int
    phase: int
    center: float
    start: int
    stop: int
    time: int
    loud: float
    flux: np.ndarray
    level: np.ndarray


def detect_subdivision(broad, beats):
    """Compare multiple divisions of the performed beat on a circular clock."""
    if len(beats) < 5 or len(broad) < 12:
        return None
    period = np.median(np.diff(beats))
    # Percentile alone can be zero in a mostly silent recording.
    scale = max(float(np.percentile(broad, 96)), float(np.max(broad)) * 0.01)
    peaks = (
        find_peaks(
            np.r_[0, broad, 0],
            prominence=max(scale * 0.095, 1e-6),
            height=max(scale * 0.15, 1e-6),
            distance=max(10, round(period / 34)),
        )[0]
        - 1
    )
    if len(peaks) < 12:
        return None
    weight = np.minimum(broad[peaks], scale * 1.9) ** 1.25
    phase = np.interp(peaks * 5, beats, np.arange(len(beats)))
    candidates = []
    for d in (1, 2, 3, 4, 6, 8):
        if period / d < 102 or period / d > 720:
            continue
        z = np.average(np.exp(2j * np.pi * d * phase), weights=weight)
        # Give subdivisions with actual offbeat evidence priority over multiples.
        support = np.bincount(np.rint(d * phase).astype(int) % d, weights=weight, minlength=d)
        enough = int(np.sum(support > 0.065 * weight.sum()))
        contrast = np.sqrt(enough / d)
        strength = abs(z) * contrast
        candidates.append((strength - (0.012 * d), d, np.angle(z) / (2 * np.pi), abs(z)))
    if not candidates:
        return None
    quality, d, offset, raw = max(candidates)
    if quality < 0.31:
        return None
    # Guard against a strong quarter pulse hiding regularly played offbeats.
    if d == 1:
        for q, other, angle, coherence in candidates:
            if other in (2, 3) and q >= quality * 0.76:
                d, offset, raw = other, angle, coherence
                break
    return int(d), float(offset), float(raw)


def lattice(data, beats, duration, groove):
    """Measure actual pick times inside adaptive cells. Do not snap them to the grid."""
    broad, flux, level = data
    div, offset, _ = groove
    points = []
    for i, (a, b) in enumerate(zip(beats, beats[1:], strict=False)):
        step = (b - a) / div
        for j in range(div):
            expected = a + step * j
            if expected >= duration:
                break
            center = expected + offset * step
            radius = min(0.415 * step, 115)
            left = max(0, round((center - radius) / 5))
            right = min(len(broad), round((center + radius) / 5) + 1)
            if right <= left or left * 5 >= duration:
                continue
            local = np.arange(left, right)
            # A little freedom for anticipation and laid-back strokes.
            bump = np.exp(-0.5 * ((5 * local - center) / max(24, step * 0.23)) ** 2)
            idx = left + int(np.argmax(broad[local] * (0.45 + 0.55 * bump)))
            t = max(0, min(duration - 1, int(idx * 5)))
            f = window_max(flux, left, right)
            energy = window_max(level, left, min(len(level), right + 4))
            points.append(
                Pulse(
                    i,
                    j,
                    center,
                    left * 5,
                    min(duration - 1, right * 5 - 1),
                    t,
                    float(broad[idx]),
                    f,
                    energy,
                )
            )
    return points


def window_max(x, left, right):
    return x[left:right].max(0) if right > left else np.zeros(x.shape[1])


def subdivision_report(samples, beats, duration):
    data = envelope(samples)
    groove = detect_subdivision(data[0], beats)
    if groove is None:
        return None, [], data
    cells = lattice(data, beats, duration, groove)
    if len(cells) < 10:
        return None, [], data
    return groove, cells, data


def aligned_peak(trace, cell):
    lo = max(0, int(np.ceil(cell.start / 10)))
    hi = min(len(trace.pulse), cell.stop // 10 + 1)
    if hi <= lo:
        return trace.at(cell.time, 0)
    x = np.arange(lo, hi)
    proximity = np.exp(-(((x * 10 - cell.time) / 72) ** 2))
    i = lo + int(np.argmax(trace.pulse[lo:hi] * (0.7 + 0.3 * proximity)))
    return trace.at(i * 10, 0)


def cross_activity(trace, other):
    strong = trace.peaks(0.31) // 10
    if len(strong) < 6:
        return 0.0
    return float((maximum_filter1d(other.pulse, 13)[strong] > 0.28).mean())
