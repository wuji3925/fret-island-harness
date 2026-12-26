"""Local signal processing. All public times are integer milliseconds."""

import math
from itertools import combinations

import numpy as np
import soundfile as sf
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks, resample_poly

from .fretboard import positions

SR = 22050
HOP = 110
PITCHES = np.arange(40, 87)
FREQ = 440 * 2 ** ((PITCHES - 69) / 12)


def read(path):
    data, rate = sf.read(path, always_2d=True, dtype="float32")
    if len(data) < rate * 0.12 or not np.isfinite(data).all():
        raise ValueError("Need at least 120 ms of finite audio")
    y = data.mean(axis=1)
    if rate != SR:
        g = math.gcd(rate, SR)
        y = resample_poly(y, SR // g, rate // g)
    return np.ascontiguousarray(y)


def attacks(y):
    """Short-time spectral flux plus level change. Bound temporary FFT memory."""
    if abs(y).max() < 1e-6:
        return np.array([]), np.zeros(1)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 512), 1024)[::HOP]
    window = np.hanning(1024).astype("f")
    vals = []
    prev = np.zeros(350)
    for i in range(0, len(frames), 512):
        mag = np.abs(rfft(frames[i : i + 512] * window))[:, :350]
        flux = np.maximum(0, np.diff(mag, axis=0, prepend=prev[None]))
        vals.append(np.linalg.norm(flux, axis=1))
        prev = mag[-1]
    z = gaussian_filter1d(np.concatenate(vals), 1)
    floor = max(np.percentile(z, 93), z.max() * 0.035)
    peaks = (
        find_peaks(np.r_[0, z, 0], height=floor * 0.28, prominence=floor * 0.24, distance=14)[0] - 1
    )
    kept = []
    for p in peaks:
        # Nearby strings can beat against one another. Reject decaying chord
        # tails with neither fresh spectral energy nor an independent attack.
        a = p * HOP
        old = abs(rfft(y[max(0, a - 1430) : max(0, a - 110)], 2048))
        new = abs(rfft(y[a + 110 : a + 1430], 2048))
        growth = np.linalg.norm(np.maximum(new - old, 0))
        if (
            growth > 0.21 * np.linalg.norm(new)
            and new.max() > 1e-6
            and np.linalg.norm(new) > 0.47 * np.linalg.norm(old)
        ):
            kept.append(p)
    return np.array(kept) * HOP / SR, z


def tempo(times):
    """Vote for repeated attack lags, with a weak preference for moderate practice tempi."""
    if len(times) < 3:
        return 120
    bpm = np.arange(60, 191, dtype=float)
    scores = np.zeros_like(bpm)
    for distance in range(1, min(9, len(times))):
        diff = times[distance:] - times[:-distance]
        beats = diff[:, None] * bpm / 60
        nearest = np.rint(beats)
        kernel = np.exp(-0.5 * ((beats - nearest) / 0.066) ** 2)
        scores += (kernel * (nearest >= 1) / (1 + 0.3 * nearest)).mean(axis=0) / distance
    return int(bpm[np.argmax(scores * np.exp(-0.12 * np.log(bpm / 110) ** 2))])


def tuning(y):
    # Circular mean of interpolated peak offsets in semitones.
    n = 8192
    blocks = y[: len(y) // n * n].reshape(-1, n)
    if not len(blocks):
        return 0.0
    mag = abs(rfft(blocks[:: max(1, len(blocks) // 100)] * np.hanning(n)))[:, :410]
    mask = (mag == maximum_filter1d(mag, 7, axis=1)) & (mag > mag.max(1, keepdims=True) * 0.18)
    mask[:, :27] = False
    mask[:, -1] = False
    i, j = np.where(mask)
    if not len(i):
        return 0.0
    a, b, c = [np.log(mag[i, j + k] + 1e-9) for k in (-1, 0, 1)]
    freq = (j + np.clip((c - a) / (4 * b - 2 * a - 2 * c + 1e-9), -0.5, 0.5)) * SR / n
    v = np.average(np.exp(2j * np.pi * 12 * np.log2(freq / 440)), weights=np.sqrt(mag[i, j]))
    return round(float(np.angle(v) * 50 / np.pi), 2) if abs(v) > 0.35 else 0.0


def spectrum(y, start, stop, cents):
    """Sample six partials per pitch with off-peak interpolation."""
    segment = y[max(0, start) : max(0, stop)]
    if len(segment) < 80:
        return np.zeros((47, 6))
    n = 16384
    mag = abs(rfft(segment * np.hanning(len(segment)), n)) / len(segment)
    bins = FREQ[:, None] * 2 ** (cents / 1200) * np.arange(1, 7) * n / SR
    return np.interp(bins, np.arange(len(mag)), mag)


def infer_pitches(y, t, end, cents, net, regression=None):
    at = round(t * SR)
    width = round(SR * min(0.19, max(0.075, end - t)))
    after = spectrum(y, at, at + width, cents)
    before = spectrum(y, at - width, at, cents)
    strength = np.maximum(after - 0.72 * before, 0.12 * after)
    fund = strength[:, 0].copy()
    # Penalise slopes of adjacent peaks and harmonics already explained by a lower pitch.
    base = max(fund.max(), 1e-7)
    sal = (
        fund + 0.32 * np.minimum(strength[:, 1], fund) + 0.23 * np.minimum(strength[:, 2], fund)
    ) / base
    for k, h in [(12, 0.62), (19, 0.41), (24, 0.3), (28, 0.22), (31, 0.19)]:
        sal[k:] -= h * fund[:-k] / base
    peaks = (fund >= maximum_filter1d(fund, 3)) & (fund > base * 0.14)
    sal = np.clip(sal, 0, 1) * np.where(peaks, 1, 0.08)
    if net is not None:
        neural = net(t)
        sal = 0.6 * sal + 0.4 * neural
    if regression is not None:
        strength = regression(t)
        # A weak model-only octave must compete with its measured fundamental.
        sal = sal * 0.42 + strength * 0.58 * np.clip(0.70 + sal * 1.5, 0.70, 1)
    order = np.argsort(-sal, kind="stable")
    return [[int(PITCHES[i]), round(float(sal[i]), 3)] for i in order[:8] if sal[i] > 0.105]


def alternatives(ranked, capo, polyphony):
    if not ranked:
        return {}
    strength = dict(ranked)
    best = ranked[0][1]
    eligible = [m for m, s in ranked if s >= max(0.17, 0.22 * best) and m >= 40 + capo][:7]
    if not eligible:
        return {}
    # Reward independently supported tones. Enumerate subsets before dropping pitches.
    groups = []
    for count in range(1, min(polyphony, len(eligible)) + 1):
        for combo in combinations(eligible, count):
            notes = tuple(sorted(combo))
            if positions(notes, capo):
                groups.append((sum(strength[m] - 0.30 * best for m in combo), notes))
    groups.sort(reverse=True)
    if not groups:
        return {}
    return {letter: list(notes) for letter, (_, notes) in zip("ABC", groups, strict=False)}


def analyze(y, lane, capo=0, polyphony=6, model=None, onsets=None):
    offset = tuning(y)
    times, flux = attacks(y)
    regression = None
    if onsets is not None and abs(y).max() > 1e-6:
        times, regression = onsets.evidence(y, offset, times, flux)
    net = None
    if model:
        from .neural import guitab

        net = guitab(model, y, offset)
    events = []
    for j, t in enumerate(times):
        until = times[j + 1] if j + 1 < len(times) else len(y) / SR
        if until - t < 0.035:
            continue
        ranked = infer_pitches(y, t, until, offset, net, regression)
        opts = alternatives(ranked, capo, polyphony)
        if not opts:
            continue
        # Measure decay instead of stretching every note to the following beat.
        start = round(t * SR)
        clip = y[start : min(round(until * SR), start + 2 * SR)]
        blocks = clip[: len(clip) // 220 * 220].reshape(-1, 220)
        rms = np.sqrt(np.mean(blocks**2, axis=1))
        if rms.max() < 1e-5:
            continue
        active = np.where(rms > rms.max() * 0.075)[0]
        # The next attack may be a few milliseconds ahead of its detected time.
        # Do not bridge a long silence to that last block.
        pauses = np.flatnonzero(np.diff(active) > 4)
        if pauses.size:
            active = active[: pauses[0] + 1]
        duration = min(round((until - t) * 1000), round((int(active[-1]) + 1) * 220000 / SR))
        best = opts["A"]
        # Evidence scores are not calibrated posterior probabilities.
        score = min(dict(ranked)[m] for m in best)
        unclear = len(opts) > 1 or score < 0.52 or len(best) > 1
        if unclear:
            opts["X"] = []
        events.append(
            dict(
                ms=round(float(t) * 1000),
                duration=duration,
                lane=lane,
                choices=opts,
                pick="A",
                ranked=ranked,
                uncertain=unclear,
                level=min(120, round(42 + 80 * float(rms.max()) ** 0.45)),
            )
        )
    return events, offset, tempo(times)
