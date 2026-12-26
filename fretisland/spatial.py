"""Independent stereo evidence. No assumed left/right assignment or instrument panning."""

import math

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import istft, resample_poly, stft

from .audio import SR


def stereo(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] not in (1, 2) or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono/stereo audio")
    if sr != SR:
        g = math.gcd(SR, sr)
        audio = resample_poly(audio, SR // g, sr // g, axis=0)
    return audio


def independence(pair):
    """Check waveform and magnitude overlap before replacing supplied stems.

    A shared onset clock does not imply shared pitches. Two genuinely separate
    recordings can play the same rhythm, while copies or inverted copies of
    one signal contain no independent evidence.
    """
    y = np.stack(pair).astype("f", copy=False)
    norm = np.linalg.norm(y, axis=1)
    if min(norm) <= max(1e-8, 0.005 * max(norm)) or y.shape[1] < 2048:
        return {"wave": 1.0, "spectrum": 1.0, "confidence": 0.0}
    cosine = float(np.clip(abs(np.dot(y[0], y[1])) / np.prod(norm), 0, 1))
    power = np.zeros(2)
    shared = 0.0
    window = 8 * SR
    for j in range(0, y.shape[1], window):
        x = y[:, j : j + window]
        if x.shape[1] < 2048:
            continue
        magnitudes = abs(stft(x, nperseg=2048, noverlap=1536, axis=-1)[2])
        shared += float((magnitudes[0] * magnitudes[1]).sum(dtype=float))
        power += (magnitudes**2).sum((1, 2), dtype=float)
    overlap = float(np.clip(shared / max(1e-12, np.sqrt(np.prod(power))), 0, 1))
    evidence = np.clip((0.64 - overlap) / 0.27, 0, 1) * np.clip((0.28 - cosine) / 0.22, 0, 1)
    return {"wave": cosine, "spectrum": overlap, "confidence": float(evidence)}


def _modes(counts):
    """Fit two equal-angle panning axes to reliable stereo bins."""
    x = np.linspace(-1, 1, len(counts))
    total = counts.sum()
    if total <= 0:
        return None
    mass = counts / total
    mu = np.array([-0.5, 0.5])
    for _ in range(20):
        right = x > mu.mean()
        weights = np.array([mass[~right].sum(), mass[right].sum()])
        if weights.min() < 0.055:
            return None
        newer = np.array([x[mask] @ mass[mask] for mask in (~right, right)]) / weights
        if abs(newer - mu).max() < 0.001:
            break
        mu = newer
    residual = np.sqrt(np.dot(mass, (x - mu[right.astype(int)]) ** 2))
    gap = mu[1] - mu[0]
    if gap < 0.17 or gap < 2.25 * residual:
        return None
    quality = np.clip((gap - 0.1) / 0.45, 0, 1) * np.clip(gap / (3.2 * residual + 1e-7), 0, 1)
    return mu, float(quality)


def pan_views(audio):
    """Soft stereo masks augmented with a spatial null for overlapping notes.

    Input is a stereo guitar estimate at SR. Return two *unordered* listening
    perspectives. Very narrow, one-sided, or incoherent scenes are skipped.
    """
    if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) < 2048:
        return None
    if not np.isfinite(audio).all():
        raise ValueError("Non-finite stereo sample")
    hop = 512
    window = 2048
    margin = window * 2
    length = SR * 8
    histogram = np.zeros(201)
    region = slice(7, 380)

    def measure(block):
        _, _, z = stft(block.T, SR, nperseg=window, noverlap=window - hop)
        a, b = np.abs(z)
        pan = (b - a) / (a + b + 1e-10)
        phase = (z[0] * z[1].conj()).real / (a * b + 1e-12)
        return z, a + b, pan, phase

    for i in range(0, len(audio), length):
        block = audio[i : i + length]
        if len(block) < window:
            break
        _, amp, pan, phase = measure(block)
        amount = amp[region]
        idx = np.rint(100 * (pan[region] + 1)).astype(int)
        valid = (amount > amount.max(0) * 0.10) & (
            (phase[region] > 0.15) | (abs(pan[region]) > 0.72)
        )
        histogram += np.bincount(idx[valid], weights=amount[valid] ** 1.35, minlength=201)
    found = _modes(gaussian_filter1d(histogram, 1.4))
    if found is None:
        return None
    axes, quality = found
    result = np.zeros((2, len(audio)), dtype="f")
    # Solve the two-source panning model only for well-conditioned scenes.
    basis = np.array([1 - axes, 1 + axes], dtype="f")
    decoder = np.linalg.inv(basis)
    for i in range(0, len(audio), length):
        lo = max(0, i - margin)
        hi = min(len(audio), i + length + margin)
        z, _, pan, phase = measure(audio[lo:hi])
        u = (pan - axes[0]) / (axes[1] - axes[0])
        w = np.clip((u + 0.03) / 1.06, 0, 1).astype("f")
        w = w**2 / (w**2 + (1 - w) ** 2)
        simple = 0.5 * (z[0] + z[1])
        reliability = np.clip(phase, 0, 1) * quality
        for j, mask in enumerate((1 - w, w)):
            beam = decoder[j, 0] * z[0] + decoder[j, 1] * z[1]
            blend = 0.52 * reliability
            masked = simple * (0.035 + 0.93 * mask)
            target = masked * (1 - blend) + beam * blend
            _, y = istft(target, SR, nperseg=window, noverlap=window - hop)
            n = min(length, len(audio) - i)
            result[j, i : i + n] = y[i - lo : i - lo + n]
    return result, {"axes": [round(float(a), 4) for a in axes], "confidence": round(quality, 4)}
