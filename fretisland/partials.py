"""Attack-specific spectral envelopes and pitch salience, retaining stereo energy."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from .audio import FREQ, SR
from .observation import clip, scale


@dataclass
class Components:
    tone: np.ndarray
    fresh: np.ndarray
    spectrum: np.ndarray
    shape: np.ndarray
    energy: np.ndarray
    bass: np.ndarray
    harmonics: np.ndarray
    stereo: np.ndarray


def _windows(audio, times, width, bias=0):
    if audio.ndim == 1:
        audio = audio[:, None]
    size = round(width * SR / 1000)
    centers = np.rint((np.asarray(times) + bias) * SR / 1000).astype(int)
    # Extract short windows in bounded batches. Frame zero is centred on the
    # attack plus bias, with zero padding outside the recording.
    before = max(size // 2 - int(centers.min()), 0)
    after = max(0, int(centers.max()) + (size + 1) // 2 - len(audio))
    blocks = np.lib.stride_tricks.sliding_window_view(
        np.pad(audio, ((before, after), (0, 0))), size, axis=0
    )
    offsets = centers + before - size // 2
    hann = np.hanning(size).astype("f")
    for lo in range(0, len(times), 32):
        yield blocks[offsets[lo : lo + 32]] * hann


def _amplitude(y, times, width, offset, freq):
    nfft = 16384
    out = []
    bins = np.minimum(np.rint(freq * nfft / SR).astype(int), nfft // 2)
    for block in _windows(y, times, width, offset):
        f = rfft(block, nfft, axis=-1)
        out.append(abs(f[..., bins]) / block.shape[-1])
    return np.concatenate(out)


def _peaks(x):
    """Discount neighbouring slopes, then suppress harmonics of stronger notes."""
    z = x * clip((x / (maximum_filter1d(x, 3, axis=-1) + 1e-8) - 0.47) * 2.1)
    value = z.copy()
    for shift, weight in [(12, 0.55), (19, 0.34), (24, 0.26), (28, 0.16), (31, 0.13)]:
        value[:, shift:] -= weight * z[:, :-shift]
    return np.maximum(value, 0.12 * z)


def bass_profile(audio, times, width, cents):
    """Find low-register pitch classes, independent of a user-specified key."""
    low = FREQ[:36] / 2 * 2 ** (cents / 1200)
    a = _amplitude(audio, times, width, round(width * 0.33), low).mean(1)
    # Use the lower octaves as weak harmonic context, never as lead onsets.
    sal = _peaks(a) * np.linspace(1.0, 0.25, len(low))
    return scale(np.roll(sal.reshape(-1, 3, 12).max(1), 4, axis=1))


def extract(audio, cells, beats, cents, bass_source=None):
    times = np.array([c.time for c in cells])
    width = int(np.clip(np.median(np.diff(times)) * 0.71, 94, 190))
    freqs = FREQ[:, None] * np.arange(1, 7) * 2 ** (cents / 1200)
    post = _amplitude(audio, times, width, round(width * 0.51), freqs)
    pre = _amplitude(audio, times, width, -round(width * 0.55), freqs)
    after = post.mean(1)
    growth = np.maximum(post - 0.87 * pre, 0.05 * post).mean(1)

    def salience(a):
        base = _peaks(a[:, :, 0])
        attack = 0.37 * np.minimum(a[:, :, 1], base) + 0.22 * np.minimum(a[:, :, 2], base)
        return base + attack

    tone = salience(after)
    new = salience(growth)
    # Keep stereo imbalance as a feature, never a fixed assignment.
    direction = (post[:, -1, :, 0] - post[:, 0, :, 0]) / (
        post[:, -1, :, 0] + post[:, 0, :, 0] + 1e-8
    )
    ratio = clip(growth[:, :, 0] / (after[:, :, 0] + 1e-8))
    energy = after[:, :, 0].max(1)
    presence = scale(tone, max(1e-6, np.percentile(tone, 99) * 0.08))
    fresh = scale(new, max(1e-6, np.percentile(new, 99) * 0.10))
    shape = scale(0.63 * presence + 0.37 * fresh)
    timbre = np.log1p(4 * after / np.maximum(1e-6, after[:, :, :1]))
    return Components(
        presence,
        fresh,
        ratio,
        shape,
        energy,
        bass_profile(
            audio if bass_source is None else bass_source,
            times,
            int(np.clip(width * 1.8, 190, 350)),
            cents,
        ),
        timbre,
        direction,
    )
