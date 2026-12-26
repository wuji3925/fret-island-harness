"""Transpose-invariant estimates of which pitches belong to a pick or a sweep."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.special import expit

from .observation import clip, scale
from .overtones import comb, roots
from .session import load


def _relative(x, shift):
    n = abs(shift)
    result = np.zeros_like(x)
    if shift < 0:
        result[:, n:] = x[:, :-n]
    else:
        result[:, :-n] = x[:, n:]
    return result


def describe(post, growth):
    """Compute only relative frequency, growth and co-activation descriptors."""
    grid = {}
    total, fresh = roots(post), roots(growth)
    x = 0.40 * total + 0.60 * fresh
    grid.update(total=total, fresh=fresh, agreement=total * fresh)
    y = post**0.65
    y = y / np.maximum(y.max((1, 2), keepdims=True), 1e-6)
    recent = np.clip(growth / (post + 1e-7), 0, 1)
    grid["base"] = y[:, :, 0]
    grid["base_growth"] = recent[:, :, 0]
    grid["new_base"] = y[:, :, 0] * recent[:, :, 0]
    grid["second"] = y[:, :, 1]
    grid["upper_odd"] = y[:, :, 2::2].mean(2)
    grid["even"] = y[:, :, 1::2].mean(2)
    grid["upper_growth"] = (recent[:, :, 1:] * y[:, :, 1:]).mean(2)
    grid["sum"] = scale(y.sum(2))
    grid["support"] = np.minimum(y[:, :, 1::2].sum(2), y[:, :, 2::2].sum(2))
    grid["center"] = x / np.maximum(0.01, maximum_filter1d(x, 3, axis=1))
    peaks = x * (grid["center"] >= 0.995)
    grid["peak"] = peaks
    grid["peak_mass"] = peaks / np.maximum(0.15, peaks.sum(1, keepdims=True))
    for n in (12, 19, 24):
        lower = _relative(peaks, -n)
        grid["lower_" + str(n)] = lower
        grid["overlap_" + str(n)] = lower * x
    grid["higher"] = _relative(peaks, 12)
    grid["density"] = np.broadcast_to((peaks**2).sum(1, keepdims=True), x.shape)
    grid["density_cross"] = x * grid["density"]
    grid["relative_height"] = np.cumsum(peaks**2, axis=1) / np.maximum(0.1, grid["density"])
    grid["height_cross"] = grid["relative_height"] * x
    chord = np.maximum.reduce([_relative(peaks, i) for i in (-9, -7, -5, -4, -3, 3, 4, 5, 7, 9)])
    grid["neighbour"] = chord
    grid["chord_joint"] = chord * x
    for k in (1, 4):
        persistence = gaussian_filter1d(peaks, k, axis=0, mode="nearest")
        grid["past_" + str(k)] = persistence
        grid["shared_" + str(k)] = persistence * x
    grid["other_attack"] = np.maximum(_relative(peaks, -1), _relative(peaks, 1))
    return list(grid), np.stack(list(grid.values()), axis=-1)


@lru_cache(maxsize=2)
def coefficients(diverse=False):
    return load(Path(__file__).with_name("overlap.json" if diverse else "tone_roles.json"))


def classify(audio, cells, cents, spectra=None, *, diverse=False):
    if spectra is None:
        t = np.array([c.time for c in cells])
        width = int(np.clip(np.median(np.diff(t)) * 0.76, 95, 182))
        spectra = comb(audio, t, width, cents)
    names, data = describe(*spectra)

    def predict(params):
        if params["features"] != names:
            raise ValueError("Incompatible harmonic descriptor")
        return data @ np.asarray(params["weights"]) + np.asarray(params["intercept"])

    logits = predict(coefficients())
    if diverse:
        logits = 0.35 * logits + 0.65 * predict(coefficients(True))
    raw = expit(logits)
    support = clip(data[:, :, 0] * 3.5)
    return [scale(np.sqrt(y) * support, 0.28) for y in np.moveaxis(raw, -1, 0)]


def personalize(components, lead, rhythm, strokes, active, levels, attacks):
    """Use exposed picks and multi-string strokes to estimate two timbres in this take."""
    confident = np.flatnonzero(active & (strokes < 0.32) & (lead.max(1) > 0.8))
    pick = np.zeros(lead.shape, bool)
    pick[confident, lead[confident].argmax(1)] = True
    brush = (active & (strokes > 0.68))[:, None] & (rhythm > 0.65) & (lead < 0.65)
    if pick.sum() < 8 or brush.sum() < 16:
        return lead, rhythm
    difference = (levels[0] - levels[1]) / (levels[0] + levels[1] + 0.1)
    onset = (attacks[0] - attacks[1]) / (attacks[0] + attacks[1] + 0.1)
    vector = np.concatenate(
        [components.harmonics[:, :, 1:], np.stack([components.stereo, difference, onset], axis=-1)],
        axis=-1,
    )
    left, right = vector[pick], vector[brush]
    a, b = np.median(left, axis=0), np.median(right, axis=0)
    spread = 0.5 * (np.cov(left, rowvar=False) + np.cov(right, rowvar=False))
    regularized = spread + np.eye(spread.shape[0]) * 0.055
    direction = np.linalg.solve(regularized, a - b)
    score = (vector - (a + b) * 0.5) @ direction
    # Isolated notes have fewer colliding harmonics. Limit how much a learned
    # signature can affect the local acoustic score.
    affinity = np.tanh(score / 3)
    return lead * (1 + 0.26 * affinity), rhythm * (1 - 0.09 * affinity)
