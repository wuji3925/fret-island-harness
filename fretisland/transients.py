"""Learned, key-independent pick/sweep features. No file, pitch or beat identities."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import expit

from .observation import scale
from .session import load


def _relative(values, valid):
    """Robust level contrast within the recording, tolerant of quiet openings."""
    if not valid.any():
        return np.zeros_like(values)
    lo, mid, hi = np.percentile(values[valid], [16, 50, 84], axis=0)
    return np.clip((values - mid) / np.maximum(0.12, hi - lo), -2, 2)


def describe(cells, data, salience):
    """Absolute time never enters a feature. Pool transient slopes on both sides."""
    _, flux, power = data
    times = np.array([c.time for c in cells]) // 5
    idx = np.clip(times[:, None] + np.arange(-6, 13), 0, len(flux) - 1)
    peak = flux[idx].astype(float)
    env = power[idx].astype(float)
    high = peak.max(1)
    valid = np.linalg.norm(high, axis=1) > max(
        1e-7, np.percentile(np.linalg.norm(high, axis=1), 90) * 0.12
    )
    fields = []

    def add(name, x, relative=False):
        values = np.asarray(x, dtype=float).reshape(len(cells), -1)
        if relative:
            values = _relative(values, valid)
        for i, col in enumerate(values.T):
            label = name if values.shape[1] == 1 else f"{name}_{i + 1}"
            fields.append((label, col))

    def log(x):
        return np.log(np.maximum(x, 1e-8))

    add("flux", log(high), True)
    add("level", log(env.max(1)), True)
    add("slope", log(high) - log(env.max(1)), True)
    for name, group in [("bass", slice(0, 1)), ("body", slice(1, 3)), ("pick", slice(3, 5))]:
        slope = np.linalg.norm(peak[:, :, group], axis=2)
        slope = scale(slope)
        pos = np.arange(slope.shape[1])
        weight = slope**2
        mass = weight.sum(1) + 1e-7
        avg = (pos * weight).sum(1) / mass
        spread = np.sqrt(((pos - avg[:, None]) ** 2 * weight).sum(1) / mass)
        add(name + "_spread", spread / 5)
        add(name + "_area", slope.mean(1))
        add(name + "_late", slope[:, 10:].mean(1))
        add(name + "_early", slope[:, :4].mean(1))
        add(name + "_relative_tail", log(slope[:, 10:].mean(1) + 0.025), True)
        add(name + "_peak", avg / 10)
    # Peak-density features discriminate harmonic single picks from moving brushes.
    energy = scale(salience)
    peaks = np.where(energy >= maximum_filter1d(energy, 3, axis=1), energy, 0)
    ordered = np.sort(peaks, axis=1)[:, ::-1]
    add("other_peaks", ordered[:, 1:6])
    add("peak_density", np.log1p((peaks**2).sum(1)), True)
    add("distribution", np.log1p((energy**2).sum(1)), True)
    add("energy_around_peaks", (energy**2).sum(1) / ((peaks**2).sum(1) + 1e-4))
    # Relative spacings only. No nominal key, root, or playable-position prior.
    for title, shifts in [("octaves", (12, 19, 24)), ("thirds", (3, 4, 8, 9)), ("fifths", (5, 7))]:
        scores = np.column_stack([(peaks[:, h:] * peaks[:, :-h]).sum(1) for h in shifts])
        add(title, scores.sum(1) / ((peaks**2).sum(1) + 1e-5))
    names, cols = zip(*fields, strict=True)
    return list(names), np.column_stack(cols)


@lru_cache(maxsize=2)
def coefficients(diverse=False):
    return load(Path(__file__).with_name("brushes.json" if diverse else "transients.json"))


def classify(cells, data, salience, *, diverse=False):
    names, features = describe(cells, data, salience)

    def predict(params):
        if names != params["features"]:
            raise ValueError("Incompatible transient descriptor")
        weights = np.asarray(params["weights"])
        return features @ weights + np.asarray(params["intercept"])

    logits = predict(coefficients())
    if diverse:
        logits = 0.35 * logits + 0.65 * predict(coefficients(True))
    return expit(logits).T
