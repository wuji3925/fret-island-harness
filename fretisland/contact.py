"""Which strings of the fretted shape were actually struck?"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from .observation import clip, scale
from .overtones import roots
from .session import load


def descriptors(shapes, spectra, cells, *, indices=None):
    post, growth = spectra
    # Per-note growth, energy relative to other attacks of that pitch and
    # strength relative to other strings. All measurements come from audio.
    tone = roots(post)
    new = roots(growth)
    total = post.sum(2)
    increase = growth.sum(2)
    p90 = np.maximum(np.percentile(total, 90, axis=0), 0.03 * np.max(total, axis=0))
    response = np.sqrt(increase / np.maximum(p90, 1e-7))
    base = np.sqrt(scale(growth[:, :, 0]))
    density = scale(np.sqrt(increase))
    odd = scale(np.sqrt(growth[:, :, 2::2].sum(2)))
    sustained = clip(increase / np.maximum(total, 1e-7))
    flux = np.array([c.flux for c in cells])
    level = np.log(np.maximum(flux, 1e-5))
    exposure = np.clip(
        (level - np.median(level, axis=0)) / np.maximum(0.5, np.std(level, axis=0)), -2, 2
    )
    grids = {
        "tone": tone,
        "new": new,
        "energy": density,
        "odd": odd,
        "base": base,
        "response": np.minimum(response, 1.6),
        "growth": sustained,
        "attack": sustained * tone,
        "support": np.sqrt(clip(base * odd)),
    }
    result = []
    names = []
    indices = range(len(shapes)) if indices is None else indices
    for i, chord in zip(indices, shapes, strict=True):
        idx = np.array(chord, dtype=int) - 40
        size = len(idx)
        pos = np.arange(size) / max(1, size - 1)
        data = {"position": pos, "bottom": 1.0 * (pos == 0), "top": 1.0 * (pos == 1)}
        for key, grid in grids.items():
            row = grid[i, idx]
            data[key] = row
            data[key + "_relative"] = row - row.mean()
        signal = 0.5 * new[i, idx] + 0.5 * density[i, idx]
        data["below"] = np.r_[0, signal[:-1]]
        data["above"] = np.r_[signal[1:], 0]
        data["span"] = signal[-1] - signal[0] + 0 * pos
        for j in (0, 1, 3, 4):
            data["accent_" + str(j)] = exposure[i, j] + 0 * pos
            data["direction_" + str(j)] = exposure[i, j] * (pos - 0.5)
        names = list(data)
        result.append(np.column_stack(list(data.values())))
    return names, result


@lru_cache(maxsize=1)
def coefficients():
    return load(Path(__file__).with_name("contact.json"))


def probabilities(shapes, spectra, cells):
    params = coefficients()
    features, rows = descriptors(shapes, spectra, cells)
    if features != params["features"]:
        raise ValueError("Incompatible brush descriptor")
    weights = np.asarray(params["weights"])
    return [expit(row @ weights + params["intercept"]) for row in rows]


def revise(options, context, confidence, starts, tones):
    """Compare all contiguous sub-strokes within a plausible grip."""
    shape, fit = context
    if len(shape) < 3 or fit < 0.48 or not options:
        return options
    local = scale(tones)
    cue = scale(starts)
    idx = np.array(shape) - 40
    if (local[idx] > 0.20).sum() < 2:
        return options
    p = confidence
    # A sounding string may be a continuation. Require evidence from the
    # local attack and its partials before extending the sweep.
    support = 0.86 * p + 0.08 * local[idx] + 0.06 * cue[idx]
    score = dict(options)
    credibility = clip((fit - 0.45) / 0.30)
    peak = max(score.values())
    n = len(shape)
    for left in range(n):
        for stop in range(left + 2, n + 1):
            selected = shape[left:stop]
            subset = idx[left:stop]
            if (local[subset] > 0.18).sum() < 2:
                continue
            utility = (support[left:stop] - 0.56).sum()
            quality = np.mean(local[subset] * 0.72 + cue[subset] * 0.28)
            # Keep alternate shapes in contention if their local evidence is strong.
            acoustic = score.get(selected, peak - 0.15)
            estimated = peak - 0.18 + 0.13 * credibility + 0.13 * (quality - 0.5) + 0.28 * utility
            score[selected] = 0.20 * acoustic + 0.80 * estimated
    return list(score.items())
