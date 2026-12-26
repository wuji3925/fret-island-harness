"""Beat-relative phrase retrieval. Every suggestion needs independent local support."""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d


def pulse_grid(beats, envelope, duration):
    """Resolve half/double aliases using density on the fractional beat grid.

    Only called on automatically estimated beats. Keep the performed timing of
    existing boundaries and skip ambiguous or sparsely supported recordings.
    """
    if len(beats) < 9:
        return beats
    a = np.asarray(beats)
    times = np.arange(len(envelope)) * 10
    period = np.median(np.diff(a))
    # Detect accents near subdivisions, with a robust global activity floor.
    power = maximum_filter1d(np.asarray(envelope, dtype=float), 11)
    if not power.size or power.max() <= 1e-6:
        return beats
    threshold = max(np.percentile(power, 78) * 0.43, power.max() * 0.055)
    slots = a[:-1, None] + np.diff(a)[:, None] * np.arange(4) / 4
    present = np.interp(slots, times, power, right=0) >= threshold
    active = present.any(axis=1)
    if active.sum() < 6:
        return beats
    density = present[active].mean(0)
    if period >= 770 and density[2] >= 0.47 and density[[1, 3]].mean() >= 0.30:
        doubled = np.sort(np.r_[a, np.rint((a[:-1] + a[1:]) / 2)]).astype(int)
        if np.diff(doubled).min() >= 100:
            return doubled[: np.searchsorted(doubled, duration) + 1].tolist()
    if period < 330 and present[::2, 0].mean() > 2.25 * present[1::2, 0].mean():
        half = a[::2].tolist()
        if half[-1] < duration:
            half.append(int(a[-1]))
        if max(np.diff(half)) <= 4000:
            return half
    return beats


def _normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def neighbours(beats, spectrum, meter, top=5):
    """Nearest non-overlapping contexts at two scales, in beat coordinates.

    Sample each beat at multiple offsets. A match uses the surrounding beats
    as well as the current one. Work in blocks to avoid an N by N allocation.
    """
    n = len(beats) - 1
    # Avoid returning self-similarities on tiny takes.
    result = [[] for _ in range(n)]
    if n < 2 * meter or not np.any(spectrum):
        return result
    times = np.asarray(beats[:-1])[:, None] + np.diff(beats)[:, None] * (np.arange(6) + 0.5) / 6
    frame = np.clip(np.rint(times / 10).astype(int), 0, len(spectrum) - 1)
    pooled = uniform_filter1d(spectrum, 7, axis=0, mode="nearest")[frame]
    local = _normalize(np.sqrt(np.maximum(0, pooled)).reshape(n, -1))
    # Context on either side makes a recurring riff distinguishable from a held chord.
    padded = np.pad(local, ((meter, meter), (0, 0)))
    vectors = _normalize(
        np.concatenate(
            [
                padded[meter + shift : meter + shift + n] / (1 + 0.42 * abs(shift))
                for shift in range(-(meter // 2), meter // 2 + 1)
            ],
            axis=1,
        )
    ).astype("f")
    ids = np.arange(n)
    for start in range(0, n, 128):
        sim = vectors[start : start + 128] @ vectors.T
        for i, row in enumerate(sim, start):
            row[np.abs(ids - i) < meter] = -1
            # Independent matches, never a chain of adjacent beats in one copy.
            for _ in range(top):
                j = int(np.argmax(row))
                if row[j] < 0.57:
                    break
                result[i].append((j, min(1.0, float(row[j]))))
                row[abs(ids - j) < max(2, meter // 2)] = -1
    return result


def align_peers(t, beats, links, radius=0.13):
    """Project a performed onset to its peers with a local clock per beat."""
    i = int(np.clip(np.searchsorted(beats, t, side="right") - 1, 0, len(beats) - 2))
    span = beats[i + 1] - beats[i]
    u = (t - beats[i]) / span
    # Early attacks close to a boundary often belong to the following beat.
    if u > 1 - radius and i + 2 < len(beats):
        i += 1
        u = (t - beats[i]) / (beats[i + 1] - beats[i])
    return [(round(beats[k] + u * (beats[k + 1] - beats[k])), weight, k) for k, weight in links[i]]
