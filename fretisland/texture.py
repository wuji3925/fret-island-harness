"""Learn attack, register and shape priors from a recording, without labels."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.special import expit

from .harmony import _dictionary
from .observation import clip, scale


def split_level(raw, valid, min_range=7):
    """Soft high/low classification in dB; collapse toward neutral on weak contrast."""
    high = np.percentile(raw[valid], 95) if valid.any() else 0
    if high < 1e-7:
        return np.zeros(len(raw))
    level = 20 * np.log10(np.maximum(raw / high, 0.002))
    x = level[valid]
    low, high = np.percentile(x, [18, 82])
    for _ in range(10):
        left = x < 0.5 * (low + high)
        if not left.any() or left.all():
            break
        low, high = x[left].mean(), x[~left].mean()
    delta = max(0.01, high - low)
    separation = min(1.0, delta / min_range)
    return (
        0.5 + (expit((level - (low + high) * 0.5) / max(1.4, delta * 0.18)) - 0.5) * separation
    ) * valid


def confident(raw):
    typical = np.percentile(raw, 88)
    return clip(raw / max(1e-7, typical * 0.23, raw.max() * 0.01))


def brush_scores(cells, tones, onsets, levels, reliable=None):
    """Estimate sweep likelihood independently from the chord identity."""
    loud = np.array([c.loud for c in cells])
    strength = confident(tones.energy)
    active = (strength > 0.24) & (loud > np.percentile(loud, 90) * 0.048)
    if reliable is not None and (active & reliable).sum() >= 10:
        active &= reliable
    flux = np.stack([p.flux for p in cells])
    level = np.stack([p.level for p in cells])
    mass = level**0.4 * flux**0.6
    bright = split_level(mass[:, -1], active)
    high = split_level(mass[:, -2], active)
    pick = split_level(mass[:, 0], active)
    attack = split_level(loud, active)
    # An isolated note can be bright too. Count independently growing tones.
    supported = 0.56 * scale(onsets) + 0.44 * tones.fresh
    independent = clip(((supported > 0.31).sum(1) - 1) / 3.5)
    poly = clip(((levels > 0.32).sum(1) - 1) / 4.0)
    sharp = 0.24 * high + 0.33 * bright + 0.14 * attack + 0.09 * pick
    logit = sharp + 0.11 * independent + 0.09 * poly
    return clip(logit * strength), active


def _smooth_states(score, table, penalty):
    # A hand changing position costs more than the loss of one weak upper partial.
    count = min(len(table), 36)
    ids = np.argsort(-score, axis=1, kind="stable")[:, :count]
    path = []
    total = score[0, ids[0]]
    for i in range(1, len(ids)):
        a, b = ids[i - 1], ids[i]
        delta = np.sum(abs(table[a, None] - table[b]), axis=-1)
        edges = total[:, None] - (0.11 * (delta > 0) + 0.012 * delta) * penalty[i]
        path.append(edges.argmax(0))
        total = edges.max(0) + score[i, b]
    j = int(np.argmax(total))
    chosen = []
    for i in reversed(range(len(ids))):
        chosen.append(ids[i, j])
        if i:
            j = path[i - 1][j]
    return np.asarray(chosen[::-1])


def accompaniment(profiles, bass, mask, cells, beats, capo):
    """Jointly fit a changing dictionary of fretboard shapes and bass roots."""
    shapes, table, effort = _dictionary(capo)
    root = np.array([s[0] % 12 for s in shapes])
    bass_index = np.array([s[0] - 40 for s in shapes])
    pcs = np.zeros((len(shapes), 12), dtype="f")
    for j, s in enumerate(shapes):
        pcs[j, np.asarray(s) % 12] = 1
    k = len(beats) - 1
    summed = np.zeros((k, 47))
    low = np.zeros((k, 12))
    strength = np.zeros(k)
    for cell, x, b, p in zip(cells, profiles, bass, mask, strict=True):
        idx = cell.beat
        weight = 0.19 + 0.81 * p
        summed[idx] += x * weight
        low[idx] += b
        strength[idx] = max(strength[idx], p)
    low = scale(low)
    avg = scale(summed)
    chroma = np.zeros((k, 12))
    for i in range(47):
        chroma[:, (i + 40) % 12] += avg[:, i]
    # Suppress melodic overtones in the harmony fit; soft pitch presence, not raw volume.
    chroma = np.sqrt(chroma)
    exact = (
        avg
        @ table.T
        / (np.maximum(np.linalg.norm(avg, axis=1), 0.03)[:, None] * np.sqrt(table.sum(1)))
    )
    harmonic = (
        chroma
        @ pcs.T
        / (np.maximum(np.linalg.norm(chroma, axis=1), 0.03)[:, None] * np.sqrt(pcs.sum(1)))
    )
    complexity = 1.25 * effort + 0.035 * (pcs.sum(1) - 3)
    support = (
        0.65 * exact
        + 0.34 * harmonic
        + 0.12 * low[:, root]
        + 0.155 * avg[:, bass_index]
        - complexity
    )
    score = support * (0.48 + 0.52 * strength[:, None])
    active = np.minimum(1.0, summed.max(1) * 3)
    best = _smooth_states(score, table, active)
    # Shrink rare unsupported changes, while leaving locally strong substitutions possible.
    counts = np.bincount(best, weights=strength, minlength=len(shapes))
    usage = np.log1p(counts) / np.log(2 + counts.max())
    chosen = _smooth_states(score + 0.067 * usage, table, active)
    confidence = exact[np.arange(k), chosen]
    return [(shapes[chosen[c.beat]], float(confidence[c.beat])) for c in cells]


def corresponding(cells, profiles, beats, div, meter):
    """Retrieve related, beat-synchronous phrases without prescribing section boundaries."""
    from .recurrence import neighbours

    frames = np.zeros((max(1, beats[-1] // 10 + 1), 47), dtype="f")
    for j, c in enumerate(cells):
        a, b = beats[c.beat], beats[c.beat + 1]
        first = round((a + (b - a) * c.phase / div) / 10)
        end = round((a + (b - a) * (c.phase + 1) / div) / 10)
        frames[first:end] = profiles[j]
    links = neighbours(beats, frames, meter, top=8)
    lookup = {(c.beat, c.phase): j for j, c in enumerate(cells)}
    return [
        [(lookup[b, c.phase], w) for b, w in links[c.beat] if (b, c.phase) in lookup and w >= 0.60]
        for c in cells
    ]


def transfer(rows, pairs):
    out = np.zeros_like(rows)
    for i, peers in enumerate(pairs):
        if peers:
            indices, weights = zip(*peers, strict=True)
            weights = np.asarray(weights) ** 5
            out[i] = np.average(rows[list(indices)], axis=0, weights=weights) * min(
                1.0, sum(weights) / 1.1
            )
    return out


def melody_profile(tones, strength, starts, shapes, strokes, active, peers):
    """Fit single-pick timbre in exposed notes and discount string sweeps."""
    current = 0.31 * scale(strength) + 0.20 * scale(starts) + 0.26 * tones.fresh + 0.23 * tones.tone
    expected = np.zeros_like(current)
    for j, (shape, fit) in enumerate(shapes):
        expected[j, np.asarray(shape) - 40] = strokes[j] * clip(fit)
    # Notes heard on weak strum frames give us a local example of the lead timbre.
    single = (strokes < 0.42) & active
    timbre = tones.harmonics[:, :, 1:]
    dominant = current.argmax(1)
    reference = timbre[np.arange(len(timbre)), dominant]
    measured = np.zeros_like(current)
    if single.sum() >= 5:
        center = np.median(reference[single], axis=0)
        mad = np.median(abs(reference[single] - center), axis=0)
        measured = np.exp(-np.mean(abs(timbre - center) / (0.34 + mad), axis=2))
    volume = scale(current)
    discount = expected * (1 - 0.72 * tones.spectrum)
    # Estimate pitch-specific colour from isolated picks. When enough examples
    # exist, a repeated note's partial balance can distinguish it from a chord.
    likeness = np.zeros_like(current)
    for k in np.unique(dominant[single]):
        take = single & (dominant == k)
        if take.sum() < 3:
            continue
        color = np.median(timbre[take, k], axis=0)
        side = np.median(tones.stereo[take, k])
        distance = np.mean(abs(timbre[:, k] - color), axis=1) + 0.26 * abs(
            tones.stereo[:, k] - side
        )
        likeness[:, k] = np.exp(-distance)
    local = volume * (1 - 0.38 * discount) * (0.90 + 0.21 * measured + 0.22 * likeness)
    consensus = transfer(local, peers)
    recurrent = local + 0.36 * consensus * clip(local / 0.34)
    # Soft vocabulary preference for recurring notes. Never populate an empty bin.
    votes = gaussian_filter1d(recurrent**2, 7, axis=0, mode="nearest")
    confidence = scale(votes)
    return recurrent * (0.91 + 0.18 * confidence), consensus


def stroke_times(data, cell):
    """Use a leading edge for sweeps so a later string does not move the onset."""
    _, flux, _ = data
    lo, hi = cell.start // 5, min(len(flux), cell.stop // 5 + 1)
    nearby = flux[lo:hi]
    if len(nearby) < 2:
        return cell.time
    levels = nearby[:, 2:].max(0)
    good = levels > max(1e-6, levels.max() * 0.007)
    if not np.any(good):
        return cell.time
    curve = (nearby[:, 2:][:, good] / levels[good]).mean(1)
    peaks = (curve == maximum_filter1d(curve, 5)) & (curve >= 0.62 * curve.max())
    possible = np.where(peaks)[0]
    if not len(possible):
        return cell.time
    j = int(possible[0])
    return max(cell.start, min(cell.stop, (lo + j) * 5))
