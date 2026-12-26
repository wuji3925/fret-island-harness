"""Infer locally sustained, playable shapes from evidence on all strings."""

from functools import lru_cache
from itertools import product

import numpy as np

from .fretboard import OPEN, features, positions
from .observation import scale


@lru_cache(maxsize=13)
def palette(capo):
    """Enumerate chord families on the fretboard; no key or progression assumed.

    Candidate roots span all pitch classes, on the lowest three strings. Include
    inversions of the upper voices, muted low strings and partial barre shapes.
    """
    shapes = set()
    for root in range(12):
        for degrees in (
            (0, 4, 7),
            (0, 3, 7),
            (0, 2, 7),
            (0, 5, 7),
            (0, 4, 7, 10),
            (0, 3, 7, 10),
            (0, 4, 7, 11),
            (0, 2, 4, 7),
        ):
            pcs = {(root + d) % 12 for d in degrees}
            for bass in (6, 5, 4):
                first = (root - OPEN[bass - 1] - capo) % 12
                if first > 8:
                    continue
                low = max(0, first - 3)
                high = min(first + 4, 22 - capo)
                choices = [
                    [
                        OPEN[s - 1] + capo + f
                        for f in range(low, high + 1)
                        if (OPEN[s - 1] + capo + f) % 12 in pcs
                    ]
                    for s in range(bass - 1, 0, -1)
                ]
                for top in product(*choices):
                    chord = (OPEN[bass - 1] + capo + first, *top)
                    if set(m % 12 for m in chord) != pcs or max(chord) > 86:
                        continue
                    if any(a >= b for a, b in zip(chord, chord[1:], strict=False)):
                        continue
                    if positions(chord, capo):
                        shapes.add(chord)
    return tuple(sorted(shapes))


@lru_cache(maxsize=13)
def _dictionary(capo):
    shapes = palette(capo)
    membership = np.zeros((len(shapes), 47), dtype="f")
    penalties = []
    for j, shape in enumerate(shapes):
        membership[j, np.asarray(shape) - 40] = 1
        low_cost = min(features(p)[2] for p in positions(shape, capo))
        # Small regularization, outweighed by even a single well-supported tone.
        penalties.append(0.19 * low_cost + 0.012 * (len({m % 12 for m in shape}) - 3))
    return shapes, membership, np.array(penalties, dtype="f")


def track_shapes(profiles, capo):
    """Dynamic programming over local harmony. Transition costs depend on shared tones."""
    shapes, table, penalty = _dictionary(capo)
    if not len(profiles) or not len(shapes):
        return [((), 0.0) for _ in profiles]
    evidence = scale(np.asarray(profiles, dtype="f"))
    denom = np.maximum(0.01, np.linalg.norm(evidence, axis=1))
    overlap = (evidence @ table.T) / denom[:, None] / np.sqrt(table.sum(1))
    bass = evidence[:, [s[0] - 40 for s in shapes]]
    score = overlap + 0.115 * bass - penalty
    # Only the local top shapes compete across a boundary. This also bounds memory.
    width = min(20, len(shapes))
    shortlist = np.argsort(-score, axis=1, kind="stable")[:, :width]
    links = []
    value = score[0, shortlist[0]]
    for j in range(1, len(evidence)):
        left, right = shortlist[j - 1], shortlist[j]
        change = np.sum(abs(table[left, None] - table[right]), axis=2)
        jump = 0.041 * (change > 0) + 0.009 * change
        if min(denom[j - 1], denom[j]) <= 0.011:
            jump *= 0
        edge = value[:, None] - jump
        links.append(edge.argmax(0))
        value = score[j, right] + edge.max(0)
    path = []
    state = int(value.argmax())
    for j in reversed(range(len(evidence))):
        choice = shortlist[j, state]
        path.append((shapes[choice], float(overlap[j, choice])))
        if j:
            state = links[j - 1][state]
    return path[::-1]


def brushes(shape, likelihood, start, evidence):
    """Consider full strokes and short brushes across neighbouring strings only."""
    if likelihood < 0.52 or len(shape) < 3:
        return []
    active = scale(evidence)
    hits = scale(start)
    covered = np.array(shape) - 40
    if (active[covered] >= 0.19).sum() < 2:
        return []
    options = [shape]
    for count in (3, 4):
        if len(shape) > count:
            options.extend([shape[-count:], shape[:count]])

    def score(option):
        idx = np.asarray(option) - 40
        density = (0.63 * active[idx] + 0.37 * hits[idx]).sum() / np.sqrt(len(idx))
        return density + (0.24 if option == shape else 0.0) * likelihood

    return sorted(options, key=score, reverse=True)
