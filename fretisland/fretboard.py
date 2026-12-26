"""FretIsland's phrase-level fingering search, decoupled from the private songbook."""

from functools import lru_cache
from itertools import combinations
from statistics import mean

OPEN = (64, 59, 55, 50, 45, 40)
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()


def name(m):
    return NAMES[m % 12] + str(m // 12 - 1)


@lru_cache(maxsize=16384)
def positions(midis, capo):
    """Enumerate increasing voicings. A barre cannot cross a lower sounding fret."""
    choices = []
    for strings in combinations(range(6, 0, -1), len(midis)):
        pos = tuple((s, m - OPEN[s - 1] - capo) for s, m in zip(strings, midis, strict=False))
        if any(f < 0 or f + capo > 22 for _, f in pos):
            continue
        pressed = [f for _, f in pos if f]
        if pressed:
            span = max(pressed) - min(pressed)
            if span > 4 or (span > 3 and min(pressed) < 4 and len(midis) > 3):
                continue
            fingers = 0
            for target in set(pressed):
                barred = False
                for _, fret in pos:
                    if fret == target and not barred:
                        fingers += 1
                        barred = True
                    if fret < target:
                        barred = False
            if fingers > 4:
                continue
        choices.append(pos)
    return tuple(choices)


@lru_cache(maxsize=16384)
def features(pos):
    frets = [f for s, f in pos if f]
    low, high = min(frets, default=0), max(frets, default=0)
    center = mean(s for s, _ in pos)
    gaps = pos[0][0] - pos[-1][0] + 1 - len(pos)
    cost = 0.015 * high + 0.07 * gaps + 0.04 * (high - low) + 0.1 * max(0, high - low - 2)
    return low, center, cost


def assign(events, capo):
    """Solve a shortest path over each player's attacks. Preserve input time and pitch."""
    for lane in sorted({e["lane"] for e in events}):
        path = []
        for e in events:
            notes = e["choices"][e["pick"]]
            if e["lane"] != lane or not notes:
                continue
            opts = positions(tuple(notes), capo)
            if not opts:
                raise ValueError(f"Unplayable choice at {e['id']}")
            costs, links = [], []
            for opt in opts:
                fret, string, local = features(opt)
                penalty, parent = 0, 0
                if path:
                    last, previous, sums, _ = path[-1]
                    gap = e["ms"] - last["ms"]

                    edges = []
                    for j, placement in enumerate(previous):
                        prev_fret, prev_string, _ = features(placement)
                        d = abs(fret - prev_fret) if min(fret, prev_fret) else 0
                        move = 0.052 * d + 0.082 * max(0, d - 2) + 0.045 * abs(string - prev_string)
                        edges.append((sums[j] + (move / max(1, gap / 280) if gap < 1500 else 0), j))
                    penalty, parent = min(edges)
                links.append(parent)
                costs.append(local + penalty)
            path.append((e, opts, costs, links))
        if not path:
            continue
        j = costs.index(min(costs))
        busy = {}
        for e, opts, _, links in reversed(path):
            e["tab"] = [list(pair) for pair in opts[j]]
            j = links[j]
            for s, _ in e["tab"]:
                if s in busy:
                    e["duration"] = min(e["duration"], busy[s] - e["ms"])
                busy[s] = e["ms"]


def chord(notes):
    pcs = {m % 12 for m in notes}
    for quality, intervals in (
        ("", [0, 4, 7]),
        ("m", [0, 3, 7]),
        ("7", [0, 4, 7, 10]),
        ("m7", [0, 3, 7, 10]),
        ("maj7", [0, 4, 7, 11]),
        ("5", [0, 7]),
    ):
        for root in range(12):
            if {(root + i) % 12 for i in intervals} == pcs:
                return NAMES[root] + quality
    return "–"
