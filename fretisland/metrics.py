"""One-to-one, lane-aware pitch/onset scoring against user-supplied labels."""

from collections import defaultdict

import numpy as np


def evaluate(score, reference, tolerance=50):
    grouped = defaultdict(lambda: [[], []])
    if type(reference) is not list or not 0 <= tolerance <= 1000:
        raise ValueError("Expected reference array and 0..1000 ms tolerance")
    for r in reference:
        if (
            type(r) is not dict
            or type(r.get("ms")) is not int
            or type(r.get("midi")) is not int
            or r.get("lane") not in score["sources"]
        ):
            raise ValueError("Each reference note needs integer ms, integer midi and a valid lane")
        grouped[(r["lane"], r["midi"])][0].append(r["ms"])
    for e in score["events"]:
        for m in e["midi"]:
            grouped[(e["lane"], m)][1].append(e["ms"])
    errors = []
    count = 0
    for target, got in grouped.values():
        target.sort()
        got.sort()
        count += len(got)
        i = j = 0
        while i < len(target) and j < len(got):
            dt = got[j] - target[i]
            if abs(dt) <= tolerance:
                errors.append(abs(dt))
                i += 1
                j += 1
            elif dt < 0:
                j += 1
            else:
                i += 1
    n = len(errors)
    return dict(
        tolerance_ms=tolerance,
        reference=len(reference),
        predicted=count,
        matched=n,
        precision=round(n / max(1, count), 4),
        recall=round(n / max(1, len(reference)), 4),
        f1=round(2 * n / max(1, len(reference) + count), 4),
        median_abs_ms=float(np.median(errors)) if errors else None,
    )
