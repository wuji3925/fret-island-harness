"""Read-only comparison against user labels. No reference is loaded during inference."""

import csv
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .metrics import evaluate
from .session import load, save, state


def totals(ref, pred, matched):
    return dict(
        reference=ref,
        predicted=pred,
        matched=matched,
        missing=ref - matched,
        extra=pred - matched,
        precision=matched / max(1, pred),
        recall=matched / max(1, ref),
        f1=2 * matched / (ref + pred) if ref + pred else None,
    )


def _key(row):
    return row["lane"], row["midi"]


def _index(rows, key):
    result = defaultdict(list)
    for i, r in enumerate(rows):
        result[key(r)].append((r["ms"], i))
    for values in result.values():
        values.sort()
    return result


def _near(values, t, tol):
    a = bisect_left(values, (t - tol, -1))
    b = bisect_right(values, (t + tol, float("inf")))
    return values[a:b]


def match(ref, pred, tol=50, key=_key):
    """Maximize distinct matches first and minimize their absolute errors second.

    A private dummy column lets each reference stay unmatched, at a penalty
    greater than every possible total error. Sparse edges keep long takes cheap.
    """
    if not ref or not pred:
        return []
    idx = _index(pred, key)
    x, y, cost = [], [], []
    m, n = len(ref), len(pred)
    for i, r in enumerate(ref):
        x.append(i)
        y.append(n + i)
        cost.append((m + 1) * (tol + 1))
        for t, j in _near(idx[key(r)], r["ms"], tol):
            x.append(i)
            y.append(j)
            cost.append(1 + abs(t - r["ms"]))
    graph = coo_matrix((cost, (x, y)), shape=(m, n + m)).tocsr()
    left, right = min_weight_full_bipartite_matching(graph)
    return [(int(a), int(b)) for a, b in zip(left, right, strict=True) if b < n]


def _options(e):
    return list(e["choices"].values()) if e["uncertain"] else [e["midi"]]


def expand(events, pool=False):
    result = []
    for e in events:
        pitches = sorted({m for o in _options(e) for m in o}) if pool else e["midi"]
        for m in pitches:
            result.append({"ms": e["ms"], "lane": e["lane"], "midi": m})
    return result


def limit(events, reference, tol=50):
    """Maximum note F1 for the existing clock, editable events and allowed shapes.

    The integer program only returns counts. Dinkelbach iterations optimize
    2 * hits / (reference + prediction); no oracle score is materialized.
    """
    if not events:
        return totals(len(reference), 0, 0)
    targets = _index(reference, _key)
    pairs = defaultdict(list)
    cost, reward = [], []
    x, y, values, low, high = [], [], [], [], []

    def variable(size, hit=0):
        cost.append(size)
        reward.append(hit)
        return len(cost) - 1

    def constrain(row, a, b):
        for j, v in row.items():
            x.append(len(low))
            y.append(j)
            values.append(v)
        low.append(a)
        high.append(b)

    for e in events:
        options = _options(e)
        choices = [variable(len(m)) for m in options]
        constrain(dict.fromkeys(choices, 1), 1, 1)
        for pitch in sorted({m for o in options for m in o}):
            eligible = _near(targets[e["lane"], pitch], e["ms"], tol)
            if not eligible:
                continue
            row = {
                j: -notes.count(pitch)
                for j, notes in zip(choices, options, strict=True)
                if pitch in notes
            }
            for _, k in eligible:
                choice = variable(0, 1)
                pairs[k].append(choice)
                row[choice] = 1
            constrain(row, -np.inf, 0)
    for variables in pairs.values():
        constrain(dict.fromkeys(variables, 1), 0, 1)
    n = len(cost)
    matrix = coo_matrix((values, (x, y)), shape=(len(low), n)).tocsc()
    linear = LinearConstraint(matrix, low, high)
    size, match_count = np.array(cost), np.array(reward)
    ratio = 0.0
    for _ in range(32):
        sol = milp(
            ratio * size - 2.0 * match_count,
            integrality=np.ones(n),
            bounds=Bounds(0, 1),
            constraints=linear,
            options={"mip_rel_gap": 0},
        )
        if not sol.success:
            raise ValueError("Could not establish the candidate ceiling")
        selected = np.rint(sol.x)
        stats = totals(len(reference), int(selected @ size), int(selected @ match_count))
        new = stats["f1"] or 0.0
        if abs(new - ratio) < 1e-11:
            return stats
        ratio = new
    raise ValueError("Candidate bound did not converge")


def compare(score, ref, cuts, tol=50, ceiling=False):
    """A boundary-crossing pair is counted in its reference bar."""
    check = evaluate(score, ref, tol)
    if (
        type(cuts) is not list
        or len(cuts) < 2
        or any(type(t) is not int for t in cuts)
        or cuts[0] != 0
        or cuts[-1] != score["ms"]
        or any(b <= a for a, b in zip(cuts, cuts[1:], strict=False))
    ):
        raise ValueError("Provide increasing integer boundaries from 0 to the audio duration")
    if any(r["ms"] < 0 or r["ms"] >= score["ms"] for r in ref):
        raise ValueError("Reference onset outside recording")
    pred = expand(score["events"])
    pairs = match(ref, pred, tol)
    if len(pairs) != check["matched"]:
        raise ValueError("Matcher disagreement")
    grouped = [defaultdict(lambda: [0, 0, 0]) for _ in cuts[1:]]
    used = dict(pairs)
    found = set(used.values())
    for i, r in enumerate(ref):
        b = bisect_right(cuts, r["ms"]) - 1
        for k in ("all", r["lane"]):
            grouped[b][k][0] += 1
            if i in used:
                grouped[b][k][1] += 1
                grouped[b][k][2] += 1
    for j, p in enumerate(pred):
        if j in found:
            continue
        b = bisect_right(cuts, p["ms"]) - 1
        for k in ("all", p["lane"]):
            grouped[b][k][1] += 1
    lanes = ["all", *score["sources"]]
    bars = [
        dict(start_ms=cuts[i], end_ms=cuts[i + 1], **{lane: totals(*row[lane]) for lane in lanes})
        for i, row in enumerate(grouped)
    ]
    result = {
        key: totals(*map(sum, zip(*(row[key] for row in grouped), strict=True))) for key in lanes
    }
    result["ignore_lane"] = totals(
        len(ref), len(pred), len(match(ref, pred, tol, lambda r: r["midi"]))
    )
    pool = expand(score["events"], pool=True)
    union = match(ref, pool, tol)
    result["coverage"] = {}
    for lane in lanes:
        count = sum(1 for i, _ in union if lane == "all" or ref[i]["lane"] == lane)
        result["coverage"][lane] = dict(
            reachable=count, recall=count / max(1, result[lane]["reference"])
        )
    if ceiling:
        result["ceiling"] = limit(score["events"], ref, tol)
    return result, bars


def run_audit(take, reference, dest, against=None, boundaries=None, tolerance=50, ceiling=False):
    score = state(take)[2]
    raw = load(reference)
    cuts = load(boundaries) if boundaries else [*score["beats"][: -1 : score["meter"]], score["ms"]]
    if Path(dest).exists() and any(Path(dest).iterdir()):
        raise ValueError("Choose an empty audit directory")
    data = {}
    rows = []
    for tag, s in [("current", score)] + ([("previous", state(against)[2])] if against else []):
        metrics, bars = compare(s, raw, cuts, tolerance, ceiling)
        data[tag] = metrics
        for number, b in enumerate(bars, 1):
            for lane in ("all", *s["sources"]):
                rows.append(
                    [
                        tag,
                        number,
                        b["start_ms"],
                        b["end_ms"],
                        lane,
                        *[b[lane][k] for k in ("matched", "missing", "extra", "f1")],
                    ]
                )
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "audit.json", dict(tolerance_ms=tolerance, **data))
    with (dest / "bars.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(
            ["version", "bar", "start_ms", "end_ms", "lane", "matched", "missing", "extra", "f1"]
        )
        table.writerows(rows)
    return data
