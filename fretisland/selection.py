"""Assess whether a disputed pitch is worth changing on a refined take."""

import numpy as np
from scipy.special import logit

from .probe import challenges, readout, requests
from .session import bindings


def indicators(score, answers=None):
    """No absolute pitch, time, key, iteration, note index or exercise identity."""
    rows = challenges(score)
    events = {e["id"]: e for e in score["events"]}
    features = []
    if answers is not None:
        prob = np.asarray(answers)
        if (
            prob.shape != (len(requests(rows)),)
            or not np.isfinite(prob).all()
            or np.any((prob < 0) | (prob > 1))
        ):
            raise ValueError("Invalid pitch answers")
        stream = iter(prob)
    for row in rows:
        e = events[row["id"]]
        evidence = e["calibration"]
        size = len(row["add"]) - len(row["remove"])
        lane = int(e["lane"] == "rhythm")

        def sign(f, row=row):
            return sum(f.get(m, 0) for m in row["add"]) - sum(f.get(m, 0) for m in row["remove"])

        amplitude = sign(dict(e["ranked"]))
        duty = sign(dict(evidence.get("context_strings", [])))
        before = evidence["loss"][e["pick"]]
        loss = evidence["loss"][row["rival"]] - before
        gap = row["gap"]
        attack = evidence.get("context_attack", evidence["pulse"])
        vector = [
            lane,
            size,
            abs(size),
            lane * size,
            loss,
            gap,
            lane * gap,
            before,
            size * attack,
            evidence["shared"],
            evidence["repeat"],
            evidence["shape_fit"],
            float(evidence["listening_change"]),
            float(evidence["recovered"]),
            amplitude,
            duty,
            lane * amplitude,
            size * evidence["pulse"],
        ]
        if answers is not None:
            support = [next(stream) for _ in row["add"]]
            support.extend(1 - next(stream) for _ in row["remove"])
            odds = logit(np.clip(support, 0.005, 0.995))
            vote = float(odds.mean())
            vector.extend([vote, float(odds.min()), lane * vote, gap * vote, size * vote])
        features.append(vector)
    return rows, np.asarray(features, dtype=float)


def select(session, score, params, answers=None):
    rows, features = indicators(score, answers)
    if not rows:
        raise ValueError("No eligible note alternatives")
    if params["version"] != 1 or params["with_reader"] != (answers is not None):
        raise ValueError("Selector is incompatible with these observations")
    values = readout(features, params["head"])
    cutoff = params["threshold"]
    if not (0.5 <= cutoff <= 1) or not np.isfinite(values).all():
        raise ValueError("Invalid decision model")
    tokens = bindings(session, score)
    edits = {}
    audit = []
    for r, value in zip(rows, values, strict=True):
        b = r["bar"]
        eligible = bool(value > cutoff)
        patch = edits.setdefault(b, dict(bar=b, binding=tokens[str(b)], edits=[]))
        if eligible:
            patch["edits"].append(dict(id=r["id"], pick=r["rival"]))
        audit.append(dict(**r, support=float(value), accepted=eligible))
    return list(edits.values()), audit
