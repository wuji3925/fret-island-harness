"""Order human listening by ambiguity and potential impact, without reference labels."""

from collections import defaultdict
from math import exp


def _rank(event):
    pick = event["pick"]
    choices = event["choices"]
    current = set(choices[pick])
    evidence = event.get("calibration", {})
    loss = evidence.get("loss", {})
    prior = evidence.get("prior", {})
    candidates = []
    for other, notes in choices.items():
        if other == pick:
            continue
        effect = len(set(notes) ^ current)
        if other in loss and pick in loss:
            difference = (
                prior.get(pick, 0) - prior.get(other, 0) + 0.25 * (loss[other] - loss[pick])
            )
            closeness = exp(-max(0, difference) / 0.15)
        else:
            # Plain analysis has no synthetic residual. Use observed pitch strength.
            ranked = dict(event.get("ranked", []))
            avg = sum(ranked.get(m, 0.0) for m in current) / max(1, len(current))
            alt = sum(ranked.get(m, 0.0) for m in notes) / max(1, len(notes))
            closeness = exp(-max(0, avg - alt) / 0.30)
        priority = closeness * effect
        kind = "add" if not current else "remove" if not notes else "replace"
        candidates.append((priority, other, kind))
    if not candidates:
        return None
    priority, other, kind = max(candidates)
    # Use the listening comparison only for ranking, not as an accuracy estimate.
    priority += 0.14 * min(loss.get(pick, 0), 1.5) * max(1, len(current))
    priority += 0.12 * int(bool(evidence.get("listening_change")))
    priority += 0.08 * int(bool(evidence.get("recovered")))
    return dict(
        id=event["id"],
        ms=event["ms"],
        lane=event["lane"],
        priority=round(priority, 5),
        reason=kind,
        alternative=other,
    )


def rank_bars(score, top=None):
    """Prioritize the most consequential choices, with a cap on density effects."""
    if top is not None and (type(top) is not int or top <= 0):
        raise ValueError("Use a positive number of bars")
    grouped = defaultdict(list)
    for e in score["events"]:
        if e["uncertain"] and not e.get("reviewed", False):
            row = _rank(e)
            if row:
                grouped[e["bar"]].append(row)
    queue = []
    for bar, items in grouped.items():
        items.sort(key=lambda r: (-r["priority"], r["ms"], r["id"]))
        total = sum(row["priority"] / (1 + 0.22 * i) for i, row in enumerate(items[:8]))
        offset = (bar - 1) * score["meter"]
        start = score["beats"][offset]
        end = min(
            score["ms"], score["beats"][min(offset + score["meter"], len(score["beats"]) - 1)]
        )
        queue.append(
            dict(
                bar=bar,
                start_ms=start,
                end_ms=end,
                priority=round(total, 5),
                focus=items[0],
                editable=len(items),
                link="review.html#event=" + items[0]["id"],
            )
        )
    return sorted(queue, key=lambda q: (-q["priority"], q["bar"]))[:top]
