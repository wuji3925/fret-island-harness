import csv
from itertools import product

import numpy as np
import pytest

from fretisland.audit import compare, limit, match, run_audit
from fretisland.fixture import demo
from fretisland.metrics import evaluate
from fretisland.session import load, start


def item(t, pitch=60, lane="lead"):
    return dict(ms=t, midi=pitch, lane=lane)


def event(ms, choices, edit=True, lane="lead"):
    return dict(
        ms=ms,
        midi=choices[0],
        choices=dict(zip("ABCX", choices, strict=False)),
        lane=lane,
        uncertain=edit,
    )


def test_match_closest_valid_label_and_resume():
    ref = [item(390), item(420), item(501), item(501, 61)]
    pred = [item(411), item(539), item(507, 61)]
    assert match(ref, pred) == [(1, 0), (2, 1), (3, 2)]
    assert match(ref, pred, 20) == [(1, 0), (3, 2)]
    assert not match(ref, pred, 0)
    assert match([item(0), item(51)], [item(49), item(81)]) == [(0, 0), (1, 1)]


def test_bound_and_stacked_leakage():
    ref = [item(245), item(245, 61), item(245, 64), item(781, 58, "rhythm")]
    events = [event(250, [[60], [61], [64], []]), event(730, [[], [58]], True, "rhythm")]
    score = dict(ms=900, events=events, sources=["lead", "rhythm"])
    s, b = compare(score, ref, [0, 250, 500, 900], tol=52, ceiling=True)
    assert b[0]["all"]["matched"] == 1 and b[1]["all"]["f1"] is None
    assert b[-1]["rhythm"]["missing"] == 1
    assert s["all"]["matched"] == 1 and s["coverage"]["all"]["reachable"] == 4
    # Three reachable pitches at the same time are mutually exclusive.
    assert s["ceiling"]["matched"] == 2 and s["ceiling"]["f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        compare(score, ref, [0, 900, 900])
    with pytest.raises(ValueError):
        compare(score, [item(940)], [0, 900])


def test_small_oracles_vs_exhaustive_search():
    rng = np.random.default_rng(42)
    for _ in range(12):
        choices = [[[int(m)] for m in rng.integers(53, 60, 2)] + [[]] for _ in range(5)]
        es = [event(110 + i * 46, c, i != 1) for i, c in enumerate(choices)]
        ref = [item(int(rng.integers(100, 340)), int(rng.integers(53, 60))) for _ in range(9)]
        best = 0
        for selected in product(*[c if j != 1 else c[:1] for j, c in enumerate(choices)]):
            score = dict(
                events=[dict(e, midi=note) for e, note in zip(es, selected, strict=True)],
                sources=["lead"],
            )
            best = max(best, evaluate(score, ref)["f1"])
        assert limit(es, ref)["f1"] == pytest.approx(best, abs=0.000051)


def test_output_has_no_writeback(tmp_path):
    demo(tmp_path / "signal")
    root = tmp_path / "take"
    start(tmp_path / "signal/lead.wav", root, rhythm=tmp_path / "signal/rhythm.wav", bpm=120)
    old = (root / "session.json").read_bytes()
    out = tmp_path / "stats"
    ref = tmp_path / "signal/reference.json"
    d = run_audit(root, ref, out, against=root, ceiling=True)
    assert d["current"] == d["previous"]
    assert load(out / "audit.json")["current"]["ceiling"]["f1"] == 1
    with (out / "bars.csv").open(encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 12
    assert (root / "session.json").read_bytes() == old
    assert not (root / "history.json").exists()
    with pytest.raises(ValueError, match="empty"):
        run_audit(root, ref, out)
