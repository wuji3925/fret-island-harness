import copy

import pytest

from fretisland.ensemble import improves_fit
from fretisland.fixture import demo
from fretisland.session import start
from fretisland.triage import rank_bars


def candidate(bar, loss=0.5):
    return dict(
        id=f"e{bar:05d}",
        bar=bar,
        pick="A",
        lane="lead",
        uncertain=True,
        ms=(bar - 1) * 2000 + 150,
        choices={"A": [62], "B": [61]},
        calibration=dict(prior={"A": 0, "B": -0.14}, loss={"A": 0.5, "B": loss}),
    )


def test_triage_matches_priority_without_reference_or_changes():
    score = dict(
        meter=4,
        beats=list(range(0, 6500, 500)),
        ms=6000,
        events=[candidate(1), candidate(2, 0.1), dict(candidate(3, 0.0), reviewed=True)],
    )
    original = copy.deepcopy(score)
    queue = rank_bars(score)
    assert [b["bar"] for b in queue] == [2, 1]
    assert rank_bars(score, 1) == queue[:1]
    assert queue[0]["link"] == "review.html#event=e00002"
    assert score == original
    with pytest.raises(ValueError):
        rank_bars(score, 0)


def test_priority_for_pending_addition(tmp_path):
    d = tmp_path / "signal"
    demo(d)
    score = start(d / "lead.wav", tmp_path / "base", rhythm=d / "rhythm.wav", bpm=120)
    assert rank_bars(score)
    e = candidate(1)
    e["choices"]["A"] = []
    score["events"] = [e]
    assert rank_bars(score)[0]["focus"]["reason"] == "add"


def test_strict_conditional_loss():
    assert improves_fit(candidate(1, 0.2), "B")
    assert not improves_fit(candidate(1, 0.5), "B")
    assert not improves_fit(candidate(1, 0.7), "B")
    with pytest.raises(ValueError, match="refined"):
        improves_fit(dict(pick="A"), "B")
