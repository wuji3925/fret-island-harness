from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from examples.encode_probes import extract
from examples.review_probes import write_patches
from examples.select_probes import apply, preferences
from fretisland.audio import SR
from fretisland.probe import cards, challenges, fit, proposals, readout, requests
from fretisland.selection import indicators, select
from fretisland.session import bindings, check_patch, load, save


def make_score():
    events = []
    for i, (a, b) in enumerate(
        [([57], [60]), ([48, 52, 55], [48, 52]), ([], [64]), ([50, 55, 59], [])]
    ):
        events.append(
            dict(
                id="e" + str(i),
                midi=a,
                pick="A",
                choices=dict(A=a, B=b),
                ms=i * 300 + 10,
                uncertain=True,
                lane="rhythm" if i % 2 else "lead",
                bar=1 + i // 2,
                ranked=[],
                calibration=dict(
                    prior={"A": 0.0, "B": -0.10},
                    loss={"A": 0.2, "B": 0.14},
                    pulse=0.71,
                    shared=0.61,
                    repeat=0.56,
                    shape_fit=0.88,
                    listening_change=False,
                    recovered=False,
                ),
            )
        )
    return dict(events=events, sources=["lead", "rhythm"])


def test_one_dispute_per_attack_and_no_unbounded_proposals():
    score = make_score()
    rows = challenges(score)
    assert len(rows) == 3
    assert requests(rows) == [
        (10, "lead", 60),
        (10, "lead", 57),
        (310, "rhythm", 55),
        (610, "lead", 64),
    ]
    assert not challenges(score, max_gap=0.03)
    # A substitution requires BOTH an observed new pitch and an absent old one.
    patches, details = proposals({}, score, rows, [0.97, 0.42, 0.08, 0.95])
    assert [r["accepted"] for r in details] == [False, True, True]
    tokens = bindings({}, score)
    for patch in patches:
        check_patch(score, tokens, patch)
    forged = deepcopy(rows)
    forged[0]["add"] = [58]
    with pytest.raises(ValueError, match="Unexpected note"):
        proposals({}, score, forged, [0.9, 0.9, 0.9, 0.9])
    with pytest.raises(ValueError, match="finite probability"):
        proposals({}, score, rows, [0.9, np.nan, 0.9, 0.9])
    score["events"][1]["reviewed"] = True
    assert len(challenges(score)) == 2


def test_all_abstain_still_emits_a_combinable_ballot(tmp_path):
    score = make_score()
    rows = challenges(score)
    patches, data = proposals({}, score, rows, [0.5] * 4)
    assert not patches
    dest = tmp_path / "vote"
    tokens = bindings({}, score)
    write_patches(dest, tokens, patches, data)
    files = list(dest.glob("*.json"))
    assert len(files) == 2
    for file in files:
        patch = load(file)
        assert patch["edits"] == []
        check_patch(score, tokens, patch)


def test_cards_use_the_same_clip_for_conflicting_pitches_and_pad_boundaries():
    t = np.arange(SR) / SR
    y = (np.sin(2 * np.pi * 220 * t) * np.exp(-3 * t)).astype("f")
    q = [(0, "lead", 57), (0, "lead", 69), (999, "rhythm", 40)]
    a, b, c = cards(y, q, 0)
    assert a[0].shape == (224, 308, 3) and a[1].shape == (80,) and a[2].shape == (22400,)
    assert np.array_equal(a[2], b[2]) and not np.array_equal(a[0], b[0])
    assert not a[2][:11200].any() and not c[2][-10000:].any()
    assert np.isfinite(a[1]).all() and c[-1] == 1
    controls, p = extract(None, "control", *zip(a, b, c, strict=True))
    assert controls.shape == (3, 80) and (p == 0.5).all()
    with pytest.raises(ValueError, match="outside"):
        list(cards(y, [(-1, "lead", 52)], 0))


def test_readout_on_two_separable_classes_is_finite():
    rng = np.random.default_rng(168)
    x = rng.normal(size=(120, 6))
    x[:, 1] = 5
    y = x[:, 2] + 0.4 * x[:, 0] > 0
    head = fit(x, y, 0.01)
    p = readout(x, head)
    assert ((p > 0.5) == y).mean() > 0.95
    with pytest.raises(ValueError):
        fit(x, np.ones(120), 1)
    with pytest.raises(ValueError):
        fit(x[:-1], y, 1)


def test_selector_supervision_does_not_mutate_the_original():
    score = make_score()
    orig = deepcopy(score)
    labels = [
        dict(ms=t, midi=m, lane=lane)
        for t, lane, m in [
            (10, "lead", 60),
            (310, "rhythm", 48),
            (310, "rhythm", 52),
            (310, "rhythm", 55),
            (610, "lead", 64),
        ]
    ]
    rows, x = indicators(score, [0.7, 0.2, 0.8, 0.9])
    assert preferences(score, labels, rows).tolist() == [1, -1, 1]
    assert score == orig
    params = dict(
        version=1, with_reader=True, threshold=0.8, head=dict(weights=[0.0] * x.shape[1], bias=0)
    )
    patches, details = select({}, score, params, [0.7, 0.2, 0.8, 0.9])
    assert not any(p["edits"] for p in patches)
    assert not any(d["accepted"] for d in details)
    with pytest.raises(ValueError, match="incompatible"):
        select({}, score, params)
    with pytest.raises(ValueError):
        indicators(score, [np.nan] * 4)


def test_cached_answer_batches_bound_to_matching_score_and_reader(tmp_path, monkeypatch):
    from fretisland.session import digest

    score = make_score()
    monkeypatch.setattr("examples.select_probes.state", lambda _: ({}, [], score))
    args = SimpleNamespace(
        take=None, answers=tmp_path, selector=tmp_path / "select.json", output=tmp_path / "out"
    )
    save(args.selector, dict(reader="head"))
    info = dict(head="head", score=digest(score), comparisons=challenges(score))
    save(tmp_path / "setup.json", info)
    (tmp_path / "chunks").mkdir()
    save(
        tmp_path / "chunks" / "00000.json",
        dict(setup=digest(info), batch="other", fitted=[0.6] * 4),
    )
    with pytest.raises(ValueError, match="Unrelated cached"):
        apply(args)
    assert not args.output.exists()
