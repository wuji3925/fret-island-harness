from itertools import chain

import numpy as np
import pytest

from examples.amplified import exercise
from fretisland.calibration import calibrate
from fretisland.context import features, forward, infer, options, parameters
from fretisland.fretboard import positions
from fretisland.metrics import evaluate
from fretisland.pulses import envelope, lattice
from fretisland.session import load, state, validate


def test_context_uses_shared_pitch_weights_and_no_absolute_clock():
    params = parameters()
    rng = np.random.default_rng(132)
    x = rng.uniform(-0.1, 0.4, size=(32, 47, len(params["pitch"]))).astype("f")
    p = rng.uniform(-0.1, 0.4, size=(32, len(params["attack"]))).astype("f")
    reference, attack = forward(x, p, params)
    shuffle = rng.permutation(47)
    other, strikes = forward(x[:, shuffle], p, params)
    np.testing.assert_allclose(other, reference[:, shuffle], atol=0.0001)
    np.testing.assert_allclose(strikes, attack, atol=0.0001)
    # The temporal network needs at most two real neighbours on either side.
    y, z = forward(x[8:18], p[8:18], params)
    np.testing.assert_allclose(y[2:-2], reference[10:16], atol=0.0001)
    np.testing.assert_allclose(z[2:-2], attack[10:16], atol=0.0001)


def test_empty_signal_is_finite_and_incompatible_parameters_fail():
    y = np.zeros((44100, 1), dtype="f")
    data = envelope(y)
    cells = lattice(data, list(range(0, 2001, 500)), 2000, (2, 0, 1.0))
    names, onset, x, p = features(y, cells, data, 0)
    assert len(names) == x.shape[-1] and len(onset) == p.shape[-1]
    assert np.isfinite(x).all() and np.isfinite(p).all()
    with pytest.raises(ValueError, match="Incompatible context"):
        infer(y, cells, data, 0, params={**parameters(), "pitch": []})


def test_context_subset_search_is_playable_and_support_gated():
    prior = [((45, 52, 57, 60, 64), 1.0)]
    evidence = np.zeros(47)
    evidence[np.array([45, 52, 57]) - 40] = 0.93
    assert options(prior, evidence, 0, 0) == prior
    assert options([], evidence, 0, 1) == []
    choices = options(prior, evidence, 0, 0.9)
    assert max(choices, key=lambda item: item[1])[0] == (45, 52, 57)
    assert all(positions(g, 0) for g, _ in choices)
    assert all(m in {45, 52, 57} for m in chain.from_iterable(g for g, _ in choices[1:]))


def test_context_chain_and_history_on_amplified_exercise(tmp_path):
    base = tmp_path / "amp"
    truth = exercise(base, 213574, 115, 3, 2, 2, bars=6)
    dest = tmp_path / "context"
    guitar = base / "guitar.wav"
    result = calibrate(
        guitar,
        guitar,
        dest,
        guitar=guitar,
        mix=base / "mix.wav",
        bpm=115,
        meter=3,
        capo=2,
        decoder="context",
    )
    assert state(dest)[2] == result
    validate(result)
    audits = load(dest / "calibration.json")
    assert audits["views"]["decoder"] == "context"
    assert 0 <= audits["views"]["groove"]["context_weight"] <= 1
    assert audits["comparison"]["joint"]["solver"] == "chain"
    assert all(positions(tuple(e["midi"]), 2) for e in result["events"] if e["midi"])
    assert evaluate(result, truth)["f1"] > 0.57
