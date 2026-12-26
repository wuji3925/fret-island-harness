import numpy as np
import pytest

from examples.benchmark_context import run, specifications
from examples.benchmark_intervals import exercises
from examples.stage import exercise
from fretisland.audio import SR
from fretisland.calibration import calibrate
from fretisland.intervals import INTERVAL_WEIGHT, _intervals, forward, infer, parameters
from fretisland.metrics import evaluate
from fretisland.pulses import envelope, lattice
from fretisland.session import load, state, validate


def test_relative_filters_read_neighbours_across_octaves_without_wrapping():
    rng = np.random.default_rng(112376)
    x = rng.standard_normal((205, 47, 4)).astype("f")
    kernels = rng.standard_normal((6, 4, 39)).astype("f")
    observed = _intervals(x, kernels)
    for step in (0, 104, 191, 192, 204):
        for pitch in (0, 4, 20, 33, 46):
            pred = np.zeros(6)
            for j in range(-19, 20):
                if 0 <= pitch + j < 47:
                    pred += kernels[:, :, j + 19] @ x[step, pitch + j]
            np.testing.assert_allclose(observed[step, pitch], pred, atol=0.00005)
    marker = np.zeros((1, 47, 4), dtype="f")
    marker[:, 46] = 1
    assert not np.any(_intervals(marker, kernels)[:, :27])
    with pytest.raises(ValueError, match="filter"):
        _intervals(x, kernels[:, :, :-1])


def test_finite_silence_and_blend_bounds():
    audio = np.zeros((SR, 2), dtype="f")
    data = envelope(audio)
    cells = lattice(data, [0, 500, 1000], 1000, (2, 0, 1.0))
    with pytest.raises(ValueError, match="interval weight"):
        infer(audio, cells, data, 0, weight=1.2)
    with pytest.raises(ValueError, match="Incompatible interval"):
        infer(audio, cells, data, 0, params={"version": 1})
    for value in (0, 0.5, 1):
        pitch, strum, onsets = infer(audio, cells, data, 0, weight=value)
        np.testing.assert_allclose(pitch.sum(1), 1, atol=1e-5)
        for a in (pitch, strum, onsets):
            assert np.isfinite(a).all()
            assert (a >= 0).all() and (a <= 1).all()


def test_prototypes_are_local_to_a_call_and_preserve_short_inputs():
    m = parameters()
    rng = np.random.default_rng(5310)
    x = rng.uniform(0, 0.7, (19, 47, len(m["pitch"]))).astype("f")
    y = rng.uniform(0, 0.7, (19, len(m["attack"]))).astype("f")
    notes, pulses = forward(x, y, m)
    a, b = forward(x[:1], y[:1], m)
    assert (a.shape, b.shape) == ((1, 47, 2), (1, 2))
    other, other_pulses = forward(x, y, m)
    np.testing.assert_array_equal(notes, other)
    np.testing.assert_array_equal(pulses, other_pulses)
    assert m["train"] == 2184 and m["validation"] == 312


def test_stage_uses_imperfect_clock_and_two_performances(tmp_path):
    data = tmp_path / "example"
    ref = exercise(data, 670000147, 116, 4, 2, 3, bars=7)
    beats = load(data / "beats.json")
    assert np.std(np.diff(beats)) > 1
    assert {r["lane"] for r in ref} == {"lead", "rhythm"}
    dest = tmp_path / "test"
    score = calibrate(
        data / "lead.wav",
        data / "rhythm.wav",
        dest,
        guitar=data / "guitar.wav",
        mix=data / "mix.wav",
        beats=beats,
        meter=4,
        capo=3,
        decoder="intervals",
    )
    validate(score)
    assert state(dest)[2] == score
    assert evaluate(score, ref)["f1"] > 0.45
    views = load(dest / "calibration.json")["views"]
    assert views["decoder"] == "intervals"
    assert views["groove"]["interval_weight"] == INTERVAL_WEIGHT


def test_interval_comparison_has_new_seeds_and_disjoint_splits():
    old = set()
    for dev in (True, False):
        for tone in (True, False):
            old.update(r[1] for r in specifications(dev, tone))
    train = {r[1] for r in exercises(True)}
    new = {r[1] for r in exercises(False)}
    assert len(new) == 48 and not new.intersection(train | old)
    case = next(r for r in exercises(True) if r[0] == "stage")
    pair = run((case, ["intervals"]))
    assert [r["set"] for r in pair] == ["regular", "mono"]
    assert pair[0]["spec"] == pair[1]["spec"]
