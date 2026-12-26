import json

import numpy as np
import pytest

from examples.benchmark_context import specifications
from examples.saturation import exercise
from fretisland.audio import SR
from fretisland.calibration import calibrate
from fretisland.context import additional_parameters, infer, parameters
from fretisland.metrics import evaluate
from fretisland.pulses import envelope, lattice
from fretisland.session import load, validate
from fretisland.spatial import independence


def test_shared_clock_is_not_shared_spectrum():
    t = np.arange(9 * SR + 9) / SR
    pulse = np.exp(-12 * (t % 0.25))
    one = pulse * np.sin(2 * np.pi * 220 * t)
    other = pulse * np.sin(2 * np.pi * 659 * t)
    separate = independence([one, other])
    assert separate["confidence"] > 0.95
    assert independence([other * 0.23, one * 1.4])["confidence"] > 0.95
    json.dumps(separate, allow_nan=False)
    for copy in (one, -one, 0.35 * one, one * 0, np.roll(one, 16)):
        assert independence([one, copy])["confidence"] < 0.01
    assert independence([one[:80], other[:80]])["confidence"] == 0.0


def test_decoder_blends_raw_evidence_and_checks_compatibility(monkeypatch):
    audio = np.zeros((SR, 2), dtype="f")
    data = envelope(audio)
    cells = lattice(data, [0, 500, 1000], 1000, (2, 0, 1.0))
    with pytest.raises(ValueError, match="blend"):
        infer(audio, cells, data, 0, blend=-0.2)
    a = infer(audio, cells, data, 0, params=parameters())
    b = infer(audio, cells, data, 0, params=additional_parameters())
    y = infer(audio, cells, data, 0, blend=1.0)
    z = infer(audio, cells, data, 0, blend=0.5)
    for idx, (old, new, pure, mixed) in enumerate(zip(a, b, y, z, strict=True)):
        np.testing.assert_allclose(new, pure, atol=1e-6)
        assert np.isfinite(mixed).all()
        assert (mixed >= 0).all() and (mixed <= 1).all()
        root = np.sqrt(old * new)
        scale = (
            root.sum(axis=1, keepdims=True) if idx == 0 else root + np.sqrt((1 - old) * (1 - new))
        )
        np.testing.assert_allclose(mixed, root / scale, atol=2e-5)
    np.testing.assert_allclose(z[0].sum(1), 1, atol=1e-5)
    monkeypatch.setattr("fretisland.context.additional_parameters", lambda: {"version": 0})
    with pytest.raises(ValueError, match="Incompatible saturation"):
        infer(audio, cells, data, 0, blend=0.5)


def test_exercise_seeds_are_disjoint():
    seen = set()
    for extended in (False, True):
        for dev in (False, True):
            rows = list(specifications(dev, extended))
            ids = {item[1] for item in rows}
            assert len(ids) == len(rows)
            assert seen.isdisjoint(ids)
            seen |= ids


def test_timbre_preserves_separate_stems(tmp_path):
    base = tmp_path / "amp"
    ref = exercise(base, 771602, 120, 4, 2, 1, bars=7, clean=True)
    dest = tmp_path / "take"
    score = calibrate(
        base / "lead_dry.wav",
        base / "rhythm_dry.wav",
        dest,
        guitar=base / "guitar.wav",
        mix=base / "mix.wav",
        bpm=120,
        meter=4,
        capo=1,
        decoder="timbre",
    )
    validate(score)
    views = load(dest / "calibration.json")["views"]
    assert views["decoder"] == "timbre"
    assert views["preserve"]
    assert views["selected"].startswith("provided")
    assert views["groove"]["timbre_weight"] == 1.0
    assert evaluate(score, ref)["f1"] >= 0.45
