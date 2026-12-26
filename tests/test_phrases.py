import json

import numpy as np
import pytest

from examples.layers import exercise
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.partials import _windows
from fretisland.pulses import detect_subdivision, lattice
from fretisland.session import load, state, validate
from fretisland.texture import split_level, transfer


def test_silent_sparse_and_incomplete_pulses():
    beats = list(range(0, 10001, 500))
    signal = np.zeros(2001)
    assert detect_subdivision(signal, beats) is None
    assert detect_subdivision(np.zeros(1), []) is None
    signal[::50] = 1
    groove = detect_subdivision(signal, beats)
    assert groove[0] == 2
    assert groove[2] > 0.99
    bands = np.ones((len(signal), 5))
    nodes = lattice((signal, bands, bands), beats, 9741, groove)
    assert all(0 <= c.start <= c.time <= c.stop < 9741 for c in nodes)
    assert all(a.stop < b.start for a, b in zip(nodes, nodes[1:], strict=False))


@pytest.mark.parametrize("bias", [-93, 0, 108])
def test_window_padding_stays_in_bounds(bias):
    samples = np.ones(22)
    windows = np.concatenate(list(_windows(samples, [0, 1, 2], 95, bias)))
    assert windows.shape[:2] == (3, 1)
    assert np.isfinite(windows).all()


def test_no_repeats_and_silence_are_neutral():
    rows = np.zeros((8, 47))
    assert not transfer(rows, [[(i % 6, 0.8)] for i in range(8)]).any()
    assert not transfer(rows + 1, [[] for _ in rows]).any()
    assert not split_level(np.zeros(8), np.zeros(8, bool)).any()


@pytest.mark.parametrize("decoder", ["phrases", "adaptive", "strings"])
def test_joint_render_is_replayable_and_keeps_live_picking(tmp_path, decoder):
    paths, truth = exercise(tmp_path / "in", 17, 96, 3, 2, bars=8, capo=1)
    root = tmp_path / "take"
    score = calibrate(
        paths["lead"],
        paths["rhythm"],
        root,
        guitar=paths["guitar"],
        bpm=96,
        meter=3,
        capo=1,
        decoder=decoder,
    )
    assert evaluate(score, truth)["f1"] > 0.72
    assert state(root)[2] == score
    validate(score)
    report = load(root / "calibration.json")
    assert report["views"]["decoder"] == decoder
    assert report["views"]["groove"]["division"] == 2
    assert max(np.diff(report["comparison"]["joint"]["loss"])) <= 1e-6
    assert min(e["ms"] for e in score["events"] if e["midi"]) > 400
    assert any(e["ms"] % 625 not in (0, 312, 313) for e in score["events"] if e["midi"])
    assert not any(e["duration"] <= 0 for e in score["events"])
    assert set(report["stages"]) == {"joint", "recurring", "rendered"}
    json.dumps(report, allow_nan=False)


def test_unknown_decoder_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="decoder"):
        calibrate("unused", "unused", tmp_path / "take", decoder="unknown")
