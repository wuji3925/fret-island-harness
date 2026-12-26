from itertools import product

import numpy as np
import pytest

from examples.strings import generate
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.overtones import roots
from fretisland.resynthesis import _path, _solve
from fretisland.session import load, state, validate
from fretisland.tone_roles import describe
from fretisland.transients import coefficients


def test_joint_render_solves_finite_chain_globally():
    rng = np.random.default_rng(85)
    for _ in range(10):
        options = [rng.normal(size=(i, 5)) for i in [3, 4, 2, 4]]
        target = rng.normal(size=(4, 5))
        prior = [rng.uniform(size=len(o)) for o in options]
        times = np.cumsum([200, 84, 149, 280])
        tails = np.r_[0, 0.39 * np.exp(-np.diff(times) / 164)]
        path = _path(target, options, prior, tails, 0.25)

        def energy(seq, options=options, target=target, tails=tails, prior=prior):
            bodies = np.stack([bank[i] for bank, i in zip(options, seq, strict=True)])
            residual = target - bodies
            residual[1:] -= bodies[:-1] * tails[1:, None]
            return 0.25 * (residual**2).sum() + sum(p[i] for p, i in zip(prior, seq, strict=True))

        oracle = min(energy(seq) for seq in product(*[range(len(bank)) for bank in options]))
        assert energy(path) == pytest.approx(oracle)
        events = [dict(choice=0, ms=ms, scores=-p) for ms, p in zip(times, prior, strict=True)]
        trace = _solve(events, target, options, 2, 0.25, exact=True)
        assert trace["solver"] == "chain"
        assert energy([e["choice"] for e in events]) == pytest.approx(oracle)
        assert trace["loss"][-1] <= trace["loss"][0] + 1e-6


def test_transpose_and_gain_equivariance_interior():
    x = np.zeros((21, 47, 9))
    x[:, 14, :] = np.array([1, 0.4, 0.6, 0.2, 0.3, 0.1, 0.18, 0.14, 0.06])
    new = np.roll(x, 5, axis=1) * 0.35
    assert np.all(roots(x).argmax(1) == 14)
    assert np.all(roots(new).argmax(1) == 19)
    assert np.isfinite(describe(x, x)[1]).all()
    assert not roots(np.zeros_like(x)).any()
    assert coefficients()["scenes"] > 0


@pytest.mark.parametrize("shared", [True, False])
def test_solving_damped_bright_strings(tmp_path, shared):
    d = tmp_path / "inputs"
    generate(d, 204, 3, 3, 2, bars=8)
    guitar = d / "guitar.wav"
    pair = (guitar, guitar) if shared else (d / "lead.wav", d / "rhythm.wav")
    out = tmp_path / "take"
    result = calibrate(*pair, out, guitar=guitar, beats=load(d / "beats.json"), meter=3, capo=2)
    assert state(out)[2] == result
    validate(result)
    assert load(out / "calibration.json")["views"]["decoder"] == "adaptive"
    assert evaluate(result, load(d / "reference.json"))["f1"] > (0.61 if shared else 0.75)
