import numpy as np
import pytest
import soundfile as sf

from fretisland.audio import SR
from fretisland.calibration import calibrate, finalize
from fretisland.evidence import packet
from fretisland.fixture import demo
from fretisland.fretboard import positions
from fretisland.harmony import palette
from fretisland.metrics import evaluate
from fretisland.panel import confirm, decision, question
from fretisland.recurrence import align_peers, neighbours, pulse_grid
from fretisland.resynthesis import listen, pluck, render
from fretisland.session import accept, binding, load, materialize, state, validate
from fretisland.spatial import pan_views


@pytest.fixture
def refined(tmp_path):
    d = tmp_path / "inputs"
    demo(d)
    dest = tmp_path / "take"
    sc = calibrate(d / "lead.wav", d / "rhythm.wav", dest, bpm=120)
    return dest, sc, load(d / "reference.json")


def test_refine_demo_and_rehear(refined):
    root, sc, ref = refined
    assert evaluate(sc, ref)["f1"] == 1
    audit = load(root / "calibration.json")
    for path in audit["comparison"].values():
        assert max(np.diff(path["loss"])) <= 1e-6
    assert state(root)[2] == sc
    assert np.isfinite(render(sc)).all()
    assert sf.info(root / "resynthesis.wav").channels == 2
    assert evaluate(dict(sources=sc["sources"], events=audit["stages"]["rendered"]), ref)["f1"] == 1
    assert len(audit["clock"]["before"]) == len(sc["beats"])


def test_pending_onsets_are_reversible(refined):
    root, original, _ = refined
    session, h, _ = state(root)
    # Inject a weak onset upstream of session creation. Do not depend on a
    # false detection in the clean regression sample.
    weak = dict(
        ms=185,
        lane="lead",
        options=[(56,), ()],
        scores=[0, 0.04],
        choice=1,
        before=1,
        errors=[0.24, 0.13],
        ranked=[[56, 0.27]],
        level=50,
        info={},
    )
    session["events"] = finalize([weak], session["beats"], 4, session["ms"])
    sc = materialize(session, [])
    e = sc["events"][0]
    assert not e["midi"]
    bar = e["bar"]
    data = packet(root, session, sc, bar)[0]
    assert next(k for k in data["events"] if k["id"] == e["id"])["calibration"]["pending_add"]
    req = dict(bar=bar, binding=binding(session, sc, bar), edits=[dict(id=e["id"], pick="B")])
    new = accept(session, h, req)
    assert next(k for k in new["events"] if k["id"] == e["id"])["midi"] == e["choices"]["B"]
    validate(new)
    assert state(root)[2] == original
    req["edits"][0]["pick"] = "X"
    with pytest.raises(ValueError):
        accept(session, h, req)


def test_resynthesis_admits_measured_attack_then_stops():
    y = np.zeros(SR)
    node = pluck(72, 0)
    y[0 : len(node)] = node
    e = dict(
        ms=0, options=[(49,), (72,), ()], scores=[0, -0.01, -0.12], choice=0, info={"pulse": 1.0}
    )
    trace = listen([e], y, 0)
    assert e["choice"] == 1
    assert trace["loss"][-1] < trace["loss"][0]
    assert trace["changes"][-1] == 0
    blank = dict(e, choice=0)
    listen([blank], np.zeros(SR), 0)
    assert blank["choice"] == 2


def test_repeat_search_uses_clock_and_nonlocal_context():
    intervals = [463, 495, 452, 481, 449, 473, 463, 457, 490, 480, 455, 457, 474, 502, 490, 449]
    beats = np.r_[0, np.cumsum(intervals)].tolist()
    signal = np.zeros((beats[-1] // 10 + 1, 47))
    for i, (a, b) in enumerate(zip(beats, beats[1:], strict=False)):
        signal[a // 10 : b // 10, i % 8 + 4] = 1
    links = neighbours(beats, signal, 4)
    assert links[3][0][0] == 11
    assert align_peers(beats[3], beats, links)[0][0] == beats[11]
    assert not any(neighbours(beats, np.zeros_like(signal), 4))
    assert all(abs(i - j) >= 4 for i, row in enumerate(links) for j, _ in row)


def test_grid_alias_preserves_real_beats_and_sparse_rubato():
    beats = list(range(0, 12001, 1000))
    accents = np.zeros(1201)
    accents[::25] = 1
    improved = pulse_grid(beats, accents, 12000)
    assert len(improved) == 25 and improved[::2] == beats
    accents[:] = 0
    accents[::100] = 1
    assert pulse_grid(beats, accents, 12000) == beats


@pytest.mark.parametrize("capo", [0, 4, 8, 12])
def test_palette_has_no_key_dependency(capo):
    shapes = palette(capo)
    assert len({s[0] % 12 for s in shapes}) == 12
    assert all(positions(s, capo) and max(s) <= 86 for s in shapes)


def test_monophonic_scene_cannot_create_a_second_source():
    y = np.tile(pluck(60, 0), 4)
    assert pan_views(np.stack((y, y), axis=1)) is None
    assert pan_views(np.stack((y, np.zeros_like(y)), axis=1)) is None


def test_panning_across_strings_and_mirroring(tmp_path):
    from examples.stress import exercise

    paths, ref, rests = exercise(tmp_path / "test", bpm=113, meter=3, repeats=2, swap=True)
    sc = calibrate(
        paths["lead"], paths["rhythm"], tmp_path / "one", guitar=paths["stereo"], bpm=113, meter=3
    )
    audio, sr = sf.read(paths["stereo"])
    sf.write(tmp_path / "other.wav", audio[:, ::-1], sr, subtype="FLOAT")
    other = calibrate(
        paths["lead"],
        paths["rhythm"],
        tmp_path / "two",
        guitar=tmp_path / "other.wav",
        bpm=113,
        meter=3,
    )
    for chart in [sc, other]:
        assert evaluate(chart, ref)["f1"] > 0.84
        assert all(
            not any(
                e["lane"] == "lead" and e["midi"] and abs(e["ms"] - t) < 50 for e in chart["events"]
            )
            for t in rests
        )
        validate(chart)
    assert abs(evaluate(sc, ref)["f1"] - evaluate(other, ref)["f1"]) < 0.03


@pytest.mark.parametrize(
    "choices",
    [
        {"A": [], "B": [54]},
        {"A": [54], "B": [50], "X": []},
        {"A": [54], "B": [50], "C": [58], "X": []},
    ],
)
def test_vlm_maps_every_label_and_abstains_on_letter_bias(choices):
    e = dict(lane="lead", strength=[[54, 0.8]], choices=choices)
    (_, a), (_, b) = [question(e, trial=k) for k in [1, 2]]
    assert all(a[k] != b[k] for k in a)

    def vote(mapping, pick):
        probs = dict.fromkeys(mapping, 0.0)
        probs[pick] = 0.94
        return decision(dict(probs, **{"?": 0.06}), mapping)

    left = vote(a, "A")
    assert not confirm(left, vote(b, "A"))["accepted"]
    right = vote(b, next(k for k in b if b[k] == a["A"]))
    assert confirm(left, right)["accepted"]
    with pytest.raises(ValueError):
        confirm(left, left)
    with pytest.raises(ValueError):
        decision(dict(A=0.4), a)


def test_silence_and_alignment(tmp_path):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(SR), SR)
    silent = calibrate(path, path, tmp_path / "output")
    assert not silent["events"]
    with pytest.raises(ValueError, match="two guitar"):
        calibrate(path, None, tmp_path / "bad")
    with pytest.raises(ValueError, match="empty"):
        calibrate(path, path, tmp_path / "output")
    long = tmp_path / "long.wav"
    sf.write(long, np.zeros(SR * 2), SR)
    with pytest.raises(ValueError, match="aligned"):
        calibrate(path, long, tmp_path / "bad")
