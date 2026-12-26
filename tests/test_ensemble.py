import pytest

from fretisland.ensemble import combine
from fretisland.fixture import demo
from fretisland.session import binding, load, save, start, state


@pytest.fixture
def setup(tmp_path):
    d = tmp_path / "signal"
    demo(d)
    root = tmp_path / "base"
    start(d / "lead.wav", root, rhythm=d / "rhythm.wav", bpm=120)
    session, _, score = state(root)
    e = next(e for e in score["events"] if e["uncertain"] and "X" in e["choices"])
    groups = []
    for j, pick in enumerate(["X", "A", "X"]):
        folder = tmp_path / f"voter{j}"
        folder.mkdir()
        save(
            folder / "response.json",
            dict(
                bar=e["bar"],
                binding=binding(session, score, e["bar"]),
                edits=[dict(id=e["id"], pick=pick)],
            ),
        )
        groups.append(folder)
    return root, score, groups


def test_majority_does_not_modify_original(tmp_path, setup):
    root, score, groups = setup
    out = tmp_path / "consensus"
    t = combine(root, out, groups)
    assert t["contested"] == t["removed"] == t["changed"] == 1
    assert t["required"] == 2
    assert state(root)[2] == score and not (root / "history.json").exists()
    assert state(out)[2] == load(out / "score.json") != score
    assert (out / "take.mid").exists() and (out / "review.html").exists()
    with pytest.raises(ValueError, match="new output"):
        combine(root, out, groups)


def test_tie_and_missing_votes_leave_picks_alone(tmp_path, setup):
    root, score, groups = setup
    dest = tmp_path / "tie"
    assert combine(root, dest, groups[:2])["accepted"] == 0
    assert state(dest)[2] == score
    for group in groups[1:]:
        path = group / "response.json"
        save(path, dict(load(path), edits=[]))
    assert combine(root, tmp_path / "missing", groups)["accepted"] == 0
    assert combine(root, tmp_path / "one", [groups[0] / "response.json"])["removed"] == 1


def test_duplicate_or_malformed_reviewer_rejected(tmp_path, setup):
    root, score, groups = setup
    dest = tmp_path / "unwritten"
    with pytest.raises(ValueError, match="distinct"):
        combine(root, dest, [groups[0]] * 2)
    path = groups[-1] / "response.json"
    with pytest.raises(ValueError, match="twice"):
        combine(root, dest, [groups[-1], path])
    save(path, dict(load(path), binding="unrelated"))
    with pytest.raises(ValueError, match="Stale"):
        combine(root, dest, groups)
    assert not dest.exists() and state(root)[2] == score


def test_optional_local_fit_filter_is_conservative(tmp_path, setup):
    from fretisland.calibration import calibrate

    root, _, groups = setup
    with pytest.raises(ValueError, match="requires a refined"):
        combine(root, tmp_path / "bad", groups, lower_loss=True)
    refined = tmp_path / "refined"
    score = calibrate(root / "lead.wav", root / "rhythm.wav", refined, bpm=120)
    e = next(
        e
        for e in score["events"]
        if e["uncertain"]
        and "X" in e["choices"]
        and e["calibration"]["loss"]["A"] <= e["calibration"]["loss"]["X"]
    )
    token = binding(state(refined)[0], score, e["bar"])
    file = tmp_path / "proposal.json"
    save(file, dict(bar=e["bar"], binding=token, edits=[dict(id=e["id"], pick="X")]))
    assert combine(refined, tmp_path / "all", [file])["removed"] == 1
    filtered = combine(refined, tmp_path / "filtered", [file], lower_loss=True)
    assert filtered["removed"] == 0 and filtered["filtered"] == 1
    assert state(tmp_path / "filtered")[2] == score
