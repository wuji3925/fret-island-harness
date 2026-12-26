from types import SimpleNamespace

import pytest

from examples import experiment, local_panel
from fretisland.ensemble import combine
from fretisland.fixture import demo
from fretisland.manifest import verify
from fretisland.panel import decision, question
from fretisland.session import bindings, load, save, start, state


@pytest.fixture
def data(tmp_path):
    audio = tmp_path / "fixture"
    demo(audio)
    take = tmp_path / "take"
    start(audio / "lead.wav", take, rhythm=audio / "rhythm.wav", bpm=120)
    session, _, score = state(take)
    tokens = bindings(session, score)
    bars = sorted({e["bar"] for e in score["events"] if e["uncertain"]})
    assert bars
    groups = []
    for n in range(3):
        group = tmp_path / str(n)
        group.mkdir()
        for bar in bars:
            e = next(e for e in score["events"] if e["bar"] == bar and e["uncertain"])
            edits = [dict(id=e["id"], pick=list(e["choices"])[-1])] if n else []
            save(group / f"{bar}.json", dict(binding=tokens[str(bar)], bar=bar, edits=edits))
        groups.append(group)
    out = tmp_path / "panel"
    return SimpleNamespace(
        take=take,
        output=out,
        groups=groups,
        run=["run", str(take), str(out)],
        reference=audio / "reference.json",
        report=tmp_path / "report",
        ballots=[x for k, g in enumerate(groups) for x in ("--ballot", f"m{k}={g}")],
        bars=bars,
    )


def test_score_and_render_replay_majority(tmp_path, data):
    receipt = experiment.main(data.run + data.ballots)
    assert verify(data.output / "blind", data.output / "sealed.json") == receipt
    assert not list(data.output.rglob("reference.json"))
    scored = experiment.main(
        [
            "score",
            str(data.output),
            str(data.reference),
            str(data.report),
            "--expect",
            receipt["sha256"],
            "--ceiling",
        ]
    )
    assert set(scored) == {"baseline", "primary/majority", *(f"primary/ext-m{n}" for n in range(3))}
    assert scored["primary/majority"]["votes"]["changed"] == len(data.bars)
    assert scored["baseline"]["scores"]["all"]["reference"] == 24
    assert "ceiling" in scored["baseline"]["scores"]
    assert load(data.report / "metrics.json")["methods"] == scored
    assert (data.report / "bars.csv").is_file()
    rendered = tmp_path / "play"
    experiment.main(["export", str(data.output), "primary/majority", str(rendered)])
    direct = tmp_path / "direct"
    combine(data.take, direct, data.groups)
    assert state(rendered) == state(direct)
    assert (rendered / "take.mid").is_file() and (rendered / "review.html").is_file()
    assert not state(data.take)[1]
    assert verify(data.output / "blind", data.output / "sealed.json") == receipt
    with pytest.raises(ValueError, match="unreviewed"):
        experiment.main(["run", str(rendered), str(tmp_path / "edited"), *data.ballots])


def test_check_seal_before_reference(data):
    experiment.main(data.run + data.ballots)
    # A nonexistent reference would fail with FileNotFoundError if opened prematurely.
    cmd = ["score", str(data.output), "missing.json", str(data.report)]
    with pytest.raises(ValueError, match="digest"):
        experiment.main(cmd + ["--expect", "0" * 64])
    (data.output / "blind" / "base" / "extra").write_bytes(b"extra")
    with pytest.raises(ValueError, match="changed"):
        experiment.main(cmd)
    with pytest.raises(ValueError, match="new output"):
        experiment.main(data.run + data.ballots + ["--resume"])
    assert not data.report.exists()


def test_strict_ballot_coverage_and_identity(data):
    with pytest.raises(ValueError, match="twice"):
        experiment.main(data.run + data.ballots + ["--ballot", f"other={data.groups[0]}"])
    with pytest.raises(ValueError, match="short lowercase"):
        experiment.main(data.run + ["--ballot", f"../x={data.groups[0]}"])
    path = next(data.groups[0].glob("*.json"))
    doc = load(path)
    save(path, dict(doc, binding="stale"))
    with pytest.raises(ValueError, match="Stale"):
        experiment.main(data.run + data.ballots)
    path.unlink()
    with pytest.raises(ValueError, match="one ballot"):
        experiment.main(data.run + data.ballots)
    assert not data.output.exists()


def test_resuming_local_model_keeps_controls_separate(tmp_path, data, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    save(checkpoint / "config.json", {"version": 1})
    calls = []

    def classify(event, picture, wave, trial):
        calls.append(trial)
        _, mapping = question(event, trial=trial)
        # Always vote for the first position. The order control must catch this.
        return decision(
            {**{k: float(k == next(iter(mapping))) for k in mapping}, "?": 0.0}, mapping
        )

    monkeypatch.setattr(local_panel, "load_reviewer", lambda *_: classify)

    def collect(args, base, tag, dest):
        local_panel.review(
            SimpleNamespace(
                take=base,
                checkpoint=checkpoint,
                output=dest,
                family=tag,
                device=args.device,
                single=True,
                top=None,
            )
        )
        if len(calls) > 0 and not args.resume:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(experiment, "collect", collect)
    cmd = data.run + ["--smol", str(checkpoint), "--device", "cpu", "--top", "1"]
    with pytest.raises(RuntimeError, match="interrupted"):
        experiment.main(cmd)
    assert not (data.output / "sealed.json").exists()
    count = len(calls)
    assert count > 0 and calls[:3] == [0, 1, 2]
    save(checkpoint / "config.json", {"version": 2})
    with pytest.raises(ValueError, match="same take"):
        experiment.main(cmd + ["--resume"])
    save(checkpoint / "config.json", {"version": 1})
    experiment.main(cmd + ["--resume"])
    assert len(calls) == count
    entries = load(data.output / "blind" / "predictions.json")
    assert entries["single/smol"]["summary"]["accepted"] == count // 3
    assert entries["primary/smol"]["summary"]["accepted"] == 0
    assert len(load(data.output / "blind" / "config.json")["bars"]) == 1
