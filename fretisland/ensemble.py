"""Pool disjoint reviewer ballots without overwriting the original observations."""

import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .export import export
from .session import bindings, check_patch, load, materialize, save, state


def _ballots(reviews, score, tokens):
    votes = defaultdict(Counter)
    seen_files = set()
    covered = set()
    for path in reviews:
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not files:
            raise ValueError("No proposal files in reviewer directory")
        seen_bars = set()
        for f in files:
            if f.resolve() in seen_files:
                raise ValueError("A proposal cannot be counted twice")
            seen_files.add(f.resolve())
            proposal = load(f)
            check_patch(score, tokens, proposal)
            bar = proposal["bar"]
            if bar in seen_bars:
                raise ValueError("Use one patch per bar for each reviewer")
            covered.add(bar)
            seen_bars.add(bar)
            for edit in proposal["edits"]:
                votes[edit["id"]][edit["pick"]] += 1
    return votes, covered


def improves_fit(event, winner):
    """Test one change conditional on the original neighbours, not the final mix."""
    loss = event.get("calibration", {}).get("loss")
    if not loss or winner not in loss or event["pick"] not in loss:
        raise ValueError("The lower-loss check requires a refined take")
    return loss[winner] < loss[event["pick"]]


def decide(session, history, score, reviews, *, lower_loss=False):
    """Vote on a frozen score. Missing proposals count as abstentions."""
    groups = [Path(r) for r in reviews]
    if not groups or len(set(p.resolve() for p in groups)) != len(groups):
        raise ValueError("Supply distinct reviewer paths")
    if lower_loss and history:
        raise ValueError("Evaluate local fit on the original refined take before further edits")
    if lower_loss and not score["detector"].startswith("joint+"):
        raise ValueError("The lower-loss check requires a refined take")
    tokens = bindings(session, score)
    votes, covered = _ballots(groups, score, tokens)
    needed = len(groups) // 2 + 1
    tally = dict(
        reviewers=len(groups),
        required=needed,
        bars=len(covered),
        editable=0,
        accepted=0,
        abstained=0,
        contested=0,
        changed=0,
        added=0,
        replaced=0,
        removed=0,
        filtered=0,
    )
    edits = defaultdict(list)
    for e in score["events"]:
        if e["bar"] not in covered or not e["uncertain"]:
            continue
        tally["editable"] += 1
        counts = votes.get(e["id"], {})
        tally["contested"] += int(len(counts) > 1)
        winner = next((p for p, c in counts.items() if c >= needed), None)
        if (
            lower_loss
            and winner is not None
            and winner != e["pick"]
            and not improves_fit(e, winner)
        ):
            tally["filtered"] += 1
            winner = None
        if winner is None:
            tally["abstained"] += 1
            continue
        tally["accepted"] += 1
        if winner != e["pick"]:
            tally["changed"] += 1
            tally[
                "added" if not e["midi"] else "removed" if not e["choices"][winner] else "replaced"
            ] += 1
        edits[e["bar"]].append({"id": e["id"], "pick": winner})
    appended = [dict(bar=b, binding=tokens[str(b)], edits=edits[b]) for b in sorted(edits)]
    return history + appended, tally, dict(votes)


def combine(take, destination, reviews, *, lower_loss=False):
    """Make a fresh, replayable take."""
    take, destination = Path(take), Path(destination)
    if destination.exists():
        raise ValueError("Choose a new output path")
    session, history, score = state(take)
    merged, tally, votes = decide(session, history, score, reviews, lower_loss=lower_loss)
    derived = materialize(session, merged)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "take"
        stage.mkdir()
        for lane in session["sources"]:
            shutil.copyfile(take / (lane + ".wav"), stage / (lane + ".wav"))
        for name in ("session.json", "calibration.json"):
            if (take / name).is_file():
                shutil.copyfile(take / name, stage / name)
        save(stage / "history.json", merged)
        if state(stage)[2] != derived:
            raise ValueError("Replayed output does not match the vote")
        warning = export(stage, derived)
        if warning:
            tally["island_warning"] = warning
        save(stage / "votes.json", dict(summary=tally, counts=votes))
        stage.rename(destination)
    return tally
