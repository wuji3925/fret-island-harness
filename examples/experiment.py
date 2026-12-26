"""Run a blind review panel, seal its decisions, then score in a separate process."""

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from fretisland import __version__, ensemble
from fretisland.audit import compare
from fretisland.ensemble import decide
from fretisland.evidence import write_packet
from fretisland.export import export
from fretisland.manifest import fingerprint, seal, verify
from fretisland.session import bindings, check_patch, digest, load, materialize, save, state
from fretisland.triage import rank_bars

from .local_panel import checkpoint_id

FAMILIES = ("smol", "q3", "omni")


def intake(args, session, score, bars):
    """Validate complete external ballot sets before starting any expensive model."""
    local, external = {}, {}
    for tag in FAMILIES:
        folder = getattr(args, tag)
        if folder is not None:
            local[tag] = checkpoint_id(folder)
    if len(local) != len(set(local.values())):
        raise ValueError("Each reviewer needs a distinct model checkpoint")
    used = set()
    tokens = bindings(session, score)
    for spec in args.ballot:
        name, sep, folder = spec.partition("=")
        if not sep or not folder or not re.fullmatch("[a-z][a-z0-9_-]{0,23}", name):
            raise ValueError("Use --ballot name=folder with a short lowercase identifier")
        tag = "ext-" + name
        if tag in external:
            raise ValueError("Duplicate external reviewer name")
        path = Path(folder)
        if not path.is_dir():
            raise ValueError("Supply one directory per reviewer")
        votes = {}
        for file in sorted(path.glob("*.json")):
            if file.resolve() in used:
                raise ValueError("A ballot file cannot be counted twice")
            used.add(file.resolve())
            patch = load(file)
            check_patch(score, tokens, patch)
            if patch["bar"] in votes:
                raise ValueError("Duplicate external ballot for the same bar")
            votes[patch["bar"]] = patch
        if set(votes) != set(bars):
            raise ValueError("Submit one ballot per selected bar. Use empty edits to abstain.")
        external[tag] = votes
    if not (local or external):
        raise ValueError("Specify a local checkpoint or at least one --ballot")
    return local, external


def copy_take(take, output, session):
    output.mkdir(parents=True, exist_ok=True)
    for filename in ["session.json", *(lane + ".wav" for lane in session["sources"])]:
        shutil.copyfile(take / filename, output / filename)


def collect(args, base, tag, dest):
    command = [
        sys.executable,
        "-m",
        "examples.local_panel",
        str(base),
        str(getattr(args, tag)),
        str(dest),
        "--family",
        tag,
        "--device",
        args.device,
        "--single",
    ]
    # A separate process keeps each model's CUDA lifetime bounded.
    subprocess.run(command, check=True)


def panel(session, score, folders, filtered):
    outputs = {"baseline": dict(history=[], summary={}, score_id=digest(score))}
    for method, models in folders.items():
        if not models:
            continue
        groups = {tag: [path] for tag, path in models.items()}
        if len(models) > 1:
            groups["majority"] = list(models.values())
        for tag, paths in groups.items():
            for lower_loss in [False, True] if filtered else [False]:
                key = f"{method}/{tag}" + ("/lower-loss" if lower_loss else "")
                history, summary, _ = decide(session, [], score, paths, lower_loss=lower_loss)
                outputs[key] = dict(
                    history=history, summary=summary, score_id=digest(materialize(session, history))
                )
    return outputs


def run(args):
    session, history, score = state(args.take)
    if history or any(e.get("reviewed") or e.get("revision") for e in session["events"]):
        raise ValueError("Start from a fresh unreviewed take")
    if args.lower_loss and not session["detector"].startswith("joint+"):
        raise ValueError("The lower-loss filter needs a refined take")
    bars = sorted({e["bar"] for e in score["events"] if e["uncertain"]})
    if args.top is not None:
        bars = sorted(r["bar"] for r in rank_bars(score, args.top))
    if not bars:
        raise ValueError("No unresolved bars")
    folder = args.output.resolve()
    take = args.take.resolve()
    if folder.is_relative_to(take) or take.is_relative_to(folder):
        raise ValueError("Keep the panel and input take in separate folders")
    work, lock = folder / "blind", folder / "sealed.json"
    if lock.exists() or (not args.resume and folder.exists() and any(folder.iterdir())):
        raise ValueError("Choose a new output folder or resume an unfinished experiment")
    local, external = intake(args, session, score, bars)
    config = dict(
        version=__version__,
        implementation_id=digest(
            {p.name: fingerprint(p) for p in Path(ensemble.__file__).parent.glob("*.py")}
        ),
        experiment_id=fingerprint(Path(__file__)),
        panel_id=fingerprint(Path(__file__).with_name("local_panel.py")),
        session_id=digest(session),
        bars=bars,
        local=local,
        external=digest(external),
        device=args.device,
        lower_loss=args.lower_loss,
    )
    base = work / "base"
    if args.resume:
        if not (work / "config.json").is_file() or load(work / "config.json") != config:
            raise ValueError("Resume needs the same take, checkpoints, ballots and settings")
        if any(f.is_symlink() for f in folder.rglob("*")):
            raise ValueError("Use a self-contained experiment directory")
    else:
        work.mkdir(parents=True)
        save(work / "config.json", config)
    copy_take(take, base, session)
    if state(base)[:2] != (session, []):
        raise ValueError("Input take changed during collection")
    for bar in bars:
        write_packet(base, session, score, bar)
    folders = {"primary": {}, "single": {}}
    for tag, votes in external.items():
        dest = work / "ballots" / tag
        dest.mkdir(parents=True, exist_ok=True)
        for bar, patch in votes.items():
            save(dest / f"{bar:04}.json", patch)
        folders["primary"][tag] = dest
    for tag in local:
        dest = work / "ballots" / tag
        collect(args, base, tag, dest)
        files = sorted((dest / "details").glob("*.json"))
        info = [load(f)["config"] for f in files]
        if sorted(i["bar"] for i in info) != bars or any(
            i["checkpoint_id"] != local[tag]
            or i["family"] != tag
            or i["script_id"] != config["panel_id"]
            or not i["single"]
            or i["device"] != args.device
            for i in info
        ):
            raise ValueError("Unexpected local model or incomplete details")
        folders["primary"][tag] = dest / "balanced"
        folders["single"][tag] = dest / "single"
    for paths in folders.values():
        for path in paths.values():
            if sorted(load(f)["bar"] for f in path.glob("*.json")) != bars:
                raise ValueError("Incomplete reviewer output")
    outputs = panel(session, score, folders, args.lower_loss)
    save(work / "predictions.json", outputs)
    receipt = seal(work, lock)
    print(
        f"Sealed {len(outputs)} predictions for {len(bars)} review bars. SHA256 {receipt['sha256']}"
    )
    return receipt


def open_panel(args):
    work = args.output / "blind"
    receipt = verify(work, args.output / "sealed.json")
    if args.expect and args.expect != receipt["sha256"]:
        raise ValueError("Unexpected manifest digest")
    session, history, _ = state(work / "base")
    if history or digest(session) != load(work / "config.json")["session_id"]:
        raise ValueError("Different initial observations")
    return work, receipt, session, load(work / "predictions.json")


def replay(session, entry):
    score = materialize(session, entry["history"])
    if digest(score) != entry["score_id"]:
        raise ValueError("The current decoder does not reproduce the sealed score")
    return score


def score_panel(args):
    work, receipt, session, outputs = open_panel(args)
    if args.report.exists() or args.report.resolve().is_relative_to(args.output.resolve()):
        raise ValueError("Choose a new report directory outside the experiment")
    # Only this subcommand accepts a reference. Check the complete run first.
    ref = load(args.reference)
    cuts = (
        load(args.cuts)
        if args.cuts
        else [*session["beats"][: -1 : session["meter"]], session["ms"]]
    )
    table, metrics = [], {}
    for name, entry in outputs.items():
        score = replay(session, entry)
        result, bars = compare(
            score, ref, cuts, args.tolerance, args.ceiling and name == "baseline"
        )
        metrics[name] = dict(scores=result, votes=entry["summary"])
        for number, bar in enumerate(bars, 1):
            for lane in ("all", *score["sources"]):
                table.append(
                    [
                        name,
                        number,
                        bar["start_ms"],
                        bar["end_ms"],
                        lane,
                        *(bar[lane][k] for k in ("matched", "missing", "extra", "f1")),
                    ]
                )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.report.parent) as scratch:
        dest = Path(scratch) / "report"
        dest.mkdir()
        save(
            dest / "metrics.json",
            dict(
                seal=receipt,
                reference_id=digest(ref),
                cuts=cuts,
                tolerance_ms=args.tolerance,
                methods=metrics,
            ),
        )
        with (dest / "bars.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["method", "bar", "start_ms", "end_ms", "lane", "matched", "missing", "extra", "f1"]
            )
            writer.writerows(table)
        if verify(work, args.output / "sealed.json") != receipt:
            raise ValueError("Run changed during evaluation")
        dest.rename(args.report)
    baseline = metrics["baseline"]["scores"]["all"]["f1"]
    for key, values in metrics.items():
        f1 = values["scores"]["all"]["f1"]
        value = "n/a" if f1 is None else f"{f1:.2%}"
        change = "" if None in (f1, baseline) else f"{(f1 - baseline) * 100:+.2f} pp"
        print(f"{key:36} F1 {value}   {change}")
    return metrics


def render(args):
    work, _, session, outputs = open_panel(args)
    if args.method not in outputs:
        raise ValueError("Choose one of " + ", ".join(outputs))
    if args.dest.exists() or args.dest.resolve().is_relative_to(args.output.resolve()):
        raise ValueError("Choose a new take outside the experiment")
    score = replay(session, outputs[args.method])
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.dest.parent) as scratch:
        dest = Path(scratch) / "take"
        copy_take(work / "base", dest, session)
        save(dest / "history.json", outputs[args.method]["history"])
        warning = export(dest, score)
        if warning:
            print(warning)
        dest.rename(args.dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    first = commands.add_parser("run", help="Run one or more reviewers and seal their predictions")
    first.add_argument("take", type=Path)
    first.add_argument("output", type=Path)
    for tag in FAMILIES:
        first.add_argument("--" + tag, type=Path, metavar="CHECKPOINT")
    first.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    first.add_argument("--ballot", action="append", default=[], metavar="NAME=FOLDER")
    first.add_argument("--top", type=int)
    first.add_argument("--lower-loss", action="store_true")
    first.add_argument("--resume", action="store_true")
    first.set_defaults(call=run)
    for command, func in [("score", score_panel), ("export", render)]:
        p = commands.add_parser(command)
        p.add_argument("output", type=Path)
        p.add_argument("--expect", help="SHA256 receipt printed by run")
        p.set_defaults(call=func)
        if command == "score":
            p.add_argument("reference", type=Path)
            p.add_argument("report", type=Path)
            p.add_argument("--cuts", type=Path)
            p.add_argument("--tolerance", type=int, default=50)
            p.add_argument("--ceiling", action="store_true")
        else:
            p.add_argument("method")
            p.add_argument("dest", type=Path)
    args = parser.parse_args(argv)
    return args.call(args)


if __name__ == "__main__":
    main()
