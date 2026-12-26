"""CLI entry points. Only 'review' makes model requests."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .evidence import packet, write_packet
from .export import export
from .fixture import demo
from .metrics import evaluate
from .providers import call
from .session import accept, canonical, load, materialize, save, start, state


def parser():
    main = argparse.ArgumentParser(prog="fret", description=__doc__)
    main.add_argument("--version", action="version", version=__version__)
    commands = main.add_subparsers(dest="command", required=True)

    def command(key, help):
        cmd = commands.add_parser(key, help=help)
        cmd.add_argument("folder", type=Path, help="Local run directory")
        return cmd

    command("demo", "Analyze a two-stem calibration fixture")
    studio = commands.add_parser(
        "studio", help="Mix to two guitar staves with five local checkpoints"
    )
    studio.add_argument("audio", type=Path)
    studio.add_argument("folder", type=Path)
    studio.add_argument("--models", type=Path, required=True)
    studio.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    studio.add_argument("--capo", type=int, default=0)
    studio.add_argument("--meter", type=int, default=4)
    studio.add_argument("--bpm", type=float)
    server = command("mcp", "Serve one analyzed run to an MCP client over stdio")
    server.add_argument(
        "--include-audio", action="store_true", help="Expose short WAVs to the MCP client"
    )
    split = commands.add_parser(
        "separate", help="Separate a mix or guitar stem with local checkpoints"
    )
    split.add_argument("audio", type=Path)
    split.add_argument("folder", type=Path)
    split.add_argument("--guitar-model", type=Path)
    split.add_argument("--parts-model", type=Path)
    split.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    analysis = commands.add_parser("analyze", help="Transcribe a recording")
    analysis.add_argument("audio", type=Path)
    analysis.add_argument("folder", type=Path)
    analysis.add_argument("--rhythm", type=Path, help="Separate aligned rhythm guitar stem")
    analysis.add_argument("--mono", action="store_true", help="One pitch per lead attack")
    analysis.add_argument("--model", type=Path, help="Optional trusted local GuITab ONNX model")
    analysis.add_argument("--onsets", type=Path, help="Local Kroma guitar safetensors checkpoint")
    analysis.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    analysis.add_argument("--capo", type=int, default=0)
    analysis.add_argument("--meter", type=int, default=4, help="Quarter beats per measure")
    for entry in (studio, analysis):
        entry.add_argument(
            "--refine",
            action="store_true",
            help="Joint two-player analysis, phrase matching and render feedback",
        )
        entry.add_argument(
            "--decoder",
            choices=["intervals", "timbre", "context", "strings", "adaptive", "phrases", "local"],
            help="Select the refinement mode (default: strings, with local fallback)",
        )
    group = analysis.add_mutually_exclusive_group()
    group.add_argument("--bpm", type=float)
    group.add_argument("--beats", type=Path, help="JSON beat boundaries in integer ms")
    for name, desc in [
        ("pack", "Write local evidence for any model"),
        ("review", "Request a proposal from an endpoint"),
    ]:
        cmd = command(name, desc)
        select = cmd.add_mutually_exclusive_group(required=True)
        select.add_argument("--bar", type=int, action="append")
        select.add_argument("--top", type=int, help="Limit to the highest priority unresolved bars")
        select.add_argument(
            "--uncertain", action="store_true", help="All bars containing unresolved attacks"
        )
        if name == "review":
            cmd.add_argument("--protocol", choices=["chat", "messages", "generate"], default="chat")
            cmd.add_argument("--endpoint", required=True)
            cmd.add_argument("--model", required=True)
            cmd.add_argument("--mode", choices=["text", "image", "audio", "both"], default="image")
            cmd.add_argument(
                "--allow-remote",
                action="store_true",
                help="Send selected evidence to remote HTTPS endpoint",
            )
    for key, desc in [
        ("check", "Check proposals and preview the changes"),
        ("apply", "Validate and commit proposals together"),
    ]:
        cmd = command(key, desc)
        cmd.add_argument("patches", type=Path, nargs="+")
        if key == "apply":
            cmd.add_argument(
                "--allow-removal", action="store_true", help="Permit suppressing an attack"
            )
        else:
            cmd.add_argument("--reference", type=Path, help="Score both versions against labels")
            cmd.add_argument(
                "--preview", type=Path, help="Export the proposed score in a fresh folder"
            )
    command("undo", "Revert the last accepted proposal")
    triage = command("triage", "Prioritize unresolved bars for listening, without a score key")
    triage.add_argument("--top", type=int)
    group = command("combine", "Create a new take from one reviewer or a strict majority")
    group.add_argument(
        "--lower-loss",
        action="store_true",
        help="Keep edits only with lower local resynthesis error",
    )
    group.add_argument("output", type=Path)
    group.add_argument(
        "reviews", type=Path, nargs="+", help="One patch directory or file per reviewer"
    )
    command("export", "Regenerate the player and score files")
    for name, desc in [
        ("seal", "Record hashes of a blind run"),
        ("verify", "Recheck a frozen run"),
    ]:
        command(name, desc).add_argument("manifest", type=Path)
    metric = command("eval", "Compare to labeled attacks")
    metric.add_argument("reference", type=Path)
    metric.add_argument("--tolerance", type=int, default=50)
    audit = command("audit", "Compare takes on one clock and find unreachable notes")
    audit.add_argument("reference", type=Path)
    audit.add_argument("output", type=Path)
    audit.add_argument("--against", type=Path, help="Optional previous take on the same timeline")
    audit.add_argument(
        "--cuts", type=Path, help="JSON millisecond bar boundaries from 0 to duration"
    )
    audit.add_argument("--ceiling", action="store_true", help="Optimize hypothetical choice F1")
    audit.add_argument("--tolerance", type=int, default=50)
    return main


def describe(folder, score):
    warning = export(folder, score)
    if warning:
        print("Skipped island.json:", warning, file=sys.stderr)
    live = [e for e in score["events"] if e["midi"]]
    print(
        canonical(
            dict(
                bpm=score["bpm"],
                attacks=len(live),
                notes=sum(len(e["midi"]) for e in live),
                unresolved=sum(
                    e["uncertain"] and not e.get("reviewed", False) for e in score["events"]
                ),
                pending_add=sum(
                    not e["midi"] and e["uncertain"] and not e.get("reviewed", False)
                    for e in score["events"]
                ),
            )
        )
    )
    print(folder / "review.html")


def run(args):
    folder = args.folder
    cmd = args.command
    if cmd in ("seal", "verify"):
        from .manifest import seal, verify

        print(canonical((seal if cmd == "seal" else verify)(folder, args.manifest)))
        return
    if cmd in ("studio", "analyze") and args.decoder and not args.refine:
        raise ValueError("--decoder requires --refine")
    if cmd == "studio":
        from .studio import transcribe

        score = transcribe(
            args.audio,
            folder,
            args.models,
            args.capo,
            args.meter,
            args.bpm,
            args.device,
            refine=args.refine,
            decoder=args.decoder or "strings",
        )
        describe(folder / "take", score)
        return
    if cmd == "mcp":
        from .server import create

        create(folder.resolve(), args.include_audio).run(transport="stdio")
        return
    if cmd == "separate":
        from .split import separate

        separate(args.audio, folder, args.guitar_model, args.parts_model, args.device)
        return
    if cmd == "demo":
        if folder.exists() and any(folder.iterdir()):
            raise ValueError("Choose an empty output folder")
        inputs = folder / "fixture"
        demo(inputs)
        # The fixture lives alongside the run, never in a published dataset.
        audio = inputs / "lead.wav"
        score = start(audio, folder / "take", rhythm=inputs / "rhythm.wav", bpm=120)
        describe(folder / "take", score)
        print(canonical(evaluate(score, load(inputs / "reference.json"))))
        return
    if cmd == "analyze":
        if args.refine:
            from .calibration import calibrate

            if args.mono:
                raise ValueError("--refine is a two-player mode, incompatible with --mono")
            score = calibrate(
                args.audio,
                args.rhythm,
                folder,
                capo=args.capo,
                bpm=args.bpm,
                beats=load(args.beats) if args.beats else None,
                meter=args.meter,
                model=args.model,
                onsets=args.onsets,
                device=args.device,
                decoder=args.decoder or "strings",
            )
            describe(folder, score)
            return
        score = start(
            args.audio,
            folder,
            rhythm=args.rhythm,
            capo=args.capo,
            mono=args.mono,
            bpm=args.bpm,
            beats=load(args.beats) if args.beats else None,
            meter=args.meter,
            model=args.model,
            onsets=args.onsets,
            device=args.device,
        )
        describe(folder, score)
        return
    if cmd == "audit":
        from .audit import run_audit

        report = run_audit(
            folder,
            args.reference,
            args.output,
            args.against,
            args.cuts,
            args.tolerance,
            args.ceiling,
        )
        print(canonical(report))
        return
    if cmd == "combine":
        from .ensemble import combine

        print(canonical(combine(folder, args.output, args.reviews, lower_loss=args.lower_loss)))
        print(args.output / "review.html")
        return
    session, history, score = state(folder)
    if cmd == "triage":
        from .triage import rank_bars

        print(canonical(rank_bars(score, args.top)))
        return
    if cmd == "eval":
        print(canonical(evaluate(score, load(args.reference), args.tolerance)))
        return
    if cmd in {"pack", "review"}:
        numbers = args.bar or sorted(
            {e["bar"] for e in score["events"] if e["uncertain"] and not e.get("reviewed")}
        )
        if args.top is not None:
            from .triage import rank_bars

            numbers = [row["bar"] for row in rank_bars(score, args.top)]
        if not numbers:
            print("No unresolved bars")
        for number in dict.fromkeys(numbers):
            if cmd == "pack":
                print(write_packet(folder, session, score, number))
                continue
            evidence = packet(folder, session, score, number)
            proposal = call(
                evidence,
                endpoint=args.endpoint,
                model=args.model,
                protocol=args.protocol,
                mode=args.mode,
                allow_remote=args.allow_remote,
            )
            if not isinstance(proposal, dict) or proposal.get("bar") != number:
                raise ValueError("Model answered a different bar")
            accept(session, history, proposal)
            dest = folder / "proposals"
            dest.mkdir(exist_ok=True)
            path = dest / f"{number:04d}-{evidence[0]['binding'][:10]}.json"
            save(path, proposal)
            print(path)
        return
    if cmd in {"apply", "check"}:
        baseline = score
        for path in args.patches:
            patch = load(path)
            after = accept(session, history, patch)
            for before, new in zip(score["events"], after["events"], strict=False):
                if new["pick"] != before["pick"]:
                    print(new["id"], before["midi"], "->", new["midi"])
                    if not new["midi"] and cmd == "apply" and not args.allow_removal:
                        raise ValueError("Suppression requires --allow-removal after listening")
            if patch["edits"]:
                history.append(patch)
            score = after
        if cmd == "check":
            if args.reference:
                labels = load(args.reference)
                print(
                    canonical(
                        {"before": evaluate(baseline, labels), "proposal": evaluate(score, labels)}
                    )
                )
            if args.preview:
                args.preview.mkdir(parents=True, exist_ok=False)
                warning = export(args.preview, score, audio_folder=folder)
                if warning:
                    print("Skipped island.json:", warning, file=sys.stderr)
                print(args.preview / "review.html")
            print("Validated. Original run unchanged.")
            return
        save(folder / "history.json", history)
    if cmd == "undo":
        if not history:
            raise ValueError("No proposal to undo")
        history.pop()
        score = materialize(session, history)
        save(folder / "history.json", history)
    describe(folder, score)


def main():
    cli = parser()
    try:
        run(cli.parse_args())
    except (ValueError, OSError, ImportError, RuntimeError, KeyError, TypeError) as exc:
        cli.error(str(exc))
