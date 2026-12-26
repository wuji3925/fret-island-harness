"""Matched synthetic comparison for the context decoder, including near-mono inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.amplified import exercise as amplifier
from examples.layers import exercise as additive
from examples.room import exercise as room
from examples.strings import generate
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.session import load, save

KINDS = ("additive", "strings", "room", "amplified")


def specifications(develop):
    rng = np.random.default_rng(30773 if develop else 91823)
    for j in range(6 if develop else 12):
        for family, kind in enumerate(KINDS):
            seed = (60000000 if develop else 80000000) + j * 10 + family
            bpm = int(rng.integers(76, 153))
            meter = [3, 4, 4, 5][(j + family) % 4]
            div = 3 if j % 4 == 1 and kind != "room" else 2
            capo = int(rng.integers(0, 6))
            yield kind, seed, bpm, meter, div, capo


def run(job):
    spec, modes = job
    kind, seed, bpm, meter, div, capo = spec
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        data = folder / "signal"
        guitar = data / "guitar.wav"
        settings = dict(guitar=guitar, meter=meter, capo=capo)
        if kind == "strings":
            generate(data, seed, meter, div, capo)
            settings["beats"] = load(data / "beats.json")
            ref = load(data / "reference.json")
        else:
            settings["bpm"] = bpm
            if kind == "room":
                ref = room(data, seed, bpm, meter, capo)
                settings["mix"] = data / "mix.wav"
            elif kind == "amplified":
                ref = amplifier(data, seed, bpm, meter, div, capo, 12)
                settings["mix"] = data / "mix.wav"
            else:
                _, ref = additive(data, seed, bpm, meter, div, capo=capo)
        sides = [("regular", (data / "lead.wav", data / "rhythm.wav"))]
        if kind in ("strings", "amplified"):
            # Collapse both views and the guitar bus to identical mono observations.
            import soundfile as sf

            stereo, rate = sf.read(guitar)
            mono = data / "mono.wav"
            sf.write(mono, stereo.mean(1), rate, subtype="FLOAT")
            sides.append(("mono", (mono, mono)))
        out = []
        for variant, pair in sides:
            result = {}
            if variant == "mono":
                settings["guitar"] = mono
            for mode in modes:
                dest = folder / (mode + "-" + variant)
                score = calibrate(*pair, dest, decoder=mode, **settings)
                metrics = {"all": evaluate(score, ref)}
                for lane in ("lead", "rhythm"):
                    part = dict(
                        sources=score["sources"],
                        events=[e for e in score["events"] if e["lane"] == lane],
                    )
                    metrics[lane] = evaluate(part, [r for r in ref if r["lane"] == lane])
                metrics["used"] = load(dest / "calibration.json")["views"]["decoder"]
                result[mode] = metrics
            out.append(dict(set=variant, spec=spec, result=result))
        return out


def summarize(rows):
    for group in ("regular", "mono"):
        subset = [r for r in rows if r["set"] == group]
        for kind in (*KINDS, "overall"):
            part = [r["result"] for r in subset if kind == "overall" or r["spec"][0] == kind]
            if not part:
                continue
            for mode in part[0]:
                numbers = {
                    lane: round(100 * np.mean([r[mode][lane]["f1"] for r in part]).item(), 2)
                    for lane in ["all", "lead", "rhythm"]
                }
                print(group, kind, mode, len(part), numbers)
            if "strings" in part[0] and "context" in part[0]:
                diff = np.array(
                    [r["context"]["all"]["f1"] - r["strings"]["all"]["f1"] for r in part]
                )
                print(
                    "change",
                    round(100 * float(diff.mean()), 2),
                    "wins",
                    int((diff > 0).sum()),
                    "losses",
                    int((diff < 0).sum()),
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--develop", action="store_true")
    parser.add_argument("--modes", nargs="+", default=["strings", "context"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    jobs = [(s, args.modes) for s in specifications(args.develop)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for batch in pool.map(run, jobs):
            for r in batch:
                print(
                    r["set"],
                    r["spec"][:2],
                    [v["all"]["f1"] for v in r["result"].values()],
                    flush=True,
                )
                rows.append(r)
    save(args.output, rows)
    summarize(rows)


if __name__ == "__main__":
    main()
