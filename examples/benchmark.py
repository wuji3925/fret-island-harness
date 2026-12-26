"""Reproduce the held-out algorithm comparison from synthetic exercises."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from examples.layers import exercise
from examples.strings import generate
from fretisland.calibration import calibrate
from fretisland.metrics import evaluate
from fretisland.session import load, save

ADDITIVE = [
    (52413, 92, 4, 2, 2),
    (63047, 125, 3, 3, 0),
    (16177, 142, 5, 2, 3),
    (19231, 129, 4, 2, 5),
    (30113, 88, 4, 3, 1),
    (53401, 120, 3, 2, 0),
]
STRINGS = [
    (45027, 3, 2, 0),
    (60059, 4, 3, 1),
    (66021, 4, 2, 3),
    (90479, 5, 2, 2),
    (26387, 3, 3, 4),
    (70289, 4, 2, 0),
]
DECODERS = ["local", "phrases", "adaptive"]


def run(job):
    folder, kind, spec = job
    folder = folder / kind / str(spec[0])
    data = folder / "input"
    guitar = data / "guitar.wav"
    if kind == "additive":
        seed, bpm, meter, div, capo = spec
        exercise(data, seed, bpm, meter, div, capo=capo)
        labels = data / "labels.json"
        timing = {"bpm": bpm}
    else:
        seed, meter, div, capo = spec
        generate(data, seed, meter, div, capo)
        labels = data / "reference.json"
        timing = {"beats": load(data / "beats.json")}
    pair = (guitar, guitar) if kind == "shared" else (data / "lead.wav", data / "rhythm.wav")
    estimates = {}
    for mode in DECODERS:
        estimates[mode] = calibrate(
            *pair, folder / mode, guitar=guitar, meter=meter, capo=capo, decoder=mode, **timing
        )
    ref = load(labels)
    report = {}
    for mode, score in estimates.items():
        report[mode] = {"all": evaluate(score, ref)}
        for lane in ("lead", "rhythm"):
            subset = dict(
                sources=score["sources"], events=[e for e in score["events"] if e["lane"] == lane]
            )
            report[mode][lane] = evaluate(subset, [r for r in ref if r["lane"] == lane])
        report[mode]["used"] = load(folder / mode / "calibration.json")["views"]["decoder"]
    save(folder / "metrics.json", report)
    return kind, seed, report


def summary(results):
    for group in ("additive", "strings", "main", "shared"):
        chosen = [
            r for key, _, r in results if ((key != "shared") if group == "main" else (key == group))
        ]
        print(group, len(chosen), "recordings")
        for mode in DECODERS:
            print(
                mode,
                {
                    lane: round(100 * np.mean([r[mode][lane]["f1"] for r in chosen]), 2)
                    for lane in ("all", "lead", "rhythm")
                },
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    jobs = [
        (args.folder, kind, spec)
        for kind, cases in (("additive", ADDITIVE), ("strings", STRINGS), ("shared", STRINGS[:4]))
        for spec in cases
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, seed, row in pool.map(run, jobs):
            results.append((group, seed, row))
            print(group, seed, [row[d]["all"]["f1"] for d in DECODERS], flush=True)
    save(args.folder / "benchmark.json", results)
    summary(results)


if __name__ == "__main__":
    main()
