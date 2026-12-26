"""Reproduce the held-out algorithm comparison from synthetic exercises."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from examples.layers import exercise
from examples.room import exercise as room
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
EXPANDED = {
    "additive": [
        (8441, 117, 4, 2, 2),
        (8219, 111, 5, 3, 3),
        (18753, 83, 3, 2, 1),
        (24571, 139, 4, 2, 4),
        (18451, 126, 3, 3, 0),
        (10663, 92, 4, 2, 0),
    ],
    "strings": [
        (70413, 3, 3, 0),
        (70067, 4, 2, 3),
        (38453, 5, 2, 4),
        (41531, 3, 2, 1),
        (13963, 4, 3, 2),
        (76081, 4, 2, 0),
    ],
    "room": [
        (61169, 80, 3, 1),
        (90813, 137, 4, 3),
        (78707, 107, 4, 0),
        (96577, 111, 5, 4),
        (90629, 145, 4, 1),
        (73629, 97, 3, 2),
    ],
}


def run(job):
    folder, kind, spec, modes = job
    folder = folder / kind / str(spec[0])
    data = folder / "input"
    guitar = data / "guitar.wav"
    if kind == "additive":
        seed, bpm, meter, div, capo = spec
        exercise(data, seed, bpm, meter, div, capo=capo)
        labels = data / "labels.json"
        timing = {"bpm": bpm}
    elif kind == "room":
        seed, bpm, meter, capo = spec
        room(data, *spec)
        labels = data / "reference.json"
        timing = {"bpm": bpm, "mix": data / "mix.wav"}
    else:
        seed, meter, div, capo = spec
        generate(data, seed, meter, div, capo)
        labels = data / "reference.json"
        timing = {"beats": load(data / "beats.json")}
    pair = (guitar, guitar) if kind == "shared" else (data / "lead.wav", data / "rhythm.wav")
    estimates = {}
    for mode in modes:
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
    for group in ("additive", "strings", "room", "main", "shared"):
        chosen = [
            r for key, _, r in results if ((key != "shared") if group == "main" else (key == group))
        ]
        if not chosen:
            continue
        print(group, len(chosen), "recordings")
        for mode in chosen[0]:
            print(
                mode,
                {
                    lane: round(100 * float(np.mean([r[mode][lane]["f1"] for r in chosen])), 2)
                    for lane in ("all", "lead", "rhythm")
                },
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Fresh scenes including partial sweeps and the strings decoder",
    )
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    cases_by_type = {"additive": ADDITIVE, "strings": STRINGS, "shared": STRINGS[:4]}
    modes = DECODERS
    if args.expanded:
        cases_by_type = dict(EXPANDED, shared=EXPANDED["strings"])
        modes = [*DECODERS, "strings"]
    jobs = [
        (args.folder, kind, spec, modes) for kind, cases in cases_by_type.items() for spec in cases
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, seed, row in pool.map(run, jobs):
            results.append((group, seed, row))
            print(group, seed, [row[d]["all"]["f1"] for d in modes], flush=True)
    save(args.folder / "benchmark.json", results)
    summary(results)


if __name__ == "__main__":
    main()
