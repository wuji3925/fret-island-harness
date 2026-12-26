"""Matched, seeded tests for interval-aware and independent pitch classifiers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from examples.benchmark_context import KINDS, run, specifications
from fretisland.session import save

FAMILIES = (*KINDS, "saturation", "stage")


def exercises(develop=False):
    if develop:
        yield from specifications(True)
        yield from specifications(True, True)
        for j in range(12):
            seed = 670000000 + j
            rng = np.random.default_rng(seed)
            meter = [4, 3, 4, 5][j % 4]
            div = 2 if j % 5 != 4 else 3
            capo = int(rng.integers(0, 6))
            bpm = int(rng.integers(84, 149))
            yield "stage", seed, bpm, meter, div, capo
        return
    rng = np.random.default_rng(72580513)
    for j in range(8):
        for i, kind in enumerate(FAMILIES):
            seed = 750000000 + j * 10 + i
            bpm = int(rng.integers(82, 150))
            meter = [4, 3, 4, 5][(j + i) % 4]
            div = 3 if j % 4 == 1 and kind != "room" else 2
            capo = int(rng.integers(0, 6))
            yield kind, seed, bpm, meter, div, capo


def summarize(rows):
    for group in ("regular", "mono", "clean"):
        for kind in (*FAMILIES, "overall"):
            part = [
                r["result"]
                for r in rows
                if r["set"] == group and (kind == "overall" or r["spec"][0] == kind)
            ]
            if not part:
                continue
            for mode in part[0]:
                scores = {
                    k: round(float(np.mean([r[mode][k]["f1"] for r in part])) * 100, 2)
                    for k in ("all", "lead", "rhythm")
                }
                print(group, kind, mode, len(part), scores)
            if "intervals" in part[0] and "timbre" in part[0]:
                delta = np.array(
                    [r["intervals"]["all"]["f1"] - r["timbre"]["all"]["f1"] for r in part]
                )
                print(
                    "change",
                    round(float(delta.mean()) * 100, 2),
                    "wins",
                    int((delta > 0).sum()),
                    "losses",
                    int((delta < 0).sum()),
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--develop", action="store_true")
    parser.add_argument("--modes", nargs="+", default=["context", "timbre", "intervals"])
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("Choose a fresh output file and a positive worker count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = [(spec, args.modes) for spec in exercises(args.develop)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for results in pool.map(run, jobs):
            for r in results:
                print(
                    r["set"],
                    r["spec"][:2],
                    [x["all"]["f1"] for x in r["result"].values()],
                    flush=True,
                )
                rows.append(r)
    save(args.output, rows)
    summarize(rows)


if __name__ == "__main__":
    main()
