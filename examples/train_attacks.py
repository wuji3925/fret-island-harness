"""Rebuild a small sweep detector from random exercises with a fixed training split.

Run this from a source checkout. No checkpoints, recordings or scores are read.
A temporary folder is used for generated signals and removed after each case.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit

from examples.layers import exercise
from examples.room import exercise as room_exercise
from examples.strings import generate
from fretisland.audio import SR, tuning
from fretisland.overtones import comb, measure
from fretisland.pulses import subdivision_report
from fretisland.session import load, save
from fretisland.spatial import stereo
from fretisland.tone_roles import describe as describe_tones
from fretisland.transients import describe


def sample(index, tones=False, diverse=False):
    rng = np.random.default_rng((71420 if diverse else 19820) + index)
    seed = int(rng.integers(100000, 10000000)) + (20000000 if diverse else 0)
    meter = int(rng.integers(3, 6))
    div = 2 if rng.random() < 0.75 else 3
    capo = int(rng.integers(0, 6))
    with TemporaryDirectory() as temp:
        base = Path(temp) / "signal"
        if diverse and index % 4 >= 2:
            bpm = int(rng.integers(78, 150))
            labels = room_exercise(base, seed, bpm, meter, capo, bars=9)
            beats = [round(i * 60000 / bpm) for i in range(meter * 10 + 1)]
        elif index % 2:
            generate(base, seed, meter, div, capo, bars=9)
            beats = load(base / "beats.json")
            labels = load(base / "reference.json")
        else:
            bpm = int(rng.integers(78, 150))
            _, labels = exercise(base, seed, bpm, meter, div, bars=9, capo=capo)
            beats = [round(i * 60000 / bpm) for i in range(meter * 10 + 1)]
        y = stereo(base / "guitar.wav")
    if rng.random() < 0.55:
        y = y.mean(1, keepdims=True)
    # Vary pickup brightness and compression without changing event labels.
    y = lfilter([1, rng.uniform(-0.65, 0.4)], [1, -rng.uniform(0, 0.67)], y, axis=0)
    y = np.tanh(y * rng.uniform(0.5, 2.0))
    y += rng.normal(0, 10 ** rng.uniform(-5, -2.3), y.shape)
    y = y.astype("f")
    grid, cells, data = subdivision_report(y, beats, round(len(y) * 1000 / SR))
    if not grid:
        return None
    times = np.array([c.time for c in cells])
    width = int(np.clip(np.median(np.diff(times)) * 0.76, 95, 182))
    cents = tuning(y.mean(1))
    if tones:
        names, features = describe_tones(*comb(y, times, width, cents))
        goal = np.zeros((len(cells), 47, 2))
        for j, c in enumerate(cells):
            for r in labels:
                if c.start <= r["ms"] <= c.stop:
                    goal[j, r["midi"] - 40, int(r["lane"] == "rhythm")] = 1
        live = goal.any((1, 2))
        return names, features[live].reshape(-1, len(names)).astype("f"), goal[live].reshape(-1, 2)
    salience = measure(y, times, width, cents)
    names, features = describe(cells, data, salience)
    labels_per_cell = []
    for c in cells:
        near = [r["lane"] for r in labels if c.start <= r["ms"] <= c.stop]
        labels_per_cell.append(["rhythm" in near, "lead" in near, near.count("rhythm") >= 5])
    labels = np.asarray(labels_per_cell, dtype=float)
    live = labels.any(1)
    return names, features[live], labels[live]


def fit(x, y):
    mu = x.mean(0)
    std = np.maximum(0.08, x.std(0))
    z = np.c_[(x - mu) / std, np.ones(len(x))]

    penalty = np.diag(np.r_[np.full(z.shape[1] - 1, 10.0), 0.0])

    def train(target):
        def objective(w):
            v = z @ w
            cost = (np.logaddexp(0, v) - target * v).sum() + 0.5 * w @ penalty @ w
            return cost, z.T @ (expit(v) - target) + penalty @ w

        def curvature(w):
            p = expit(z @ w)
            return z.T @ (z * (p * (1 - p))[:, None]) + penalty

        result = minimize(
            objective,
            np.zeros(z.shape[1]),
            method="Newton-CG",
            jac=True,
            hess=curvature,
            options={"maxiter": 200, "xtol": 1e-7},
        )
        if not result.success and abs(result.jac).max() > 0.001:
            raise RuntimeError(result.message)
        return result.x

    w = np.column_stack([train(target) for target in y.T])
    weights = w[:-1] / std[:, None]
    return weights, w[-1] - mu @ weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cases", type=int, default=96)
    parser.add_argument("--tones", action="store_true")
    parser.add_argument(
        "--diverse",
        action="store_true",
        help="Include partial strokes, bass leakage and cabinet effects",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    samples = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, batch in enumerate(
            executor.map(
                sample, range(args.cases), [args.tones] * args.cases, [args.diverse] * args.cases
            )
        ):
            if batch is not None:
                samples.append(batch)
            if i % 12 == 11:
                print(i + 1, "scenes processed", flush=True)
    names = samples[0][0]
    assert all(row[0] == names for row in samples)
    x = np.concatenate([row[1] for row in samples])
    y = np.concatenate([row[2] for row in samples])
    weights, bias = fit(x, y)
    output = dict(
        features=names,
        heads=["lead", "rhythm"] if args.tones else ["brush", "lead", "full"],
        scenes=len(samples),
        examples=len(x),
        weights=weights.round(7).tolist(),
        intercept=bias.round(7).tolist(),
    )
    save(args.output, output)
    print(len(samples), "scenes,", len(x), "pitch candidates" if args.tones else "attacks")


if __name__ == "__main__":
    main()
