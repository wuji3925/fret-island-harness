"""Fit the conditional string contact model from simulated partial grips."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import lfilter

from examples import layers, room, strings
from examples.train_attacks import fit
from fretisland.audio import SR, tuning
from fretisland.contact import descriptors
from fretisland.overtones import comb
from fretisland.pulses import subdivision_report
from fretisland.session import load, save
from fretisland.spatial import stereo


def simulate(index):
    rng = np.random.default_rng(61000 + index)
    seed = int(rng.integers(10000000, 20000000))
    bpm = int(rng.integers(80, 145))
    meter = int(rng.integers(3, 6))
    div = 2 if rng.random() < 0.8 else 3
    capo = int(rng.integers(0, 6))
    beats = [round(t * 60000 / bpm) for t in range(10 * meter + 1)]
    with TemporaryDirectory() as temp:
        base = Path(temp) / "input"
        if index % 4 == 0:
            _, labels = layers.exercise(base, seed, bpm, meter, div, bars=9, capo=capo)
        elif index % 4 == 1:
            strings.generate(base, seed, meter, div, capo, bars=9)
            beats = load(base / "beats.json")
            labels = load(base / "reference.json")
        else:
            labels = room.exercise(base, seed, bpm, meter, capo, bars=9)
        y = stereo(base / "guitar.wav")
    y = lfilter([1.0, rng.uniform(-0.6, 0.4)], [1, -rng.uniform(-0.2, 0.6)], y, axis=0)
    y = np.tanh(y * rng.uniform(0.45, 2.0))
    y += rng.normal(0, 10 ** rng.uniform(-5, -2.5), size=y.shape)
    y = y.astype("f")
    grid, cells, _ = subdivision_report(y, beats, round(len(y) * 1000 / SR))
    if not grid:
        return None
    at = np.array([c.time for c in cells])
    width = int(np.clip(np.median(np.diff(at)) * 0.76, 95, 182))
    spectra = comb(y, at, width, tuning(y.mean(1)))
    active = []
    grips = {}
    for c in cells:
        notes = {
            r["midi"] for r in labels if r["lane"] == "rhythm" and c.start <= r["ms"] <= c.stop
        }
        bar = (c.beat - 1) // meter
        grips.setdefault(bar, set()).update(notes)
        active.append((bar, notes))
    # Use the simulated fretting hand only during supervised training. At
    # inference the decoder must infer that shape from the recording.
    rows = [
        (j, tuple(sorted(grips[b])), notes)
        for j, (b, notes) in enumerate(active)
        if len(notes) >= 2 and 3 <= len(grips[b]) <= 6
    ]
    if not rows:
        return None
    idx, chords, truth = zip(*rows, strict=True)
    names, features = descriptors(chords, spectra, cells, indices=idx)
    targets = [
        [float(m in notes)] for shape, notes in zip(chords, truth, strict=True) for m in shape
    ]
    return names, np.vstack(features), np.asarray(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cases", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j, row in enumerate(pool.map(simulate, range(args.cases))):
            if row:
                rows.append(row)
            if j % 16 == 15:
                print(j + 1, "scenes", flush=True)
    x = np.vstack([r[1] for r in rows])
    y = np.vstack([r[2] for r in rows])
    weights, bias = fit(x, y)
    save(
        args.output,
        dict(
            features=rows[0][0],
            scenes=len(rows),
            examples=len(x),
            weights=weights[:, 0].round(7).tolist(),
            intercept=round(float(bias[0]), 7),
        ),
    )
    print(len(x), "string examples")


if __name__ == "__main__":
    main()
