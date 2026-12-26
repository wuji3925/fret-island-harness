"""Construct independent, pitch-shared training tensors using generated attacks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import lfilter

from examples.amplified import exercise as amplifier
from examples.layers import exercise as additive
from examples.room import exercise as room
from examples.strings import generate
from fretisland.audio import SR, tuning
from fretisland.context import features
from fretisland.pulses import subdivision_report
from fretisland.session import load
from fretisland.spatial import stereo


def case(index, root, extended=False):
    dest = root / f"{index:05d}.npz"
    if dest.exists():
        raise ValueError("Use an empty training directory")
    rng = np.random.default_rng((642008 if extended else 174289) + index)
    seed = (208000000 if extended else 50000000) + index
    meter = int(rng.integers(3, 6))
    capo = int(rng.integers(0, 6))
    bpm = int(rng.integers(78, 154))
    div = 2 if rng.random() < 0.77 else 3
    bars = 9
    beats = [round(i * 60000 / bpm) for i in range(meter * (bars + 1) + 1)]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "guitars"
        family = index % 8
        if extended and (family in (0, 3, 6, 7) or (family == 5 and index % 16 == 5)):
            from examples.saturation import exercise

            labels = exercise(path, seed, bpm, meter, div, capo, bars)
        elif family in (0, 3, 6, 7) or (extended and family == 5):
            labels = amplifier(path, seed, bpm, meter, div, capo, bars)
        elif family in (1, 5):
            labels = room(path, seed, bpm, meter, capo, bars)
        elif family == 2:
            generate(path, seed, meter, div, capo, bars)
            labels = load(path / "reference.json")
            beats = load(path / "beats.json")
        else:
            _, labels = additive(path, seed, bpm, meter, div, bars=bars, capo=capo)
        signal = stereo(path / "guitar.wav")
    if rng.random() < 0.52:
        signal = signal.mean(axis=1, keepdims=True)
    y = lfilter([1, rng.uniform(-0.64, 0.36)], [1, -rng.uniform(0, 0.62)], signal, axis=0)
    y = np.tanh(y * rng.uniform(0.4, 2.8))
    y += rng.normal(0, 10 ** rng.uniform(-5, -2.3), y.shape)
    y = y.astype("f")
    drift = rng.uniform(0, 14)
    beats[1:-1] = [v + int(rng.uniform(-drift, drift)) for v in beats[1:-1]]
    groove, cells, data = subdivision_report(y, beats, round(len(y) * 1000 / SR))
    if not groove:
        return 0, 0
    names, global_names, pitch, overall = features(y, cells, data, tuning(y.mean(1)))
    truth = np.zeros((len(cells), 47, 2), dtype=np.uint8)
    live = np.ones(len(cells), dtype=np.uint8)
    for i, c in enumerate(cells):
        near = [e for e in labels if c.start <= e["ms"] <= c.stop]
        for e in near:
            truth[i, e["midi"] - 40, int(e["lane"] == "rhythm")] = 1
        if any(len({n["ms"] for n in near if n["lane"] == k}) > 1 for k in ("lead", "rhythm")):
            live[i] = 0
    if not np.isfinite(pitch).all() or not np.isfinite(overall).all():
        raise ValueError("Non-finite feature")
    np.savez(
        dest,
        pitch=pitch.astype("f2"),
        pulses=overall.astype("f2"),
        truth=truth,
        valid=live,
        names=names,
        global_names=global_names,
    )
    return int(live.sum()), int((truth * live[:, None, None]).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cases", type=int, default=1152)
    p.add_argument(
        "--extended", action="store_true", help="Vary partials, timbre and saturation per string"
    )
    args = p.parse_args()
    args.dest.mkdir(exist_ok=False, parents=True)
    total = 0
    notes = 0
    count = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (size, n) in enumerate(
            pool.map(
                case, range(args.cases), [args.dest] * args.cases, [args.extended] * args.cases
            ),
            1,
        ):
            total += size
            notes += n
            count += int(size > 0)
            if i % 32 == 0:
                print(i, count, total, notes, flush=True)
    print(count, "examples", total, "pulses", notes, "tones")


if __name__ == "__main__":
    main()
