"""Create pitch questions from generated technical exercises. Separate answer files."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import maximum_filter1d

from examples.amplified import exercise as amp
from examples.layers import exercise as additive
from examples.room import exercise as room
from examples.strings import generate
from fretisland.audio import tuning
from fretisland.overtones import measure
from fretisland.probe import cards
from fretisland.session import load, save
from fretisland.spatial import stereo


def questions(signal, labels, rng, cents, pairs=16):
    """A positive and a plausible absent pitch at identical time, role and loudness."""
    out = []
    targets = []
    for lane in ("lead", "rhythm"):
        groups = defaultdict(list)
        for e in labels:
            if e["lane"] == lane:
                groups[e["ms"]].append(e["midi"])
        times = sorted(groups)
        chosen = rng.choice(times, size=pairs, replace=len(times) < pairs)
        positions = chosen + rng.integers(-22, 23, pairs)
        strength = measure(signal, positions, 146, cents)
        peaks = strength >= maximum_filter1d(strength, 3, axis=-1)
        for j, (t, at) in enumerate(zip(chosen, positions, strict=True)):
            goal = int(rng.choice(groups[t]))
            avoid = {p for old in times if abs(old - at) <= 50 for p in groups[old]}
            order = np.argsort(-strength[j], kind="stable")
            hard = [int(i + 40) for i in order if i + 40 not in avoid and peaks[j, i]]
            if not hard:
                hard = [int(i + 40) for i in order if i + 40 not in avoid]
            other = int(rng.choice(hard[: int(rng.integers(1, 6))]))
            out.extend([(int(at), lane, goal), (int(at), lane, other)])
            targets.extend([1, 0])
    shuffle = rng.permutation(len(out))
    return [out[i] for i in shuffle], [targets[i] for i in shuffle]


def case(job):
    dest, i, split = job
    rng = np.random.default_rng(901927 + i)
    seed = 94000000 + i
    bpm = int(rng.integers(78, 149))
    meter = int(rng.integers(3, 6))
    capo = int(rng.integers(0, 6))
    div = 2 if rng.random() < 0.78 else 3
    with TemporaryDirectory() as tmp:
        d = Path(tmp) / "signal"
        if i % 8 in (0, 2, 4, 7):
            labels = amp(d, seed, bpm, meter, div, capo, 9)
        elif i % 8 in (1, 5):
            labels = room(d, seed, bpm, meter, capo, 9)
        elif i % 8 == 3:
            generate(d, seed, meter, div, capo, 9)
            labels = load(d / "reference.json")
        else:
            _, labels = additive(d, seed, bpm, meter, div, 9, capo=capo)
        signal = stereo(d / "guitar.wav")
    if rng.random() < 0.50:
        signal = signal.mean(1, keepdims=True)
    cents = tuning(signal.mean(1))
    req, truth = questions(signal, labels, rng, cents)
    picture, numeric, audio, role = zip(*cards(signal, req, cents), strict=True)
    name = f"{i:04d}"
    np.savez(
        dest / "questions" / (name + ".npz"),
        image=np.stack(picture),
        control=np.stack(numeric),
        audio=np.stack(audio),
        lane=np.asarray(role, dtype=np.uint8),
    )
    save(dest / "targets" / (name + ".json"), dict(split=split, truth=truth))
    return len(truth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--validation", type=int, default=16)
    parser.add_argument("--test", type=int, default=16)
    a = parser.parse_args()
    if min(a.train, a.validation, a.test) < 1:
        parser.error("All three partitions need at least one scene")
    a.output.mkdir(parents=True, exist_ok=False)
    for part in ("questions", "targets"):
        (a.output / part).mkdir()
    plan = ["train"] * a.train + ["validation"] * a.validation + ["test"] * a.test
    jobs = [(a.output, i, split) for i, split in enumerate(plan)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        count = 0
        for i, n in enumerate(pool.map(case, jobs), 1):
            count += n
            if i % 8 == 0:
                print(i, "exercises", count, "questions", flush=True)
        print("ready", i, count)


if __name__ == "__main__":
    main()
