"""Rehearse review decisions on fresh, full decoder outputs from generated signals."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from examples.amplified import exercise as amplifier
from examples.layers import exercise as additive
from examples.room import exercise as room
from examples.strings import generate
from fretisland.audio import tuning
from fretisland.calibration import calibrate
from fretisland.probe import cards, challenges, requests
from fretisland.session import load, save
from fretisland.spatial import stereo


def case(job):
    out, i, split = job
    seed = 98000000 + i
    rng = np.random.default_rng(280053 + i)
    bpm = int(rng.integers(77, 152))
    meter = int(rng.integers(3, 6))
    div = 3 if rng.random() < 0.23 else 2
    capo = int(rng.integers(0, 6))
    family = i % 8
    with TemporaryDirectory() as tmp:
        d = Path(tmp) / "source"
        settings = dict(meter=meter, capo=capo, bpm=bpm)
        if family in (1, 5):
            truth = room(d, seed, bpm, meter, capo, bars=9)
        elif family in (0, 2, 4, 7):
            truth = amplifier(d, seed, bpm, meter, div, capo, bars=9)
        elif family == 3:
            generate(d, seed, meter, div, capo, bars=9)
            truth = load(d / "reference.json")
            settings["beats"] = load(d / "beats.json")
        else:
            _, truth = additive(d, seed, bpm, meter, div, 9, capo=capo)
        if (d / "mix.wav").exists():
            settings["mix"] = d / "mix.wav"
        guitar = d / "guitar.wav"
        pair = [d / "lead.wav", d / "rhythm.wav"]
        # Some trials deliberately collapse both estimates. The label file
        # is never passed to calibrate() or to the multimodal feature extractor.
        if rng.random() < 0.50:
            raw, rate = sf.read(guitar)
            guitar = d / "mono.wav"
            sf.write(guitar, raw.mean(1), rate, subtype="FLOAT")
            pair = [guitar, guitar]
        result = calibrate(
            *pair, Path(tmp) / "analysis", guitar=guitar, decoder="context", **settings
        )
        y = stereo(guitar)
    rows = challenges(result)
    items = requests(rows)
    if not items:
        raise ValueError(f"No close proposals for scene {i}")
    image, numeric, wave, roles = zip(*cards(y, items, tuning(y.mean(1))), strict=True)
    name = f"{i:04d}"
    np.savez(
        out / "questions" / (name + ".npz"),
        image=np.stack(image),
        control=np.stack(numeric),
        audio=np.stack(wave),
        lane=np.asarray(roles, dtype=np.uint8),
    )
    save(out / "targets" / (name + ".json"), dict(split=split, truth=truth, score=result))
    return len(rows), len(items)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for part in ["questions", "targets"]:
        (args.output / part).mkdir()
    splits = ["train"] * 32 + ["validation"] * 12 + ["test"] * 16
    jobs = [(args.output, i, s) for i, s in enumerate(splits)]
    counts = defaultdict(lambda: np.zeros(2, dtype=int))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (a, b) in enumerate(pool.map(case, jobs)):
            counts[splits[i]] += np.array([a, b])
            print(i, splits[i], counts[splits[i]].tolist(), flush=True)


if __name__ == "__main__":
    main()
