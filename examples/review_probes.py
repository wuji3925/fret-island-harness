"""Check disputed pitches with a local readout. Emits candidate-only review patches."""

import argparse
from pathlib import Path

import numpy as np

from examples.encode_probes import arguments, check, extract, identity
from examples.local_panel import load_reviewer
from fretisland.audio import SR, tuning
from fretisland.manifest import fingerprint
from fretisland.probe import cards, challenges, proposals, readout, requests
from fretisland.session import bindings, digest, load, save, state
from fretisland.spatial import stereo


def write_patches(out, tokens, patches, details):
    out.mkdir(exist_ok=False)
    decisions = {p["bar"]: p for p in patches}
    for bar in sorted({r["bar"] for r in details}):
        patch = decisions.get(bar, dict(bar=bar, binding=tokens[str(bar)], edits=[]))
        save(out / f"{patch['bar']:04d}.json", patch)
    save(out.with_suffix(".json"), details)
    print(
        out.name,
        sum(r["accepted"] for r in details),
        "edits in",
        sum(bool(p["edits"]) for p in patches),
        "bars",
        flush=True,
    )


def review(a):
    s, history, score = state(a.take)
    if history or any(e.get("reviewed", False) for e in score["events"]):
        raise ValueError("Begin with an unreviewed, refined analysis")
    head = load(a.weights)
    config = identity(a.family, a.checkpoint, a.device)
    if head["version"] != 1 or head["config"] != digest(config):
        raise ValueError("Readout does not match the requested model, device or feature extractor")
    if not (0.5 < a.threshold <= 1 and 0 <= a.max_gap <= 2):
        raise ValueError("Invalid decision thresholds")
    y = stereo(a.guitar)
    if abs(len(y) * 1000 / SR - score["ms"]) > 20:
        raise ValueError("Supply the aligned guitar recording")
    cents = tuning(y.mean(1))
    rows = challenges(score, a.max_gap)
    items = requests(rows)
    if not items:
        raise ValueError("No close pitch alternatives")
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    setup = dict(
        model=config,
        score=digest(score),
        guitar=fingerprint(a.guitar),
        head=digest(head),
        gap=a.max_gap,
        threshold=a.threshold,
        comparisons=rows,
    )
    path = out / "setup.json"
    if path.exists():
        if load(path) != setup:
            raise ValueError("Use a fresh directory after changing the configuration")
    else:
        if any(out.iterdir()):
            raise ValueError("Choose an empty folder")
        save(path, setup)
    if (out / "fitted").exists() or (out / "direct").exists():
        raise ValueError("Already exported. Use a fresh folder")
    records = out / "chunks"
    records.mkdir(exist_ok=True)
    encoder = None
    direct = []
    fitted = []
    for start in range(0, len(items), 64):
        subset = items[start : start + 64]
        file = records / f"{start:05d}.json"
        if not file.exists():
            if a.family != "control" and encoder is None:
                encoder = load_reviewer(a.family, a.checkpoint, a.device, encode=True)
            image, features, wave, roles = zip(*cards(y, subset, cents), strict=True)
            x, base = extract(encoder, a.family, image, features, wave, roles)
            prob = np.zeros(len(x))
            for lane in [0, 1]:
                mask = np.asarray(roles) == lane
                if mask.any():
                    prob[mask] = readout(x[mask], head["heads"][str(lane)])
            save(
                file,
                dict(
                    setup=digest(setup),
                    batch=digest(subset),
                    direct=base.tolist(),
                    fitted=prob.tolist(),
                ),
            )
        record = load(file)
        if record["setup"] != digest(setup) or record["batch"] != digest(subset):
            raise ValueError("Mismatched cached predictions")
        direct.extend(record["direct"])
        fitted.extend(record["fitted"])
        print(a.family, len(fitted), "/", len(items), flush=True)
    tokens = bindings(s, score)
    if a.family != "control":
        write_patches(
            out / "direct", tokens, *proposals(s, score, rows, direct, a.threshold, a.max_gap)
        )
    write_patches(
        out / "fitted", tokens, *proposals(s, score, rows, fitted, a.threshold, a.max_gap)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("take", type=Path)
    parser.add_argument("guitar", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--max-gap", type=float, default=0.30)
    arguments(parser)
    args = parser.parse_args()
    check(parser, args)
    review(args)
