"""Extract local model representations without opening any note labels."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from examples import local_panel
from examples.local_panel import checkpoint_id, load_reviewer
from fretisland import probe
from fretisland.manifest import fingerprint
from fretisland.session import digest


def identity(family, folder, device):
    return dict(
        family=family,
        device=None if family == "control" else device,
        checkpoint=None if family == "control" else checkpoint_id(folder),
        reader=fingerprint(Path(local_panel.__file__)),
        cards=fingerprint(Path(probe.__file__)),
    )


def extract(encoder, family, pictures, controls, clips, lanes):
    if family == "control":
        return np.asarray(controls), np.full(len(controls), 0.5)
    rows = []
    direct = []
    for image, wave, k in zip(pictures, clips, lanes, strict=True):
        role = "rhythm" if k else "lead"
        vector, yes = encoder(
            dict(lane=role), Image.fromarray(image), wave if family == "omni" else None, 0
        )
        rows.append(vector)
        direct.append(yes)
    return np.stack(rows), np.asarray(direct)


def run(inputs, output, family, folder, device):
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(inputs.glob("*.npz"))
    if not files:
        raise ValueError("No generated questions")
    config = identity(family, folder, device)
    encoder = None
    for source in files:
        name = output / source.name
        file_id = fingerprint(source)
        if name.exists():
            with np.load(name, allow_pickle=False) as z:
                if str(z["config"]) != digest(config) or str(z["source"]) != file_id:
                    raise ValueError("Wrong cache. Select a fresh output directory")
            continue
        if family != "control" and encoder is None:
            encoder = load_reviewer(family, folder, device, encode=True)
        with np.load(source, allow_pickle=False) as z:
            lanes = z["lane"]
            x, baseline = extract(encoder, family, z["image"], z["control"], z["audio"], lanes)
        if not np.isfinite(x).all() or not np.isfinite(baseline).all():
            raise ValueError("Non-finite model representation")
        tmp = name.with_suffix(".partial")
        with tmp.open("wb") as sink:
            np.savez(sink, config=digest(config), source=file_id, x=x, direct=baseline, lane=lanes)
        tmp.replace(name)
        print(source.name, family, x.shape, flush=True)
    print(family, len(files), "exercises complete")


def arguments(p):
    p.add_argument("--family", required=True, choices=["control", "smol", "q3", "omni"])
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")


def check(parser, a):
    if a.family != "control" and (a.checkpoint is None or not a.checkpoint.is_dir()):
        parser.error("Supply a local checkpoint for this family")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    arguments(parser)
    args = parser.parse_args()
    check(parser, args)
    run(args.questions, args.output, args.family, args.checkpoint, args.device)
