"""Fit only a logistic decision layer, using labels of generated exercises."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from fretisland.probe import fit, readout
from fretisland.session import load, save


def metrics(probs, y):
    ok = (probs >= 0.5) == y
    keep = np.maximum(probs, 1 - probs) >= 0.8
    n = int(np.sum(y))
    rank = rankdata(probs)
    auc = (rank[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
    truth = np.where(y, probs, 1 - probs)
    return dict(
        n=len(y),
        accuracy=float(ok.mean()),
        bce=float(-np.log(np.maximum(1e-9, truth)).mean()),
        auc=float(auc),
        brier=float(np.mean((probs - y) ** 2)),
        confident=int(keep.sum()),
        selective_accuracy=float(ok[keep].mean()) if keep.any() else None,
    )


def load_examples(inputs, targets):
    data = []
    ids = set()
    for path in sorted(targets.glob("*.json")):
        annotations = load(path)
        split = annotations["split"]
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown split")
        labels = annotations["truth"]
        with np.load(inputs / (path.stem + ".npz"), allow_pickle=False) as z:
            ids.add(str(z["config"]))
            if (
                len(labels) != len(z["x"])
                or len(labels) != len(z["direct"])
                or len(labels) != len(z["lane"])
            ):
                raise ValueError("Missing answers")
            data.append((np.full(len(labels), split), z["lane"], z["x"], z["direct"], labels))
    if len(ids) != 1 or len(data) != len(list(inputs.glob("*.npz"))):
        raise ValueError("Use a complete set and a single encoder")
    return ids.pop(), [np.concatenate(rows) for rows in zip(*data, strict=True)]


def train(inputs, targets, out):
    if out.exists():
        raise ValueError("Choose a fresh output file")
    config, (part, lanes, x, direct, y) = load_examples(inputs, targets)
    split = {k: part == k for k in ("train", "validation", "test")}
    report = dict(
        version=1, config=config, heads={}, counts={k: int(m.sum()) for k, m in split.items()}
    )
    combined = np.zeros(len(part))
    for lane in [0, 1]:
        tr, va, te = [(lanes == lane) & split[k] for k in split]
        if any(set(y[m]) != {0, 1} for m in [tr, va, te]):
            raise ValueError("Missing labels")
        candidates = []
        for regularizer in (0.003, 0.03, 0.3, 3.0, 30.0):
            head = fit(x[tr], y[tr], regularizer)
            scores = metrics(readout(x[va], head), y[va])
            candidates.append((head, scores))
        head, dev = min(candidates, key=lambda pair: pair[1]["bce"])
        report["heads"][str(lane)] = dict(**head, validation=dev)
        combined[te] = readout(x[te], head)
    test = report["heldout"] = {}
    for label, mask in (("lead", lanes == 0), ("rhythm", lanes == 1), ("all", lanes >= 0)):
        te = mask & split["test"]
        stats = dict(fitted=metrics(combined[te], y[te]))
        if np.any(direct[te] != 0.5):
            stats["direct"] = metrics(direct[te], y[te])
        test[label] = stats
        print(label, stats)
    save(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("targets", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    train(args.inputs, args.targets, args.output)
