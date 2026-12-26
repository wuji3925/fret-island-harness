"""Calibrate the decision to *edit* separately from the binary pitch question."""

import argparse
from pathlib import Path

import numpy as np

from examples.review_probes import write_patches
from fretisland.metrics import evaluate
from fretisland.probe import fit, readout, requests
from fretisland.selection import indicators, select
from fretisland.session import bindings, digest, load, save, state


def preferences(score, reference, rows):
    """Measure each change independently. Added, deleted and replaced notes differ."""
    old = evaluate(score, reference)
    events = {e["id"]: e for e in score["events"]}
    y = []
    for row in rows:
        e = events[row["id"]]
        before = e["midi"]
        e["midi"] = e["choices"][row["rival"]]
        try:
            new = evaluate(score, reference)
        finally:
            e["midi"] = before
        gain = new["matched"] * (old["reference"] + old["predicted"]) - old["matched"] * (
            new["reference"] + new["predicted"]
        )
        y.append(int(np.sign(gain)))
    return np.asarray(y)


def pitch_answers(file, reader):
    with np.load(file, allow_pickle=False) as z:
        if str(z["config"]) != reader["config"]:
            raise ValueError("Unexpected encoder")
        lanes, x = z["lane"], z["x"]
        probs = np.zeros(len(lanes))
        for k in (0, 1):
            mask = lanes == k
            if mask.any():
                probs[mask] = readout(x[mask], reader["heads"][str(k)])
        return probs


def accuracy(group, head, threshold):
    """Evaluate simultaneous edits on whole exercises, including ties."""
    stats = []
    for a in group:
        score = a["score"]
        ref = a["truth"]
        old = evaluate(score, ref)
        edits = {}
        if head is not None:
            values = readout(a["x"], head)
            for row, v in zip(a["rows"], values, strict=True):
                if v > threshold:
                    edits[row["id"]] = row["rival"]
        events = [
            dict(e, midi=e["choices"][edits[e["id"]]]) if e["id"] in edits else e
            for e in score["events"]
        ]
        new = evaluate(dict(score, events=events), ref)
        stats.append(dict(n=len(edits), before=old["f1"], after=new["f1"]))
    return dict(
        edits=sum(r["n"] for r in stats),
        count=len(stats),
        before=float(np.mean([r["before"] for r in stats])),
        after=float(np.mean([r["after"] for r in stats])),
        improved=sum(r["after"] > r["before"] for r in stats),
        regressed=sum(r["after"] < r["before"] for r in stats),
        cases=stats,
    )


def train(a):
    if a.output.exists():
        raise ValueError("Choose a new output file")
    if bool(a.reader) != bool(a.inputs):
        raise ValueError("Supply both a readout and encoded questions, or neither")
    reader = load(a.reader) if a.reader else None
    groups = {k: [] for k in ("train", "validation", "test")}
    for file in sorted(a.targets.glob("*.json")):
        case = load(file)
        probs = pitch_answers(a.inputs / (file.stem + ".npz"), reader) if reader else None
        case["rows"], case["x"] = indicators(case["score"], probs)
        groups[case["split"]].append(case)
    training = groups["train"]
    x = np.concatenate([case["x"] for case in training])
    y = np.concatenate([preferences(c["score"], c["truth"], c["rows"]) for c in training])
    ok = y != 0
    candidates = []
    for regularization in (0.01, 0.1, 1, 10):
        model = fit(x[ok], y[ok] > 0, regularization)
        for threshold in (0.50, 0.60, 0.70, 0.80, 0.90, 1.0):
            dev = accuracy(groups["validation"], model, threshold)
            candidates.append((model, threshold, dev))
    model, threshold, dev = max(
        candidates, key=lambda r: (r[2]["after"], -r[2]["edits"], r[1], r[0]["penalty"])
    )
    test = accuracy(groups["test"], model, threshold)
    result = dict(
        version=1,
        with_reader=bool(reader),
        reader=digest(reader) if reader else None,
        head=model,
        threshold=threshold,
        training=int(ok.sum()),
        validation=dev,
        test=test,
    )
    save(a.output, result)
    print(
        "threshold",
        threshold,
        "penalty",
        model["penalty"],
        "test",
        {k: v for k, v in test.items() if k != "cases"},
    )


def apply(a):
    if a.output.exists() or a.output.with_suffix(".json").exists():
        raise ValueError("Choose a new patch directory")
    session, history, score = state(a.take)
    if history:
        raise ValueError("Use an unreviewed take")
    answers = None
    selector = load(a.selector)
    if a.answers:
        info = load(a.answers / "setup.json")
        rows, _ = indicators(score)
        if (
            info["head"] != selector["reader"]
            or info["score"] != digest(score)
            or info["comparisons"] != rows
        ):
            raise ValueError("The answers must use the original readout and the same score")
        answers = []
        questions = requests(rows)
        for i in range(0, len(questions), 64):
            path = a.answers / "chunks" / f"{i:05d}.json"
            z = load(path)
            batch = questions[i : i + 64]
            if (
                z["setup"] != digest(info)
                or z["batch"] != digest(batch)
                or len(z["fitted"]) != len(batch)
            ):
                raise ValueError("Unrelated cached answers")
            answers.extend(z["fitted"])
    patches, audit = select(session, score, selector, answers)
    write_patches(a.output, bindings(session, score), patches, audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    cmd = p.add_subparsers(dest="action", required=True)
    learn = cmd.add_parser("train")
    learn.add_argument("targets", type=Path)
    learn.add_argument("output", type=Path)
    learn.add_argument("--inputs", type=Path)
    learn.add_argument("--reader", type=Path)
    review = cmd.add_parser("apply")
    review.add_argument("take", type=Path)
    review.add_argument("selector", type=Path)
    review.add_argument("output", type=Path)
    review.add_argument("--answers", type=Path)
    args = p.parse_args()
    (train if args.action == "train" else apply)(args)
