"""Train a pitch-relative decoder on full, synthetic technical exercises."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from examples.train_context import across_pitches, adjacent, export, objective
from fretisland.session import save


class IntervalNet(nn.Module):
    """Share the relation filters across pitch and summarize each performance."""

    def __init__(self, pitch, attack):
        super().__init__()
        self.pulse = nn.Linear(attack, 16)
        self.pitch = nn.Linear(pitch, 24)
        self.colour = nn.Linear(3 * 24 + 16, 24)
        self.bands = nn.Linear(24, 4)
        self.relative = nn.Conv1d(4, 12, kernel_size=39, padding=19, bias=False)
        self.pool = nn.Linear(24, 5)
        self.key = nn.Linear(24, 8)
        self.query = nn.Linear(24, 8)
        self.projection = nn.Linear(24 + 12 + 5, 24)
        self.pattern = nn.Linear(3 * (2 * 24 + 16), 24)
        self.classify = nn.Linear(3 * 24 + 24 + 24, 32)
        self.notes = nn.Linear(32, 2)
        self.strike = nn.Linear(24, 2)
        self.noise = nn.Dropout(0.08)

    def forward(self, x, pulses):
        b, steps, n, _ = x.shape
        a = self.noise(F.silu(self.pulse(pulses)))
        p = self.noise(F.silu(self.pitch(x)))
        h = self.noise(F.silu(self.colour(torch.cat([adjacent(p), across_pitches(a, n)], -1))))
        # Relative intervals include harmonics and neighbouring semitones. No
        # absolute registers or learnt per-note biases enter these filters.
        stack = F.silu(self.bands(h)).reshape(b * steps, n, 4)
        rel = self.relative(stack.transpose(1, 2)).transpose(1, 2).reshape(b, steps, n, 12)
        # Infer five latent timbre profiles from the current exercise only.
        # Normalized pooling prevents longer recordings from receiving larger
        # scores, and avoids a quadratic attention matrix.
        weights = torch.sigmoid(self.pool(h)).reshape(b, -1, 5)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-5)
        keys = self.key(h).reshape(b, -1, 8)
        profiles = weights.transpose(1, 2) @ keys
        scores = self.query(h).reshape(b, -1, 8) @ profiles.transpose(1, 2)
        joined = torch.cat([h, rel, 0.35 * scores.reshape(b, steps, n, 5)], -1)
        y = self.noise(F.silu(self.projection(joined)))
        state = torch.cat([a, y.mean(-2) * 4.0, y.amax(-2)], -1)
        c = self.noise(F.silu(self.pattern(adjacent(state))))
        body = torch.cat([p, adjacent(y), across_pitches(c, n)], -1)
        return self.notes(F.silu(self.classify(body))), self.strike(c)


def sources(folders):
    """Retain each generator's original development split, including the file order."""
    train, valid = [], []
    for folder in folders:
        files = sorted(folder.glob("*.npz"))
        if len(files) < 16:
            raise ValueError("Each source needs at least 16 exercises")
        k = (len(files) * 7 // 8) // 8 * 8
        train.extend(files[:k])
        valid.extend(files[k:])
    return train, valid


def read(folders):
    files = sources(folders)
    norm = []
    columns = None
    data = []
    for group in files:
        rows = defaultdict(list)
        total = [0, 0]
        centers = [0, 0]
        squares = [0, 0]
        for path in group:
            with np.load(path, allow_pickle=False) as z:
                keys = [z[k].tolist() for k in ("names", "global_names")]
                if columns is not None and keys != columns:
                    raise ValueError("Inconsistent measurements")
                columns = keys
                row = [z[k] for k in ("pitch", "pulses", "truth", "valid")]
            if not all(np.isfinite(r).all() for r in row):
                raise ValueError("Non-finite training data")
            if not norm:
                for i, source in enumerate(row[:2]):
                    x = source.reshape(-1, source.shape[-1]).astype("f")
                    total[i] += len(x)
                    centers[i] += x.sum(0, dtype=np.float64)
                    squares[i] += (x * x).sum(0, dtype=np.float64)
            rows[len(row[3])].append(row)
        if not norm:
            for n, s, square in zip(total, centers, squares, strict=True):
                mu = s / n
                sd = np.sqrt(np.maximum(0, square / n - mu * mu))
                norm.append([mu.astype("f"), np.maximum(0.055, sd).astype("f")])
        batches = {}
        for length in sorted(rows):
            group = rows.pop(length)
            # Each batch has the true exercise length, with no artificial silence.
            for row in group:
                for j, (mu, sd) in enumerate(norm):
                    row[j] = np.clip((row[j].astype("f") - mu) / sd, -6, 6).astype("f2")
            batches[length] = [torch.from_numpy(np.stack(col)) for col in zip(*group, strict=True)]
        data.append(batches)
    info = dict(
        pitch=columns[0],
        attack=columns[1],
        norm=[[v.astype(float).round(7).tolist() for v in pair] for pair in norm],
        train=len(files[0]),
        validation=len(files[1]),
        pulses=[sum(int(t[3].sum().item()) for t in group.values()) for group in data],
        tones=[
            sum(int((t[2] * t[3][..., None, None]).sum().item()) for t in group.values())
            for group in data
        ],
    )
    return info, *data


def batches(group, shuffle):
    order = []
    for length, tensors in group.items():
        size = max(2, 800 // length)
        n = len(tensors[0])
        perm = torch.randperm(n) if shuffle else torch.arange(n)
        order.extend((length, idx) for idx in perm.split(size))
    for j in torch.randperm(len(order)).tolist() if shuffle else range(len(order)):
        length, idx = order[j]
        yield [t.index_select(0, idx).float() for t in group[length]]


@torch.no_grad()
def evaluate(net, group):
    net.eval()
    cost, total = 0.0, 0.0
    stats = np.zeros((4, 3))
    for x, p, t, w in batches(group, False):
        notes, strikes = net(x, p)
        cost += objective((notes, strikes), t, w).item() * w.sum().item()
        total += w.sum().item()
        attack = t.amax(-2)
        pitch = F.one_hot(notes[..., 0].argmax(-1), notes.shape[-2])
        pairs = [
            (strikes[..., 0] > 0, attack[..., 0]),
            (strikes[..., 1] > 0, attack[..., 1]),
            (pitch * (strikes[..., 0:1] > 0), t[..., 0]),
            (notes[..., 1] > 0, t[..., 1]),
        ]
        for j, (pred, target) in enumerate(pairs):
            mask = w if j < 2 else w[..., None]
            stats[j] += [
                (pred * mask).sum().item(),
                (target * mask).sum().item(),
                (pred * target * mask).sum().item(),
            ]
    values = 2 * stats[:, 2] / np.maximum(1, stats[:, :2].sum(1))
    return cost / total, values


def train(folders, out, epochs=26, threads=4):
    if out.exists():
        raise ValueError("Use a new output path")
    torch.set_num_threads(threads)
    torch.manual_seed(358003)
    torch.use_deterministic_algorithms(True)
    info, train_set, test_set = read(folders)
    print({k: info[k] for k in ["train", "validation", "pulses", "tones"]}, flush=True)
    net = IntervalNet(len(info["pitch"]), len(info["attack"]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00025)
    best = np.inf
    for epoch in range(epochs):
        net.train()
        fit = []
        for x, p, t, w in batches(train_set, True):
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x, p), t, w)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            fit.append(loss.item())
        metric, scores = evaluate(net, test_set)
        if not np.isfinite(metric):
            raise ValueError("Diverged")
        if metric < best:
            best = metric
            save(out, dict(version=2, **info, epoch=epoch + 1, weights=export(net)))
        print(
            epoch + 1,
            round(float(np.mean(fit)), 4),
            round(metric, 4),
            scores.round(4).tolist(),
            flush=True,
        )
        schedule.step()


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("out", type=Path)
    cmd.add_argument("inputs", type=Path, nargs="+")
    cmd.add_argument("--threads", type=int, default=4)
    cmd.add_argument("--epochs", type=int, default=26)
    args = cmd.parse_args()
    train(args.inputs, args.out, args.epochs, args.threads)
