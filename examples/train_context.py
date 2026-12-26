"""Train the optional context decoder on technical exercises only. CPU PyTorch."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fretisland.session import save


def adjacent(x):
    zero = torch.zeros_like(x[:, :1])
    return torch.cat([torch.cat([zero, x[:, :-1]], 1), x, torch.cat([x[:, 1:], zero], 1)], -1)


def across_pitches(x, count):
    return x.unsqueeze(-2).expand(-1, -1, count, -1)


class ContextNet(nn.Module):
    """Apply the same scorer to every possible note regardless of pitch."""

    def __init__(self, pitch, attack):
        super().__init__()
        self.attack = nn.Linear(attack, 16)
        self.pitch = nn.Linear(pitch, 24)
        self.colour = nn.Linear(3 * 24 + 16, 20)
        self.pattern = nn.Linear(3 * (2 * 20 + 16), 24)
        self.classify = nn.Linear(3 * 20 + 24 + 24, 24)
        self.notes = nn.Linear(24, 2)
        self.strike = nn.Linear(24, 2)
        self.noise = nn.Dropout(0.09)

    def forward(self, x, pulses):
        n = x.shape[-2]
        a = self.noise(F.silu(self.attack(pulses)))
        p = self.noise(F.silu(self.pitch(x)))
        y = self.noise(F.silu(self.colour(torch.cat([adjacent(p), across_pitches(a, n)], -1))))
        state = torch.cat([a, y.mean(-2) * 4.0, y.amax(-2)], -1)
        c = self.noise(F.silu(self.pattern(adjacent(state))))
        h = torch.cat([p, adjacent(y), across_pitches(c, n)], -1)
        logits = self.notes(F.silu(self.classify(h)))
        return logits, self.strike(c)


def objective(prediction, truth, weight):
    notes, strikes = prediction
    attack = truth.amax(-2)
    # The melody head is conditional on a picked note. A separate binary head
    # handles silence, so the pitch softmax cannot force an attack on a rest.
    attack_loss = F.binary_cross_entropy_with_logits(strikes, attack, reduction="none").sum(-1)
    lead_loss = -(F.log_softmax(notes[..., 0], -1) * truth[..., 0]).sum(-1)
    brush_loss = F.binary_cross_entropy_with_logits(notes[..., 1], truth[..., 1], reduction="none")
    total = attack_loss + 1.25 * lead_loss + 0.45 * brush_loss.sum(-1)
    return (total * weight).sum() / weight.sum().clamp(min=1.0)


def read(folder):
    def text(x):
        return [str(s) for s in x]

    blocks = []
    for file in sorted(folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as z:
            keys = [text(z[k]) for k in ["names", "global_names"]]
            if not blocks:
                columns = keys
            elif columns != keys:
                raise ValueError("Features changed within the training set")
            fields = [z[k].astype("f") for k in ("pitch", "pulses", "truth", "valid")]
            if not all(np.isfinite(v).all() for v in fields):
                raise ValueError("Non-finite features")
            blocks.append((int(file.stem), fields))
    if len(blocks) < 8:
        raise ValueError("Need at least eight generated exercises")
    # Eight consecutive examples cover the full mixture of generator types.
    split = max(4, (len(blocks) * 7 // 8) // 8 * 8)
    groups = [blocks[:split], blocks[split:]]
    norm = []
    for i in (0, 1):
        rows = [a[i].reshape(-1, a[i].shape[-1]) for _, a in groups[0]]
        n = sum(len(r) for r in rows)
        mean = sum(r.sum(0, dtype=np.float64) for r in rows) / n
        square = sum((r * r).sum(0, dtype=np.float64) for r in rows) / n
        std = np.maximum(0.055, np.sqrt(np.maximum(0.0, square - mean * mean)))
        norm.append([mean.astype("f"), std.astype("f")])
    data = []
    for part in groups:
        pieces = [[], [], [], []]
        for _, row in part:
            for i, (mu, sd) in enumerate(norm):
                row[i] = np.clip((row[i] - mu) / sd, -6, 6)
            # Two guard cells at each end avoid truncating temporal context.
            for start in range(0, len(row[-1]), 30):
                left = max(0, start - 2)
                right = min(len(row[-1]), start + 32)
                off = 2 + left - start
                for k, v in enumerate(row):
                    a = np.zeros((34, *v.shape[1:]), dtype="f")
                    a[off : off + right - left] = v[left:right]
                    if k == 3:
                        a[:2] = 0
                        a[-2:] = 0
                    pieces[k].append(a)
        data.append([torch.from_numpy(np.stack(p)) for p in pieces])
    info = dict(
        pitch=columns[0],
        attack=columns[1],
        norm=[[v.round(7).tolist() for v in pair] for pair in norm],
        train=len(groups[0]),
        validation=len(groups[1]),
        pulses=[int(a[-1].sum().item()) for a in data],
        tones=[int((a[2] * a[3][..., None, None]).sum().item()) for a in data],
    )
    return info, data[0], data[1]


def export(net):
    return {
        name: a.detach().cpu().numpy().astype(np.float64).round(6).tolist()
        for name, a in net.state_dict().items()
    }


def batches(set_, perm, count):
    for idx in perm.split(count):
        yield [t.index_select(0, idx) for t in set_]


def train(folder, path, epochs=24, threads=4):
    if path.exists():
        raise ValueError("Use a new weights path")
    torch.set_num_threads(threads)
    torch.manual_seed(43025)
    torch.use_deterministic_algorithms(True)
    info, lessons, holdout = read(folder)
    print({k: info[k] for k in ["train", "validation", "pulses", "tones"]}, flush=True)
    net = ContextNet(lessons[0].shape[-1], lessons[1].shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00035)
    best = np.inf
    for epoch in range(epochs):
        net.train()
        fit = []
        for x, p, t, w in batches(lessons, torch.randperm(len(lessons[0])), 16):
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x, p), t, w)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            fit.append(loss.item())
        net.eval()
        score = 0.0
        stats = np.zeros((4, 3))
        with torch.no_grad():
            for x, p, t, w in batches(holdout, torch.arange(len(holdout[0])), 16):
                notes, strikes = net(x, p)
                score += objective((notes, strikes), t, w).item() * w.sum().item()
                attack = t.amax(-2)
                pitch = F.one_hot(notes[..., 0].argmax(-1), notes.shape[-2])
                for j, (pred, target) in enumerate(
                    [
                        (strikes[..., 0] > 0, attack[..., 0]),
                        (strikes[..., 1] > 0, attack[..., 1]),
                        (pitch * (strikes[..., 0:1] > 0), t[..., 0]),
                        (notes[..., 1] > 0, t[..., 1]),
                    ]
                ):
                    mask = w if j < 2 else w[..., None]
                    stats[j] += [
                        (pred * mask).sum().item(),
                        (target * mask).sum().item(),
                        (pred * target * mask).sum().item(),
                    ]
        score /= holdout[3].sum().item()
        f1 = 2 * stats[:, 2] / np.maximum(1, stats[:, :2].sum(1))
        if score < best:
            best = score
            save(path, dict(version=1, **info, epoch=epoch + 1, weights=export(net)))
        print(
            epoch + 1,
            round(float(np.mean(fit)), 4),
            round(score, 4),
            f1.round(4).tolist(),
            flush=True,
        )
        schedule.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    train(args.inputs, args.weights, args.epochs, args.threads)
