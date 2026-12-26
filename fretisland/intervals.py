"""Pitch-relative filters plus profiles inferred anew for each recording."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from fretisland.context import _adjacent, features
from fretisland.session import load

INTERVAL_WEIGHT = 1.0


@lru_cache(maxsize=1)
def parameters():
    return load(Path(__file__).with_name("intervals.json"))


def _intervals(x, kernels):
    """Cross-correlations on the pitch axis. Do not wrap across input boundaries."""
    count, channels, width = kernels.shape
    if width % 2 == 0 or channels != x.shape[-1]:
        raise ValueError("Malformed interval filter")
    radius = width // 2
    w = kernels.reshape(count, -1).T
    y = np.empty((*x.shape[:-1], count), dtype="f")
    for a in range(0, len(x), 192):
        chunk = x[a : a + 192]
        padded = np.pad(chunk, ((0, 0), (radius, radius), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1)
        y[a : a + len(chunk)] = (windows.reshape(-1, channels * width) @ w).reshape(
            len(chunk), x.shape[1], count
        )
    return y


def forward(pitch, pulses, params):
    """Infer per-note and per-attack logits using the trainer's shared matrices."""

    def normalize(x, k):
        mu, sd = np.asarray(params["norm"][k], dtype="f")
        return np.clip((x - mu) / sd, -6, 6).astype("f")

    weights = {k: np.asarray(v, dtype="f") for k, v in params["weights"].items()}

    def linear(name, x, activate=True):
        m = weights[name + ".weight"]
        y = (x.reshape(-1, x.shape[-1]) @ m.T + weights[name + ".bias"]).reshape(
            *x.shape[:-1], m.shape[0]
        )
        return y * expit(y) if activate else y

    def tile(x):
        return np.broadcast_to(x[:, None], (*pitch.shape[:2], x.shape[-1]))

    a = linear("pulse", normalize(pulses, 1))
    p = linear("pitch", normalize(pitch, 0))
    h = linear("colour", np.concatenate([_adjacent(p), tile(a)], -1))
    rel = _intervals(linear("bands", h), weights["relative.weight"])
    gates = expit(linear("pool", h, False)).reshape(-1, 5)
    gates /= np.maximum(gates.sum(0, keepdims=True), 1e-5)
    profiles = gates.T @ linear("key", h, False).reshape(-1, 8)
    related = linear("query", h, False).reshape(-1, 8) @ profiles.T
    joined = np.concatenate([h, rel, 0.35 * related.reshape(*h.shape[:2], 5)], -1)
    y = linear("projection", joined)
    state = np.concatenate([a, y.mean(-2) * 4, y.max(-2)], -1)
    c = linear("pattern", _adjacent(state))
    body = np.concatenate([p, _adjacent(y), tile(c)], -1)
    return linear("notes", linear("classify", body), False), linear("strike", c, False)


def infer(audio, cells, data, cents, spectra=None, params=None, *, weight=INTERVAL_WEIGHT):
    if not 0 <= weight <= 1:
        raise ValueError("Invalid interval weight")
    params = parameters() if params is None else params
    names, attack, pitch, pulses = features(audio, cells, data, cents, spectra)
    if params["version"] != 2 or names != params["pitch"] or attack != params["attack"]:
        raise ValueError("Incompatible interval weights")
    notes, strikes = forward(pitch, pulses, params)
    if weight < 1:
        from . import context

        a, b = context.forward(pitch, pulses, context.parameters())
        c, d = context.forward(pitch, pulses, context.additional_parameters())
        notes = weight * notes + ((1 - weight) / 2) * (a + c)
        strikes = weight * strikes + ((1 - weight) / 2) * (b + d)
    return softmax(notes[:, :, 0], axis=1), expit(notes[:, :, 1]), expit(strikes)
