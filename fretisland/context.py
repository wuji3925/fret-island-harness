"""Pitch-shared attack and string evidence across adjacent pulses.

The feature extractor only sees the current guitar waveform and pulse lattice.
Absolute time, meter, phase, title, key, fret, capo and chord identity are excluded.
The inference network uses NumPy. Its training program lives under examples/.
"""

from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .fretboard import positions
from .overtones import comb, roots
from .session import load
from .tone_roles import describe as tone_features
from .transients import describe as attack_features


def features(audio, cells, data, cents, spectra=None):
    times = np.array([c.time for c in cells])
    width = int(np.clip(np.median(np.diff(times)) * 0.76, 95, 182))
    if spectra is None:
        spectra = comb(audio, times, width, cents)
    long, change = spectra
    quick, rise = comb(audio, times, min(80, round(width * 0.64)), cents)
    salience = 0.4 * roots(long) + 0.6 * roots(change)
    tone_names, tones = tone_features(long, change)
    pulse_names, pulses = attack_features(cells, data, salience)
    banks = [tones]
    names = list(tone_names)
    for name, x in (("long", long), ("new", change), ("quick", quick), ("rise", rise)):
        peak = np.maximum(x.max((1, 2), keepdims=True), 1e-7)
        upper = np.maximum(np.percentile(x, 95, axis=0, keepdims=True), 0.04 * peak)
        color = np.sqrt(x / peak)
        banks.append(color)
        names.extend(name + "_" + str(i) for i in range(color.shape[-1]))
        relative = np.minimum(x / np.maximum(upper, 1e-7), 3.0)
        banks.append(np.stack([relative[:, :, 0], relative[:, :, 1:].mean(2)], axis=-1))
        names += [name + "_response", name + "_upper"]
    for prefix, x in (("sustain", long), ("onset", change), ("transient", rise)):
        mass = x.sum((1, 2))
        floor = max(1e-7, np.percentile(mass, 90) * 0.003)
        contrast = np.log(np.maximum(floor, mass) / floor)
        pulses = np.column_stack([pulses, contrast])
        pulse_names.append(prefix + "_level")
    pitch = np.concatenate(banks, axis=-1)
    return names, pulse_names, pitch.astype("f"), pulses.astype("f")


@lru_cache(maxsize=1)
def parameters():
    return load(Path(__file__).with_name("context.json"))


@lru_cache(maxsize=1)
def additional_parameters():
    return load(Path(__file__).with_name("timbre.json"))


def _adjacent(x):
    zero = np.zeros_like(x[:1])
    return np.concatenate(
        [np.concatenate([zero, x[:-1]]), x, np.concatenate([x[1:], zero])], axis=-1
    )


def forward(pitch, attacks, params):
    """Return logits with the same weights and receptive field as the trainer."""

    def normalized(values, index):
        mu, sd = np.asarray(params["norm"][index], dtype="f")
        return np.clip((values - mu) / sd, -6, 6)

    def linear(name, x, activate=True):
        matrix = np.asarray(weights[name + ".weight"], dtype="f")
        bias = np.asarray(weights[name + ".bias"], dtype="f")
        out = (x.reshape(-1, x.shape[-1]) @ matrix.T + bias).reshape(*x.shape[:-1], -1)
        return out * expit(out) if activate else out

    def tile(x):
        return np.broadcast_to(x[:, None], (*pitch.shape[:2], x.shape[-1]))

    weights = params["weights"]
    a = linear("attack", normalized(attacks, 1))
    p = linear("pitch", normalized(pitch, 0))
    y = linear("colour", np.concatenate([_adjacent(p), tile(a)], axis=-1))
    state = np.concatenate([a, y.mean(-2) * 4.0, y.max(-2)], axis=-1)
    c = linear("pattern", _adjacent(state))
    h = linear("classify", np.concatenate([p, _adjacent(y), tile(c)], axis=-1))
    return linear("notes", h, False), linear("strike", c, False)


def infer(audio, cells, data, cents, spectra=None, params=None, blend=0.0):
    if not 0 <= blend <= 1:
        raise ValueError("Expected a blend in [0, 1]")
    params = parameters() if params is None else params
    names, pulse_names, pitch, attacks = features(audio, cells, data, cents, spectra)
    if params["version"] != 1 or names != params["pitch"] or pulse_names != params["attack"]:
        raise ValueError("Incompatible context weights")
    if blend:
        other = additional_parameters()
        if other["version"] != 1 or names != other["pitch"] or pulse_names != other["attack"]:
            raise ValueError("Incompatible saturation weights")
    notes, strikes = forward(pitch, attacks, other if blend == 1 else params)
    if 0 < blend < 1:
        tones, attack = forward(pitch, attacks, other)
        notes = (1 - blend) * notes + blend * tones
        strikes = (1 - blend) * strikes + blend * attack
    return softmax(notes[:, :, 0], axis=1), expit(notes[:, :, 1]), expit(strikes)


def options(candidates, probability, capo, amount):
    """Mix expected string utility with playable shape scores.

    A light stroke need not match a dictionary shape. Search additional
    high-evidence subsets, retaining the original alternatives as a prior.
    """
    if not candidates or amount <= 0:
        return candidates
    keep = dict(candidates)
    top = max(keep.values())
    order = np.argsort(-probability, kind="stable")
    heard = sorted(int(i + 40) for i in order[:7] if i >= capo and probability[i] > 0.32)
    trial = []
    for size in range(2, min(6, len(heard)) + 1):
        for group in combinations(heard, size):
            value = sum(float(probability[m - 40]) - 0.45 for m in group)
            trial.append((group, value))
    added = 0
    for group, _ in sorted(trial, key=lambda pair: -pair[1]):
        if group not in keep and positions(group, capo):
            keep[group] = top - 0.18
            added += 1
        if added >= 4:
            break
    scores = []
    for group, prior in keep.items():
        expected = sum(float(probability[m - 40]) - 0.45 for m in group)
        score = (1 - 0.50 * amount) * (prior - top) + 0.48 * amount * expected
        scores.append((group, score))
    return scores
