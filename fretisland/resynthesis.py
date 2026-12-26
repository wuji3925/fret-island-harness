"""Synthesize plucked-string hypotheses, listen in spectral space and revise locally."""

from functools import lru_cache
from itertools import groupby, product

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from .audio import SR

WIDTH = round(0.138 * SR)
NFFT = 8192


@lru_cache(maxsize=512)
def pluck(note, cents):
    """A shared damped string model for scoring and the audible comparison."""
    t = np.arange(round(SR * 0.55), dtype="f") / SR
    fundamental = 440 * 2 ** ((note - 69 + cents / 100) / 12)
    signal = np.zeros(len(t), dtype="f")
    for k, level in enumerate((1, 0.48, 0.28, 0.17, 0.11, 0.06), start=1):
        if k * fundamental < SR * 0.48:
            phase = 2 * np.pi * k * fundamental * t * (1 + 0.00003 * k * k)
            signal += level * np.sin(phase) * np.exp(-(6 + k) * t)
    return signal * (1 - np.exp(-650 * t))


def render(score):
    """Audible stereo proof. Lead on left, rhythm on right, before mastering."""
    result = np.zeros((round(score["ms"] * SR / 1000), 2), dtype="f")
    for e in score["events"]:
        i = round(e["ms"] * SR / 1000)
        for pitch in e["midi"]:
            wave = pluck(pitch, score["cents"][e["lane"]])
            n = min(len(wave), round(e["duration"] * SR / 1000), len(result) - i)
            if n < 1:
                continue
            piece = wave[:n] * (e["level"] / 127)
            fade = min(180, n)
            piece[-fade:] *= np.linspace(1, 0, fade)
            result[i : i + n, int(e["lane"] == "rhythm")] += piece
    return result * (0.9 / max(0.01, float(abs(result).max())))


@lru_cache(maxsize=32)
def _bins(cents):
    hz = 440 * 2 ** ((np.arange(38, 104, 0.5) - 69 + cents / 100) / 12)
    return np.rint(hz * NFFT / SR).astype(int)


def fingerprint(samples, cents):
    """Log-spaced spectral peaks, robust to small detuning and phase differences."""
    x = np.zeros(WIDTH, dtype="f")
    x[: min(len(samples), WIDTH)] = samples[:WIDTH]
    power = abs(rfft(x * np.hanning(WIDTH), NFFT))
    return maximum_filter1d(power, 3)[_bins(cents)]


@lru_cache(maxsize=512)
def _voice(note, cents):
    return fingerprint(pluck(note, cents), cents)


def _observed(y, at, cents, pulse):
    i = round(at * SR / 1000)
    current = fingerprint(y[i : i + WIDTH], cents)
    pre = fingerprint(y[max(0, i - WIDTH) : i], cents)
    fresh = np.maximum(current - 0.68 * pre, 0.15 * current)
    # Normalization alone would make a faint chord tail as loud as a new strike.
    mass = np.linalg.norm(fresh)
    rise = np.clip(1.65 * mass / max(1e-7, np.linalg.norm(current)), 0, 1)
    attack = np.clip(pulse / 0.32, 0, 1)
    return fresh * (rise * (0.16 + 0.84 * attack) / max(1e-7, mass))


def _simulate(notes, cents, target):
    if not notes:
        return np.zeros_like(target)
    waves = np.stack([_voice(m, cents) for m in notes])
    waves /= np.linalg.norm(waves, axis=1, keepdims=True) + 1e-9
    # Allow softer strings, but every proposed string must contribute to the comparison.
    level = np.maximum(waves @ target, 0.12)
    profile = level @ waves
    profile /= max(np.linalg.norm(profile), 1e-9)
    # A proposed note cannot turn itself down to (almost) silence to avoid a penalty.
    return profile * np.clip(profile @ target, 0.68, 1.0)


def listen(events, y, cents, rounds=4):
    """Coordinate descent on coupled spectral residuals, per player.

    Use rendered note templates and a short tail from the preceding attack.
    The cost is measured at every attack plus the departure from the acoustic
    and repetition prior. An edit must improve the *entire* affected interval.
    """
    if not events:
        return {"loss": [0.0], "changes": []}
    targets = np.stack([_observed(y, e["ms"], cents, e["info"]["pulse"]) for e in events])
    options = [
        np.stack([_simulate(notes, cents, target) for notes in e["options"]])
        for e, target in zip(events, targets, strict=True)
    ]
    return _solve(events, targets, options, rounds, 0.31)


def _path(targets, options, prior, tails, weight):
    """Exact minimum of the chain energy for the finite set of proposals."""
    total = prior[0] + weight * ((targets[0] - options[0]) ** 2).sum(1)
    path = []
    for i in range(1, len(options)):
        residual = targets[i] - options[i] - tails[i] * options[i - 1][:, None]
        table = total[:, None] + weight * (residual**2).sum(2)
        path.append(table.argmin(0))
        total = table.min(0) + prior[i]
    best = [int(np.argmin(total))]
    for parents in reversed(path):
        best.append(parents[best[-1]])
    return np.asarray(best[::-1])


def _solve(events, targets, options, rounds, weight, exact=False):
    n = len(events)
    idx = np.array([e["choice"] for e in events], dtype=int)
    prior = [np.max(e["scores"]) - np.asarray(e["scores"]) for e in events]
    bodies = np.stack([v[j] for v, j in zip(options, idx, strict=True)])
    intervals = np.diff([e["ms"] for e in events])
    if (intervals <= 0).any():
        raise ValueError("Expected a strictly increasing lane")
    tails = np.r_[0.0, 0.39 * np.exp(-intervals / 164)]

    def loss():
        residual = targets - bodies
        residual[1:] -= tails[1:, None] * bodies[:-1]
        return float(
            weight * (residual**2).sum() + sum(p[j] for p, j in zip(prior, idx, strict=True))
        )

    def costs(i):
        expected = targets[i] - tails[i] * bodies[i - 1]
        error = ((expected - options[i]) ** 2).sum(1)
        if i + 1 < n:
            next_residual = targets[i + 1] - bodies[i + 1]
            error += ((next_residual - tails[i + 1] * options[i]) ** 2).sum(1)
        return error

    trace = {"loss": [loss()], "changes": []}
    if exact:
        best = _path(targets, options, prior, tails, weight)
        count = int((best != idx).sum())
        idx[:] = best
        bodies[:] = np.stack([v[j] for v, j in zip(options, idx, strict=True)])
        trace["changes"].append(count)
        trace["loss"].append(loss())
        trace["solver"] = "chain"
        rounds = 0
    for step in range(rounds):
        count = 0
        for i in range(n) if step % 2 == 0 else reversed(range(n)):
            cost = weight * costs(i) + prior[i]
            best = int(np.argmin(cost))
            if cost[best] + 1e-6 < cost[idx[i]]:
                count += 1
                idx[i] = best
                bodies[i] = options[i][best]
        trace["loss"].append(loss())
        trace["changes"].append(count)
        if not count:
            break
    for i, event in enumerate(events):
        event["choice"] = int(idx[i])
        event["errors"] = costs(i).tolist()
    return trace


def listen_scene(events, audio, cents, rounds=5, *, exact=False):
    """Jointly compare both players at the same location in a shared scene.

    Each pair of proposals becomes one state. Render to the same spectrum and
    evaluate against the same observed pick; one player cannot consume all
    the evidence independently of the other player.
    """
    if not events:
        return {"loss": [0.0], "changes": []}
    if audio.ndim == 1:
        audio = audio[:, None]
    grouped = [list(g) for _, g in groupby(events, key=lambda e: e["info"]["cell"])]
    observations = []
    blocks = []
    possibilities = []
    spectra = []
    for group in grouped:
        at = min(e["ms"] for e in group)
        level = max(e["info"]["pulse"] for e in group)
        raw = np.array([_observed(y, at, cents, level) for y in audio.T]).mean(0)
        observations.append(raw)
        states = list(product(*(range(len(e["options"])) for e in group)))
        possibilities.append(states)
        contributions = [
            np.stack([_simulate(notes, cents, raw) for notes in e["options"]]) for e in group
        ]
        bank = []
        prior = []
        for state in states:
            profiles = [p[k] for p, k in zip(contributions, state, strict=True)]
            total = sum(profiles)
            mass = np.linalg.norm(total)
            if mass > 1e-6:
                direction = total / mass
                total = direction * np.clip(direction @ raw, 0.68, 1.0)
            bank.append(total)
            prior.append(sum(e["scores"][k] for e, k in zip(group, state, strict=True)))
        spectra.append(np.stack(bank))
        current = tuple(e["choice"] for e in group)
        blocks.append(dict(ms=at, choice=states.index(current), scores=prior))
    trace = _solve(blocks, np.stack(observations), spectra, rounds, 0.25, exact)
    for group, block, states in zip(grouped, blocks, possibilities, strict=True):
        chosen = states[block["choice"]]
        for lane, e in enumerate(group):
            e["choice"] = chosen[lane]
            # Report the residual conditional on the other player's winner.
            e["errors"] = [
                block["errors"][states.index((*chosen[:lane], i, *chosen[lane + 1 :]))]
                for i in range(len(e["options"]))
            ]
    return trace
