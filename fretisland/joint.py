"""Joint inference across the two players, with local and recurring evidence."""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from .audio import alternatives
from .fretboard import positions
from .harmony import brushes, track_shapes
from .observation import clip, scale
from .recurrence import align_peers


def _unit(x):
    return x / max(0.075, x.max())


def clock_points(voices, combined, beats, peers, duration):
    """Search for missed attacks on the sum and at analogous positions.

    A time suggested by another phrase is only a search location. The local
    observation must have a real peak; there is no grid-only insertion.
    """
    tracks = [*voices, combined]
    pulse = np.maximum.reduce([t.pulse for t in tracks])
    duration = min(duration, len(pulse) * 10)
    width = int(np.clip(np.median(np.diff(beats)) / 55, 7, 11))
    seen = np.zeros_like(pulse)
    for track in tracks:
        seen[track.peaks(0.205) // 10] = 1
    echo = np.zeros_like(pulse)
    for i in np.flatnonzero(seen):
        for target, w, _ in align_peers(i * 10, beats, peers):
            j = target // 10
            if j < 0 or j >= len(pulse):
                continue
            a, b = max(0, j - 5), min(len(pulse), j + 6)
            k = a + int(np.argmax(pulse[a:b]))
            if pulse[k] > 0.082 and w >= 0.62:
                echo[k] = max(echo[k], w)
    loc = find_peaks(np.r_[0, pulse, 0], height=0.10, prominence=0.041, distance=5)[0] - 1
    priority = pulse + 0.08 * seen + 0.055 * echo
    points = []
    taken = np.zeros(len(pulse), bool)
    for i in np.argsort(-priority, kind="stable"):
        if priority[i] < 0.106:
            break
        if (not seen[i] and not echo[i]) or taken[i] or 10 * i >= duration - 8:
            continue
        points.append((int(i * 10), bool(echo[i] and not seen[i])))
        taken[max(0, i - width + 1) : i + width] = True
    # A weak pulse may also be supported by two different listening perspectives.
    for i in loc:
        if not taken[i] and 10 * i < duration - 8 and sum(t.pulse[i] > 0.125 for t in tracks) >= 2:
            points.append((int(i * 10), False))
            taken[max(0, i - width + 1) : i + width] = True
    return sorted(points)


def shape_context(rhythm, combined, beats, capo):
    profiles = []
    for lo, hi in zip(beats, beats[1:], strict=False):
        a, b = max(0, lo // 10 - 4), min(len(rhythm.pitch), hi // 10 - 3)
        if a >= b:
            profiles.append(np.zeros(47))
            continue
        row = 0.82 * rhythm.pitch[a:b] + 0.18 * combined.pitch[a:b]
        # Weight both sustained and short sounds; late resonances alone are weak.
        profiles.append(0.58 * row.mean(0) + 0.28 * row.max(0) + 0.14 * rhythm.onset[a:b].max(0))
    return track_shapes(profiles, capo)


def _peers(trace, at, beats, links):
    hits, w, ids = [], [], []
    for t, weight, j in align_peers(at, beats, links):
        if t < 0 or t >= len(trace.pulse) * 10 or weight < 0.59:
            continue
        sample = trace.at(t, radius=7, tab=False)
        ids.append(j)
        hits.append(sample.evidence * clip(sample.strength / 0.36))
        w.append(weight**4)
    if not hits:
        return np.zeros(47), []
    return np.average(hits, axis=0, weights=w) * min(1, sum(w) / 1.1), ids


def _rank(row, capo):
    return [
        [40 + int(i), round(float(row[i]), 4)]
        for i in np.argsort(-row, kind="stable")
        if row[i] > 0.045 and i >= capo
    ][:9]


def _melodies(row, start, capo):
    ranked = _rank(row, capo)
    options = [(m,) for m, value in ranked[:4] if value > 0.085]
    if len(options) >= 2:
        dyad = tuple(sorted(o[0] for o in options[:2]))
        if min(start[m - 40] for m in dyad) > 0.46 and positions(dyad, capo):
            options.append(dyad)

    def grade(option):
        idx = np.asarray(option) - 40
        if len(option) == 1:
            return float(row[idx[0]])
        return float(row[idx].mean() + 0.18 * min(start[idx]) - 0.095)

    return [(o, grade(o)) for o in options]


def _strums(row, start, context, capo):
    ranked = _rank(row, capo)
    closest = alternatives(ranked, capo, 6)
    candidates = {tuple(m) for m in closest.values()}
    shape, likelihood = context
    regular = brushes(shape, likelihood, start, row)
    candidates.update(regular)
    if not candidates:
        return []
    norm = np.linalg.norm(row) + 1e-6
    shape_idx = np.asarray(shape, int) - 40
    credibility = clip((likelihood - 0.5) * 2.8)
    measured = row[shape_idx].sum() / (norm * np.sqrt(max(1, len(shape))))

    def grade(option):
        idx = np.asarray(option) - 40
        similarity = row[idx].sum() / (norm * np.sqrt(len(option)))
        fit = 0.78 * similarity + 0.22 * start[idx].mean()
        if option in regular:
            fit += credibility * measured * (0.21 if option == regular[0] else 0.11)
        return float(fit)

    return [(o, grade(o)) for o in sorted(candidates)]


def _judgment(lane, sample, other, total, repeat, context, local, spatial, capo, fallback):
    """Compare independent picks, brush sweeps, bleed and a no-attack explanation."""
    support = sample.evidence
    own = sample.strength
    other_strength = other.strength
    shared = np.minimum(other.evidence, support)
    cross = total.evidence * (1 - clip(other.evidence * 1.08))
    peak = support.max()
    fit = _unit(other.evidence) @ _unit(support)
    agreement = fit / max(
        0.01, np.linalg.norm(_unit(other.evidence)) * np.linalg.norm(_unit(support))
    )
    # Shared notes are valid when both perspectives have an independent attack.
    separation = clip(1 - agreement)
    borrowed = clip((other_strength - own) * 2.5) * agreement
    local_gate = 0.14 + 0.86 * clip(support / 0.27)
    if lane == "lead":
        # In a collapsed separation, use exposed single notes left over from the chord.
        shape, reliability = context
        left = total.evidence.copy()
        if reliability > 0.60:
            left[np.asarray(shape, int) - 40] *= 0.64
        concentrated = left.max() / max(0.025, np.linalg.norm(left))
        carrier = max(0.0, float(concentrated) - 0.36) * total.strength * fallback
        recovered = np.maximum(left * (0.48 * fallback), cross * 0.25)
        fresh = np.maximum(support, recovered)
        values = fresh - (0.08 + 0.14 * borrowed) * shared
        values += local_gate * repeat * 0.30 + 0.09 * sample.onset
        confidence = (
            0.68 * own
            + 0.16 * sample.flux * own**0.4
            + 0.16 * peak
            + 0.48 * carrier
            + 0.065 * separation * own
        )
        confidence -= 0.15 * borrowed * (1 - 0.4 * spatial)
        confidence += 0.13 * min(1.0, repeat.max() * 1.4) * clip(peak * 3)
        confidence -= 0.21 * clip((0.215 - own) / 0.14) * (1 - fallback)
        options = _melodies(values, sample.onset, capo)
        gate = 0.238 + 0.047 * (1 - local)
    else:
        values = support + 0.13 * cross + 0.14 * local_gate * repeat
        # A sweep usually creates several independent pitches or a noisy transient.
        rel = scale(sample.onset)
        spread = clip(((rel > 0.32).sum() - 1) / 2.5)
        density = clip(((scale(support) > 0.32).sum() - 1) / 2.5)
        confidence = 0.56 * own + 0.21 * sample.flux * own**0.36 + 0.12 * peak
        confidence += 0.12 * spread + 0.07 * density + 0.065 * repeat.max()
        confidence -= 0.13 * borrowed + 0.11 * (1 - spread) * (1 - density)
        confidence -= 0.19 * clip((0.24 - own) / 0.15)
        options = _strums(values, sample.onset, context, capo)
        gate = 0.35 + 0.045 * (1 - local)
    margin = float(confidence - gate)
    return options, margin, np.maximum(values, 0), float(agreement)


def build_events(voices, combined, beats, links, duration, capo, spatial, fallback):
    """Propose both players jointly and retain rejected, audible alternatives."""
    contexts = shape_context(voices[1], combined, beats, capo)
    points = clock_points(voices, combined, beats, links, duration)
    anchors = np.array([t for t, _ in points])
    output = []
    for j, (t, borrowed_time) in enumerate(points):
        left = (int(anchors[j - 1]) + t) // 2 + 1 if j else 0
        right = (int(anchors[j + 1]) + t) // 2 if j + 1 < len(points) else duration - 1
        bi = max(0, min(len(beats) - 2, int(np.searchsorted(beats, t + 45, side="right")) - 1))
        total = combined.at(t)
        samples = [tr.at(t) for tr in voices]
        group = []
        for k, lane in enumerate(("lead", "rhythm")):
            obs, opposite = samples[k], samples[1 - k]
            repeat, peers = _peers(voices[k], t, beats, links)
            local = float(
                maximum_filter1d(voices[k].pulse[max(0, t // 10 - 60) : t // 10 + 60], 5).mean()
            )
            local = float(clip(local * 5))
            if obs.strength < 0.075 and (k or fallback < 0.32 or total.strength < 0.19):
                continue
            opts, margin, row, agree = _judgment(
                lane, obs, opposite, total, repeat, contexts[bi], local, spatial, capo, fallback
            )
            if not opts or margin < -0.16 or max(row) < 0.115:
                continue
            best = sorted(opts, key=lambda pair: (-pair[1], pair[0]))[:3]
            choices = [o for o, _ in best] + [()]
            scores = [float(s - best[0][1]) for _, s in best] + [-margin]
            initial = len(scores) - 1 if margin < 0 else 0
            at = obs.time if obs.strength >= 0.13 else total.time
            at = max(left, min(right, at))
            best_peer = sorted({int(p) for p in peers})[:5]
            group.append(
                dict(
                    ms=at,
                    lane=lane,
                    options=choices,
                    scores=scores,
                    choice=initial,
                    ranked=_rank(row, capo),
                    level=int(40 + min(80, 75 * obs.level**0.55)),
                    info=dict(
                        pulse=round(obs.strength, 4),
                        role_margin=round(margin, 4),
                        shared=round(agree, 4),
                        peer_beats=best_peer,
                        repeat=round(float(repeat.max()), 4),
                        recovered=bool(borrowed_time or obs.strength < 0.205),
                        shape_fit=round(contexts[bi][1], 4),
                    ),
                )
            )
        if len(group) == 2:
            a, b = group
            if a["options"][0] == b["options"][0] and a["info"]["shared"] > 0.76:
                weak = min(group, key=lambda g: (g["info"]["pulse"], g["lane"] == "lead"))
                if min(a["info"]["pulse"], b["info"]["pulse"]) < 0.6:
                    weak["scores"][-1] = max(0.18, weak["scores"][-1])
                    weak["choice"] = len(weak["scores"]) - 1
                    weak["info"]["possible_bleed"] = True
        output.extend(group)
    return sorted(output, key=lambda e: (e["ms"], e["lane"]))
