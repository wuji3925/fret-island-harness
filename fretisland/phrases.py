"""Decode a shared guitar scene with a flexible pulse model and separate player states."""

import numpy as np

from .joint import _melodies, _rank, _strums
from .observation import clip, scale
from .partials import extract
from .pulses import aligned_peak, cross_activity, subdivision_report
from .texture import (
    accompaniment,
    brush_scores,
    corresponding,
    melody_profile,
    stroke_times,
    transfer,
)


def _emit(time, lane, options, margin, strength, role, attributes, repeat, similar, source):
    if not options or margin < -0.17:
        return None
    candidates = sorted(options, key=lambda v: (-v[1], v[0]))[:3]
    choices = [m for m, s in candidates] + [()]
    priors = [float(s - candidates[0][1]) for m, s in candidates] + [-float(margin)]
    info = dict(
        pulse=round(float(role), 4),
        role_margin=round(float(margin), 4),
        peer_beats=similar,
        repeat=round(float(repeat.max()), 4),
        recovered=bool(source.strength < 0.205),
        **attributes,
    )
    return dict(
        ms=int(time),
        lane=lane,
        options=choices,
        scores=priors,
        choice=0 if margin >= 0 else len(choices) - 1,
        ranked=strength,
        level=int(40 + 75 * source.level**0.55),
        info=info,
    )


def _voice_options(row, start, capo, ambiguity):
    options = _melodies(row, start, capo)
    # Simultaneous energy on a mixed channel is weak evidence for lead double stops.
    return [
        (option, score - (0.32 * ambiguity if len(option) > 1 else 0)) for option, score in options
    ]


def _brush_options(row, start, context, capo, bass, ambiguity):
    options = _strums(row, start, context, capo)
    group, fit = context
    if fit < 0.49 or len(group) < 4:
        return options
    grades = dict(options)
    if not grades:
        return []
    # Only complete the grip if a local pitch pair confirms it.
    idx = np.asarray(group) - 40
    scaled = scale(row)
    if (scaled[idx] > 0.18).sum() < 2:
        return options
    full = float(bass)
    complete = clip((fit - 0.42) / 0.34)
    # On a well-supported grip, a missing upper string is more plausible than
    # an unrelated bass finger. Require evidence before invoking this prior.
    for option in grades:
        common = len(set(option) & set(group))
        grades[option] -= complete * (
            0.045 * (len(option) - common) + 0.09 * (option[-1] != group[-1])
        )
    norm = np.linalg.norm(row) + 1e-7
    for width in sorted({3, 4, len(group)}):
        chord = group[-width:]
        pos = idx[-width:]
        cosine = row[pos].sum() / (norm * np.sqrt(width))
        fit_bonus = 0.26 * complete
        target = 3 + (len(group) - 3) * full
        size_cost = 0.19 * abs(target - width) / max(1, len(group) - 3)
        val = 0.62 * cosine + 0.17 * start[pos].mean() + fit_bonus + 0.16 * ambiguity - size_cost
        grades[chord] = max(val, grades.get(chord, -1) - size_cost * 0.8)
    return list(grades.items())


def _profiles(voices, total, cells):
    records = [[aligned_peak(track, c) for c in cells] for track in [*voices, total]]

    def rows(key):
        return np.stack([np.array([getattr(r, key) for r in side]) for side in records])

    levels = rows("evidence")
    attacks = rows("onset")
    weights = np.array([0.23, 0.23, 0.54])
    profiles = weights @ levels.reshape(3, -1)
    onsets = weights @ attacks.reshape(3, -1)
    return (
        records,
        levels,
        attacks,
        profiles.reshape(len(cells), -1),
        onsets.reshape(len(cells), -1),
    )


def decode(
    audio,
    voices,
    total,
    beats,
    duration,
    meter,
    capo,
    cents,
    bass_source=None,
    parts=None,
    contact=False,
    contextual=False,
    timbre=False,
    intervals=False,
    known_separation=0.0,
):
    """Return None rather than forcing a beat model on free or independent parts."""
    if (timbre and not contextual) or (contextual and not contact):
        raise ValueError("Timbre requires context, and context requires string evidence")
    if intervals and not timbre:
        raise ValueError("Interval decoding requires timbre-aware stem protection")
    groove, cells, data = subdivision_report(audio, beats, duration)
    if groove is None:
        return None
    overlap = min(cross_activity(*voices), cross_activity(*reversed(voices)))
    if parts is None and overlap < 0.48:
        return None
    if parts is not None and any(len(v.peaks(0.22)) < 6 for v in voices):
        return None
    div, phase, regularity = groove
    records, levels, attacks, combined, onsets = _profiles(voices, total, cells)
    shared = np.sum(levels[0] * levels[1], axis=1) / (
        np.linalg.norm(levels[0], axis=1) * np.linalg.norm(levels[1], axis=1) + 1e-6
    )
    if np.median(shared) < 0.48 and parts is None:
        return None
    ambiguity = float(clip(np.median(shared) * 1.15))
    components = extract(audio, cells, beats, cents, bass_source)
    reliable = None
    if contact and parts is None:
        raise ValueError("String analysis requires two listening perspectives")
    if parts is not None:
        reliable = np.max([[s.strength for s in view] for view in records], axis=0) > 0.18
    strokes, active = brush_scores(cells, components, onsets, combined, reliable)
    separation = 0.0
    detector = None
    chord_signal = (
        0.32 * levels[1]
        + 0.27 * combined
        + 0.12 * components.tone
        + 0.14 * components.fresh
        + 0.15 * attacks[1]
    )
    melody = scale(0.5 * combined + 0.5 * levels[0])
    new = scale(0.5 * onsets + 0.5 * attacks[0])
    if parts is not None:
        from .overtones import resolve
        from .tone_roles import classify as pitch_roles
        from .tone_roles import personalize
        from .transients import classify

        separation, lead, brush, spectra = resolve(
            parts, audio, records, cells, cents, shared, overlap, known_separation
        )
        harmonic_lead = lead
        if separation < 0.90:
            detector = classify(cells, data, (lead + brush) / 2, diverse=contact)
            strokes = 0.38 * strokes + 0.62 * detector[0]
            lead_role, brush_role = pitch_roles(audio, cells, cents, spectra, diverse=contact)
            lead_role, brush_role = personalize(
                components, lead_role, brush_role, strokes, active, levels, attacks
            )
        # Interpolate continuously. With informative stems, grant each
        # instrument its own attack clock and timbral fingerprint.
        chord_signal = (1 - separation) * (0.70 * chord_signal + 0.30 * brush) + separation * (
            0.20 * levels[1] + 0.10 * attacks[1] + 0.70 * brush
        )
        melody = (1 - separation) * (0.70 * melody + 0.30 * lead) + separation * (
            0.18 * levels[0] + 0.82 * lead
        )
        new = (1 - separation) * new + separation * (0.15 * attacks[0] + 0.85 * lead)
        if detector is not None:
            alpha = 0.55 * (1 - separation)
            chord_signal = (1 - alpha) * chord_signal + alpha * brush_role
            melody = (1 - alpha) * melody + alpha * lead_role
            new = (1 - alpha) * new + alpha * lead_role
        measured = np.array([s.strength for s in records[1]])
        strokes = (1 - separation) * strokes + separation * clip(measured * 1.13)
    amount = 0.0
    if contextual and contact:
        from .context import infer, options

        # Give individual tracks more weight when their attacks are independent,
        # while retaining timing and chord evidence from the joint scene.
        amount = 0.95 * (1 - 0.50 * separation)
        if timbre:
            amount = 0.95 * (1 - 0.68 * separation)
        if intervals:
            from .intervals import INTERVAL_WEIGHT
            from .intervals import infer as related

            timbre_weight = (1 - INTERVAL_WEIGHT) * 0.5
            lead_cond, strum_prob, strikes = related(audio, cells, data, cents, spectra)
        else:
            timbre_weight = 1.0 if timbre else 0.0
            lead_cond, strum_prob, strikes = infer(
                audio, cells, data, cents, spectra, blend=timbre_weight
            )
        conditional = clip(strum_prob / np.maximum(strikes[:, 1:2], 0.34))
        strokes = (1 - amount) * strokes + amount * strikes[:, 1]
        amount_shape = 0.66 * amount
        chord_signal = (1 - amount_shape) * chord_signal + amount_shape * np.sqrt(strum_prob)
    shapes = accompaniment(chord_signal, components.bass, strokes, cells, beats, capo)
    contacts = None
    if contact:
        from .contact import probabilities, revise
        from .overtones import comb

        if spectra is None:
            times = np.array([c.time for c in cells])
            width = int(np.clip(np.median(np.diff(times)) * 0.76, 95, 182))
            spectra = comb(audio, times, width, cents)
        contacts = probabilities([s for s, _ in shapes], spectra, cells)
    peers = corresponding(cells, components.shape + combined, beats, div, meter)
    empty = [[] for _ in cells]
    local, _ = melody_profile(components, melody, new, shapes, strokes, active, empty)
    moving, repeated = melody_profile(components, melody, new, shapes, strokes, active, peers)
    head = np.array([c.phase for c in cells])
    bottom = np.array(
        [
            np.mean([row[m - 40] for m in shape[: max(1, len(shape) - 3)]])
            for row, (shape, _) in zip(chord_signal, shapes, strict=True)
        ]
    )
    low = np.array([c.flux[0] for c in cells])
    bass_energy = 0.56 * bottom + 0.44 * clip(low / max(1e-6, np.percentile(low, 85)))
    # Infer whether any phase consistently carries lighter or heavier sweeps.
    phase_bias = np.zeros(len(cells))
    for k in range(div):
        reliable = (head == k) & active & (strokes > 0.44)
        if reliable.sum() >= 4:
            phase_bias[head == k] = np.median(bass_energy[reliable]) - np.median(
                bass_energy[active]
            )
    bass = clip(0.78 + (bass_energy - 0.44) * 1.75 + phase_bias * 3.8)
    if detector is not None:
        fill = detector[2] / np.maximum(0.30, detector[0])
        bass = clip(0.70 * bass + 0.30 * fill)
    harmonic = transfer(chord_signal, peers)
    timing = transfer(strokes, peers)
    passages = []
    for consensus in (False, True):
        output = []
        lead = moving if consensus else local
        for j, c in enumerate(cells):
            if not active[j]:
                continue
            a, b, x = (r[j] for r in records)
            related = [cells[p].beat for p, _ in peers[j]] if consensus else []
            near = repeated[j] if consensus else np.zeros(47)
            strength = max(x.strength, 0.8 * a.strength)
            strike = 0.70 * strength + 0.16 * components.fresh[j].max() + 0.14 * new[j].max()
            strike = (1 - separation) * strike + separation * a.strength
            if detector is not None:
                strike *= 1 - 0.62 * (1 - separation) * (1 - detector[1, j])
            attack_margin = strike - 0.45 + 0.09 * near.max()
            if detector is not None:
                blend = (1 - separation) * 0.84 * strokes[j]
                prior = 1.15 * (detector[1, j] - 0.50) + 0.30 * (strike - 0.68)
                attack_margin = (1 - blend) * attack_margin + blend * prior
            fit = shapes[j][1]
            attrs = dict(
                cell=j,
                shared=round(float(shared[j]), 4),
                shape_fit=round(fit, 4),
                phase=c.phase,
                division=div,
                brush=round(float(strokes[j]), 4),
            )
            if detector is not None:
                attrs["transient_scores"] = {
                    name: round(float(value), 4)
                    for name, value in zip(("brush", "lead", "full"), detector[:, j], strict=True)
                }
            lrow = (1 - 0.82 * separation) * lead[j] + 0.82 * separation * melody[j]
            if detector is not None:
                pick = 0.18 + 0.42 * (1 - strokes[j])
                profile = (1 - pick) * lead_role[j] + pick * harmonic_lead[j]
                lrow = (1 - alpha * 1.30) * lrow + alpha * 1.30 * profile
            if amount > 0:
                activity = float(strikes[j, 0])
                influence = amount * (1 - 0.75 * separation) if timbre else amount
                lrow = (1 - influence) * lrow + influence * np.sqrt(lead_cond[j])
                if consensus:
                    lrow += 0.12 * influence * near * clip(lrow / 0.24)
                attack_margin = (1 - influence) * attack_margin + influence * (activity - 0.47)
                attrs["context_attack"] = round(activity, 4)
            lead_choices = _voice_options(lrow, new[j], capo, max(ambiguity, separation))
            onset = a.time if a.strength >= 0.33 else x.time
            onset = np.clip(onset, c.start, c.stop)
            note = _emit(
                onset,
                "lead",
                lead_choices,
                attack_margin,
                _rank(lrow, capo),
                strike,
                attrs,
                near,
                related,
                a,
            )
            if note:
                output.append(note)
            repeats = harmonic[j] if consensus else np.zeros(47)
            cue = strokes[j]
            # Neighbours can strengthen a weak local cue; they cannot create an attack.
            margin = (cue - 0.57) * 1.30 + (0.13 * (timing[j] - 0.5) if consensus else 0.0)
            weight = clip(0.5 * cue + 0.5 * b.strength)
            rrow = chord_signal[j] + 0.17 * repeats * clip(chord_signal[j] / 0.25)
            start = 0.65 * attacks[1, j] + 0.35 * onsets[j]
            chord_options = _brush_options(rrow, start, shapes[j], capo, bass[j], ambiguity)
            if contacts is not None:
                chord_options = revise(chord_options, shapes[j], contacts[j], start, rrow)
                attrs["grip"] = list(shapes[j][0])
                attrs["string_support"] = np.round(contacts[j], 4).tolist()
            if amount > 0:
                chord_options = options(chord_options, conditional[j], capo, amount)
                margin += amount * 0.10
                attrs["context_attack"] = round(float(strikes[j, 1]), 4)
                attrs["context_strings"] = _rank(strum_prob[j], capo)
            strum = _emit(
                int(np.clip(b.time, c.start, c.stop))
                if separation > 0.50 and b.strength > 0.32
                else stroke_times(data, c),
                "rhythm",
                chord_options,
                margin,
                _rank(rrow, capo),
                weight,
                attrs,
                repeats,
                related,
                b,
            )
            if strum:
                output.append(strum)
        passages.append(sorted(output, key=lambda e: (e["ms"], e["lane"])))
    report = dict(
        division=div,
        phase=phase,
        regularity=regularity,
        overlap=overlap,
        similarity=float(np.median(shared)),
        cells=len(cells),
        separation=float(separation),
    )
    if contextual:
        report["context_weight"] = float(amount)
        if timbre:
            report["timbre_weight"] = float(timbre_weight)
        if intervals:
            report["interval_weight"] = INTERVAL_WEIGHT
    return passages[0], passages[1], report
