"""Reanalyse a pair of guitar voices without reference labels or song-specific inputs."""

import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SR, read, tempo, tuning
from .joint import build_events
from .observation import observe, orient, pitch_focus
from .recurrence import neighbours, pulse_grid
from .resynthesis import listen, listen_scene, render
from .session import clock, materialize, save
from .spatial import independence, pan_views, stereo


def _same_size(data, size):
    if abs(len(data) - size) > SR * 0.020:
        raise ValueError("Guitar perspectives must be aligned within 20 ms")
    return np.pad(data[:size], (0, max(0, size - len(data))))


def _stats(views, total):
    focus = [pitch_focus(t) for t in views]
    activity = [len(t.peaks(0.22)) for t in views]
    balance = min(activity) / max(1, max(activity))
    abundance = sum(activity) / max(1, len(total.peaks()))
    return dict(focus=focus, counts=activity, balance=balance, coverage=abundance)


def choose_views(pair, guitar, cents, detector, model, *, explore=False, protect=False):
    """Use separated voices or a content-oriented stereo pair as primary evidence."""

    def record(y):
        return observe(y, cents, detector, model)

    # The independent sum is always observed, including for mono recordings.
    total = record(pair[0] + pair[1] if guitar is None else guitar.mean(axis=1))
    traces = [record(y) for y in pair]
    report = {"provided": _stats(traces, total), "selected": "provided"}
    provided = report["provided"]
    f1, f2 = provided["focus"]
    swap = f2 > f1 + 0.17 and provided["balance"] > 0.48
    if swap:
        pair = pair[::-1]
        traces = traces[::-1]
        report["selected"] = "provided_reversed"
    spread = 0.0
    reliable = False
    if protect:
        coherence = independence(pair)
        reliable = coherence["confidence"] >= 0.65 and provided["balance"] >= 0.20
        report["independence"] = coherence
        report["preserve"] = reliable
    separated = pan_views(guitar) if guitar is not None and not reliable else None
    origin = "stereo"
    if not reliable and (separated is None or (explore and separated[1]["confidence"] < 0.35)):
        # Two imperfect estimates of the same scene can provide two useful
        # perspectives even when the recording itself is mono. Equalize their
        # scales for the pan histogram; don't amplify an empty track.
        rms = np.array([np.linalg.norm(y) for y in pair], dtype=float)
        if min(rms) > 0.025 * max(rms):
            overlap = float(np.dot(*pair) / np.prod(rms))
            report["correlation"] = overlap
            if 0.18 < overlap < 0.98:
                scene = np.stack(pair, axis=1) * (rms.mean() / rms).astype("f")
                alternative = pan_views(scene)
                if alternative is not None and (
                    separated is None or alternative[1]["confidence"] > separated[1]["confidence"]
                ):
                    separated = alternative
                    origin = "estimated_pair"
    if separated is not None:
        audio, geometry = separated
        raw = [record(y) for y in audio]
        a, b = orient(*raw)
        stats = _stats([raw[a], raw[b]], total)
        stats.update(geometry)
        stats["order"] = [a, b]
        report[origin] = stats
        old_contrast = max(0.0, pitch_focus(traces[0]) - pitch_focus(traces[1]))
        contrast = stats["focus"][0] - stats["focus"][1]
        better = (
            contrast + 0.26 * stats["balance"] + 0.19 * stats["confidence"]
            > old_contrast + 0.26 * provided["balance"] + 0.065
        )
        if stats["balance"] >= 0.16 and (better or provided["balance"] < 0.36):
            traces = [raw[a], raw[b]]
            pair = [audio[a], audio[b]]
            spread = geometry["confidence"]
            report["selected"] = origin
    report["active"] = _stats(traces, total)
    active = report["active"]
    has_lead = active["counts"][0] / max(1, len(total.peaks(0.22)))
    partial = float(np.clip(1 - has_lead * 1.45, 0, 1))
    # No phantom second guitar when one of the user-provided stems is silent.
    fallback = partial if min(active["counts"]) > 0 and guitar is not None else 0.0
    report["rescue_weight"] = fallback
    return pair, traces, total, spread, fallback, report


def _stage(events):
    return [
        {"lane": e["lane"], "ms": e["ms"], "midi": list(e["options"][e["choice"]])}
        for e in events
        if e["options"][e["choice"]]
    ]


def finalize(events, beats, meter, duration):
    """Map the winning hypothesis to A, including A=[] on a potential addition."""
    result = []
    for j, e in enumerate(events):
        selected = e["choice"]
        choices = {"A": list(e["options"][selected])}
        keys = {"A": selected}
        for k, option in enumerate(e["options"]):
            if k == selected or not option or len(choices) >= 3:
                continue
            letter = "ABC"[len(choices)]
            choices[letter] = list(option)
            keys[letter] = k
        if choices["A"]:
            choices["X"] = []
            keys["X"] = len(e["options"]) - 1
        info = e["info"]
        info["loss"] = {k: round(float(e["errors"][v]), 4) for k, v in keys.items()}
        info["prior"] = {k: round(float(e["scores"][v]), 4) for k, v in keys.items()}
        info["before_listen"] = list(e["options"][e["before"]])
        info["listening_change"] = selected != e["before"]
        info["pending_add"] = not choices["A"]
        bar = int(np.searchsorted(beats, e["ms"], side="right") - 1) // meter + 1
        stable = (
            len(choices) == 2
            and choices["A"]
            and info["role_margin"] > 0.42
            and not info["listening_change"]
            and not info["recovered"]
        )
        result.append(
            dict(
                id=f"e{j + 1:05d}",
                lane=e["lane"],
                ms=e["ms"],
                bar=bar,
                choices=choices,
                pick="A",
                ranked=e["ranked"],
                level=e["level"],
                uncertain=not stable,
                calibration=info,
                duration=min(duration - e["ms"], 500),
            )
        )
    # Reserve physical time for every choice, including attacks added later by a reviewer.
    ends = {}
    for e in reversed(result):
        e["duration"] = min(e["duration"], ends.get(e["lane"], duration) - e["ms"])
        ends[e["lane"]] = e["ms"]
    return result


def calibrate(
    lead,
    rhythm,
    dest,
    *,
    guitar=None,
    beats=None,
    bpm=None,
    meter=4,
    capo=0,
    automatic=False,
    model=None,
    onsets=None,
    device="cpu",
    decoder="strings",
    mix=None,
):
    """A new take. Callers never pass an earlier transcription or a score."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose an empty output folder")
    if not 0 <= capo <= 12 or not 2 <= meter <= 6:
        raise ValueError("Invalid capo or meter")
    if not rhythm:
        raise ValueError("Refinement requires two guitar views. Use --rhythm or studio.")
    decoders = ("intervals", "timbre", "context", "strings", "adaptive", "phrases", "local")
    if decoder not in decoders:
        raise ValueError("Choose a decoder from " + ", ".join(decoders))
    adaptive = decoder in ("adaptive", "strings", "context", "timbre", "intervals")
    protect = decoder in ("timbre", "intervals")
    pair = [read(lead), read(rhythm)]
    size = max(map(len, pair))
    pair = [_same_size(y, size) for y in pair]
    duration = round(size * 1000 / SR)
    g = stereo(guitar) if guitar else None
    if g is not None:
        g = np.stack([_same_size(y, size) for y in g.T], axis=1)
    cents = tuning(pair[0] + pair[1])
    detector = None
    if onsets is not None:
        from .onsets import Notes

        detector = Notes(onsets, device)
    pair, voices, total, spatial, fallback, selection = choose_views(
        pair, g, cents, detector, model, explore=adaptive, protect=protect
    )
    if beats is None and bpm is None:
        bpm = tempo(total.peaks() / 1000)
        automatic = True
    original = clock(duration, 120 if bpm is None else bpm, meter, beats)
    beats = pulse_grid(original, total.pulse, duration) if automatic else original
    beats = clock(duration, 120, meter, beats)
    bpm = round(60000 / float(np.median(np.diff(beats))), 2)
    profiles = total.pitch * total.level[:, None]
    links = neighbours(beats, profiles, meter)
    structured = None
    if decoder == "phrases" or adaptive:
        from .phrases import decode

        structured = decode(
            g if g is not None else np.stack(pair, axis=1),
            voices,
            total,
            beats,
            duration,
            meter,
            capo,
            cents,
            read(mix) if mix else None,
            parts=pair if adaptive else None,
            contact=protect or decoder in ("strings", "context"),
            contextual=protect or decoder == "context",
            timbre=protect,
            intervals=decoder == "intervals",
            known_separation=selection["independence"]["confidence"]
            if selection.get("preserve")
            else 0.0,
        )
    if structured is None:
        bare = [[] for _ in beats[:-1]]
        first = build_events(voices, total, beats, bare, duration, capo, spatial, fallback)
        events = build_events(voices, total, beats, links, duration, capo, spatial, fallback)
        selection["decoder"] = "local"
    else:
        first, events, description = structured
        selection["decoder"] = decoder
        selection["groove"] = description
    stages = {"joint": _stage(first), "recurring": _stage(events)}
    for e in events:
        e["before"] = e["choice"]
    lanes = ["lead", "rhythm"]
    if structured is None:
        history = {
            lane: listen([e for e in events if e["lane"] == lane], y, cents)
            for lane, y in zip(lanes, pair, strict=True)
        }
    else:
        history = {
            "joint": listen_scene(
                events,
                g if g is not None else np.stack(pair, axis=1),
                cents,
                exact=adaptive,
            )
        }
    stages["rendered"] = _stage(events)
    result = finalize(events, beats, meter, duration)
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    for lane, y in zip(lanes, pair, strict=True):
        file = dest / (lane + ".wav")
        sf.write(file, y, SR, subtype="FLOAT")
        sources[lane] = hashlib.sha256(file.read_bytes()).hexdigest()
    session = dict(
        version=1,
        sources=sources,
        ms=duration,
        capo=capo,
        beats=beats,
        meter=meter,
        bpm=bpm,
        cents=dict.fromkeys(lanes, cents),
        events=result,
        detector="joint+recurrence+resynthesis+"
        + selection["decoder"]
        + ("+kroma" if detector else "")
        + ("+guitab" if model else ""),
    )
    score = materialize(session, [])
    save(dest / "session.json", session)
    save(
        dest / "calibration.json",
        dict(
            views=selection,
            clock=dict(before=original, after=beats),
            comparison=history,
            links=links,
            stages=stages,
        ),
    )
    sf.write(dest / "resynthesis.wav", render(score), SR, subtype="PCM_16")
    return score
