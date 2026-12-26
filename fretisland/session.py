"""Immutable observations and replayable decisions. No model-supplied paths or notes."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SR, analyze, read
from .fretboard import OPEN, assign, positions


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    temp.replace(path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def clock(duration, bpm, meter, beats=None):
    if not 2 <= meter <= 6 or not 30 <= bpm <= 300:
        raise ValueError("Meter must be 2..6, BPM 30..300")
    if beats is None:
        beats = [round(i * 60000 / bpm) for i in range(1 + int(np.ceil(duration * bpm / 60000)))]
    if (
        not isinstance(beats, list)
        or len(beats) < 2
        or beats[0] != 0
        or any(type(i) is not int for i in beats)
        or any(not 100 <= b - a <= 4000 for a, b in zip(beats, beats[1:], strict=False))
        or beats[-1] < duration
    ):
        raise ValueError(
            "Beat boundaries must run from 0 through the audio end in 100–4000 ms steps"
        )
    return beats


def start(
    source,
    dest,
    *,
    rhythm=None,
    capo=0,
    bpm=None,
    meter=4,
    beats=None,
    mono=False,
    model=None,
    onsets=None,
    device="cpu",
):
    if not 0 <= capo <= 12:
        raise ValueError("Capo must be 0..12")
    if bpm is not None and not 30 <= bpm <= 300:
        raise ValueError("BPM must be 30..300")
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose an empty output folder to preserve earlier reviews")
    audio = {"lead": read(source)}
    if rhythm:
        audio["rhythm"] = read(rhythm)
        if abs(len(audio["lead"]) - len(audio["rhythm"])) > SR * 0.02:
            raise ValueError("Stems must start together and have matching durations (20 ms)")
    size = max(map(len, audio.values()))
    duration = round(size * 1000 / SR)
    events, detune = [], {}
    detector = None
    if onsets:
        from .onsets import Notes

        detector = Notes(onsets, device)
    for lane, y in audio.items():
        found, detune[lane], estimate = analyze(
            y, lane, capo, 1 if mono and lane == "lead" else 6, model, detector
        )
        events.extend(found)
    bpm = bpm if bpm is not None else estimate
    grid = clock(duration, bpm, meter, beats)
    if beats is not None:
        bpm = round(60000 / float(np.median(np.diff(grid))), 2)
    for i, e in enumerate(sorted(events, key=lambda r: (r["ms"], r["lane"]))):
        e["id"] = f"e{i + 1:05d}"
        e["duration"] = min(e["duration"], duration - e["ms"])
        e["bar"] = (int(np.searchsorted(grid, e["ms"], side="right")) - 1) // meter + 1
    events.sort(key=lambda r: r["ms"])
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    for lane, y in audio.items():
        # Store only local, tag-free listening copies; no original names.
        fn = dest / (lane + ".wav")
        sf.write(fn, np.pad(y, (0, size - len(y))), SR, subtype="FLOAT")
        sources[lane] = hashlib.sha256(fn.read_bytes()).hexdigest()
    observations = dict(
        version=1,
        sources=sources,
        ms=duration,
        capo=capo,
        beats=grid,
        meter=meter,
        bpm=bpm,
        cents=detune,
        events=events,
        detector="spectral" + ("+guitab" if model else "") + ("+kroma" if onsets else ""),
    )
    save(dest / "session.json", observations)
    return materialize(observations, [])


def materialize(session, history):
    result = deepcopy(session)
    index = {e["id"]: e for e in result["events"]}
    for patch in history:
        for edit in patch["edits"]:
            target = index[edit["id"]]
            target["pick"] = edit["pick"]
            target["reviewed"] = True
            target["revision"] = target.get("revision", 0) + 1
    for event in result["events"]:
        event["midi"] = event["choices"][event["pick"]]
        event["tab"] = []
    assign(result["events"], session["capo"])
    validate(result)
    return result


def validate(score):
    last = {}
    for e in score["events"]:
        if not (0 <= e["ms"] < e["ms"] + e["duration"] <= score["ms"]):
            raise ValueError("Attack or release outside audio")
        if not e["midi"] and not e["tab"]:
            continue
        if tuple(map(tuple, e["tab"])) not in positions(tuple(e["midi"]), score["capo"]):
            raise ValueError("Unplayable fingering")
        for (s, f), pitch in zip(e["tab"], e["midi"], strict=False):
            key = e["lane"], s
            if e["ms"] < last.get(key, 0) or OPEN[s - 1] + f + score["capo"] != pitch:
                raise ValueError("String collision or pitch mismatch")
            last[key] = e["ms"] + e["duration"]


def state(folder):
    folder = Path(folder)
    session = load(folder / "session.json")
    if session["version"] != 1 or set(session["sources"]) not in ({"lead"}, {"lead", "rhythm"}):
        raise ValueError("Unsupported recording")
    for lane, expected in session["sources"].items():
        if hashlib.sha256((folder / (lane + ".wav")).read_bytes()).hexdigest() != expected:
            raise ValueError("Listening copy changed. Analyze again in a fresh folder.")
    history = load(folder / "history.json") if (folder / "history.json").exists() else []
    return session, history, materialize(session, history)


def binding(session, score, bar):
    rows = [e for e in score["events"] if e["bar"] == bar]
    if not rows:
        raise ValueError("No attacks in that bar")
    # Scope the revision to this bar so disjoint responses can be merged in any order.
    return _bar_digest(digest(session), bar, rows)


def _bar_digest(token, bar, rows):
    return digest([token, bar, [(e["id"], e["pick"], e.get("revision", 0)) for e in rows]])


def bindings(session, score):
    """Generate the same revision tokens as binding(), hashing a long take only once."""
    token = digest(session)
    grouped = {}
    for event in score["events"]:
        grouped.setdefault(event["bar"], []).append(event)
    return {str(bar): _bar_digest(token, bar, rows) for bar, rows in grouped.items()}


def accept(session, history, patch):
    """Validate the entire response in memory. Invalid edits never partially apply."""
    score = materialize(session, history)
    check_patch(score, bindings(session, score), patch)
    return materialize(session, history + [patch])


def check_patch(score, tokens, patch):
    """Validate one proposal against one fixed take, also usable in a blind vote."""
    if type(patch) is not dict or set(patch) != {"binding", "bar", "edits"}:
        raise ValueError("Expected exactly binding, bar and edits")
    bar = patch["bar"]
    if type(bar) is not int or str(bar) not in tokens or patch["binding"] != tokens[str(bar)]:
        raise ValueError("Stale or unrelated review")
    allowed = {e["id"]: e["choices"] for e in score["events"] if e["bar"] == bar and e["uncertain"]}
    edits = patch["edits"]
    if type(edits) is not list or len(edits) > len(allowed):
        raise ValueError("Invalid edit list")
    seen = set()
    for edit in edits:
        if (
            type(edit) is not dict
            or set(edit) != {"id", "pick"}
            or not all(type(x) is str for x in edit.values())
        ):
            raise ValueError("Each decision needs an id and a pick")
        key = edit["id"]
        if key in seen or edit["pick"] not in allowed.get(key, {}):
            raise ValueError("Unknown, repeated, locked or out-of-bar decision")
        seen.add(key)
