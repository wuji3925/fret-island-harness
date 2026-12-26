"""Lossless event JSON, performance MIDI, FretIsland score bridge and standalone review."""

import base64
import io
from importlib.resources import files

import mido
import numpy as np
import soundfile as sf

from .audio import SR
from .fretboard import chord
from .session import bindings, canonical, digest, load, save


def midi_file(score):
    grid = score["beats"]
    resolution = 960

    def tick(ms):
        return round(float(np.interp(ms, grid, np.arange(len(grid)))) * resolution)

    result = mido.MidiFile(ticks_per_beat=resolution)
    clock = result.add_track("Performance")
    clock.append(mido.MetaMessage("time_signature", numerator=score["meter"], denominator=4))
    prior = None
    last = 0
    for j, (a, b) in enumerate(zip(grid, grid[1:], strict=False)):
        if b - a != prior:
            prior = b - a
            clock.append(
                mido.MetaMessage("set_tempo", tempo=prior * 1000, time=(j - last) * resolution)
            )
            last = j
    for lane in score["sources"]:
        track = result.add_track(lane)
        events = []
        channels = range(6) if lane == "lead" else (6, 7, 8, 10, 11, 12)
        for channel in channels:
            track.append(mido.Message("program_change", channel=channel, program=25))
        for e in score["events"]:
            if e["lane"] != lane:
                continue
            start = tick(e["ms"])
            end = max(start + 1, tick(e["ms"] + e["duration"]))
            for pitch, (string, _) in zip(e["midi"], e["tab"], strict=False):
                events.append((start, 1, pitch, e["level"], string))
                events.append((end, 0, pitch, 0, string))
        last = 0
        for when, on, pitch, vel, s in sorted(events):
            track.append(
                mido.Message(
                    "note_on" if on else "note_off",
                    note=pitch,
                    velocity=vel,
                    channel=channels[s - 1],
                    time=when - last,
                )
            )
            last = when
    return result


def bars(score):
    beats = score["beats"]
    meter = score["meter"]
    for i in range(0, len(beats) - 1, meter):
        if beats[i] >= score["ms"]:
            break
        yield beats[i : i + meter + 1]


def island(score, wave):
    """Assign increasing slots by dynamic programming; never erase a collision."""
    measures = []
    for number, grid in enumerate(bars(score), 1):
        beats = len(grid) - 1
        div = 8 if beats <= 4 else 4
        slots = beats * div
        timestamps = np.interp(np.arange(slots) / div, np.arange(beats + 1), grid)
        take = dict(
            div=div,
            soft=0,
            voicing={},
            double={},
            check=[0, 0],
            start=grid[0] / 1000,
            end=min(score["ms"], grid[-1]) / 1000,
        )
        for key in ["lead", "rhythm", "pick", "level", "duration", "hold", "spread"]:
            take[key] = [0] * slots
        strokes = ["."] * slots
        bar = dict(t=[x / 1000 for x in grid], n=[None] * slots, r=0, c=["–"] * beats, take=take)
        if beats != score["meter"]:
            bar["signature"] = beats
        for lane in score["sources"]:
            es = [
                e for e in score["events"] if e["midi"] and e["bar"] == number and e["lane"] == lane
            ]
            if len(es) > slots:
                raise ValueError(f"Bar {number} has more attacks than FretIsland slots")
            last = np.zeros(slots)
            links = []
            for event in es:
                cost = (timestamps - event["ms"]) ** 2
                if links:
                    ids = np.array([last[:k].argmin() if k else 0 for k in range(slots)])
                    cost += last[ids]
                    cost[0] = np.inf
                else:
                    ids = np.zeros(slots, int)
                links.append(ids)
                last = cost
            idx = int(last.argmin())
            for e, link in zip(reversed(es), reversed(links), strict=False):
                lead = lane == "lead"
                take[lane][idx] = round(e["ms"] - timestamps[idx])
                take["pick" if lead else "level"][idx] = e["level"]
                take["duration" if lead else "hold"][idx] = e["duration"]
                if e["uncertain"]:
                    take["check"][0 if lead else 1] |= 1 << idx
                if lead:
                    bar["n"][idx] = e["tab"][-1]
                    if len(e["tab"]) > 1:
                        take["double"][str(idx)] = e["tab"][:-1]
                else:
                    bar["r"] |= 1 << idx
                    strokes[idx] = "P" if len(e["tab"]) == 1 else "D"
                    take["voicing"][str(idx)] = e["tab"]
                label = chord([m - score["capo"] for m in e["midi"]])
                if label != "–":
                    bar["c"][idx // div] = label
                idx = int(link[idx])
        take["strokes"] = "".join(strokes)
        measures.append(bar)
    return dict(
        id=digest(score["sources"])[:14],
        bpm=score["bpm"],
        meter=score["meter"],
        measured=True,
        key="–",
        capo=score["capo"],
        tone="Coast",
        pre=[],
        wave=wave,
        shapes={},
        sections=[[0, "Take"]],
        bars=measures,
    )


def export(folder, score, audio_folder=None):
    save(folder / "score.json", score)
    if score["detector"].startswith("joint+"):
        from .resynthesis import render

        sf.write(folder / "resynthesis.wav", render(score), SR, subtype="PCM_16")
    midi_file(score).save(str(folder / "take.mid"))
    mix = np.mean(
        [
            sf.read((audio_folder or folder) / (lane + ".wav"), dtype="float32")[0]
            for lane in score["sources"]
        ],
        axis=0,
    )
    mix = mix / max(0.01, float(abs(mix).max())) * 0.92
    wave = [round(float(abs(a).max()), 3) for a in np.array_split(mix, min(900, len(mix)))]
    audio = io.BytesIO()
    sf.write(audio, mix, SR, format="WAV", subtype="PCM_16")
    html = files("fretisland").joinpath("review.html").read_text(encoding="utf8")
    tokens = {}
    if audio_folder is None and (folder / "session.json").is_file():
        tokens = bindings(load(folder / "session.json"), score)
    from .triage import rank_bars

    queue = [r["focus"]["id"] for r in rank_bars(score)]
    data = dict(score=score, wave=wave, bars=list(bars(score)), bindings=tokens, queue=queue)
    html = html.replace("__SESSION__", canonical(data).replace("<", "\\u003c"))
    html = html.replace("__WAV__", base64.b64encode(audio.getvalue()).decode("ascii"))
    (folder / "review.html").write_text(html, encoding="utf8")
    try:
        bridge = island(score, wave)
    except ValueError as exc:
        (folder / "island.json").unlink(missing_ok=True)
        return str(exc)
    save(folder / "island.json", bridge)
    return None
