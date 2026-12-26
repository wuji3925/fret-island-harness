"""Bar-local review packets. Clip and graph share the same absolute time origin."""

from io import BytesIO

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import stft

from .audio import SR
from .fretboard import name
from .session import binding, canonical, save

GUIDE = """Review guitar transcription from this local recording. The image shows energy by pitch
(brighter = stronger, higher on the page = higher pitch). Vertical lines mark measured attacks.
Harmonics are not necessarily independent notes. MIDI is sounding pitch. Times are absolute ms.
Only return a single JSON object with exactly binding, bar and edits. Copy binding and bar.
An edit is {"id":"event identifier","pick":"one supplied choice letter"}. A is the baseline,
If A is empty, B or C can restore a locally supported missed attack. X suppresses a likely
false onset when offered. When available, calibration.loss compares resynthesized hypotheses
(lower residual is better); peer_beats are zero-based analogue beats, not ground truth.
Pick only from each event's choices and only
where editable=true. Use [] for edits if unsure. Do not invent events or advance the clock."""


def packet(folder, session, score, bar):
    token = binding(session, score, bar)
    i = (bar - 1) * score["meter"]
    left = max(0, score["beats"][i] - 180)
    right = min(score["ms"], score["beats"][min(i + score["meter"], len(score["beats"]) - 1)] + 180)
    if right - left > 16000:
        raise ValueError("Review window exceeds 16 seconds. Check beat times.")
    cases = [
        dict(
            id=e["id"],
            ms=e["ms"],
            lane=e["lane"],
            current=e["pick"],
            editable=e["uncertain"],
            choices=e["choices"],
            strength=e["ranked"],
            **({"calibration": e["calibration"]} if "calibration" in e else {}),
        )
        for e in score["events"]
        if e["bar"] == bar
    ]
    data = dict(binding=token, bar=bar, clip_ms=[left, right], events=cases)
    tracks = {}
    for lane in session["sources"]:
        tracks[lane], _ = sf.read(
            folder / (lane + ".wav"),
            start=round(left * SR / 1000),
            stop=round(right * SR / 1000),
            dtype="float32",
        )
    png = graph(tracks, data)
    buf = BytesIO()
    clip = np.mean(list(tracks.values()), axis=0)
    sf.write(
        buf, clip / max(0.01, float(abs(clip).max())) * 0.88, SR, format="WAV", subtype="PCM_16"
    )
    return data, png, buf.getvalue()


def graph(tracks, data):
    w, h = 1024, 320
    canvas = Image.new("RGB", (w, h * len(tracks) + 48), "#101f2b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    lo, hi = data["clip_ms"]
    draw.text(
        (16, 12),
        f"FRET ISLAND    /    BAR {data['bar']:02d}      {lo} - {hi} ms",
        font=ImageFont.load_default(size=18),
        fill="#e7f3ee",
    )

    def x(ms):
        return 60 + round((w - 90) * (ms - lo) / (hi - lo))

    for index, (lane, y) in enumerate(tracks.items()):
        top = 48 + index * h
        draw.text((8, top), lane.upper(), font=font, fill="#88e6d6")
        frame = min(3072, len(y))
        f, t, p = stft(y, SR, nperseg=frame, noverlap=frame - 100, nfft=8192)
        pitches = np.linspace(88, 36, 260)
        band = np.vstack(
            [np.interp(440 * 2 ** ((pitches - 69) / 12), f, row) for row in abs(p).T]
        ).T
        scaled = np.clip(1 + np.log10((band + 1e-8) / (band.max() + 1e-8)) / 2.5, 0, 1)
        if band.max() < 1e-7:
            scaled.fill(0)
        colors = np.stack([12 + 235 * scaled**2, 32 + 201 * scaled, 49 + 115 * scaled], axis=2)
        canvas.paste(Image.fromarray(colors.astype("uint8")).resize((w - 90, 260)), (60, top + 24))
        for m in range(40, 89, 8):
            yy = top + 24 + round((88 - m) * 259 / 52)
            draw.text((8, yy - 7), name(m), font=font, fill="#b4cbd3")
            draw.line((52, yy, 59, yy), fill="#89bcbf")
        last = -100
        for event in data["events"]:
            if event["lane"] != lane:
                continue
            xx = x(event["ms"])
            color = "#ffc479" if event["editable"] else "#a3c7d9"
            draw.line((xx, top + 20, xx, top + 284), fill=color)
            if xx - last > 65:
                draw.text((xx - 4, top), event["id"], font=font, fill=color)
                last = xx
        for ms in range(((lo + 249) // 250) * 250, hi, max(250, 250 * round((hi - lo) / 3000))):
            draw.text((x(ms) - 10, top + 289), str(ms), font=font, fill="#b4cbd3")
    buf = BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def write_packet(folder, session, score, bar):
    data, png, wav = packet(folder, session, score, bar)
    dest = folder / "packets" / f"{bar:04d}-{data['binding'][:10]}"
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "request.json", data)
    save(dest / "template.json", dict(binding=data["binding"], bar=bar, edits=[]))
    (dest / "prompt.txt").write_text(GUIDE + "\n" + canonical(data), encoding="utf8")
    (dest / "evidence.png").write_bytes(png)
    (dest / "clip.wav").write_bytes(wav)
    return dest
