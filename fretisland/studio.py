"""Offline multitrack pipeline with fixed, user-provided checkpoint names."""

import hashlib
from pathlib import Path

import numpy as np

from .audio import SR, read
from .session import start

CHECKPOINTS = {
    "mega": "mega.safetensors",
    "parts": "parts.ckpt",
    "tab": "e25.onnx",
    "notes": "kroma.safetensors",
    "beat": "final0.ckpt",
}
DIGESTS = {
    "mega": "24fbd2bd29f134f94cb2396e5f43d6b8dcbcef621ae75783275b1c9c281c6fec",
    "parts": "b3c47bca33609ca1ba0bb2d2076410bfd1eb941b051b72afc1f3e24d12b17eef",
    "tab": "3ce79d9240f2b90558ece516cb13927da7ac95dc3e865531604f785b7828ec22",
    "notes": "26919a2fa15652f3a63255ea413a64ffbbeba99efa0a2a2dab425d13f57f2de0",
    "beat": "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331",
}


def locate(folder):
    paths = {}
    for key, name in CHECKPOINTS.items():
        path = Path(folder) / name
        if not path.is_file():
            path = Path(folder) / "takes" / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[key]:
            raise ValueError(f"Missing or unexpected {name}. See docs/models.md")
        paths[key] = path
    return paths


def align(beats, downbeats, duration, meter):
    """Use the first strong bar as an anchor. Retain local timing up to missing beats."""
    points = np.unique(np.rint(np.asarray(beats) * 1000).astype(int))
    down = np.asarray(downbeats) * 1000
    if len(points) < 3:
        raise ValueError("Too few beats. Supply --bpm or use analyze with explicit beat times.")
    period = float(np.median(np.diff(points)))
    if not 200 <= period <= 2000:
        raise ValueError("Unstable beat tracking. Supply --bpm.")
    native = []
    for p in points:
        if native and p - native[-1] < period * 0.49:
            continue
        if native and p - native[-1] > period * 1.65:
            gap = p - native[-1]
            count = round(gap / period)
            native.extend(np.linspace(native[-1], p, count + 1)[1:-1].tolist())
        native.append(float(p))
    if len(native) < 2:
        raise ValueError("Too few distinct beats. Supply --bpm.")
    # Pick the most common downbeat phase for this fixed meter.
    phase = 0
    if len(down):
        hits = [int(np.argmin(abs(np.array(native) - t))) % meter for t in down]
        phase = int(np.bincount(hits).argmax())
    anchor = next(
        (i for i in range(phase, len(native), meter) if native[i] >= meter * period * 0.75), None
    )
    if anchor is not None:
        # Accommodate lead-in silence with whole measures before the anchor.
        count = max(1, round(native[anchor] / (period * meter))) * meter
        grid = np.linspace(0, native[anchor], count + 1).tolist() + native[anchor + 1 :]
    else:
        grid = [0] + [v for v in native if v >= period * 0.5]
    while grid[-1] < duration:
        grid.append(grid[-1] + period)
    return [round(t) for t in grid]


def transcribe(
    source,
    folder,
    models,
    capo=0,
    meter=4,
    bpm=None,
    device="cpu",
    *,
    refine=False,
    decoder="adaptive",
):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty output folder")
    if not 0 <= capo <= 12 or not 2 <= meter <= 6 or (bpm is not None and not 30 <= bpm <= 300):
        raise ValueError("Check capo, meter and BPM")
    weights = locate(models)
    from .split import separate

    beats = None
    if bpm is None:
        from beat_this.inference import Audio2Beats

        original = read(source)
        tracker = Audio2Beats(checkpoint_path=str(weights["beat"]), device=device)
        ticks, accents = tracker(original, SR)
        beats = align(ticks, accents, round(len(original) * 1000 / SR), meter)
        del tracker
    stems = folder / "stems"
    separate(source, stems, weights["mega"], weights["parts"], device)
    if refine:
        from .calibration import calibrate

        return calibrate(
            stems / "lead.wav",
            stems / "rhythm.wav",
            folder / "take",
            guitar=stems / "guitar.wav",
            capo=capo,
            meter=meter,
            bpm=bpm,
            beats=beats,
            automatic=bpm is None,
            decoder=decoder,
            mix=source,
            model=weights["tab"],
            onsets=weights["notes"],
            device=device,
        )
    return start(
        stems / "lead.wav",
        folder / "take",
        rhythm=stems / "rhythm.wav",
        capo=capo,
        meter=meter,
        bpm=bpm,
        beats=beats,
        model=weights["tab"],
        onsets=weights["notes"],
        device=device,
    )
