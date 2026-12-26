"""Position-controlled multimodal choices. The reviewer cannot supply note values."""

import math

from PIL import ImageDraw


def focus(image, packet, event):
    """Same local pitch window and pointer on every trial."""
    lo, hi = packet["clip_ms"]
    x = 60 + round(934 * (event["ms"] - lo) / (hi - lo))
    y = 48 if event["lane"] == "lead" else 368
    r = round(934 * 700 / (hi - lo))
    picture = image.crop((x - r, y + 20, x + r, y + 284))
    draw = ImageDraw.Draw(picture)
    draw.polygon([(r - 9, 0), (r + 9, 0), (r, 13)], fill="#ff4836")
    draw.polygon([(r - 9, 263), (r + 9, 263), (r, 250)], fill="#ff4836")
    return picture


def question(event, audio=False, trial=0):
    """trial 0 keeps the original labels; trials 1 and 2 have no common positions."""
    if trial not in (0, 1, 2):
        raise ValueError("Unsupported trial")
    choices = event["choices"]
    keys = list(choices)
    if not 2 <= len(keys) <= 4:
        raise ValueError("Need two to four alternatives")
    if trial == 2:
        shift = len(keys) // 2
        keys = keys[shift:] + keys[:shift]
    mapping = dict(zip("ABCD"[: len(keys)], keys, strict=True)) if trial else {k: k for k in keys}
    values = " ".join(f"{m}:{w:.2f}" for m, w in event["strength"][:7])
    prompt = (
        "Review a guitar attack. The red pointers mark the target time on the spectrogram. "
        "Pitch rises from MIDI 36 at bottom to 88 at top. Distinguish new notes from continuing harmonics. "
        + ("Listen for the attack at 0.70 seconds in the audio. " if audio else "")
        + f"Track: {event['lane']}. MIDI pitch:strength {values}. "
    )
    hint = event.get("calibration") if trial else None
    if hint:
        prompt += (
            f"Local attack strength {hint['pulse']:.2f}. Agreement of the two tracks "
            f"{hint['shared']:.2f} (possible bleed). Evidence from similar beats "
            f"{hint['repeat']:.2f}. A lower resynthesis error means a closer spectral fit. "
        )
    options = []
    for label, key in mapping.items():
        value = ",".join(str(m) for m in choices[key]) if choices[key] else "no new attack"
        suffix = f" (error {hint['loss'][key]:.2f})" if hint else ""
        options.append(f"{label}={value}{suffix}")
    prompt += "Which set of notes starts here? " + " ".join(options)
    prompt += ". ?=unsure. Answer only one letter or ?."
    return prompt, mapping


def decision(distribution, mapping, threshold=0.20):
    """Translate model labels back to actual proposals; retain the evidence for auditing."""
    if set(distribution) != set(mapping) | {"?"} or not 0 <= threshold <= 1:
        raise ValueError("Expected every trial label plus abstention")
    if (
        not all(math.isfinite(x) and 0 <= x <= 1 for x in distribution.values())
        or abs(sum(distribution.values()) - 1) > 1e-4
    ):
        raise ValueError("Expected normalized scores")
    ordered = sorted(distribution, key=distribution.get, reverse=True)
    margin = distribution[ordered[0]] - distribution[ordered[1]]
    pick = mapping.get(ordered[0], "?")
    return {
        "choice": pick,
        "margin": margin,
        "accepted": pick != "?" and margin >= threshold,
        "mapping": mapping,
        "scores": distribution,
    }


def confirm(first, second):
    """Accept two independent, above-margin replies only for the same option."""
    a, b = first["mapping"], second["mapping"]
    if (
        set(a) != set(b)
        or len(set(a.values())) != len(a)
        or set(a.values()) != set(b.values())
        or any(a[k] == b[k] for k in a)
    ):
        raise ValueError("Every label must move between trials")
    agreed = first["choice"] == second["choice"]
    return {
        "choice": first["choice"] if agreed else "?",
        "accepted": bool(agreed and first["accepted"] and second["accepted"]),
        "agreed": agreed,
        "margin": min(first["margin"], second["margin"]),
    }
