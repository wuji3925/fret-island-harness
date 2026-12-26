"""Independent note questions for a frozen multimodal encoder.

A query contains one measured onset, one candidate pitch and one guitar role.
It carries no answer, original take identifier, timecode, filename or option index
into the encoder. All proposals must still be legal choices from that take.
"""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d
from scipy.optimize import minimize
from scipy.signal import resample_poly
from scipy.special import expit

from .audio import FREQ, SR
from .partials import _windows
from .session import bindings


def challenges(score, max_gap=0.30):
    """One close rival per event. Only a string toggle or one pitch exchange."""
    out = []
    for e in score["events"]:
        if not e["uncertain"] or e.get("reviewed"):
            continue
        info = e.get("calibration", {})
        prior = info.get("prior", {})
        loss = info.get("loss", {})
        base = e["pick"]
        now = set(e["choices"][base])
        alternatives = []
        for k, row in e["choices"].items():
            if k == base or any(a not in loss or a not in prior for a in [k, base]):
                continue
            want = set(row)
            more = sorted(want - now)
            less = sorted(now - want)
            if max(len(more), len(less)) != 1:
                continue
            gap = prior[base] - prior[k] + 0.25 * (loss[k] - loss[base])
            if gap <= max_gap:
                alternatives.append((gap, k, more, less))
        if not alternatives:
            continue
        gap, k, more, less = min(alternatives)
        out.append(
            dict(
                id=e["id"],
                bar=e["bar"],
                lane=e["lane"],
                ms=e["ms"],
                rival=k,
                gap=round(float(gap), 6),
                add=more,
                remove=less,
            )
        )
    return out


def requests(chosen):
    return [(r["ms"], r["lane"], p) for r in chosen for p in r["add"] + r["remove"]]


def proposals(session, score, rows, scores, threshold=0.80, max_gap=0.30):
    """Accept the rival only with strong directional support for every difference."""
    if not 0.5 < threshold <= 1:
        raise ValueError("Choose a threshold in (0.5, 1]")
    if rows != challenges(score, max_gap):
        raise ValueError("Unexpected note comparison")
    probs = np.asarray(scores)
    if (
        probs.shape != (len(requests(rows)),)
        or not np.isfinite(probs).all()
        or np.any(probs < 0)
        or np.any(probs > 1)
    ):
        raise ValueError("Expected one finite probability per disputed pitch")
    tokens = bindings(session, score)
    accepted = defaultdict(list)
    stream = iter(probs)
    review = []
    for r in rows:
        values = [float(next(stream)) for _ in r["add"]]
        values.extend(1 - float(next(stream)) for _ in r["remove"])
        confidence = min(values)
        decision = confidence >= threshold
        if decision:
            accepted[r["bar"]].append(dict(id=r["id"], pick=r["rival"]))
        review.append(dict(**r, support=values, accepted=decision))
    return [
        dict(bar=b, binding=tokens[str(b)], edits=edits) for b, edits in sorted(accepted.items())
    ], review


def _spectra(y, times, cents):
    """Pitch-aligned local energy and growth over a 0.8-second view."""
    order = np.arange(1, 7)
    freq = FREQ[:, None] * 2 ** (cents / 1200) * order * (1 + 0.000024 * order**2)
    frame = 8192
    centers = np.rint(freq * frame / SR).astype(int)
    side = np.rint(np.minimum(FREQ[:, None] * 0.36, 21 + freq * 0.007) * frame / SR).astype(int)
    valid = freq < 0.47 * SR
    bins = np.clip(np.stack([centers - side, centers, centers + side], -1), 0, frame // 2)
    out = []
    for block in _windows(y, times, 122):
        f = np.mean(abs(rfft(block, frame)), axis=1)
        e = maximum_filter1d(f, 3, axis=1)[:, bins]
        peak = e[:, :, :, 1]
        floor = np.minimum(e[:, :, :, 0], e[:, :, :, 2])
        out.append(np.maximum(peak - floor, peak * 0.06) * valid)
    return np.concatenate(out).astype("f")


def _card(spectrum, pitch):
    i = pitch - 40
    if not 0 <= i < 47:
        raise ValueError("Pitch outside the guitar grid")
    # Horizontal columns share a time axis. Normalization within this very
    # clip prevents loudness or a recording's identity from labelling the view.
    spectral = spectrum.transpose(1, 0, 2)
    current = max(1e-5, np.quantile(spectral[:, 18:30], 0.998))
    rgb = np.clip(spectral / current, 0.0, 1.0) ** 0.56
    bright = rgb[:, :, 0]
    harmonics = rgb[:, :, 1:].mean(-1)
    harmonic = rgb[:, :, 2::2].mean(-1)
    env = 0.60 * bright + 0.40 * harmonics
    gain = np.maximum(env - np.pad(env, ((0, 0), (4, 0)))[:, :41], 0)
    top = np.zeros((29, 41, 3), dtype=np.float32)
    selected = np.arange(i + 14, i - 15, -1)
    inside = (selected >= 0) & (selected < 47)
    top[inside] = np.stack([1.65 * gain, bright, 1.8 * harmonic], -1)[selected[inside]]
    target = rgb[i].T
    fresh = np.maximum(target - np.pad(target, ((0, 0), (4, 0)))[:, :41], 0)
    bottom = np.stack([fresh * 1.4, target, target * 0.9], -1)
    picture = Image.new("RGB", (308, 224), (12, 23, 30))
    for panel, y, height in [(top, 0, 154), (bottom, 164, 60)]:
        pixels = np.clip(235 * panel + 10, 0, 255).astype("uint8")
        picture.paste(
            Image.fromarray(pixels).resize((308, height), Image.Resampling.BILINEAR), (0, y)
        )
    draw = ImageDraw.Draw(picture)
    for x, dx in [(0, 1), (307, -1)]:
        draw.polygon([(x, 71), (x + 11 * dx, 77), (x, 83)], fill="#ffde4f")
    draw.polygon([(147, 0), (161, 0), (154, 10)], fill="#ffde4f")
    draw.polygon([(147, 153), (161, 153), (154, 143)], fill="#ffde4f")
    draw.line((154, 158, 154, 223), fill="#ffc25c")
    # An acoustic control derived from the same measurements, no VLM or labels.
    fields = []
    for window in [slice(11, 17), slice(17, 21), slice(21, 25), slice(25, 30), slice(30, 36)]:
        tone = env[:, window].mean(1)
        fields.extend(target[:, window].mean(1))
        fields.extend(fresh[:, window].max(1))
        fields.extend([tone[i], tone.max(), tone.mean(), float((tone > tone[i]).sum()) / 47])
    return np.asarray(picture), np.asarray(fields, dtype="f")


def cards(y, queries, cents):
    """Prepare anonymous, pitch-centred images, controls and 1.4 s mono clips."""
    if len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("Expected a finite guitar listening copy")
    mono = y.mean(1) if y.ndim > 1 else y
    audio = resample_poly(mono, 320, 441).astype("f")
    offsets = np.arange(-400, 401, 20)
    for start in range(0, len(queries), 64):
        subset = queries[start : start + 64]
        t = np.array([q[0] for q in subset])
        if np.any(t < 0) or np.any(t >= len(mono) * 1000 / SR + 0.5):
            raise ValueError("Onset outside recording")
        stamps, reindex = np.unique(t[:, None] + offsets, return_inverse=True)
        spectra = _spectra(y, stamps, cents)
        for (ms, lane, midi), index in zip(subset, reindex.reshape(-1, 41), strict=True):
            if lane not in ("lead", "rhythm"):
                raise ValueError("Unknown voice")
            picture, numeric = _card(spectra[index], midi)
            center = round(ms * 16)
            a, b = max(0, center - 11200), min(len(audio), center + 11200)
            clip = np.zeros(22400, dtype="f")
            clip[a - center + 11200 : b - center + 11200] = audio[a:b]
            clip *= 0.92 / max(0.01, float(abs(clip).max()))
            yield picture, numeric, clip, int(lane == "rhythm")


def fit(x, truth, regularizer):
    """A standardized, regularized logistic readout. The encoder stays frozen."""
    x = np.asarray(x, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    if x.ndim != 2 or target.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Expected a feature matrix and one label per row")
    if set(target) != {0, 1} or not np.isfinite(regularizer) or regularizer <= 0:
        raise ValueError("Need both classes and positive regularization")
    center = x.mean(0)
    scale = np.maximum(1e-5, x.std(0)) * np.sqrt(x.shape[1])
    z = (x - center) / scale

    def objective(params):
        w = params[:-1]
        v = z @ w + params[-1]
        cost = np.logaddexp(0, v).sum() - target @ v + regularizer * (w @ w) * 0.5
        residual = expit(v) - target
        return cost, np.r_[z.T @ residual + regularizer * w, residual.sum()]

    result = minimize(
        objective,
        np.zeros(z.shape[1] + 1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not result.success and np.max(abs(result.jac)) > 0.0001:
        raise ValueError(result.message)
    w = result.x[:-1] / scale
    return dict(weights=w.tolist(), bias=float(result.x[-1] - center @ w), penalty=regularizer)


def readout(x, params):
    return expit(np.asarray(x) @ np.asarray(params["weights"]) + params["bias"])
