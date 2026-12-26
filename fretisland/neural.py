"""Optional GuITab ONNX posterior fusion, adapted from FretIsland's take_pitch pass."""

import numpy as np

from .audio import SR
from .fretboard import OPEN


def guitab(path, y, cents):
    import librosa
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    net = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    x = np.pad(y, (0, max(0, 432 * 256 - len(y))))
    spec = abs(
        librosa.cqt(
            x,
            sr=SR,
            hop_length=256,
            fmin=41.2034446141 * 2 ** (cents / 1200),
            n_bins=288,
            bins_per_octave=36,
        )
    )
    feat = (librosa.amplitude_to_db(spec, ref=spec.max() + 1e-9, top_db=80) / 80 + 1).T.astype("f")
    n = len(feat)
    out = np.zeros((n, 47), "f")
    denom = np.zeros((n, 1), "f")
    ramp = np.maximum(0.001, np.hanning(432))[:, None]
    for i in np.rint(np.linspace(0, n - 432, 1 + int(np.ceil((n - 432) / 252)))).astype(int):
        tabs, attack = net.run(None, {"x": feat[None, i : i + 432]})
        window = np.zeros((432, 47), "f")
        for k, m in enumerate(reversed(OPEN)):
            region = window[:, m - 40 : m - 20]
            np.maximum(
                region, tabs[0, :, k, 1:21] * (0.7 + 0.3 * attack[0, :, k, None]), out=region
            )
        out[i : i + 432] += window * ramp
        denom[i : i + 432] += ramp
    out /= denom
    if not np.isfinite(out).all():
        raise ValueError("Non-finite GuITab output")

    def lookup(seconds):
        i = int(seconds * SR / 256)
        return out[max(0, i - 2) : i + 9].max(0)

    return lookup
