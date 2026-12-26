"""FretIsland's 100 Hz Kroma onset/frame inference port, with local weights only."""

import numpy as np
import soxr
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.signal import find_peaks
from torch import nn

from .audio import HOP, SR


class Notes:
    def __init__(self, path, device="cpu"):
        self.device = device
        self.precision = torch.float16 if device == "cuda" else torch.float32
        state = load_file(str(path))
        self.state = {k: v.float() for k, v in state.items()}
        self.mel = self.state["logmel_extractor.melW"].to(device)
        self.win = torch.hann_window(2048, device=device)
        self.legs = {}
        self.units = {}
        self.out = {}
        self.input_bn = self.bn("bn0")
        for name in ["velocity", "reg_onset", "reg_offset", "frame"]:
            base = name + "_model."
            seq = []
            for i in range(1, 5):
                for j in [1, 2]:
                    p = base + f"conv_block{i}."
                    w = self.state[p + f"conv{j}.weight"]
                    mult, bias = self.bn(p + f"bn{j}")
                    mult, bias = mult.cpu(), bias.cpu()
                    conv = nn.Conv2d(w.shape[1], w.shape[0], kernel_size=3, padding=1)
                    conv.weight.data = w * mult[:, None, None, None]
                    conv.bias.data = bias
                    seq.extend([conv, nn.ReLU(inplace=True)])
                seq.append(nn.AvgPool2d((1, 2)))
            convs = (
                nn.Sequential(*seq)
                .eval()
                .to(device, dtype=self.precision, memory_format=torch.channels_last)
            )
            linear = nn.Linear(1792, 768)
            scale, shift = self.bn(base + "bn5")
            linear.weight.data = self.state[base + "fc5.weight"] * scale.cpu()[:, None]
            linear.bias.data = shift.cpu()
            self.legs[name] = (convs, linear.to(device, dtype=self.precision))
            self.loadunit(base + "gru", base + "fc", 2)
            if name in ["reg_onset", "frame"]:
                self.loadunit(name + "_gru", name + "_fc", 1)
        self.state.clear()

    def bn(self, layer):
        def get(k):
            return self.state[layer + "." + k]

        eps = 1e-5 if layer.endswith(".bn5") else 0.01
        mul = get("weight") / torch.sqrt(get("running_var") + eps)
        return mul.to(self.device), (get("bias") - get("running_mean") * mul).to(self.device)

    def loadunit(self, name, out, layers):
        net = nn.GRU(
            self.state[name + ".weight_ih_l0"].shape[-1],
            256,
            layers,
            batch_first=True,
            bidirectional=True,
        )
        net.load_state_dict({k: self.state[name + "." + k] for k in net.state_dict()})
        self.units[name] = net.to(self.device, dtype=self.precision).eval()
        self.out[name] = [
            self.state[out + "." + k].to(self.device, dtype=self.precision)
            for k in ["weight", "bias"]
        ]

    def unit(self, p, x):
        y, _ = self.units[p](x)
        return F.linear(y, *self.out[p]).sigmoid()

    def pass_through(self, y):
        amp = (
            torch.stft(y, 2048, hop_length=160, window=self.win, return_complex=True).abs().square()
        )
        mel = torch.matmul(amp.transpose(1, 2), self.mel)
        m, b = self.input_bn
        x = (10 * mel.clamp_min(1e-10).log10() * m + b).unsqueeze(1).to(self.precision)
        heads = {}
        for name, (cnn, fc) in self.legs.items():
            h = cnn(x).transpose(1, 2).flatten(2)
            heads[name] = self.unit(name + "_model.gru", fc(h).relu_())
        a = heads["reg_onset"]
        on = self.unit("reg_onset_gru", torch.cat((a, a.sqrt() * heads["velocity"]), 2))
        off = heads["reg_offset"]
        frame = self.unit("frame_gru", torch.cat((heads["frame"], on, off), 2))
        return torch.stack((on, frame, off, heads["velocity"]), dim=3)[:, :, 14:69].float()

    @torch.inference_mode()
    def predict(self, x, batch=1):
        # Keep one second of context on either side; blend only away from padded edges.
        hop = 760
        count = len(x) // 160 + 1
        n = int(np.ceil(count / hop))
        x = np.pad(x, (120 * 160, 160 * (n * hop + 120) - len(x)), mode="reflect")
        out = []
        for start in range(0, n, batch):
            windows = np.stack(
                [
                    x[j * hop * 160 : (j * hop + 1000) * 160]
                    for j in range(start, min(start + batch, n))
                ]
            )
            est = self.pass_through(torch.as_tensor(windows, device=self.device))
            out.append(est[:, 120 : 120 + hop].reshape(-1, 55, 4).cpu().numpy())
        pred = np.concatenate(out)[:count]
        if not np.isfinite(pred).all():
            raise ValueError("Non-finite Kroma output")
        return pred

    def roll(self, y, cents):
        """Aligned MIDI 40..86 onset, frame, release and velocity estimates."""
        ratio = 2 ** (cents / 1200)
        x = soxr.resample(y, SR, 16000 * ratio)
        estimate = self.predict(x * min(12, 0.84 / max(0.002, float(abs(x).max()))))[:, 5:52]
        return estimate, 100 * ratio

    def evidence(self, y, cents, acoustic, flux):
        estimate, rate = self.roll(y, cents)
        on = estimate[:, :, 0]
        frame = estimate[:, :, 1]
        peaks = on.max(1)
        # Merge two clocks, retaining weak attacks only with acoustic support.
        candidates = []
        indices = find_peaks(np.r_[0, peaks, 0], height=0.13, prominence=0.065, distance=6)[0] - 1
        for idx in indices:
            at = idx / rate
            nearest = None
            if len(acoustic):
                nearest = acoustic[np.abs(acoustic - at).argmin()]
            if nearest is not None and abs(nearest - at) < 0.034:
                at = 0.7 * nearest + 0.3 * at
            elif peaks[idx] < 0.24:
                continue
            candidates.append(at)
        floor = np.percentile(flux, 90)
        for t in acoustic:
            i = round(t * rate)
            q = peaks[max(0, i - 4) : i + 5]
            if q.size and q.max() > 0.085 and flux[round(t * SR / HOP)] > floor:
                candidates.append(t)
        accepted = []
        for t in sorted(candidates):
            if not accepted or t - accepted[-1] > 0.058:
                accepted.append(t)

        def lookup(t):
            i = round(t * rate)
            hit = on[max(0, i - 4) : i + 5].max(0)
            active = frame[max(0, i - 2) : i + 11].max(0)
            return np.clip(1.1 * hit + 0.37 * active, 0, 1)

        return np.array(accepted), lookup
