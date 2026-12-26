"""FretIsland stereo separator. Weights are local inputs and never distributed."""

import hashlib
import math

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.signal import resample_poly

from .studio import DIGESTS

SR = 44100


def separate(source, folder, guitar_model=None, parts_model=None, device="cpu"):
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Choose an empty folder")
    if not guitar_model and not parts_model:
        raise ValueError("Supply --guitar-model for a mix or --parts-model for a guitar stem")
    for key, path in (("mega", guitar_model), ("parts", parts_model)):
        if path and hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[key]:
            raise ValueError("Unexpected checkpoint for " + key)
    mix, rate = sf.read(source, always_2d=True, dtype="float32")
    if len(mix) < rate * 0.12 or not np.isfinite(mix).all() or mix.shape[1] > 2:
        raise ValueError("Expected at least 120 ms of mono or stereo audio")
    if mix.shape[1] == 1:
        mix = np.repeat(mix, 2, axis=1)
    if rate != SR:
        g = math.gcd(rate, SR)
        mix = resample_poly(mix, SR // g, rate // g, axis=0)
    folder.mkdir(exist_ok=True, parents=True)

    def save(lane, data):
        sf.write(folder / (lane + ".wav"), data, SR, subtype="FLOAT")

    guitar = mix
    if guitar_model:
        guitar = Splitter("mega", guitar_model, device).separate(mix)[0]
        save("guitar", guitar)
        save("backing", mix - guitar)
    if parts_model:
        lead = Splitter("parts", parts_model, device).separate(guitar)[0]
        save("lead", lead)
        save("rhythm", guitar - lead)
    print(folder)


def norm(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, eps=1e-20)


class Splitter:
    def __init__(self, name, path, device="cpu"):
        self.name = name
        self.device = device
        self.dtype = (
            torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        )
        self.mel = name == "parts"
        self.n_bands = 60 if self.mel else 62
        self.depth = 4 if self.mel else 12
        self.hop = 441 if self.mel else 512
        self.length = dict(mega=882000, parts=132300)[name]
        self.heads = [0]
        w = (
            torch.load(path, map_location="cpu", weights_only=True)
            if self.mel
            else load_file(str(path))
        )
        self.sizes = [len(w[f"band_split.to_features.{i}.0.gamma"]) for i in range(self.n_bands)]
        self.w = {
            k: v.to(device=device, dtype=self.dtype)
            for k, v in w.items()
            if not k.startswith("mask_estimators") or int(k.split(".")[1]) in self.heads
        }
        self.window = torch.hann_window(2048, device=device)
        if self.mel:
            from librosa.filters import mel

            bank = mel(sr=SR, n_fft=2048, n_mels=self.n_bands)
            bank[0, 0] = bank[-1, -1] = 1
            if not np.array_equal(np.sum(bank > 0, axis=1) * 4, self.sizes):
                raise ValueError("Invalid mel bands")
            self.indices = torch.tensor(np.nonzero(bank > 0)[1], device=device)
            self.overlap = torch.tensor((bank > 0).sum(0), dtype=torch.float32, device=device)[
                :, None
            ]
        elif sum(self.sizes) != 4100:
            raise ValueError("Invalid bands")
        self.rpe = {}
        self.swap = torch.arange(64, device=device) ^ 1

    def rope(self, x):
        n = x.shape[-2]
        if n not in self.rpe:
            angles = torch.outer(
                torch.arange(n, dtype=torch.float32, device=self.device),
                10000 ** (-torch.arange(32, device=self.device).float() / 32),
            )
            rot = angles.sin()[..., None] * torch.tensor([-1, 1], device=self.device)
            self.rpe[n] = (
                angles.cos().repeat_interleave(2, -1).to(self.dtype),
                rot.flatten(1).to(self.dtype),
            )
        co, si = self.rpe[n]
        return torch.addcmul(x * co, x.index_select(-1, self.swap), si)

    def linear(self, x, p):
        return F.linear(x, self.w[p + ".weight"], self.w.get(p + ".bias"))

    def axis(self, x, layer, axis):
        shape = x.shape
        x = x.reshape(-1, *shape[-2:])
        head = f"layers.{layer}.{axis}"
        p = head + ".layers.0.0."
        y = norm(x, self.w[p + "norm.gamma"])
        q, k, v = (
            self.linear(y, p + "to_qkv")
            .view(*x.shape[:2], 3, 8, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(self.rope(q), self.rope(k), v)
        del q, k, v
        a = a.transpose(1, 2) * self.linear(y, p + "to_gates").sigmoid().unsqueeze(-1)
        x = x + self.linear(a.flatten(2), p + "to_out.0")
        del a, y
        p = head + ".layers.0.1.net."
        h = norm(x, self.w[p + "0.gamma"])
        x = x + self.linear(F.gelu(self.linear(h, p + "1")), p + "4")
        if self.mel:
            x = norm(x, self.w[head + ".norm.gamma"])
        return x.view(shape)

    def predict(self, chunk):
        batch, channels, n = chunk.shape
        fft = torch.stft(
            chunk.flatten(0, 1), 2048, hop_length=self.hop, window=self.window, return_complex=True
        )
        frames = fft.shape[-1]
        fft = fft.view(batch, 2, 1025, frames).permute(0, 3, 2, 1).contiguous()
        src = fft.index_select(2, self.indices) if self.mel else fft
        packed = torch.view_as_real(src).flatten(2)
        arr = []
        for i, band in enumerate(packed.split(self.sizes, dim=2)):
            p = f"band_split.to_features.{i}."
            # Normalize the narrow bands in float32, also on quiet tail samples.
            v = norm(band, self.w[p + "0.gamma"].float()).to(self.dtype)
            arr.append(self.linear(v, p + "1"))
        x = torch.stack(arr, 2)
        del arr, packed, src, band, v
        for j in range(self.depth):
            x = self.axis(x.transpose(1, 2).contiguous(), j, 0)
            x = self.axis(x.transpose(1, 2).contiguous(), j, 1)
        if not self.mel:
            x = norm(x, self.w["final_norm.gamma"])
        out = []
        for head in self.heads:
            masks = []
            for i, band in enumerate(x.unbind(2)):
                p = f"mask_estimators.{head}.to_freqs.{i}.0."
                y = self.linear(band, p + "0").tanh()
                if self.mel:
                    y = self.linear(y, p + "2").tanh()
                masks.append(F.glu(self.linear(y, p + ("4" if self.mel else "2"))))
            z = torch.cat(masks, -1).float().view(batch, frames, -1, 4)
            if self.mel:
                y = z.new_zeros((batch, frames, 1025, 4))
                z = y.index_add_(2, self.indices, z) / self.overlap
            signal = fft * torch.view_as_complex(z.view(batch, frames, 1025, 2, 2))
            signal[:, :, 0] = 0
            spec = signal.permute(0, 3, 2, 1).reshape(-1, 1025, frames)
            audio = torch.istft(spec, 2048, hop_length=self.hop, window=self.window, length=n)
            out.append(audio.view(batch, channels, n))
        return torch.stack(out, dim=1)

    @torch.inference_mode()
    def separate(self, signal):
        mini = 1
        n = len(signal)
        length = self.length
        hop = length // 2
        padding = length // 2
        steps = math.ceil(n / hop) + 1
        audio = np.pad(
            signal, ((padding, (steps - 1) * hop + length - n - padding), (0, 0)), mode="reflect"
        )
        total = np.zeros((len(self.heads), len(audio), 2), np.float32)
        div = np.zeros(len(audio), np.float32)
        fade = np.hanning(length).astype("float32")
        for s in range(steps):
            offsets = [i * hop for i in range(s, min(steps, s + mini))]
            block = np.stack([audio[o : o + length].T for o in offsets])
            x = torch.as_tensor(block, device=self.device)
            est = self.predict(x).transpose(-1, -2).cpu().numpy()
            if not np.isfinite(est).all():
                raise ValueError("Non-finite sample")
            for u, o in enumerate(offsets):
                total[:, o : o + length] += est[u] * fade[:, None]
                div[o : o + length] += fade
        return total[:, padding : padding + n] / div[None, padding : padding + n, None]
