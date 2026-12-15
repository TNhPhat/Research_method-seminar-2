"""Frozen CNN14, using the checkpoint's STFT and mel weights."""

import torch
import torch.nn.functional as F
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from scipy.io.wavfile import read
from pathlib import Path
from weights import p

torch.set_num_threads(4)
state = torch.load(p, map_location="cpu", weights_only=True)["model"]


def bn(x, k):
    return F.batch_norm(
        x,
        *[
            state[k + "." + s]
            for s in ["running_mean", "running_var", "weight", "bias"]
        ],
        training=False,
    )


@torch.inference_mode()
def embed(f):
    sr, y = read(f)
    assert y.ndim == 1 and y.dtype == np.int16 and sr == 44100
    y = resample_poly(y.astype("float32") / 32768, 320, 441)
    x = F.pad(torch.from_numpy(y)[None, None, :], (512, 512), mode="reflect")
    power = sum(
        F.conv1d(
            x, state["spectrogram_extractor.stft.conv_" + part + ".weight"], stride=320
        )
        ** 2
        for part in ["real", "imag"]
    )
    mel = power.transpose(1, 2) @ state["logmel_extractor.melW"]
    x = 10 * mel.clamp_min(1e-10).log10()
    x = bn(x[:, None].transpose(1, 3), "bn0").transpose(1, 3)
    for i in range(1, 7):
        for j in [1, 2]:
            k = f"conv_block{i}."
            x = F.relu(
                bn(F.conv2d(x, state[k + f"conv{j}.weight"], padding=1), k + f"bn{j}")
            )
        if i < 6:
            x = F.avg_pool2d(x, 2)
    x = x.mean(dim=3)
    x = x.amax(dim=2) + x.mean(dim=2)
    v = F.relu(F.linear(x, state["fc1.weight"], state["fc1.bias"])).numpy()[0]
    assert v.shape == (2048,) and np.isfinite(v).all()
    return v


if __name__ == "__main__":
    data = {}
    for i in pd.read_csv("private/e.csv").ID:
        visits = []
        for q in ["agua", "brasero", "dia", "mesa"]:
            fs = [Path(f"private/raw/FESS_ses{s}_{q}_{i:04}.wav") for s in [1, 2]]
            if all(f.exists() for f in fs):
                visits.append([embed(f) for f in fs])
        if visits:
            a, b = np.mean(visits, axis=0)
            data[i] = np.r_[b, b - a]
        print(len(data), len(visits), flush=True)
    pd.DataFrame.from_dict(data, orient="index").to_csv("private/spec.csv")
