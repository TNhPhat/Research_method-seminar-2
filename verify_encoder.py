"""Compare the compact implementation with the published panns-inference model."""

from importlib.metadata import distribution
from pathlib import Path
import runpy
import numpy as np
from scipy.io.wavfile import read
from scipy.signal import resample_poly
import torch
from spectral import state, embed

# Import just the library model definitions, avoiding label-file downloads.
source = distribution("panns-inference").locate_file("panns_inference/models.py")
import sys, types

pkg = types.ModuleType("reference_panns")
pkg.__path__ = [str(source.parent)]
sys.modules[pkg.__name__] = pkg
model = runpy.run_path(str(source), run_name="reference_panns.models")["Cnn14"](
    32000, 1024, 320, 64, 50, 14000, 527
)
model.load_state_dict(state, strict=True)
model.eval()
with torch.inference_mode():
    samples = sorted(Path("private/raw").glob("*_ses1_agua_*.wav"))[:3]
    assert len(samples) == 3
    for f in samples:
        sr, y = read(f)
        x = torch.from_numpy(resample_poly(y.astype("float32") / 32768, 320, 441))[
            None, :
        ]
        expected = model(x)["embedding"].numpy()[0]
        actual = embed(f)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        print("maximum absolute deviation", abs(expected - actual).max())
