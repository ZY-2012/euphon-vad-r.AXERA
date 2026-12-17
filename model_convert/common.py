"""Shared paths/helpers for Euphon VAD-R -> AX650 conversion.

Source model: https://huggingface.co/tetiai/euphon-vad-r
Original ONNX is already fully static (48 inputs / 58 outputs, streaming 20 ms frame).
No graph surgery is needed: host feeds the 44 state tensors back every frame, exactly
like the official euphon_vadr.runtime Listener.
"""
import os
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ORIGIN = os.path.join(HERE, "origin")
ONNX = os.path.join(ORIGIN, "euphon-vad-r.onnx")
CALIB_WAVS = os.path.join(HERE, "calib_wavs")
BUILD = os.path.join(HERE, "build")
EXPORT = os.path.join(BUILD, "export")


def load_wav_16k(path, max_sec=None):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = int(np.gcd(int(sr), 16000))
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    if max_sec:
        x = x[: int(max_sec * 16000)]
    return np.asarray(x, dtype=np.float32)
