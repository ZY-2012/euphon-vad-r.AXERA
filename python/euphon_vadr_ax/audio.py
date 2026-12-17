"""Minimal dependency-free WAV reader -> 16 kHz mono float32."""
import wave

import numpy as np


def read_wav_16k(path):
    """Read RIFF/WAVE (PCM8/16/24/32 or IEEE float32), downmix mono, resample to 16 kHz."""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 12 or buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file: " + path)
    import struct
    pos = 12
    fmt = channels = rate = bits = 0
    data = None
    while pos + 8 <= len(buf):
        cid = buf[pos:pos + 4]
        csz = struct.unpack_from("<I", buf, pos + 4)[0]
        body = buf[pos + 8:pos + 8 + csz]
        if cid == b"fmt " and len(body) >= 16:
            fmt, channels, rate = struct.unpack_from("<HHI", body, 0)
            bits = struct.unpack_from("<H", body, 14)[0]
        elif cid == b"data":
            data = body
        pos += 8 + csz + (csz & 1)
    if data is None:
        raise ValueError("missing data chunk: " + path)
    nbytes = bits // 8
    n = len(data) // (nbytes * max(1, channels))
    if fmt == 3 and bits == 32:
        a = np.frombuffer(data[: n * channels * 4], dtype="<f4").astype(np.float32)
    elif bits == 16:
        a = np.frombuffer(data[: n * channels * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 24:
        raw = np.frombuffer(data[: n * channels * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        v = np.where(v >= 0x800000, v - 0x1000000, v)
        a = (v / 8388608.0).astype(np.float32)
    elif bits == 32:
        a = np.frombuffer(data[: n * channels * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    elif bits == 8:
        a = (np.frombuffer(data[: n * channels], dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV format fmt={fmt} bits={bits}")
    if channels > 1:
        a = a.reshape(n, channels).mean(axis=1)
    if rate != 16000 and len(a) > 1:
        # linear resample (sufficient for speech; keeps SDK numpy-only)
        t = np.arange(int(round(len(a) * 16000 / rate)), dtype=np.float64) * (rate / 16000.0)
        a = np.interp(t, np.arange(len(a), dtype=np.float64), a).astype(np.float32)
    return a.astype(np.float32)


def write_wav_pcm16(path, x, rate=16000):
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())
