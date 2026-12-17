"""Generate real-speech streaming calibration traces for euphon-vad-r.

Runs the original FP32 ONNX exactly like the official runtime (20 ms = 320 samples
per frame, explicit state feedback), and records every input tensor (audio chunks +
44 state tensors) at sampled frames across several user/agent scenarios:
  - user speech only
  - agent speech only
  - user + agent overlapping (barge-in / echo)
  - speech with leading/trailing silence

Pulsar2 expects one Numpy tar.gz per input tensor, each containing batch-dim .npy
arrays (0000.npy ... N-1.npy).

Usage: python3 make_calib.py [--frames 32]
Outputs:
  build/export/{model.onnx, model_meta.json, calib_data/<input>.tar.gz, calib_stats.json}
"""
import argparse
import json
import os
import tarfile
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from common import BUILD, CALIB_WAVS, EXPORT, ONNX, load_wav_16k

FRAME = 320
N_FRAMES = 32


def _indices(n, k):
    """Pick k frame indices spanning early + steady state of an n-frame trace."""
    if n <= k:
        return list(range(n))
    early = [0, 1, 2, 4, 8]
    early = [i for i in early if i < n]
    early = early[: max(1, min(len(early), max(1, k // 4)))]
    rest = np.unique(np.linspace(max(early) + 1, n - 1, k - len(early)).round().astype(int)).tolist()
    out = []
    for i in early + rest:
        if i not in out:
            out.append(i)
    while len(out) < min(k, n):
        for i in range(n):
            if i not in out:
                out.append(i)
                break
    return out[:k]


def build_scenarios():
    w = [load_wav_16k(os.path.join(CALIB_WAVS, f"user{i}.wav")) for i in range(6)]
    sos = np.zeros(16000, np.float32)  # 1 s silence
    # (name, user audio, agent audio, sample budget)
    return [
        ("user_only", np.concatenate([w[0], sos, w[1], w[2]]), None, 28),
        ("agent_only", None, np.concatenate([w[3], sos, w[4], w[5]]), 20),
        ("overlap", np.concatenate([w[4], w[1], w[2]]), np.concatenate([w[5], w[2], w[0]]), 30),
        ("overlap2", np.concatenate([sos[:8000], w[0], sos[:8000], w[3]]),
         np.concatenate([w[1], sos[:8000], w[5], w[4]]), 28),
        ("turn_taking", np.concatenate([w[3], w[0], w[5]]),
         np.concatenate([w[1], w[4], w[2]]), 22),
    ]


def collect(args):
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    names = [i.name for i in ins]
    shapes = [list(i.shape) for i in ins]
    state_names = [n[3:] for n in names if n.startswith("in_")]
    audio_names = ["user_chunk", "agent_chunk"]

    samples = []  # list of dict[name] = np.ndarray (batch dim included)
    scenario_info = []
    for name, user, agent, budget in build_scenarios():
        n_samples = max(len(user) if user is not None else 0,
                        len(agent) if agent is not None else 0)
        n_frames = n_samples // FRAME
        if n_frames == 0:
            continue
        if user is None:
            user = np.zeros(n_frames * FRAME, np.float32)
        if agent is None:
            agent = np.zeros(n_frames * FRAME, np.float32)
        user = np.pad(user[: n_frames * FRAME], (0, max(0, n_frames * FRAME - len(user))))
        agent = np.pad(agent[: n_frames * FRAME], (0, max(0, n_frames * FRAME - len(agent))))
        idx = set(_indices(n_frames, args.frames * budget // sum(b for _, _, _, b in build_scenarios())))
        idx.add(0)
        state = {n: np.zeros(shapes[names.index(f"in_{n}")], np.float32) for n in state_names}
        picked = 0
        for fi in range(n_frames):
            u = user[fi * FRAME:(fi + 1) * FRAME]
            a = agent[fi * FRAME:(fi + 1) * FRAME]
            feeds = {"user_chunk": u[None, :], "agent_chunk": a[None, :]}
            feeds.update({f"in_{n}": state[n] for n in state_names})
            if fi in idx:
                rec = {}
                for k, v in feeds.items():
                    rec[k] = np.ascontiguousarray(v, np.float32)
                samples.append(rec)
                picked += 1
            outs = sess.run(None, feeds)
            out_names = [o.name for o in sess.get_outputs()]
            res = dict(zip(out_names, outs))
            for n in state_names:
                state[n] = np.ascontiguousarray(res[f"out_{n}"], np.float32)
        scenario_info.append({"name": name, "frames": n_frames, "sampled": picked})
        print(f"  trace {name:12s}: frames={n_frames:4d} sampled={picked}")
    print(f"total calibration frames: {len(samples)}")
    return names, shapes, samples, scenario_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    args = ap.parse_args()
    os.makedirs(EXPORT, exist_ok=True)

    names, shapes, samples, scenario_info = collect(args)
    cal = os.path.join(EXPORT, "calib_data")
    os.makedirs(cal, exist_ok=True)
    stats = {}
    for j, name in enumerate(names):
        arrs = [s[name] for s in samples]
        arr = np.stack(arrs)
        mx, mn = float(arr.max()), float(arr.min())
        absmax = float(np.abs(arr).max())
        stats[name] = {"shape": list(arr.shape[1:]), "min": mn, "max": mx,
                       "absmax": absmax, "mean_abs": float(np.abs(arr).mean())}
        with tempfile.TemporaryDirectory() as td:
            for k in range(len(arr)):
                np.save(os.path.join(td, f"{k:04d}.npy"), arr[k].astype(np.float32))
            with tarfile.open(os.path.join(cal, name + ".tar.gz"), "w:gz") as tar:
                for k in range(len(arr)):
                    fn = f"{k:04d}.npy"
                    tar.add(os.path.join(td, fn), arcname=fn)
        print(f"  {name:24s} shape={list(arr.shape)} min={mn:.4f} max={mx:.4f}")

    m = onnx.load(ONNX, load_external_data=False)
    inputs = [{"name": i.name,
               "shape": [d.dim_value for d in i.type.tensor_type.shape.dim],
               "dtype": "float32", "layout": "NCHW"} for i in m.graph.input]
    outputs = [{"name": o.name,
                "shape": [d.dim_value for d in o.type.tensor_type.shape.dim],
                "dtype": "float32", "layout": "NCHW"} for o in m.graph.output]
    meta = {
        "model_name": "euphon-vad-r",
        "framework": "onnx",
        "source": "https://huggingface.co/tetiai/euphon-vad-r",
        "onnx": "model.onnx",
        "inputs": inputs,
        "outputs": outputs,
        "num_calib_samples": len(samples),
        "calib_scenarios": scenario_info,
        "note": ("Streaming 20 ms frames (320 @16 kHz) with 44 explicit state tensors; "
                 "host feeds state outputs back as state inputs every frame."),
    }
    json.dump(meta, open(os.path.join(EXPORT, "model_meta.json"), "w"), indent=2)
    json.dump(stats, open(os.path.join(EXPORT, "calib_stats.json"), "w"), indent=2)

    # Copy source ONNX next to export metadata for reproducible compile.
    import shutil
    shutil.copyfile(ONNX, os.path.join(EXPORT, "model.onnx"))
    print("wrote", EXPORT)


if __name__ == "__main__":
    main()
