#!/usr/bin/env python3
"""Run Euphon VAD-R on the AX650 NPU (axmodel) over WAV audio.

Usage:
  python3 python/demo.py user.wav [--agent agent.wav] [--model models/euphon-vad-r.axmodel]
  python3 python/demo.py samples/input_user.wav --agent samples/input_agent.wav --dump out.npz
  python3 python/demo.py samples/input_user.wav --bench 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from euphon_vadr_ax import Listener, read_wav_16k  # noqa: E402

PROB_KEYS = ["vad", "eot", "backchannel", "concept", "intensity", "tone",
             "barge_in", "para", "speech_rate", "vap"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("user")
    ap.add_argument("--agent")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "euphon-vad-r.axmodel"))
    ap.add_argument("--config", default=os.path.join(ROOT, "models", "config.json"))
    ap.add_argument("--speech-prob", action="store_true")
    ap.add_argument("--rate", default="medium", choices=["off", "low", "medium", "high"])
    ap.add_argument("--step-ms", type=int, default=100, help="chunk size fed to Listener.push")
    ap.add_argument("--bench", type=int, default=1, help="repeat full pass N times")
    ap.add_argument("--dump", help="save per-frame probability outputs to .npz")
    ap.add_argument("--events-out", help="save emitted events as JSON list")
    ap.add_argument("--summary", action="store_true", help="print summary to stderr")
    args = ap.parse_args()

    user = read_wav_16k(args.user)
    agent = read_wav_16k(args.agent) if args.agent else np.zeros_like(user)
    n = max(len(user), len(agent))
    user = np.pad(user, (0, n - len(user)))
    agent = np.pad(agent, (0, n - len(agent)))
    step = max(320, int(args.step_ms * 16))

    t_load = time.perf_counter()
    listener = Listener(args.model, args.config,
                        options={"emit_speech_prob": args.speech_prob, "reaction_rate": args.rate})
    load_s = time.perf_counter() - t_load

    events = []
    probs = {k: [] for k in PROB_KEYS}
    recording = [bool(args.dump)]
    if args.dump:
        orig_frame_outputs = listener.frame_outputs

        def capture(u, a):
            p = orig_frame_outputs(u, a)
            if recording[0]:
                for k in PROB_KEYS:
                    probs[k].append(np.asarray(p[k]).copy())
            return p
        listener.frame_outputs = capture

    t0 = time.perf_counter()
    for rep in range(args.bench):
        listener.reset()
        ev = []
        for i in range(0, n, step):
            ev.extend(listener.push(user[i:i + step], agent[i:i + step]))
        events = ev
        if rep == 0:
            recording[0] = False
    total_s = time.perf_counter() - t0
    dur = n / 16000.0
    avg_s = total_s / max(1, args.bench)
    n_frames = n // 320
    print(f"model={os.path.basename(args.model)} audio={dur:.3f}s frames={n_frames} "
          f"load={load_s:.3f}s time={avg_s:.4f}s per_frame={avg_s*1000/max(1,n_frames):.3f}ms "
          f"rtf={avg_s/dur:.4f}", file=sys.stderr)
    if args.summary:
        counts = {}
        for e in events:
            counts[e.type] = counts.get(e.type, 0) + 1
        print("events:", json.dumps(counts, ensure_ascii=False), file=sys.stderr)
    if args.dump:
        np.savez(args.dump, **{k: np.stack(v) for k, v in probs.items()})
    if args.events_out:
        json.dump([e.to_dict() for e in events], open(args.events_out, "w"), ensure_ascii=False, indent=1)
    for e in events:
        print(e.to_json())


if __name__ == "__main__":
    main()
