"""Compare AX650 board dumps (from python/demo.py --dump/--events-out) with host FP32 ONNX.

Usage:
  python3 eval_board.py --user ../samples/input_user.wav --dump ../reports/board_user_only.npz \
      --events ../reports/board_user_only.json
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
from euphon_vadr_ax.logic import EventLogic, LogicConfig  # noqa: E402

ORIG_ONNX = os.path.join(ROOT, "model_convert", "origin", "euphon-vad-r.onnx")
KEYS = ["vad", "eot", "backchannel", "concept", "intensity", "tone",
        "barge_in", "para", "speech_rate", "vap"]
THRESH = {"vad": 0.5, "eot": 0.57, "backchannel": 0.5, "barge_in": 0.7, "para": 0.5}


def read_wav(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        g = int(np.gcd(int(sr), 16000))
        x = resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32)
    return x.astype(np.float32)


def host_run(user_wav, agent_wav, config_path):
    user = read_wav(user_wav)
    agent = read_wav(agent_wav) if agent_wav else np.zeros_like(user)
    n = max(len(user), len(agent))
    user = np.pad(user, (0, n - len(user)))
    agent = np.pad(agent, (0, n - len(agent)))
    nf = n // 320
    sess = ort.InferenceSession(ORIG_ONNX, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    state_names = [k[3:] for k in in_names if k.startswith("in_")]
    shapes = {i.name: i.shape for i in sess.get_inputs()}
    state = {k: np.zeros(shapes[f"in_{k}"], np.float32) for k in state_names}
    cfg = json.load(open(config_path))
    lcfg = {k: float(v) for k, v in cfg.get("thresholds", {}).items()
            if k in ("eot_threshold", "eot_min_silence_ms", "barge_threshold", "bc_threshold")}
    logic = EventLogic(LogicConfig(**lcfg))
    probs = {k: [] for k in KEYS}
    agent_hang = 0
    events = []
    for fi in range(nf):
        u = user[fi * 320:(fi + 1) * 320]
        a = agent[fi * 320:(fi + 1) * 320]
        feeds = {"user_chunk": u[None, :], "agent_chunk": a[None, :]}
        feeds.update({f"in_{k}": v for k, v in state.items()})
        res = dict(zip(out_names, sess.run(None, feeds)))
        for k in state_names:
            state[k] = res["out_" + k]
        p = {k: np.asarray(v)[0] for k, v in res.items() if not k.startswith("out_")}
        for k in KEYS:
            probs[k].append(np.asarray(p[k]).copy())
        db = float(10 * np.log10(np.mean(np.square(a, dtype=np.float64)) + 1e-12))
        if db > -50.0:
            agent_hang = 10
        else:
            agent_hang = max(0, agent_hang - 1)
        pp = {k: (float(v) if np.ndim(v) == 0 else v) for k, v in p.items()}
        for e in logic.step(pp, agent_hang > 0):
            events.append(e.to_dict())
    return {k: np.stack(v) for k, v in probs.items()}, events, state, sess


def metrics(ref, hyp):
    r = ref.astype(np.float64).reshape(-1)
    h = hyp.astype(np.float64).reshape(-1)
    num = float(np.dot(r, h))
    den = float(np.linalg.norm(r) * np.linalg.norm(h))
    cos = num / den if den > 0 else 1.0
    mae = float(np.mean(np.abs(r - h)))
    mx = float(np.max(np.abs(r - h)))
    diff = r - h
    snr = float(10 * np.log10(np.sum(r * r) / max(np.sum(diff * diff), 1e-12)))
    corr = float(np.corrcoef(r, h)[0, 1]) if np.std(r) > 0 and np.std(h) > 0 else 1.0
    return {"cos": cos, "mae": mae, "max_abs": mx, "snr_db": snr, "corr": corr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--agent")
    ap.add_argument("--dump", required=True)
    ap.add_argument("--events")
    args = ap.parse_args()
    board = np.load(args.dump)
    ref, ref_events, final_state, _ = host_run(args.user, args.agent,
                                               os.path.join(ROOT, "models", "config.json"))
    report = {"user": args.user, "agent": args.agent}
    for k in KEYS:
        report[k] = metrics(ref[k], board[k])
    # binary decision agreement
    agree = {}
    for k, th in THRESH.items():
        agree[k] = float(np.mean((ref[k].reshape(-1) >= th) == (board[k].reshape(-1) >= th)))
    agree["concept_argmax"] = float(np.mean(
        np.argmax(ref["concept"], axis=1) == np.argmax(board["concept"], axis=1)))
    report["decision_agreement"] = agree
    report["events_host"] = ref_events
    if args.events:
        report["events_board"] = json.load(open(args.events))
        report["events_exact_match"] = report["events_host"] == report["events_board"]
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
