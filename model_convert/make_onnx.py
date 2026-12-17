"""Prepare euphon-vad-r ONNX for Pulsar2 8.0.

Pulsar2's quant executor has no Einsum implementation. The original graph has two
Einsum nodes in the log-mel front-end with equation ``bft,fm->btm`` (a dense
mel-filterbank projection over the FFT bins). We rewrite each one as a small Conv2d
whose kernel spans the full frequency axis:

  a [1,F,T] --Transpose(0,2,1)--> [1,T,F] --Unsqueeze(1)--> [1,1,T,F]
      --Conv2d(weight [M,1,1,F] = fb.T, kernel 1xF)--> [1,M,T,1]
      --Squeeze(3)--> [1,M,T] --Transpose(0,2,1)--> [1,T,M] == bft,fm->btm

This is mathematically identical, avoids Pulsar2's Einsum limitation and its
MatMul->FullyConnected scalar-bias crash, and avoids the broadcast Mul+ReduceSum
rewrite which was miscompiled by Pulsar2's NPU backend in testing.

Everything else (static shapes, 44 state inputs/outputs) is kept unchanged.

Usage: python3 make_onnx.py
Output: build/export/model.onnx + equivalence check against origin/euphon-vad-r.onnx
"""
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from common import EXPORT, ONNX

OUT = os.path.join(EXPORT, "model.onnx")


def _const_value(node):
    for a in node.attribute:
        if a.name == "value":
            return numpy_helper.to_array(a.t)
    raise RuntimeError("Constant node without value")


def rewrite_einsum(src=ONNX, dst=OUT):
    m = onnx.load(src)
    consts = {n.output[0]: _const_value(n) for n in m.graph.node if n.op_type == "Constant"}
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    new_nodes = []
    extra_inits = []
    replaced = 0
    for node in m.graph.node:
        if node.op_type == "Einsum":
            eq = None
            for a in node.attribute:
                if a.name == "equation":
                    v = helper.get_attribute_value(a)
                    eq = v.decode() if isinstance(v, bytes) else v
            if eq != "bft,fm->btm":
                raise RuntimeError(f"unexpected Einsum equation {eq} at {node.name}")
            a, b, y = node.input[0], node.input[1], node.output[0]
            fb = consts.get(b, inits.get(b))
            if fb is None:
                raise RuntimeError(f"Einsum filterbank input {b} is not constant")
            fb = fb.astype(np.float32)
            F, M = fb.shape
            Fp = ((F + 15) // 16) * 16
            padw = Fp - F
            w = np.zeros((M, 1, 1, Fp), np.float32)
            w[:, 0, 0, :F] = fb.T
            base = f"mel_fb_{replaced}"
            wname = base + "_conv_w"
            extra_inits.append(numpy_helper.from_array(w, wname))
            ax1 = base + "_axis1"
            ax3 = base + "_axis3"
            pname = base + "_pads"
            extra_inits.append(numpy_helper.from_array(np.array([1], np.int64), ax1))
            extra_inits.append(numpy_helper.from_array(np.array([3], np.int64), ax3))
            extra_inits.append(numpy_helper.from_array(
                np.array([0, 0, 0, 0, 0, 0, 0, padw], np.int64), pname))
            tr = helper.make_node("Transpose", [a], [y + "_tr"], name=node.name + "_transpose",
                                  perm=[0, 2, 1])
            uq = helper.make_node("Unsqueeze", [y + "_tr", ax1], [y + "_unsq"],
                                  name=node.name + "_unsqueeze")
            pad = helper.make_node("Pad", [y + "_unsq", pname], [y + "_pad"],
                                   name=node.name + "_pad", mode="constant")
            conv = helper.make_node("Conv", [y + "_pad", wname], [y + "_conv"],
                                    name=node.name + "_conv",
                                    kernel_shape=[1, Fp], strides=[1, 1],
                                    pads=[0, 0, 0, 0], dilations=[1, 1], group=1)
            sq = helper.make_node("Squeeze", [y + "_conv", ax3], [y + "_sq"],
                                  name=node.name + "_squeeze")
            tr2 = helper.make_node("Transpose", [y + "_sq"], [y], name=node.name + "_transpose2",
                                   perm=[0, 2, 1])
            new_nodes.extend([tr, uq, pad, conv, sq, tr2])
            replaced += 1
        else:
            new_nodes.append(node)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    for init in extra_inits:
        m.graph.initializer.append(init)
    onnx.checker.check_model(m)
    os.makedirs(EXPORT, exist_ok=True)
    onnx.save(m, dst)
    print(f"rewrote {replaced} Einsum -> Conv2d projection -> {dst}")
    return replaced




def squash_logs(m):
    """Make Log's input range NPU-U16 friendly: Log(x) = 8 * Log(((x^(1/2))^(1/2))^(1/2)).

    The raw log-mel power spans many orders of magnitude (1e-12..300); quantising that
    to U16 with one scale zeroes quiet bins and destroys log-mel features. Three Sqrt
    ops compress the dynamic range before the (U16) Log, and Mul(8) restores the exact
    natural-log value. Front-end ops stay FP32 via layer_configs.
    """
    eight = numpy_helper.from_array(np.array(8.0, np.float32), "log_squash_eight")
    out_nodes = []
    n = 0
    for node in m.graph.node:
        if node.op_type == "Log":
            x, y = node.input[0], node.output[0]
            out_nodes.append(helper.make_node("Sqrt", [x], [y + "_sq1"], name=node.name + "_sq1"))
            out_nodes.append(helper.make_node("Sqrt", [y + "_sq1"], [y + "_sq2"], name=node.name + "_sq2"))
            out_nodes.append(helper.make_node("Sqrt", [y + "_sq2"], [y + "_sq3"], name=node.name + "_sq3"))
            out_nodes.append(helper.make_node("Log", [y + "_sq3"], [y + "_log8"], name=node.name + "_log8"))
            out_nodes.append(helper.make_node("Mul", [y + "_log8", "log_squash_eight"], [y],
                                              name=node.name + "_mul8"))
            n += 1
        else:
            out_nodes.append(node)
    del m.graph.node[:]
    m.graph.node.extend(out_nodes)
    if n:
        m.graph.initializer.append(eight)
    print(f"squashed {n} Log nodes (3x Sqrt + Mul 8)")


def verify(src=ONNX, dst=OUT):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    s0 = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(dst, so, providers=["CPUExecutionProvider"])
    names = [i.name for i in s0.get_inputs()]
    shapes = [list(i.shape) for i in s0.get_inputs()]
    state = {n: np.zeros(shapes[i], np.float32) for i, n in enumerate(names) if n.startswith("in_")}
    max_abs = 0.0
    max_state = 0.0
    wav_path = os.path.join(os.path.dirname(__file__), "calib_wavs", "user0.wav")
    import soundfile as sf
    x, sr = sf.read(wav_path, dtype="float32")
    nf = min(len(x) // 320, 40)
    for fi in range(nf):
        u = x[fi * 320:(fi + 1) * 320]
        feeds = {"user_chunk": u[None, :], "agent_chunk": np.zeros_like(u)[None, :]}
        feeds.update(state)
        o0 = dict(zip([o.name for o in s0.get_outputs()], s0.run(None, feeds)))
        o1 = dict(zip([o.name for o in s1.get_outputs()], s1.run(None, feeds)))
        for k in ["vad", "eot", "backchannel", "concept", "intensity", "tone",
                  "barge_in", "para", "speech_rate", "vap"]:
            d = float(np.abs(o0[k] - o1[k]).max())
            max_abs = max(max_abs, d)
        for k in state:
            ok = "out_" + k[3:]
            d = float(np.abs(o0[ok] - o1[ok]).max())
            max_state = max(max_state, d)
            state[k] = o0[ok].astype(np.float32)
    print(f"equivalence: max abs diff probs={max_abs:.3e}, states={max_state:.3e} over {nf} frames")
    if max_abs > 1e-4 or max_state > 1e-4:
        raise SystemExit("rewritten ONNX differs from original")
    return {"max_abs_probs": max_abs, "max_abs_states": max_state, "frames": nf}


if __name__ == "__main__":
    rewrite_einsum()
    m = onnx.load(OUT)
    squash_logs(m)
    onnx.checker.check_model(m)
    onnx.save(m, OUT)
    res = verify()
    json.dump(res, open(os.path.join(EXPORT, "onnx_rewrite_check.json"), "w"), indent=2)
