"""Fast AX650 NPU engine for euphon-vad-r (pyaxengine + direct buffer I/O).

Euphon VAD-R has 46 inputs / 54 outputs because every transformer KV cache is an
explicit state tensor (~10 MB per direction per 20 ms frame). The stock
axengine.InferenceSession.run() allocates fresh numpy arrays for all 54 outputs and
flushes/invalidates caches through Python loops each frame, costing ~20 ms/frame on
AX650N. Here we operate directly on the session's preallocated AX_ENGINE_IO_BUFFER_T
buffers:

  - audio chunks are memcpy'd into their input buffers;
  - state outputs are copied straight into the matching state input buffers
    (never materialised as numpy arrays);
  - only the 10 tiny probability outputs are returned as numpy arrays.

Steady-state cost is ~7-8 ms/frame (NPU RunSyncV2 itself ~3 ms), comfortably below
the 20 ms frame period.
"""
import ctypes
import os

import numpy as np


class Engine:
    def __init__(self, path):
        self.path = str(path)
        if os.path.splitext(self.path)[1].lower() != ".axmodel":
            raise RuntimeError("this package only supports precompiled .axmodel on AX650")
        try:
            import axengine as axe
            from axengine._axe_capi import sys_lib, engine_lib, engine_cffi
        except ImportError as e:
            raise RuntimeError(
                "axengine is not available: run this package on an AX650 board (pyaxengine)"
            ) from e

        self._sys = sys_lib
        self._lib = engine_lib
        self._ffi = engine_cffi
        self.sess = axe.InferenceSession(self.path, providers=["AxEngineExecutionProvider"])
        self._s = self.sess._sess
        self._io = self._s._io[0]
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self._in_idx = {n: i for i, n in enumerate(self.input_names)}
        self._out_idx = {n: i for i, n in enumerate(self.output_names)}

        io = self._io
        self._in_phy = [io.pInputs[i].phyAddr for i in range(io.nInputSize)]
        self._in_vir = [io.pInputs[i].pVirAddr for i in range(io.nInputSize)]
        self._in_size = [io.pInputs[i].nSize for i in range(io.nInputSize)]
        self._in_addr = [int(engine_cffi.cast("uintptr_t", p)) for p in self._in_vir]
        self._out_phy = [io.pOutputs[i].phyAddr for i in range(io.nOutputSize)]
        self._out_vir = [io.pOutputs[i].pVirAddr for i in range(io.nOutputSize)]
        self._out_size = [io.pOutputs[i].nSize for i in range(io.nOutputSize)]
        self._out_addr = [int(engine_cffi.cast("uintptr_t", p)) for p in self._out_vir]

        self._state_names = [n[3:] for n in self.input_names if n.startswith("in_")]
        # (out buffer index, in buffer index, bytes) for all 44 explicit states
        self._state_pairs = []
        for n in self.input_names:
            if n.startswith("in_"):
                oi = self._out_idx["out_" + n[3:]]
                ii = self._in_idx[n]
                self._state_pairs.append((oi, ii, min(self._out_size[oi], self._in_size[ii])))
        self._audio_pairs = [
            (self._in_idx["user_chunk"], self._in_size[self._in_idx["user_chunk"]]),
            (self._in_idx["agent_chunk"], self._in_size[self._in_idx["agent_chunk"]]),
        ]
        # head outputs (probabilities) -> (out index, temp numpy buffer, bytes)
        self._heads = []
        for o in self.sess.get_outputs():
            if not o.name.startswith("out_"):
                shape = tuple(o.shape)
                buf = np.empty(shape, dtype=o.dtype)
                self._heads.append((o.name, self._out_idx[o.name], buf,
                                    int(np.prod(shape)) * buf.dtype.itemsize))
        # state shapes for reset/diagnostics
        self.state_shapes = {}
        for i in self.sess.get_inputs():
            if i.name.startswith("in_"):
                self.state_shapes[i.name[3:]] = tuple(i.shape)
        self.reset_state()

    def reset_state(self):
        """Zero all explicit state input buffers (audio inputs are overwritten per frame)."""
        for oi, ii, size in self._state_pairs:
            ctypes.memset(self._in_addr[ii], 0, size)
            self._sys.AX_SYS_MflushCache(self._in_phy[ii], self._in_vir[ii], self._in_size[ii])

    def run_frame(self, user_chunk, agent_chunk):
        """Run one 20 ms frame. user/agent are 1-D or [1,320] float32 arrays."""
        u = np.ascontiguousarray(user_chunk, dtype=np.float32).reshape(-1)
        a = np.ascontiguousarray(agent_chunk, dtype=np.float32).reshape(-1)
        u_ptr = u.ctypes.data
        a_ptr = a.ctypes.data
        ctypes.memmove(self._in_addr[self._audio_pairs[0][0]], u_ptr,
                       min(len(u) * 4, self._audio_pairs[0][1]))
        ctypes.memmove(self._in_addr[self._audio_pairs[1][0]], a_ptr,
                       min(len(a) * 4, self._audio_pairs[1][1]))

        # CPU wrote audio + previous frame's state copy -> flush all input caches
        for i in range(self._io.nInputSize):
            self._sys.AX_SYS_MflushCache(self._in_phy[i], self._in_vir[i], self._in_size[i])

        ret = self._lib.AX_ENGINE_RunSyncV2(self._s._handle[0], self._s._context[0],
                                            self._s._io)
        if ret != 0:
            raise RuntimeError(f"AX_ENGINE_RunSyncV2 failed: {ret}")

        # NPU wrote outputs -> invalidate caches before CPU reads them
        for i in range(self._io.nOutputSize):
            self._sys.AX_SYS_MinvalidateCache(self._out_phy[i], self._out_vir[i],
                                              self._out_size[i])

        # state feedback directly output buffer -> input buffer
        for oi, ii, size in self._state_pairs:
            ctypes.memmove(self._in_addr[ii], self._out_addr[oi], size)

        # copy tiny probability outputs and hand back independent arrays
        out = {}
        for name, oi, buf, nbytes in self._heads:
            ctypes.memmove(buf.ctypes.data, self._out_addr[oi], nbytes)
            out[name] = buf.copy()
        return out

    def dump_state(self):
        """Diagnostic copy of all explicit states (10 MB); not used per frame."""
        res = {}
        for n in self.state_names():
            ii = self._in_idx["in_" + n]
            shape = self.state_shapes[n]
            arr = np.empty(shape, dtype=np.float32)
            ctypes.memmove(arr.ctypes.data, self._in_addr[ii], arr.nbytes)
            res[n] = arr
        return res

    def state_names(self):
        return list(self._state_names)
