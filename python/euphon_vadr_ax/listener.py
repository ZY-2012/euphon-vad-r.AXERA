"""Streaming Euphon VAD-R listener backed by the AX650 axmodel.

API mirrors the official euphon_vadr.runtime Listener (ONNX-model path, no
Silero/Smart-Turn fallback). Feed 16 kHz mono float32 audio in any chunk size; the
model runs one 20 ms (320 sample) frame at a time with explicit on-NPU state
buffers.

    listener = Listener("models/euphon-vad-r.axmodel", "models/config.json")
    for event in listener.push(user_chunk, agent_chunk):
        print(event.to_json())
"""
from __future__ import annotations

import json
import os

import numpy as np

from .engine import Engine
from .logic import EventLogic, LogicConfig

SR = 16000
FRAME = 320
AGENT_HANGOVER_FRAMES = 10  # 200 ms
CALIBRATED = ("eot_threshold", "eot_min_silence_ms", "barge_threshold", "bc_threshold")


def _db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


class Listener:
    def __init__(self, model_path: str, config_path: str | None = None,
                 config: LogicConfig | None = None, options: dict | None = None,
                 agent_threshold_db: float = -50.0):
        self.engine = Engine(model_path)
        self.state_names = self.engine.state_names()
        self.thresholds = {}
        if config is None:
            if config_path and os.path.exists(config_path):
                cfg = json.load(open(config_path))
                self.thresholds = {k: float(v) for k, v in cfg.get("thresholds", {}).items()
                                   if k in CALIBRATED}
            config = LogicConfig(**{**self.thresholds, **(options or {})})
        self.logic = EventLogic(config)
        self.agent_threshold_db = agent_threshold_db
        self.reset()

    def reset(self) -> None:
        self.engine.reset_state()
        self.logic.reset()
        self._ubuf = np.zeros(0, dtype=np.float32)
        self._abuf = np.zeros(0, dtype=np.float32)
        self._agent_override = None
        self._agent_hang = 0
        self.time = 0.0

    def set_agent_speaking(self, speaking: bool | None) -> None:
        """Tell the listener whether the agent is speaking (None = detect from agent audio)."""
        self._agent_override = speaking

    def push(self, user: np.ndarray, agent: np.ndarray | None = None):
        user = np.asarray(user, dtype=np.float32).reshape(-1)
        agent = np.zeros_like(user) if agent is None else np.asarray(agent, dtype=np.float32).reshape(-1)
        if len(agent) != len(user):
            raise ValueError("user and agent chunks must have the same length")
        self._ubuf = np.concatenate([self._ubuf, user])
        self._abuf = np.concatenate([self._abuf, agent])
        events = []
        while len(self._ubuf) >= FRAME:
            u, self._ubuf = self._ubuf[:FRAME], self._ubuf[FRAME:]
            a, self._abuf = self._abuf[:FRAME], self._abuf[FRAME:]
            events.extend(self._frame(u, a))
        return events

    def frame_outputs(self, u: np.ndarray, a: np.ndarray) -> dict:
        """Run one 20 ms frame and return probability outputs."""
        res = self.engine.run_frame(u, a)
        return {k: np.asarray(v)[0] for k, v in res.items()}

    def _frame(self, u: np.ndarray, a: np.ndarray):
        self.time += FRAME / SR
        p = self.frame_outputs(u, a)
        p = {k: (float(v) if np.ndim(v) == 0 else v) for k, v in p.items()}
        if self._agent_override is not None:
            agent_active = self._agent_override
        else:
            if _db(a) > self.agent_threshold_db:
                self._agent_hang = AGENT_HANGOVER_FRAMES
            else:
                self._agent_hang = max(0, self._agent_hang - 1)
            agent_active = self._agent_hang > 0
        return self.logic.step(p, agent_active)
