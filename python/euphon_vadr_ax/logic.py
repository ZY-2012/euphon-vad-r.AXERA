"""Turns per-frame model outputs (every 20 ms) into events.

Kept separate from the model so the rules can be tested with synthetic
probabilities. Rules (piano.md, sections 1-ter and 4):
- VAD with hysteresis -> speech_start / speech_end;
- end_of_turn once per user turn, after a short silence, when the end-of-turn
  probability is high; a silence timeout closes the turn anyway;
- while the agent speaks, user speech is either barge_in (sustained, high barge-in
  probability) or user_backchannel (ends before that);
- backchannel only while the user holds the floor, never while the agent speaks,
  at least ``bc_min_gap_s`` apart, with a rate setting (low / medium / high);
- filler if the agent has not started ``filler_after_ms`` after end_of_turn;
- acoustic signals (user_laugh, raised_voice, whisper, filled_pause) on rising edges.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import events as ev
from .events import CONCEPTS, Event

FRAME_S = 0.02
PARA_SIGNALS = (ev.USER_LAUGH, ev.RAISED_VOICE, ev.WHISPER, ev.FILLED_PAUSE)
RATE_SCALE = {"low": 1.25, "medium": 1.0, "high": 0.8}  # multiplies the backchannel threshold


@dataclass
class LogicConfig:
    vad_on: float = 0.5
    vad_off: float = 0.35
    vad_min_on_ms: int = 60
    vad_min_off_ms: int = 160
    eot_threshold: float = 0.5
    eot_min_silence_ms: int = 100
    eot_max_silence_ms: int = 2500
    barge_threshold: float = 0.5
    barge_min_ms: int = 200
    bc_threshold: float = 0.5
    bc_min_gap_s: float = 1.5
    reaction_rate: str = "medium"  # low | medium | high | off
    filler_after_ms: int = 700
    para_threshold: float = 0.5
    para_min_ms: int = 100
    emit_speech_prob: bool = False

    def frames(self, ms: float) -> int:
        return max(1, int(round(ms / 1000 / FRAME_S)))


@dataclass
class _State:
    t: int = 0  # frames processed
    in_speech: bool = False
    on_count: int = 0
    off_count: int = 0
    onset: int = 0
    offset: int = 0
    turn_open: bool = False
    turn_closed_at: int = -1
    overlap: bool = False  # user speech that started while the agent spoke
    overlap_hits: int = 0
    overlap_decided: bool = False
    last_bc: float = -1e9
    awaiting_agent: bool = False
    para_on: list = field(default_factory=lambda: [False] * 4)
    para_count: list = field(default_factory=lambda: [0] * 4)


class EventLogic:
    def __init__(self, cfg: LogicConfig | None = None):
        self.cfg = cfg or LogicConfig()
        self.s = _State()

    def reset(self) -> None:
        self.s = _State()

    def step(self, p: dict, agent_active: bool) -> list[Event]:
        """p: per-frame outputs: vad, eot, backchannel, concept (7), intensity, tone (3; both untrained in v1),
        barge_in, para (4) — probabilities in [0, 1]."""
        c, s = self.cfg, self.s
        s.t += 1
        now = s.t * FRAME_S
        out: list[Event] = []
        if c.emit_speech_prob:
            out.append(Event(ev.SPEECH_PROB, now, {"p": round(float(p["vad"]), 3)}))

        # ---- VAD hysteresis
        started = ended = False
        if not s.in_speech:
            s.on_count = s.on_count + 1 if p["vad"] >= c.vad_on else 0
            if s.on_count == 1:
                s.onset = s.t - 1
            if s.on_count >= c.frames(c.vad_min_on_ms):
                s.in_speech, s.off_count, started = True, 0, True
                out.append(Event(ev.SPEECH_START, now, {"onset": round(s.onset * FRAME_S, 3)}))
        else:
            s.off_count = s.off_count + 1 if p["vad"] < c.vad_off else 0
            if s.off_count == 1:
                s.offset = s.t - 1
            if s.off_count >= c.frames(c.vad_min_off_ms):
                s.in_speech, s.on_count, ended = False, 0, True
                out.append(Event(ev.SPEECH_END, now, {"offset": round(s.offset * FRAME_S, 3)}))

        # ---- user speech over the agent: barge-in or user backchannel
        if started:
            if agent_active:
                s.overlap, s.overlap_hits, s.overlap_decided = True, 0, False
            else:
                s.turn_open = True
                s.awaiting_agent = False
        if s.overlap and not s.overlap_decided:
            if not agent_active:  # the agent stopped by itself: a normal user turn
                s.overlap, s.turn_open = False, True
            elif s.in_speech:
                s.overlap_hits = s.overlap_hits + 1 if p["barge_in"] >= c.barge_threshold else 0
                if s.overlap_hits >= c.frames(c.barge_min_ms):
                    s.overlap_decided, s.turn_open = True, True
                    out.append(Event(ev.BARGE_IN, now, {"onset": round(s.onset * FRAME_S, 3)}))
            if ended and not s.overlap_decided:
                s.overlap = False
                out.append(Event(ev.USER_BACKCHANNEL, now, {"onset": round(s.onset * FRAME_S, 3)}))
        if s.overlap and s.overlap_decided and ended:
            s.overlap = False

        # ---- end of turn
        if s.turn_open and not s.in_speech and not s.overlap:
            silence_ms = (s.t - s.offset) * FRAME_S * 1000
            if silence_ms >= c.eot_min_silence_ms and (
                p["eot"] >= c.eot_threshold or silence_ms >= c.eot_max_silence_ms
            ):
                reason = "model" if p["eot"] >= c.eot_threshold else "silence_timeout"
                s.turn_open, s.turn_closed_at, s.awaiting_agent = False, s.t, True
                out.append(Event(ev.END_OF_TURN, now, {"probability": round(float(p["eot"]), 3),
                                                       "reason": reason}))

        # ---- backchannel while the user holds the floor
        if (c.reaction_rate != "off" and s.turn_open and not agent_active and not s.overlap
                and now - s.last_bc >= c.bc_min_gap_s):
            th = min(0.99, c.bc_threshold * RATE_SCALE.get(c.reaction_rate, 1.0))
            if p["backchannel"] >= th:
                concepts = np.asarray(p["concept"], dtype=np.float64).copy()
                concepts[CONCEPTS.index("thinking")] = -1  # thinking is the filler event
                # intensity and tone are reserved outputs, not trained in v1: not reported
                out.append(Event(ev.BACKCHANNEL, now, {
                    "concept": CONCEPTS[int(np.argmax(concepts))],
                    "probability": round(float(p["backchannel"]), 3)}))
                s.last_bc = now

        # ---- filler while the answer is not ready
        if s.awaiting_agent:
            if agent_active or s.in_speech:
                s.awaiting_agent = False
            elif (s.t - s.turn_closed_at) * FRAME_S * 1000 >= c.filler_after_ms:
                s.awaiting_agent = False
                out.append(Event(ev.FILLER, now, {"concept": "thinking"}))

        # ---- acoustic signals on rising edges
        for i, name in enumerate(PARA_SIGNALS):
            if p["para"][i] >= c.para_threshold:
                s.para_count[i] += 1
                if not s.para_on[i] and s.para_count[i] >= c.frames(c.para_min_ms):
                    s.para_on[i] = True
                    out.append(Event(name, now, {"probability": round(float(p["para"][i]), 3)}))
            else:
                s.para_count[i] = 0
                s.para_on[i] = False
        return out
