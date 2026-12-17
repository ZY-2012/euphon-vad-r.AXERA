"""Events emitted by euphon-vad-r.

Event and concept names are part of the public API and are in English.
The model never receives or returns a language: the app knows it and maps
concepts to words or pre-generated clips.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# Event types
SPEECH_PROB = "speech_prob"
SPEECH_START = "speech_start"
SPEECH_END = "speech_end"
BACKCHANNEL = "backchannel"
FILLER = "filler"
END_OF_TURN = "end_of_turn"
BARGE_IN = "barge_in"
USER_BACKCHANNEL = "user_backchannel"
# acoustic signals about the user's speech (never emotions)
USER_LAUGH = "user_laugh"
RAISED_VOICE = "raised_voice"
WHISPER = "whisper"
FILLED_PAUSE = "filled_pause"
SIGNALS = (USER_LAUGH, RAISED_VOICE, WHISPER, FILLED_PAUSE)

EVENT_TYPES = (
    SPEECH_PROB,
    SPEECH_START,
    SPEECH_END,
    BACKCHANNEL,
    FILLER,
    END_OF_TURN,
    BARGE_IN,
    USER_BACKCHANNEL,
    *SIGNALS,
)

# Backchannel concepts (agent reactions, never user emotions).
CONCEPTS = (
    "continuer",
    "agreement",
    "understanding",
    "surprise",
    "empathy",
    "laugh_along",
    "thinking",
)
# Reserved for a later version (the model has these outputs, but they were not trained in v1
# and the runtime does not report them).
INTENSITIES = ("low", "high")
TONES = ("neutral", "warm", "excited")


@dataclass(frozen=True)
class Event:
    """One event.

    t: stream time in seconds at which the event is emitted (this is what the
       app sees, so it includes the detection latency).
    data: extra fields, e.g. ``onset`` for speech_start, ``probability`` and
       ``reason`` for end_of_turn, ``concept`` for filler/backchannel.
    """

    type: str
    t: float
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"t": round(self.t, 3), "type": self.type, **self.data}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)
