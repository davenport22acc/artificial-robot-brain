"""One controller per conversation. Only learned projections survive a restart."""

import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np

from .circuits import MEMORY, OUTPUT
from .model import Brain

GUIDANCE = {
    "listen": "Reflect what you heard in one sentence, then give the speaker room.",
    "offer_help": "Acknowledge what they shared and ask whether they want a suggestion.",
    "recharge": "Keep it brief. Say the simulated robot is taking a short pause.",
}


class Controller:
    def __init__(self, path: Path):
        self.path = path
        self.lock = Lock()
        self.brain = Brain()
        self.decision_id = None
        if path.exists():
            learned = np.load(path, allow_pickle=False)
            initial = self.brain.weights[MEMORY, OUTPUT]
            if (
                learned.shape != initial.shape
                or not np.isfinite(learned).all()
                or np.any(learned[initial == 0] != 0)
                or np.any(learned[initial > 0] < 0.1)
                or np.any(learned > 4)
            ):
                raise ValueError("Invalid memory checkpoint")
            self.brain.weights[MEMORY, OUTPUT] = learned

    def observe(self, distress: float):
        with self.lock:
            state, _ = self.brain.observe(distress)
            self.decision_id = uuid4().hex
            return {
                **state,
                "decision_id": self.decision_id,
                "guidance": GUIDANCE[state["action"]],
            }

    def state(self):
        with self.lock:
            return {**self.brain.state(), "decision_id": self.decision_id}

    def trace(self):
        with self.lock:
            return self.brain.trace()

    def set_coupling(self, value: float):
        with self.lock:
            self.brain.set_coupling(value)
            return {"coupling": self.brain.coupling}

    def feedback(self, decision_id: str, reward: float):
        with self.lock:
            if not self.decision_id or decision_id != self.decision_id:
                raise ValueError("Feedback must refer to the current decision")
            result = self.brain.feedback(reward)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, self.brain.weights[MEMORY, OUTPUT], allow_pickle=False)
            os.replace(tmp, self.path)
            return result
