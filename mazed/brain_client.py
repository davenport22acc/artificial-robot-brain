"""HTTP client for the shared adaptive brain the stage page is watching."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

GUIDANCE = {
    "listen": "Reflect what you heard in one sentence, then give the speaker room.",
    "offer_help": "Acknowledge what they shared and ask whether they want a suggestion.",
    "recharge": "Keep it brief. Say the simulated robot is taking a short pause.",
}


class BrainClient:
    def __init__(self, base=None, token=None, poster=None):
        self.base = (base or os.environ.get("BRAIN_URL", "http://127.0.0.1:8765")).rstrip("/")
        if token is None and os.environ.get("DEMO_NO_AUTH") != "1":
            token = os.environ.get("BRAIN_TOKEN")
        self.token = token
        self._poster = poster

    def post(self, path, body):
        if self._poster:
            return self._poster(path, body)
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        request = Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=15) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise ValueError(detail or f"Brain returned {exc.code}") from exc
        except URLError as exc:
            raise ValueError("The robot brain service is not reachable.") from exc

    def observe(self, rating):
        state = self.post("/observe", {"distress": float(rating) / 10})
        return {
            "decision_id": state["decision_id"],
            "action": state["action"],
            "guidance": GUIDANCE[state["action"]],
        }

    def outcome(self, decision_id, rating):
        after = None if rating is None else float(rating) / 10
        return self.post("/outcome", {"decision_id": decision_id, "after": after})
