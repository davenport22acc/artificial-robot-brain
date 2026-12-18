"""Reproduce the v4 public EEG run without connecting to any hardware."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from brain.runtime import load
from eeg.learn import CALIBRATION, OUT


def check_service():
    from fastapi.testclient import TestClient

    from brain.service import create_app

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo.npz"
        env = {
            "BRAIN_PUBLIC_REPLAY": "1",
            "BRAIN_PATH": str(path),
            "BRAIN_TOKEN": "offline-test",
            "BRAIN_CALIBRATION": "",
            "DEMO_NO_AUTH": "0",
        }
        with patch.dict(os.environ, env), TestClient(create_app()) as api:
            api.headers["Authorization"] = "Bearer offline-test"
            for run in (1, 2):
                response = api.post("/observe", json={"distress": 0.6})
                response.raise_for_status()
                decision = response.json()
                eeg = decision["public_eeg"]
                if eeg["run"] != run or eeg["subject"] != 10:
                    raise RuntimeError("Unexpected replay window")
                reply = api.post(
                    "/outcome",
                    json={"decision_id": decision["decision_id"], "after": 0.4},
                )
                reply.raise_for_status()
                state = api.get("/activity").json()
                kinds = {w["kind"] for w in state["windows"]}
                if (
                    not {"public_eeg", "decision", "outcome"} <= kinds
                    or state["turn"]["public_eeg"] != eeg
                ):
                    raise RuntimeError("Missing EEG or response on the stage")
                print(
                    "Replay",
                    eeg,
                    "action",
                    decision["action"],
                    "reward",
                    reply.json()["reward"],
                )
        resumed = load(path)
        if (
            resumed.pending
            or len(resumed.history) != 2
            or resumed.history[-1]["public_eeg"]["run"] != 2
        ):
            raise RuntimeError("Replay history did not survive a checkpoint")
    print("Public replay, decisions, synthetic outcomes and restore passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eeg-python", default=sys.executable, help="Python with requirements-eeg.txt"
    )
    parser.add_argument("--local", action="store_true", help="Use verified data/tiny")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--emotion",
        action="store_true",
        help="Run the independent EEGEmotions-27 experiment",
    )
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="Exercise the trained public replay only",
    )
    args = parser.parse_args()
    if not args.check_only:

        def run(python, module, *flags):
            subprocess.run([python, "-u", "-m", module, *flags], check=True)

        local = ["--local"] if args.local else []
        if args.emotion:
            run(args.eeg_python, "eeg.emotion_windows", *local)
        if not args.emotion or not CALIBRATION.exists():
            run(args.eeg_python, "eeg.public_windows", *local)
        if not CALIBRATION.exists():
            run(
                args.eeg_python,
                "eeg.train",
                "--out",
                str(CALIBRATION.parent),
                *(["--model", "data/tiny"] if args.local else []),
            )
            run(sys.executable, "eeg.calibrate", "--out", str(CALIBRATION.parent))
        if args.emotion:
            run(sys.executable, "eeg.emotion")
            run(sys.executable, "experiments.emotion")
            return
        run(sys.executable, "eeg.learn")
        run(sys.executable, "experiments.public_adapter")
        print("Evaluation saved in", OUT / "report.json")
    check_service()


if __name__ == "__main__":
    main()
