# Sophie and the shared v4 brain

Run [mazed.v4](../mazed/v4.py) instead of the legacy worker for a single-speaker demo. The [stage page](../web/demo.html) and the voice worker use one brain service. The microphone lobby on the separate Sophie branch dispatches the same LiveKit agent name, `robot-brain`. Only run one worker with this name on the project during the demo.

## Check without a microphone

From the repository root in PowerShell, with the core development environment installed, run

```powershell
.\.venv\Scripts\python -m pip install -r requirements-voice.txt
.\.venv\Scripts\python -m pytest -q tests/test_voice_v4.py
```

This checks the installed Mazed tool dispatcher, HTTP contract, stage state, skips and stale turns with synthetic ratings. A skipped test means the optional plugin was unavailable. No voice call is placed.

## Connect a live room

Use one participant and one room at a time. Start a fresh brain for each participant. Spoken content goes through LiveKit and Mazed. Obtain permission for the call before opening a microphone. This setup sends no EEG, experiment logs or headset files to either service.

1. Put `MAZED_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the worker's ignored `.env.local` or process environment. The lobby and worker need the same LiveKit project. Keep secrets out of the browser and Git.
2. Start a fresh loopback-only demo service in one terminal. This setting allows any local client to control the demo. Use a protected environment and set a matching `BRAIN_TOKEN` on both processes for authenticated operation instead.

```powershell
$env:DEMO_NO_AUTH = "1"
$env:BRAIN_PATH = "data/voice-demo-$([guid]::NewGuid()).npz"
# Optional for a fresh checkpoint if the public calibration exists
# $env:BRAIN_CALIBRATION = "data/public-v4/public_circuit.npz"
.\.venv\Scripts\python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8765
```

3. Open http://127.0.0.1:8765/demo.html. In a second terminal on the same host run

```powershell
$env:DEMO_NO_AUTH = "1"
$env:BRAIN_URL = "http://127.0.0.1:8765"
.\.venv\Scripts\python -m mazed.v4 dev
```

4. Dispatch `robot-brain` in the microphone lobby or a new LiveKit room. Keep the stage in view. Let Sophie submit both ratings, leaving the operator buttons alone. The speaker supplies a distress rating from zero to ten. The worker calls `/observe`, retains the decision ID locally and returns only the action and response guidance to Sophie.
5. After the spoken response, give a new distress rating. `/outcome` uses that number divided by ten. A declined rating or a normal disconnect with an open turn sends a null outcome to skip learning. If the worker crashes or a request times out, check the stage and use **No second report** to clear a pending turn. Do not retry a rating blindly.

The stage displays the selected action and learning result. Its explanatory sentence is separate from the live voice transcript. Check tool use during a real call before presenting it. The relief score is self-reported and does not establish that the reply caused a change.
