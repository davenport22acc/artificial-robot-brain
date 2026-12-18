# Cyton EEG to Mazed speech

[Watch the demo on YouTube](https://youtube.com/shorts/q6grxS3aTek) · [Open the local app](http://127.0.0.1:8770/)

## Hosted experiment

The public Vercel and Fly builds serve the white EEG interface at `/`. Select one of the eleven released scenes and press **Replay** to view the previously computed UBM and neural simulation results, including the receptor-blocking comparison. The voice selector plays stored, generic Mazed Percept-1 replies. New EEG uploads, direct headset access, fresh model inference and new Mazed generation use the local app.

The [deployment instructions](deployment.md) cover both platforms. The [live dashboard](https://artificial-robot-brain.vercel.app/legacy/) uses the independent shared-brain service.

## Run a decision

Choose one source, select a screened scene or window if available, then press **Start**. Follow the signal from the headset through UBM Tiny and the 300 simulated neurons to Sophie's spoken reply. Open **Agent architecture** to see how the components connect.

| Input | What to provide |
| --- | --- |
| **Experiment dataset** | Select one of the [11 released scenes](../datasets/cyton-screened) or use your own session via `EEG_DEMO_SESSION`. |
| **Upload EEG** | Choose an original OpenBCI GUI Cyton TXT file (8 channels, 250 Hz, up to 128 MiB). Optionally add its matching Empathy Lab `events.jsonl` (up to 1 MiB) for scene markers and self-ratings. |
| **Live Cyton** | Start the data stream and TXT recording in OpenBCI GUI. Each decision reads the latest eight seconds from disk. Wait for eight new seconds before repeating. This input is experimental and awaits hardware verification. |

For marked recordings, the app verifies scene and ratings markers against the raw samples and screens the middle eight seconds of each complete scene. A byte-identical upload of the configured recording can reuse its markers. Other TXT-only uploads yield consecutive, non-overlapping eight-second windows without ratings. The local server retains the latest successful upload's screened windows in memory and ignores paths in uploaded JSON.

## Setup

1. Prepare the [core and EEG environments](public-adapter.md#reproduce-from-the-repository-root). Put the pinned [UBM Tiny](https://huggingface.co/facebook/universal-brain-tiny/tree/ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769) `config.json` and `model.safetensors` in `data/tiny/` and build the [balanced public emotion checkpoints](emotion.md#reproduce). The encoder verifies the local files and runs offline. Set `EEG_PYTHON` to override the default interpreter in `data/eeg-env`.
2. For fresh speech, set `MAZED_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the server environment or ignored root `.env.local`. Sophie receives a fixed instruction for the winning action via LiveKit. EEG, self-ratings and scene text stay local. The app publishes no microphone or camera track.
3. From the repository root in PowerShell, install dependencies and start the server. Leave the optional line commented for the bundled experiment. For a private session, point it to the folder containing `events.jsonl` from protocol `de-personal-02` referencing the original TXT under `Documents/OpenBCI_GUI/Recordings`.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-voice.txt
# $env:EEG_DEMO_SESSION = 'C:\path\to\experiment-session'
.\.venv\Scripts\python -m mazed.stage
```

For offline playback, place a WAV and matching JSON with a `text` field for each of `listen`, `offer_help` and `recharge` in `data/stage-audio/` before startup. Select saved audio to hear a previous Mazed reply for the chosen behavior. **Simulation only** runs the circuit without a voice request or saved audio. **Watch demo** opens the YouTube player on demand.

## Read the results

The demo preselects Scene 15 when available to illustrate release in this experiment. It initially highlights the first run in which blocking changed the choice, or the first release if all choices stayed the same. Select any of the twelve runs to inspect its firing rates, release, energy cost and paired choices in **Agent architecture**. This example illustrates a mechanism. Evaluate agreement with human ratings over all eligible scenes.

- **Human EEG.** The app rejects windows with gaps or poor signal quality. The 1–40 Hz filter applies only to the preview. The encoder excludes Fp1 and produces 16 tokens of 192 values per remaining channel. The public adapter uses token means and standard deviations at the four matching sites P7, P8, O1 and O2.
- **Simulated activity.** The [3D brain](../mazed/brain3d/robot-brain.blend) and spike raster replay the first of twelve runs. The calm and distress curves show mean firing rates across runs in 25 ms bins. Each run has 300 ms of sensory input and 400 ms of action selection.
- **Action.** When the distress population fires faster than the calm population over the input period, the circuit releases a synthetic signal, spends simulated ATP and favors offering help. A matched replay blocks receptor currents to test whether that signal changed the choice. The action with the most votes wins. A tie goes to the first tied action in fixed seed order.
- **Interpretation.** Self-ratings are for comparison only. The model stays frozen during replay. The learning loop in the architecture describes a future feedback experiment. Simulated distress alone cannot establish what the wearer felt or whether the agent experiences empathy.
