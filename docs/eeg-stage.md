# Recorded Cyton EEG to Mazed speech

Open [the local demo](http://127.0.0.1:8770/), choose **Recording**, select a screened scene and press **Run EEG → Speak**. The browser shows the measured traces, simulated spikes, votes, selected instruction, transcript and audio player. Repeat with a second scene. Each click runs inference again with the same twelve random seeds. Speech can vary.

The timeline activates the headset, UBM encoder, artificial brain and Mazed voice as the server progresses. The rotating [Blender brain](../mazed/brain3d/robot-brain.blend) maps 300 individual model cells to illustrated spatial positions and 600 sampled synapses from the public-trained checkpoint. Its lights replay the measured spike times of the first of twelve simulations over approximately five seconds. The population rates reflect the current 25 ms bin during playback and the full 700 ms run afterward. The [Blender headset](../mazed/brain3d/eeg-headset.blend) illustrates the eight-channel montage and Cyton board. Both spatial models are schematic.

## Setup

1. Prepare the [balanced public emotion checkpoints](emotion.md#reproduce) and verified UBM Tiny files under `data/tiny`. The encoder runs offline in the separate EEG environment. Set `EEG_PYTHON` if its Python executable is elsewhere.
2. Install the voice dependencies with `.\.venv\Scripts\python -m pip install -r requirements-voice.txt`. Set `MAZED_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the ignored root file `.env.local` or the server environment.
3. Choose the local experiment folder containing `events.jsonl`. Its first entry must reference the original Cyton 250 Hz TXT file under `Documents/OpenBCI_GUI/Recordings`. Keep both files private. Start the server from the repository root in PowerShell.

```powershell
$env:EEG_DEMO_SESSION = 'C:\path\to\experiment-session'
.\.venv\Scripts\python -m mazed.stage
```

**New Mazed reply** uses a fresh LiveKit room. The only scene-dependent input to Sophie is a fixed instruction for the winning behavior. The browser receives a WAV and any returned transcript. The demo publishes no microphone or camera track. Raw EEG, ratings and scene text remain on the computer.

**Saved Mazed audio** uses previously captured replies for each behavior without a network request. This option requires local `listen`, `offer_help` and `recharge` files in `data/stage-audio`, each with a WAV and matching JSON containing a `text` field. Restart after adding them. The repository excludes these files. If a new reply fails, explicitly select saved audio and rerun the scene.

**Live Cyton** is a separate, experimental input. Selecting it reads the latest eight seconds of a fresh OpenBCI GUI TXT recording. Pressing Run captures a window for one decision. It does not open the serial port or fall back to a recorded scene. Hardware verification is pending.

## What the display means

The replay reader checks the confirmed scene and ratings marker offsets for protocol `de-personal-02`, then screens the middle 2,000 samples for gaps and signal quality. The 1–40 Hz filter applies to the display. Fp1 was railed in this setup and is always excluded. The frozen encoder receives Fp2, C3, C4, P7, P8, O1 and O2. Only P7, P8, O1 and O2 match sites in the public adapter. We use their token means and standard deviations and set unavailable feature contributions to zero. There is no training on the wearer's recordings.

The raster shows one of twelve 300-cell simulations. Each uses 300 ms of sensory input and 400 ms for action selection. The largest vote count wins. Ties use the first matching vote in fixed seed order. Vote counts measure variation across simulations. Mean release is a synthetic signal. The receptor comparison counts choices that changed when its currents were blocked with the same noise. Neither measure establishes empathy or reliably identifies the wearer's emotion.
