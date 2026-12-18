# Learning from eight channels of public EEG

**Question.** Can a public EEG recording drive the simulated neurons strongly enough for their spikes to distinguish eyes open from eyes closed on new participants? We chose this task because the recordings include that label. They contain no distress ratings or empathy outcomes.

## What learns

```mermaid
flowchart TD
    Raw[8 seconds of EEG at 8 sites] --> U[Frozen UBM Tiny]
    U --> Z[8 vectors of length 192]
    Z --> D[Learned ridge decoder]
    Raw -.->|spectral targets during fitting| D
    D --> P[8 sites x 3 band fractions]
    P --> I[24 pulse trains]
    I --> S[24 sensory cells in the social population]
    S -->|570 learned connections| A[Two banks of 24 excitatory cells in the affect population]
    A --> R[Compare spike rates for eye state]
    R -.->|training error against run label| S
    A --> B[Ongoing circuit state]
    X[Separate distress rating] --> B
    B --> C[Action and subsequent feedback]
```

1. **Encode.** [The extractor](../eeg/public_windows.py) selects Fp1, Fp2, C3, C4, P7, P8, O1 and O2 at 160 Hz, with standard coordinates. It passes all eight sites together to [Meta UBM Tiny](https://huggingface.co/facebook/universal-brain-tiny/tree/ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769). Each site has 16 time tokens. We average those tokens within each site and check the layout by reversing signals and coordinates together. The encoder weights stay frozen.
2. **Fit the adapter.** [Ridge regression](../eeg/adapter.py) learns 192 coefficients and one intercept for each of three bands, shared across electrodes. The targets are Hann-windowed power fractions in 4–8, 8–13 and 13–30 Hz relative to 4–30 Hz, measured on the same window. We fit the scaler, intercepts and site means on training participants only. The 579 coefficients reconstruct spectra from UBM features.
3. **Drive the cells.** Each fraction becomes a pulse rate in Hz given by `clip(40 + 120 × (fraction − training site mean), 5, 75)`. The 24 inputs each drive one excitatory cell with 1 ms pulses of 90 model units for 300 simulated ms. This compresses eight seconds into a sensory cue. The mapping is an engineering choice and makes no claim that a scalp electrode corresponds to three biological cells.
4. **Train synapses.** [The trainer](../eeg/learn.py) starts from the v4 P7 calibration. During three shuffled passes it reads the actual input spike rates and compares two groups of 24 excitatory cells. A larger mean rate in the second group predicts closed eyes. For each existing connection, the update is `0.08 × error × clip((input Hz − 40) / 30, −1, 1) × bank sign`. Error is the target (open −1, closed +1) minus the clipped difference in bank rates divided by 12 Hz. Bank signs are −1 for open and +1 for closed. Strengths stay in [0.2, 6.2] before coupling. Only these connections change during this phase. The cells keep their existing ion channels, morphology and metabolism.
5. **Use the brain.** The state after stimulation feeds into a normal robot decision. Neither the run label nor the predicted eye state selects an action. A separate rating still supplies distress. The ordinary outcome rule can then update the action pathway and social coupling in the replay copy.

## Public pilot

We used [Schalk et al., EEG Motor Movement/Imagery Dataset v1.0.0, PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) (DOI 10.13026/C28G6P, ODC-By 1.0). The [manifest](../eeg/physionet.sha256) lists the [published checksums](https://physionet.org/files/eegmmidb/1.0.0/SHA256SUMS.txt) for 24 EDF files. R01 is eyes open and R02 is eyes closed. Seven non-overlapping eight-second windows per recording use the first 56 seconds. S001–S009 supplied 126 training windows. S010–S012 supplied **42 distinct test windows**. We do not know whether Meta used these participants in pretraining. The [UBM weights](https://huggingface.co/facebook/universal-brain-tiny) carry a noncommercial CC BY-NC 4.0 license.

[The evaluation](../experiments/public_adapter.py) resets the circuit for each window and repeats it with matched simulation noise across conditions (seeds 101, 102, 103). Every condition gets 100 ms of warm-up and 300 ms of stimulation or background activity. Plasticity is off. These repeats measure simulation variability. The sample still contains only three test participants.

| Condition | Eye-state accuracy |
| --- | ---: |
| Two calibrated decay factors alone | 50.0% |
| Learned adapter, original synapses | 40.5% |
| Learned adapter and trained synapses | **73.8%** |
| Trained circuit, windows shuffled within participant | 50.8% |
| Direct O1/O2 alpha fraction above the training mean | **78.6%** |

The trained circuit scored 85.7%, 97.6% and 38.1% for S010, S011 and S012 respectively. The simpler raw alpha rule won overall. Mean absolute error in reconstructed band fractions was 7.60 percentage points versus 12.69 for always predicting each site's training mean.

With an identical synthetic distress rating of 6/10, the robot changed its action in 8 of 126 paired simulations relative to the original synapses and 12 of 126 relative to shuffled input. This measures sensitivity. We have no ground truth for whether the chosen actions helped anyone.

**Consecutive replay.** The robot classified **30 of 42 windows correctly (71.4%)**. It chose listen 18 times, recharge 14 times and offer help 10 times. This test carries over voltages, energy, synaptic state and feedback across all 42 windows, alternating open and closed windows within each participant. Synthetic ratings are 6/10 before and 4/10 afterward. There are no wall-clock idle steps. An interactive session adds idle steps, so its predictions may differ.

## Reproduce from the repository root

Use the core development environment and the EEG environment described in the README. For a fresh install in PowerShell, run these commands once.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
python -m venv data/eeg-env
.\data\eeg-env\Scripts\python -m pip install -r requirements-eeg.txt
```

Run the complete experiment with one command.

```powershell
.\.venv\Scripts\python -m experiments.public_pipeline --eeg-python .\data\eeg-env\Scripts\python.exe
```

Add `--local` for the verified UBM Tiny files in `data/tiny`. Missing public EDF files are downloaded. The runner reuses the public P7 calibration in `data/public-v4` or creates it if missing. It reads no Cyton recordings. Outputs stay under ignored `data/public-adapter/` and are replaced on rerun.

| File | Contents |
| --- | --- |
| `windows.npz` | UBM features, spectral targets, participant, run, start time and provenance |
| `adapter.npz` | Trained decoder and normalization |
| `brain.npz` | Trained v4 weights at time zero with empty history |
| `report.json` | Aggregate metrics, 126 matched simulations and 42 consecutive turns |

For a quick service check with the saved files, run `.\.venv\Scripts\python -m experiments.public_pipeline --check-only`. It submits two decisions and outcomes through FastAPI, checks the spike windows and reloads the temporary checkpoint. It needs no headset or voice account.

## Optional local dashboard

Use a fresh PowerShell session. Keep this replay separate from any other robot. The example runs without authentication on loopback only.

```powershell
$env:DEMO_NO_AUTH = "1"
$env:BRAIN_PUBLIC_REPLAY = "1"
$env:BRAIN_PATH = "data/public-adapter/demo-$([guid]::NewGuid()).npz"
Remove-Item Env:BRAIN_CALIBRATION -ErrorAction SilentlyContinue
.\.venv\Scripts\python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8766
```

Open [the replay dashboard](http://127.0.0.1:8766/demo.html). Send a test rating, compare the actual eye condition with the prediction, then record or skip the follow-up. Each accepted observation consumes one public window. The dashboard comparison tool runs a separate coupling experiment and does not advance replay. After 42 turns, restart with a fresh output path. The original trained checkpoint stays unchanged. For the [Mazed worker](mazed-v4.md), keep authentication enabled and point the worker at that authenticated service.
