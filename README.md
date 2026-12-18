# Artificial Robot Brain

A research project to build a biologically inspired robot brain that develops empathy through experience. Mazed provides the conversational interface. Artificial neurons determine the robot's internal dynamics, action selection, and learning.

**Working prototype.** Run the circuit locally with synthetic cues or connect the [Mazed Percept-1 agent](mazed/agent.py) to LiveKit. The agent asks for a spoken distress rating and feedback. The simulation runs in response to events. EEG acquisition, Meta UBM, continuous real-time operation and physical actuators remain research goals.

[Run it locally](#4-run-the-prototype) · [Voice setup](#mazed-percept-1) · [Neural circuit](brain/circuits.py)

## 1. Artificial brain architecture

![Circuit diagram of the 300 simulated spiking neurons and feedback loop](docs/architecture.svg)

The circuit contains 240 excitatory and 60 inhibitory cells. The seven populations describe engineering roles. Their sizes and connections are design choices awaiting experimental calibration.

| Neural population | Function |
| --- | --- |
| Interoception | Encodes the simulated energy deficit. |
| Social perception | Receives the person's explicit distress rating. |
| Affective processing | Processes both the robot's own distress and distress originating from another person. |
| Regulation | Inhibits excessive activity and restores internal equilibrium. |
| Memory | Retains associations between experiences, actions, and outcomes. |
| Neuromodulation | Controls when connections strengthen or weaken through experience. |
| Action selection | Competing neural populations determine how the robot responds. |

The software prototype uses Izhikevich spiking neurons with excitatory and inhibitory connections, recurrent activity, and membrane recovery dynamics. [Neuron model paper](https://www.izhikevich.org/publications/spikes.pdf)

## 2. How empathy develops

The central hypothesis is **homeostatic coupling**. When the robot detects that a person is distressed, part of its own neural regulation circuit becomes active. Helping the person recover becomes one of the ways the robot can restore its own equilibrium.

The [simulator](brain/model.py) integrates each neuron at 1 ms intervals. Each observation drives 400 ms of activity. The highest mean firing rate among affordable action groups wins. Helping costs four percentage points of battery capacity, listening is free and recharging restores up to 15 points.

![Paired spike rasters for the same synthetic social input with coupling disabled and enabled](experiments/spikes.svg)

In this example (seed 7), social neurons fire at 48.8 Hz in both runs. Turning on the connection to shared affect raises its mean rate from 13.7 to 32.5 Hz. The leading action changes from listening to offering help. This checks a deliberately wired bias toward helping. It does not establish that empathy emerged through training.

The simulator marks connections from memory cells that fired shortly before spikes in the chosen action group. Explicit feedback drives 120 ms of modulatory activity. Reward sign, modulatory firing and the timing trace jointly determine each update. Existing excitatory memory-to-action weights stay within 0.1–4.0. Other projections are fixed.

The robot's overall drive can be represented as

$$D(t) = D_{\mathrm{self}}(t) + \lambda D_{\mathrm{human}}(t)$$

The coupling strength $\lambda$ determines how strongly the person's state affects the robot's own regulation. Yoshida and Man have explored this mechanism in simulated agents. [Homeostatic Coupling for Prosocial Behavior](https://arxiv.org/abs/2506.12894)

For learning, the design uses **reward-modulated synaptic plasticity**. When the robot selects an action and receives feedback that it helped, recently active pathways can change. Over time, that affects which actions the brain selects. [Three-factor learning rules](https://pubmed.ncbi.nlm.nih.gov/26834568/)

## 3. EEG experiments

The OpenBCI Cyton and Ultracortex Mark IV, alongside published neuroscience datasets, will provide measurements to constrain the network's dynamics.

- Oscillation frequencies and relative power.
- Response onset and duration following an emotional stimulus.
- Recovery time.
- Changes in activity across neural populations.

We will tune circuit parameters on one set of recordings and test the resulting dynamics on another. A population-level readout from the artificial brain will provide a signal for comparison with the human EEG. [EEG forward modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC6305460/) · [EEG study of observed pain](https://link.springer.com/article/10.3758/s13415-025-01382-1)

### Meta Universal Brain Model

We will evaluate Meta's Universal Brain Model (UBM) as a pretrained EEG encoder. It was designed to extract representations from EEG, MEG, iEEG, fMRI, and fNIRS. The released Tiny model is a starting point for local inference. [Universal Brain Model code and tutorials](https://github.com/facebookresearch/universal-brain) · [Tiny model weights](https://huggingface.co/facebook/universal-brain-tiny)

- Record timestamped, labeled sessions with the eight-channel Cyton, retaining the actual electrode positions.
- Prepare EEG using the model's documented preprocessing and extract embeddings. Compare a lightweight readout trained on those embeddings with conventional EEG features such as band power and event-related responses.
- Use measurable population dynamics and validated features to evaluate candidate artificial neural circuits on held-out recordings.
- Evaluate whether learned EEG representations improve generalization across sessions. Distress and empathy labels will come from the experimental protocol and participant feedback.

The UBM code is MIT-licensed. Its published weights carry a CC BY-NC 4.0 noncommercial license. We will use the weights for research within those terms. [Model card and license](https://huggingface.co/facebook/universal-brain-base)

### Synchronized human EEG and artificial neuron recordings

The aim is to compare the dynamics of the human brain with the artificial neural circuit under controlled conditions. The initial human recording uses the eight-channel OpenBCI Cyton on the Ultracortex Mark IV. Record the actual electrode positions, reference, sampling frequency (250 Hz for the Cyton), electrode contact checks, and signal-quality flags.

Use BrainFlow or the OpenBCI GUI to acquire EEG. Record EEG, artificial neuron telemetry, experimental events, Mazed speech onset and offset, and optional heart and respiration signals on a synchronized timeline using Lab Streaming Layer (LSL). Preserve original timestamps and verify event timing against the stimulus presentation. Store raw personal recordings locally. [OpenBCI LSL guide](https://docs.openbci.com/Software/CompatibleThirdPartySoftware/LSL/)

For the simulated brain, capture each neuron's spikes and membrane potential, population firing rates, excitatory and inhibitory synaptic currents, internal homeostatic error, and any changes in synaptic weights. Build a population-level EEG proxy from the synaptic activity of the excitatory populations, and retain the original neural telemetry for causal analysis. Scalp EEG measures electrical fields generated by neural populations, so comparing physical voltages directly would require a biophysical forward model. For Prima-Lux, record available neuron telemetry and output events with calibrated timestamps and export weights before and after each learning experiment. [EEG forward modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC6305460/) · [Artificial Brains telemetry](https://github.com/artificial-brains-inc/artificial_brains#live-neuron-telemetry) · [Weight export](https://github.com/artificial-brains-inc/artificial_brains/blob/main/WEIGHTS.md)

#### Measurement protocol

1. **Baseline calibration.** Record six randomized pairs of 30-second eyes-open and eyes-closed blocks while seated and still. With the standard Mark IV montage, O1 and O2 are channels 7 and 8. Verify this against the physical wiring. Measure the posterior alpha response to removing visual input. Apply corresponding visual-input conditions to the artificial circuit and investigate whether its oscillations respond in the same direction. [OpenBCI EEG setup](https://docs.openbci.com/GettingStarted/Biosensing-Setups/EEGSetup/) · [Public baseline EEG data](https://physionet.org/content/eegmmidb/1.0.0/)
2. **Event-related response.** Present randomized, emotionally salient and matched neutral cues with registered onset times. Record the human response and feed the same labeled observations to the artificial brain. Average repeated trials around the cue and compare the baseline-corrected response. A 2026 study of observed pain reported a group-level late positive potential at 500–900 ms and reduced theta and alpha power at 650–1300 ms. Its individual-trial classification was at chance, and those EEG responses had no established association with subjective empathy ratings. Use these windows as initial research targets to test. [EEG study of observed pain](https://link.springer.com/article/10.3758/s13415-025-01382-1)
3. **Signal processing.** Exclude or flag channels and windows with poor contact, railing, blinks, speech, jaw or head movements. Preserve raw samples. Use the same analysis windows and frequency bands for both signals, resample their population-level readouts onto a common time grid with anti-alias filtering, and normalize each signal against its own pre-event baseline. Record the analysis parameters for reproducibility.
4. **Validation.** Fit a small set of circuit parameters, including synaptic strengths and time constants, using designated calibration trials. Freeze those parameters and evaluate the predictions on later runs or held-out participants. Compare with a baseline circuit and randomly time-shifted or shuffled event labels. For the eight-channel pilot, use sensor-level measurements and population dynamics to constrain candidate circuits. The exact underlying human neuron-level connectivity remains underdetermined by scalp EEG. [EEG inverse problem](https://pmc.ncbi.nlm.nih.gov/articles/PMC2605581/)

| Comparison | Human EEG | Artificial neural circuit |
| --- | --- | --- |
| Oscillations | Peak frequency and relative power in theta, alpha and beta bands | Matching features of the population-level EEG proxy |
| Event response | Averaged change from pre-cue baseline, peak and latency | Averaged change following the same cue in the neural readout |
| Recovery | Time to return toward baseline | Time for population activity and homeostatic error to recover |
| Connectivity | Sensor-level coherence or phase relationships, with artifact controls | Timing relationships between neural populations |
| Learning | Changes across repeated sessions and participant feedback | Changes in action selection, eligibility traces and synaptic weights |

Report effect sizes, uncertainty, trial counts, rejected trials, and held-out prediction errors for each comparison. Matching an EEG feature constrains a candidate neural mechanism; additional circuit interventions and behavioral evidence are needed to investigate its role in empathy.

## 4. Run the prototype

Use Python 3.11–3.13. These PowerShell commands run a synthetic experiment without any keys.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m experiments.empathy
.\.venv\Scripts\python -m pytest -q
```

[The experiment](experiments/empathy.py) compares seeds 0–9 with neutral and high inputs at both coupling settings. It also writes a separate three-second simulated recording to `data/simulated.npz` with spikes, post-reset voltages, excitatory and inhibitory currents, cue markers and a population proxy in arbitrary units. The proxy averages net synaptic current over excitatory cells. Timestamps are simulated milliseconds. Regenerate the figure with `python -m experiments.raster` in the environment.

### Mazed Percept-1

[Percept-1 for LiveKit](https://percept.mazed.ai/) runs the English voice conversation. Its two function tools post to the shared brain at `BRAIN_URL` (default `http://127.0.0.1:8743`), so `/state` and `/trace` show the live call. The offline voice test exercises the pinned plugin's schema and dispatch code. A live call requires beta access and a reachable LiveKit project.

1. Install the optional voice dependencies with `.\.venv\Scripts\python -m pip install -r requirements-voice.txt`. Rerun the tests to include the plugin test.
2. Set `MAZED_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` locally in the environment or an ignored `.env.local` file. Keep credentials and participant data out of Git.
3. Run `.\.venv\Scripts\python -m mazed.agent dev`. Dispatch the named agent `robot-brain` to a new single-speaker room in LiveKit. Use a room with microphone only and obtain consent before sharing audio with these services.
4. Try an explicit rating such as “nine out of ten”. Percept calls `observe(9)`, which normalizes the rating to 0.9 and returns an action, guidance and a decision ID. Say whether the reply helped. The agent calls `feedback` with that ID and a reward of −1, 0 or +1. Voice tool use follows model instructions and needs verification in a live room.

Each job has its own brain. Feedback saves learned weights in `data/jobs/<job-id>.npy`. New jobs start fresh to avoid transferring learning between participants. To resume a known checkpoint locally, pass its path to `brain.controller.Controller`. Only the latest decision accepts feedback, once. A new observation replaces any unrated decision.

### Optional local HTTP API

Use the [FastAPI adapter](mazed/api.py) for a single local robot with one worker. This instance uses its own `data/http.npy` checkpoint and is independent of the voice worker.

```powershell
$env:BRAIN_TOKEN = .\.venv\Scripts\python -c "import secrets; print(secrets.token_urlsafe())"
.\.venv\Scripts\python -m uvicorn mazed.api:create_app --factory --host 127.0.0.1
```

Use a bearer token in the Authorization header. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

| Endpoint | Function |
| --- | --- |
| `POST /observe` | Send `{"distress": 0.9}` on a 0–1 scale. Returns the decision ID, action, guidance and firing rates. |
| `GET /state` | Read the most recent simulation window, energy, coupling and pending feedback status. |
| `GET /trace` | Read the last 400 ms window: 20 ms population rates, `[ms, neuron]` spikes, population slices and inhibitory cells. |
| `POST /coupling` | Send `{"value": 0}` or `{"value": 1}`. Rescales the social-to-affect projection without redrawing it. |
| `POST /feedback` | Send `{"decision_id": "<returned ID>", "reward": 1}`. Rewards range from −1 to +1. |
| `GET /` | Static files from `web/`, with no bearer token. API routes keep the token. |

Set `DEMO_NO_AUTH=1` to skip the bearer check for a localhost demo. `BRAIN_TOKEN` is then optional. Writes that send `Sec-Fetch-Site` with a value other than `same-origin` or `none` are refused.

## 5. Research experiments

The paired simulation above is the first wiring check. The following experiments are planned.

### Experiment A: Does the artificial brain develop functional empathy?

The hypothesis is that shared homeostatic regulation turns another person's distress into an internal need of the robot. Empathy studies in humans motivate investigating shared circuitry involved in one's own and another person's affective experience. [Singer et al., 2004](https://pubmed.ncbi.nlm.nih.gov/14976305/) · [Homeostatic coupling](https://arxiv.org/abs/2506.12894)

Start with two copies of the same artificial circuit, with matched initial synaptic weights, sensor inputs, and experimental timing.

- **Coupled condition ($\lambda > 0$).** The person's distress can influence the robot's own homeostatic regulation through the affective population.
- **Uncoupled condition ($\lambda = 0$).** The robot still receives the same observations of the person. The homeostatic coupling pathway is disabled.

Run matched episodes in which the robot encounters a simulated mild resource deficit, observes another person's distress or neutral state, and can choose between helping, waiting, and attending to its own needs. Helping consumes a bounded amount of its available energy. Use the same action costs and feedback in both conditions. Repeat across random seeds, measure learning and its retention, and evaluate both circuits on new situations with plasticity temporarily frozen.

| Hypothesis | Proposed evidence |
| --- | --- |
| Emotional resonance | The person's distress changes activity in the robot's affective and regulatory populations, including at the same level of the robot's physical needs. |
| Shared circuitry | A common affective population responds to the robot's own need and the person's need. Compare the overlap and time course of neural activation. |
| Intrinsic motivation | The coupled circuit chooses helpful actions under a resource cost and distinguishes distress from neutral situations. |
| Emotional memory | Experience changes selected synaptic weights and improves helpful action selection in held-out situations. Test retention across sessions. |
| Causal role of coupling | The effects on internal state and behavior weaken when the pathway is disabled under otherwise matched conditions. |

Primary machine-side outcomes are the difference in helping frequency and resource expenditure across conditions and the change in the shared affective population following social cues. Record the complete state trajectory and synaptic changes. Include sham or shuffled social inputs as an additional control and report the full set of outcomes.

### Experiment B: Does the human respond to the robot's neural state?

Use the Cyton to record human EEG during randomly ordered blocks of live interaction and yoked replay. In the live condition, the artificial brain's regulation influences Mazed's response and, when available, a robot actuator. In the replay condition, the presentation comes from an earlier live session with comparable voice, timing, and movement characteristics. The participant is unaware of the condition during the blocks.

Measure how understood the participant feels on a 1–7 scale after each block as a primary human-side outcome. Compare EEG features and optional heart and respiration measurements as secondary outcomes. When estimating synchrony, account for shared sensory cues and movement, and include time-shifted controls. If EEG is later used as an input to the circuit, reserve independent measurements for evaluating human responses, since direct EEG feedback can itself create correlations.

Evidence from Experiments A and B can establish whether the machine's internal mechanism supports learned affective and prosocial behavior and whether that behavior has measurable consequences for the person. The question of subjective experience remains open and can be evaluated through converging indicators of artificial consciousness. [Consciousness indicators](https://www.sciencedirect.com/science/article/pii/S1364661325002864)

## 6. Path to a physical robot

The Prima-Lux platform documents neural populations, excitatory and inhibitory connections, reward-modulated plasticity, and neuron telemetry. The corresponding circuits can subsequently be implemented on its synthetic neurons and their dynamics recalibrated for the hardware. [Artificial Brains SDK](https://github.com/artificial-brains-inc/artificial_brains) · [Weight export](https://github.com/artificial-brains-inc/artificial_brains/blob/main/WEIGHTS.md)

Whether this architecture produces subjective feeling remains a research hypothesis. The initial prototype evaluates the measurable effects of coupling, learning, and neural regulation.
