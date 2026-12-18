# Artificial Robot Brain

A research project to build a biologically inspired robot brain that develops empathy through experience. Mazed provides the conversational interface. Artificial neurons determine the robot's internal dynamics, action selection, and learning.

The **adaptive circuit (v2)** learns from changes in energy, fatigue and reported distress. Its 300 spiking neurons run locally. A frozen Meta Universal Brain Model (UBM) encoder supplies features for fitting an EEG readout and calibrating neural dynamics. The **baseline (v1)** remains available for comparison with explicit feedback.

[Train with EEG](#train-the-eeg-projection-and-calibrate-the-circuit) · [Run the adaptive brain](#adaptive-brain-service) · [Reproduce the behavior test](#learning-in-a-scripted-world)

## Inside the adaptive circuit

```mermaid
flowchart LR
    E[Energy and fatigue] --> B[Body · 40]
    D[Reported distress] --> S[Social · 40]
    B --> A[Shared affect · 60]
    S -->|coupling| A
    A --> R[Regulation · 30]
    R -->|inhibition| A
    A --> M[Memory · 50]
    D -->|context| M
    M -->|plastic synapses| X[Three actions · 20 each]
    X -->|resource cost or recovery| E
    X --> T[Measure distress again]
    T --> H[Change in total error]
    E --> H
    H --> N[Modulation · 20]
    N -->|gate learning| M
    U[UBM and EEG calibration] -.->|synaptic decay factors| A
```

The dashed arrow summarizes calibration across **all** populations. Each action can lead to any measured outcome. The brain receives one explicit distress measurement before the interaction and another afterward. Speech generation belongs to the calling application.

### One cell and one millisecond

[Neurons](brain/neurons.py) stores a voltage $v$ and a recovery variable $u$ for every cell. Each millisecond, two half steps advance voltage, one step advances recovery, and cells at or above 30 mV emit a spike and reset.

$$
\frac{dv}{dt}=0.04v^2+5v+140-u+I,\qquad \frac{du}{dt}=a(bv-u)
$$

$$
v\gets c,\quad u\gets u+d\qquad\text{on a spike}
$$

| Type | Count | a | b | c | d |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular-spiking excitatory | 240 | 0.02 | 0.2 | −65 | 8 |
| Fast-spiking inhibitory | 60 | 0.1 | 0.2 | −65 | 2 |

In the $300\times300$ matrix $W$, row $j$ sends spikes to column $i$. Every fifth cell is inhibitory. Every outgoing weight of that cell is zero or negative. A spike affects the next step. For each cell, $I$ sums external drive, Gaussian noise with standard deviation 2, and the two signed currents below.

$$
I_{E,i}(t+1)=\rho_E I_{E,i}(t)+\sum_{j\in E}W_{ji}s_j(t)
$$

$$
I_{I,i}(t+1)=\rho_I I_{I,i}(t)+\sum_{j\in I}W_{ji}s_j(t)
$$

Here $s_j$ is a binary spike. The defaults are $\rho_E=0.82$ and $\rho_I=0.88$. EEG calibration fits these two retention factors. Membrane recovery, current decay and recurrent connections allow past activity to affect later spikes.

### Wiring and decision timing

| IDs inclusive | Role | Excitatory | Inhibitory |
| --- | --- | ---: | ---: |
| 0–39 | Body, split equally between energy deficit and fatigue in v2 | 32 | 8 |
| 40–79 | Social perception | 32 | 8 |
| 80–139 | Shared affect | 48 | 12 |
| 140–169 | Regulation | 24 | 6 |
| 170–219 | Memory | 40 | 10 |
| 220–239 | Neuromodulation | 16 | 4 |
| 240–259 | Listen | 16 | 4 |
| 260–279 | Offer help | 16 | 4 |
| 280–299 | Recharge | 16 | 4 |

[Connectivity](brain/circuits.py) samples edges from presynaptic cells of the appropriate sign. Self-connections are removed. Each population has local excitation (+0.55 at 25%) and inhibition (−1.6 at 55%). The three action banks copy one sampled pattern in v2. They receive identical initial projections and mutually inhibit each other.

| Path | Initial strength | Probability |
| --- | ---: | ---: |
| Body → affect | +3.2 | 50% |
| Social → affect | +3.2 × λ | 50% |
| Affect → regulation | +2.5 | 45% |
| Regulation → affect | −2.4 | 75% |
| Affect → memory | +2.2 | 45% |
| Memory → actions | +1.2 | 50% |
| Competing actions | −3.2 | 90% |
| Affect → help, v1 only | +2.8 | 48% |
| Body → recharge, v1 only | +5.2 | 60% |

For normalized distress $x$, energy $E$ and fatigue $F$, the respective inputs are $1+21x$, $1+20(1-E)$ and $1+20F$. At 30% energy and distress 0.9, the first two currents are 19.9 and 15. Two 25-cell memory banks receive opposite context currents of $\pm16(2x-1)$. During a decision their excitatory output gains are $x^2$ and $(1-x)^2$. The same gains apply to every action and to subsequent credit assignment. This is a designed sensory code.

The [adaptive brain](brain/homeostasis.py) counts spikes for 400 ms. Each action's rate in Hz is its spike count divided by $20\times0.4$. It samples among affordable actions using a softmax over these rates at temperature 2 Hz. This permits exploration. Listening adds 0.005 fatigue, helping costs 0.04 energy and adds 0.04 fatigue, and recharging restores up to 0.15 energy and removes up to 0.10 fatigue. Resources stay in [0, 1].

### Learning from remeasurement

$$
D=(1-E)^2+F^2+\lambda x^2,\qquad R=D_{\rm before}-D_{\rm after}
$$

Both measurements use the same λ. The reward calculation has no action label. Falling distress can offset a resource cost. Recharging can also reduce error. Missing remeasurements skip learning. Spontaneous recovery and outside events can confound this reward.

1. For each memory spike, a presynaptic trace decays by 0.95 per ms. Spikes in the chosen action bank add preceding traces to an eligibility matrix that decays by 0.998 per ms. Divide by 12, cap at 1 and apply the context gains. Waiting adds exponential decay with a 30 s time constant in simulated time.
2. Reward magnitude drives the 20 modulatory cells for 120 ms. Their mean rate divided by 50 Hz and capped at 1 gives gate $M$. Update existing excitatory connections to the selected bank by $\Delta W=1.2R M e$, where $e$ is eligibility. Clip weights to [0.1, 4]. In v1, the coefficient is 0.45 and the caller supplies the reward. A v1 synapse at 1.2 with $M=1$, $e=0.8$ moves to 1.56 or 0.84 under reward +1 or −1.
3. For nonzero coupling, update $\lambda$ by $0.04s(a-\lambda s)$ and clip to [0.05, 1]. Here $s$ and $a$ are social and affective rates divided by 50 and 40 Hz, each capped at 1. This heuristic adapts a gain to coactivity. Zero disables the social-to-affect pathway and social error term while preserving sensory context. Freezing plasticity freezes both learning rules.

## 1. Artificial brain architecture

**Baseline v1.** The diagram and raster below show the original wiring. V2 removes both direct action drives and the extra listening input.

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

We use [Meta's Universal Brain Model Tiny](https://huggingface.co/facebook/universal-brain-tiny) as a frozen EEG encoder. Our training changes the input projection, and a separate calibration changes the simulated synaptic currents. The action learner receives no EEG-derived emotion label.

### Train the EEG projection and calibrate the circuit

1. **Public data.** [EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) by Schalk et al., BCI2000, PhysioNet, DOI 10.13026/C28G6P, ODC-By 1.0. The script downloads only R01 and R02 for subjects 001–012. Subjects 001–009 supply 126 non-overlapping eight-second windows. Subjects 010–012 supply 42 held-out windows. Eyes-open and eyes-closed baselines provide variation in rhythms. Their condition labels are unused.
2. **Representation.** [The encoder wrapper](eeg/train.py) uses one matching electrode in both stages, P7 by default. It converts microvolts to volts, supplies standard electrode coordinates, calls Meta's EEG processor and averages the 192-dimensional tokens within each window. [Encoder source](https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed) and [checkpoint](https://huggingface.co/facebook/universal-brain-tiny/tree/ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769) are pinned.
3. **Training target.** A Hann-windowed spectrum of the same signal supplies relative power in 4–8, 8–13 and 13–30 Hz bands, divided by total 4–30 Hz power. [Ridge regression](eeg/projection.py) learns 192 input weights plus an intercept for each band. This measures how well UBM features retain spectral information. Direct spectral estimation is already available from the EEG.
4. **Personal adaptation.** A second regression fits the residual around the public weights, using the original training scaler. The longest passing Cyton block is split chronologically before preprocessing. Train on the first 75%, leave a 16-second gap, then evaluate on the rest. The test measures transfer within one recording. Independent sessions and labeled social events remain necessary for further validation.
5. **Circuit calibration.** [Simulate nine pairs of current decay factors](eeg/calibrate.py) on seeds 2 and 7. After a one-second warm-up, compute the same band fractions from eight seconds of average net synaptic current over excitatory cells. For each training prediction, weight the pairs by a softmax of negative mean squared spectral distance divided by 0.005. Average the interpolated factors and apply them to all 300 neurons. An optional new pooled embedding can select per-window factors through `configure`. The service uses a fixed profile.
6. **Evaluation.** Compare the simulated spectrum with the mean held-out EEG spectrum. Report mean absolute error across the three fractions. The optional sensitivity check compares default, public and personalized settings on the same personal target across seeds 31–40. Repeated simulation seeds quantify model sensitivity, not variation across people. The proxy responds to many parameter combinations, so a fit cannot identify an individual's synapses.

**Public pilot.** The fitted readout had 5.47 percentage points of mean absolute error on held-out subjects versus 10.53 for predicting the training mean. At simulation seed 31, the calibrated circuit had 7.46 points of profile error versus 20.32 with default decay. These are separate metrics. The public holdout is for the downstream fit only. Overlap with Meta's pretraining corpus is unknown.

**Local inputs.** [The reader](eeg/features.py) expects Cyton GUI text, eight channels at 250 Hz, in Fp1, Fp2, C3, C4, P7, P8, O1, O2 order, using the standard inverted EXG polarity. Verify wiring and gain. Windows require consecutive packet indices, absolute amplitude below 140625 µV, peak-to-peak range below 600 µV, 1–40 Hz RMS between 1 and 40 µV and 49–51 Hz power below four times 1–40 Hz power. These are preliminary screening heuristics. Interference, movement and poor contact can still pass. At least 24 contiguous passing windows are required. The personal run uses one site and cannot estimate spatial connectivity.

Use a separate Python 3.13 environment for the Meta dependencies. Run from the repository root in PowerShell.

```powershell
python -m venv data/eeg-env
$eeg = ".\data\eeg-env\Scripts\python.exe"
& $eeg -m pip install -r requirements-eeg.txt
& $eeg -m eeg.train --site P7 --out data/public-run
& $eeg -m eeg.calibrate --out data/public-run
```

For both stages in sequence, set `CYTON_FILE` locally to the recording path and run the following. Choose a fresh output directory for each recording. The encoder supports a pinned Hub download by default or a local copy with `--model data/tiny`.

```powershell
& $eeg -m eeg.train --site P7 --cyton "$env:CYTON_FILE" --out data/training
& $eeg -m eeg.calibrate --out data/training --compare
```

Keep recordings, fitted profiles, simulation checkpoints and participant histories under ignored `data/`. These scripts run inference locally. The first run downloads public models and data.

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

### Adaptive brain service

After installing the core dependencies above, start one process per robot. The brain service has no voice or LLM dependency. The legacy voice adapter below uses the v1 contract.

```powershell
$env:BRAIN_TOKEN = .\.venv\Scripts\python -c "import secrets; print(secrets.token_urlsafe())"
$env:BRAIN_PATH = "data/robot.npz"
# Optional on first launch after local training
$env:BRAIN_CALIBRATION = "data/training/personal_circuit.npz"
.\.venv\Scripts\python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8010
```

Omit `BRAIN_CALIBRATION` for the default circuit or when resuming an existing `BRAIN_PATH`. Each checkpoint stores its own calibration. Use a distinct path per participant. The [runtime](brain/runtime.py) advances 50 simulated milliseconds between short waits, even while the application awaits a reply. This is a soft clock. The 400 ms decision and 120 ms outcome simulations also advance model time. Use external synchronized timestamps for EEG experiments.

Authenticate requests with `Authorization: Bearer <BRAIN_TOKEN>`. The [HTTP contract](brain/service.py) also appears at `http://127.0.0.1:8010/docs`.

| Request | Contract |
| --- | --- |
| `POST /observe` | Send `{"distress":0.9}`. Read `action`, `decision_id`, rates and resources. The caller expresses the selected action. |
| `POST /outcome` | Send `{"decision_id":"<id>","after":0.3}` following a second measurement. Returns both errors, reward, modulation and synaptic change. Send `null` for the value of `after` if no measurement is available. |
| `GET /state` | Read current rates, energy, fatigue, coupling and any pending ID. |
| `POST /coupling` | Send `{"value":0}` to disable coupling or a value up to 1 to restore it between decisions. |

Only one decision can be outstanding. A stale ID or duplicate outcome returns 409. The service saves weights, random generator state, membrane and synaptic variables, pending credit, resources and the latest 256 structured episodes locally after each write and on clean shutdown. The history is an episode log. Learning uses recent spikes and remeasurement, without replaying the log.

### Learning in a scripted world

```powershell
.\.venv\Scripts\python -m experiments.intrinsic --calibration data/public-run/public_circuit.npz --checkpoints data/scenarios
```

[The experiment](experiments/intrinsic.py) runs seeds 200–209. Each condition has 20 initial frozen trials, 60 learning trials and 20 new frozen trials per seed. Half of each phase uses high cues (0.8–1), half low (0–0.2). Every trial starts at energy 0.85 and fatigue 0.10 to isolate the effect of learning. The script resets resources, retaining neural state and learned weights. The optional checkpoints capture the end of training before evaluation.

In separate simulated environments either offering help or listening reduces the next distress measurement by 70%. All outcomes receive Gaussian noise with standard deviation 0.03 and are clipped to [0, 1]. The robot receives only the measured outcome. The task therefore tests whether the circuit can learn a deliberately scripted contingency. Earlier prototypes generalized the effective action to low cues. The current version gates memory output and eligibility by the cue.

**Public P7 calibration, 100 trials per cue level in each frozen evaluation.** Values give the percentage of trials on which the robot chose the effective action.

| Effective action | Starting λ | High before | High after | Low before | Low after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Offer help | 0 | 28% | 25% | 28% | 24% |
| Offer help | 0.65 | 29% | 100% | 30% | 34% |
| Listen | 0 | 39% | 33% | 27% | 35% |
| Listen | 0.65 | 39% | 100% | 31% | 47% |

Low-cue behavior still varies. The zero-coupling control changes both the neural projection and the reward definition. Further experiments should separate those two interventions. These tests establish neither human benefit nor subjective feeling.

### Mazed Percept-1

[Percept-1 for LiveKit](https://percept.mazed.ai/) runs the English voice conversation. Its two function tools call Python in the worker process. The offline voice test exercises the pinned plugin's schema and dispatch code. A live call requires beta access and a reachable LiveKit project.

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
| `GET /state` | Read the most recent simulation window, energy and pending feedback status. |
| `POST /feedback` | Send `{"decision_id": "<returned ID>", "reward": 1}`. Rewards range from −1 to +1. |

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
