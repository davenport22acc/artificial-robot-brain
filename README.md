# Artificial Robot Brain

A research project testing whether a robot can learn to respond to someone else's distress. The spiking circuit chooses an action. A separate application can use Mazed to express it.

**[Watch the demo](https://youtube.com/shorts/q6grxS3aTek) · [Run the EEG-to-voice app](docs/eeg-stage.md)**

Choose **Experiment dataset**, **Upload EEG** (Cyton TXT with optional `events.jsonl`) or the experimental **Live Cyton** input. Press **Start** to follow eight seconds of EEG through UBM Tiny, the spiking circuit and the vote that guides Sophie's Mazed reply. Open **Agent architecture** for the full pipeline. The app displays any available self-ratings alongside simulated calm and distress. Only EEG drives the decision.

The **v4 adaptive circuit** simulates 300 cells with branching dendrites, voltage-gated ion channels, delayed axons and local ATP production and use. The base calibration uses public EEG to set two synaptic decay parameters. The optional [eight-channel EEG adapter](docs/public-adapter.md) also trains connections between simulated neurons. The [public emotion experiment](#can-recorded-empathic-pain-change-the-robots-behavior) drives a simulated response from EEG alone. The separate interactive voice service continues to use explicit ratings.

**Can it feel?** We can measure a change in the robot's internal state, how long it lasts and whether interfering with it changes a choice. Even a positive result on all three tests would leave subjective experience unresolved. In v4, interrupting the social pathway changed **0 of 20** trained high-distress choices. See [the intervention results](#does-the-internal-state-guide-behavior).

[Inside one neuron](#inside-one-neuron) · [Circuit](#inside-the-adaptive-circuit) · [Public EEG calibration](#train-the-eeg-projection-and-calibrate-the-circuit) · [Run the service](#adaptive-brain-service) · [Behavior test](#learning-in-a-scripted-world)

## Inside one neuron

![Illustration of the dendrites, cell body and axon of a neuron](mazed/brain3d/neuron.png)

The illustration shows the parts of a neuron. The diagram below shows which of those parts the code simulates.

```mermaid
flowchart LR
    E[Excitation] --> T[Six dendritic tips]
    T <--> B[Three stems]
    I[Inhibition] --> B
    B <--> S[Soma with Na and K channels]
    S -->|upward crossing of 0 mV| A[Axon delay of 1–4 ms]
    A --> R[Terminal release]
    S -->|sodium entry| P[Sodium pump]
    G[Glucose and oxygen availability] --> M[ATP production]
    D[ADP] --> M
    M --> F[Local ATP pool]
    F -->|powers| P
    P --> D
    R -->|cost| D
    F -->|ATP-sensitive K current| S
    F -->|release strength| A
```

[The cable solver](brain/cable.py) takes twenty 0.05 ms steps inside each 1 ms network update. Numba compiles the solver on first use. [Cell metabolism](brain/biophysics.py) updates once per network step.

| Component | What the simulation computes |
| --- | --- |
| Dendrites | Three stems each split into two thinner tips. Each of the nine compartments has a voltage, leak, capacitance and axial connection. Excitation enters the tips and inhibition enters the stems. Current between neighbors depends on their voltage difference and geometry. |
| Geometry | For excitatory cells, segment lengths span 90–165 µm and diameters span 0.8–2.6 µm. Inhibitory cells use 80% of these lengths and 85% of these diameters. Soma diameters are 22 and 18 µm. The model assumes 150 Ω cm axial resistivity and 1 µF/cm² capacitance. |
| Soma | Sodium activation and inactivation use gates `m` and `h`. Potassium activation uses `n`. Conductances are 120 m³h and 36 n⁴ mS/cm² with reversal potentials +50 and −77 mV. Gates relax toward their voltage-dependent steady states. An upward 0 mV crossing emits a spike. The currents then repolarize the cell without a forced voltage reset. |
| Axon | The delay is 1–4 ms by cell index. A queue preserves the strength of a spike already in flight if learning changes the synapse. Terminal arrivals feed the learning trace. |
| ATP supply | Each cell starts with 2.7 mM ATP in a fixed 3 mM ATP + ADP pool. Glycolytic and oxidative production rates are 0.00045 and 0.0018 mM/ms multiplied by glucose availability, robot energy and ADP / (0.25 + ADP). Oxidation also scales with oxygen availability. Substrate availability ranges from 0 to 1. |
| ATP use | Integrated inward sodium current adds to a local sodium load. The pump clears three modeled sodium ions per ATP. Maintenance costs 0.00012 mM per ms and release costs 0.0015 mM times its strength. |
| Feedback | With ATP fraction r, the extra K conductance is 1.5 max(0, 1 − r/0.7)² mS/cm². Release scales by min(1, r/0.45). Above both thresholds a small ATP change can persist without affecting signaling. |

These are synthetic shapes and simplified rate laws. Ion reversal potentials are fixed. Potassium concentration, pump current, individual mitochondria and axon geometry are omitted. The parameters are engineering assumptions. EEG cannot identify them from the spectrum used here.

The voltage model draws on [Hodgkin and Huxley](https://www.damtp.cam.ac.uk/user/gold/pdfs/teaching/old_literature/HodgkinHuxley.pdf) and [NEURON cable geometry](https://web.mit.edu/neuron_v7.3/doc/help/neuron/neuron/geometry.html). [Synaptic ATP synthesis](https://pmc.ncbi.nlm.nih.gov/articles/PMC3955179/), [sodium pump stoichiometry](https://pmc.ncbi.nlm.nih.gov/articles/PMC5153536/) and [signaling costs](https://pmc.ncbi.nlm.nih.gov/articles/PMC2901447/) motivate the energy model.

```python
from brain.homeostasis import AdaptiveBrain

brain = AdaptiveBrain(seed=7, version=4)
decision, trace = brain.observe(0.9, record=True)
print(decision["metabolism"])
print(trace["branches"][:, 83, :])  # nine voltages for cell 83
print(trace["atp"][:, 83], trace["pump"][:, 83])
brain.outcome(decision["decision_id"], after=0.4)
```

An observation gives 400 × 300 samples per scalar field and 400 × 300 × 9 dendritic voltages. `v` records the end of each millisecond and `peak` retains the highest substep voltage. `sodium` and `potassium` integrate current density over that millisecond. `proximal` and `distal` select the first stem and its first tip. Checkpoints retain gates, compartments, metabolites and pending releases. Use `record="proxy"` with `simulate` for spectral analysis alone.

Earlier models remain available. V3 uses [two dendritic compartments and a dimensionless reserve](https://github.com/davenport22acc/artificial-robot-brain/blob/d65cb0b30b92ccd0c4bc25ab4a1764ccf7b4a6ae/README.md#inside-one-neuron), v2 uses point cells and v1 is the explicit-feedback baseline.

## Inside the adaptive circuit

```mermaid
flowchart LR
    E[Energy and fatigue] --> B[Body · 40]
    D[Reported distress] --> S[Social · 40]
    B --> A[Shared affect · 60]
    S -->|coupling and trainable synapses| A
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
    P[Eight public EEG channels] --> V[Frozen UBM Tiny]
    V --> W[Learned band fractions]
    W -->|24 pulse trains| S
    U[UBM and EEG calibration] -.->|synaptic decay factors| A
```

The dashed arrow summarizes calibration across **all** populations. Each action can lead to any measured outcome. The brain receives one explicit distress measurement before the interaction and another afterward. Speech generation belongs to the calling application.

### Earlier soma model in v1–v3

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

### Synaptic signals in all versions

In the $300\times300$ matrix $W$, row $j$ sends spikes to column $i$. Every fifth cell is inhibitory, with outgoing weights of zero or less. Signed synaptic currents decay at each step. For each sign $k$ in $\{E,I\}$,

$$
I_{k,i}(t+1)=\rho_k I_{k,i}(t)+\sum_{j\in k}A_{ji}(t+1)
$$

Here $A_{ji}$ is the sum of weighted releases arriving at the next integration boundary. V3 and v4 schedule these at emission. V1 and v2 have one-step delay and unit release. The defaults are $\rho_E=0.82$ and $\rho_I=0.88$. EEG calibration fits these two retention factors. V3 routes these currents through two compartments. V4 converts them to dendritic conductances. The point models add them directly to soma input.

### Wiring and decision timing

| IDs inclusive | Role | Excitatory | Inhibitory |
| --- | --- | ---: | ---: |
| 0–39 | Body, split equally between energy deficit and fatigue in v2–v4 | 32 | 8 |
| 40–79 | Social perception | 32 | 8 |
| 80–139 | Shared affect | 48 | 12 |
| 140–169 | Regulation | 24 | 6 |
| 170–219 | Memory | 40 | 10 |
| 220–239 | Neuromodulation | 16 | 4 |
| 240–259 | Listen | 16 | 4 |
| 260–279 | Offer help | 16 | 4 |
| 280–299 | Recharge | 16 | 4 |

[Connectivity](brain/circuits.py) samples edges from presynaptic cells of the appropriate sign. Self-connections are removed. Each population has local excitation (+0.55 at 25%) and inhibition (−1.6 at 55%). The three action banks copy one sampled pattern in v2–v4. They receive identical initial projections and mutually inhibit each other.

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

1. The presynaptic trace retains 95% of its value per ms and accumulates the strength of incoming memory releases. Spikes in the chosen action bank add preceding traces to an eligibility matrix that decays by 0.998 per ms. Divide by 12, cap at 1 and apply the context gains. Waiting adds exponential decay with a 30 s time constant in simulated time.
2. Reward magnitude drives the 20 modulatory cells for 120 ms. Their mean rate divided by 50 Hz and capped at 1 gives gate $M$. Update existing excitatory connections to the selected bank by $\Delta W=1.2R M e$, where $e$ is eligibility. Clip weights to [0.1, 4]. In v1, the coefficient is 0.45 and the caller supplies the reward. A v1 synapse at 1.2 with $M=1$, $e=0.8$ moves to 1.56 or 0.84 under reward +1 or −1.
3. For nonzero coupling, update $\lambda$ by $0.04s(a-\lambda s)$ and clip to [0.05, 1]. Here $s$ and $a$ are social and affective rates divided by 50 and 40 Hz, each capped at 1. This heuristic adapts a gain to coactivity. Zero disables the social-to-affect pathway and social error term while preserving sensory context. Freezing plasticity freezes both learning rules.

## 1. Artificial brain architecture

**Baseline v1.** The diagram and raster below show the original wiring. V2–v4 remove both direct action drives and the extra listening input.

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

The v1 baseline uses Izhikevich spiking neurons with excitatory and inhibitory connections, recurrent activity, and membrane recovery dynamics. [Neuron model paper](https://www.izhikevich.org/publications/spikes.pdf)

## 2. Hypothesis and baseline behavior

The central hypothesis is **homeostatic coupling**. When the robot detects that a person is distressed, part of its own neural regulation circuit becomes active. Helping the person recover becomes one of the ways the robot can restore its own equilibrium.

The [v1 simulator](brain/model.py) integrates each neuron at 1 ms intervals. Each observation drives 400 ms of activity. The highest mean firing rate among affordable action groups wins. Helping costs four percentage points of battery capacity, listening is free and recharging restores up to 15 points.

![Paired spike rasters for the same synthetic social input with coupling disabled and enabled](experiments/spikes.svg)

In this example (seed 7), social neurons fire at 48.8 Hz in both runs. Turning on the connection to shared affect raises its mean rate from 13.7 to 32.5 Hz. The leading action changes from listening to offering help. This checks a deliberately wired bias toward helping. It does not establish that empathy emerged through training.

The simulator marks connections from memory cells that fired shortly before spikes in the chosen action group. Explicit feedback drives 120 ms of modulatory activity. Reward sign, modulatory firing and the timing trace jointly determine each update. Existing excitatory memory-to-action weights stay within 0.1–4.0. Other projections are fixed.

The robot's overall drive can be represented as

$$D(t) = D_{\mathrm{self}}(t) + \lambda D_{\mathrm{human}}(t)$$

The coupling strength $\lambda$ determines how strongly the person's state affects the robot's own regulation. Yoshida and Man have explored this mechanism in simulated agents. [Homeostatic Coupling for Prosocial Behavior](https://arxiv.org/abs/2506.12894)

For learning, the design uses **reward-modulated synaptic plasticity**. When the robot selects an action and receives feedback that it helped, recently active pathways can change. Over time, that affects which actions the brain selects. [Three-factor learning rules](https://pubmed.ncbi.nlm.nih.gov/26834568/)

## 3. EEG experiments

The v4 calibration uses public EEG. Future experiments with the OpenBCI Cyton and Ultracortex Mark IV could constrain additional dynamics.

- Oscillation frequencies and relative power.
- Response onset and duration following an emotional stimulus.
- Recovery time.
- Changes in activity across neural populations.

We will tune circuit parameters on one set of recordings and test the resulting dynamics on another. A population-level readout from the artificial brain will provide a signal for comparison with the human EEG. [EEG forward modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC6305460/) · [EEG study of observed pain](https://link.springer.com/article/10.3758/s13415-025-01382-1)

### Meta Universal Brain Model

We use [Meta's Universal Brain Model Tiny](https://huggingface.co/facebook/universal-brain-tiny) as a frozen EEG encoder. Our training changes the input projection, and a separate calibration changes the simulated synaptic currents. The action learner receives no EEG-derived emotion label.

### Can recorded empathic pain change the robot's behavior?

**Yes, in an exploratory replay.** For EEG recorded during empathic-pain videos, the robot offered help on **36 of 48** simulated decisions (75.0%). For calm videos it offered help on **23 of 48** (47.9%). The same comparison with the simulated receptor blocked was 14 versus 13 offers. We designed the receptor to favor offering help. The experiment demonstrates a functional pathway from recorded EEG to action. Whether the robot has a subjective experience remains unknown.

[Interactive results on the local service](http://127.0.0.1:8766/emotion.html) · [Aggregate measurements](web/emotion-results.json) · [Experimental methods and limitations](docs/emotion.md)

```mermaid
flowchart LR
    E[24 seconds of public EEG] --> U[Frozen UBM Tiny]
    U --> P[Learned paired projections]
    P --> S[24 sensory cells]
    S -->|570 trained synapses| B[Two banks of 24 cells]
    B -->|Difference in firing rates| M[Decaying synthetic signal]
    M --> C[Small ATP cost in 60 cells]
    M -->|Switchable receptor| A[Action competition]
    A --> R[Listen, offer help or recharge]
```

We used [EEGEmotions-27](https://github.com/huytungst/EEGEmotions-27/tree/4b8c590e227b2dee179741664acb623991d14f15) by Phuong et al. The release includes trials with strong self-reported target emotions. We trained on 30 people's calm and empathic-pain recordings. **16 different people** supplied the test recordings. Fear and sadness were additional test conditions. Three simulation seeds per recording give 48 decisions per condition. There are still only 16 test participants.

| Condition | Firing gap (Hz) | Signal released (0–1) | Simulated ATP cost (mM per affect cell) | Offered help | With receptor blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calm | −1.37 | 0.161 | 0.0097 | 47.9% | 27.1% |
| Empathic pain | +2.23 | 0.301 | 0.0181 | 75.0% | 29.2% |
| Fear | +0.12 | 0.181 | 0.0108 | 54.2% | 31.3% |
| Sadness | −1.79 | 0.132 | 0.0079 | 54.2% | 33.3% |

- **EEG decoding.** On the 32 calm and empathic-pain recordings, a simple amplitude classifier scored 50.0%, the learned UBM adapter alone 81.25%, the original circuit with that adapter 56.25% and the trained circuit 75.0%. The adapter alone performed best. The trained firing gap was larger for empathic pain in 12 of 16 pairs (two-sided sign test p = 0.077).
- **Intervention.** With identical EEG, simulated physiology, ATP charge and noise, blocking the receptor changed 53 of 192 decisions. The difference in offers between empathic pain and calm fell from 27.1 to 2.1 percentage points. The active difference had a descriptive 95% participant bootstrap interval of +12.5 to +43.8 points.
- **Failure and revision.** The [first circuit](docs/emotion-initial.json) saturated and offered help on every matched trial. We changed the input coding and normalized incoming weights after seeing those results. We reused the same 16 participants, so the revision needs a fresh test on new people and new videos.
- **Continuous operation.** A separate run replayed 64 recordings without resetting the brain between decisions, saved and restored halfway through, and produced 47 offers, 6 listens and 11 recharges. No human outcome was available. We skipped reward learning.

The signal and ATP cost are simulated. No biological neurotransmitter was measured, and the robot sustained no permanent damage. These results cannot separate the effects of video content, attention, movement and emotion. They also cannot establish that the offers helped anyone.

Run from the repository root with the [two Python environments](docs/public-adapter.md#reproduce-from-the-repository-root). Add `--local` for the verified model in `data/tiny`.

```powershell
.\.venv\Scripts\python -m experiments.public_pipeline --emotion --eeg-python .\data\eeg-env\Scripts\python.exe
```

### Train the eight-channel EEG adapter

[Run the complete experiment](docs/public-adapter.md) from verified public recordings through UBM, spiking neurons, a robot decision and a simulated outcome. The adapter learns 579 coefficients. A second learning rule uses the spikes and open/closed labels to change **570 existing synapses**. The resulting spike rates classified eye state with **73.8% accuracy** across 42 held-out windows repeated with three noise seeds. A simple posterior alpha threshold scored **78.6%**. The three held-out participants varied considerably. This is a sensory learning test. The robot still needs a separate distress rating.

### Train the EEG projection and calibrate the circuit

1. **Public data.** [EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) by Schalk et al., BCI2000, PhysioNet, DOI 10.13026/C28G6P, ODC-By 1.0. The script downloads only R01 and R02 for subjects 001–012. Subjects 001–009 supply 126 non-overlapping eight-second windows. Subjects 010–012 supply 42 held-out windows. Eyes-open and eyes-closed baselines provide variation in rhythms. This P7 calibration ignores the condition labels.
2. **Representation.** [The encoder wrapper](eeg/train.py) uses one matching electrode in both stages, P7 by default. It converts microvolts to volts, supplies standard electrode coordinates, calls Meta's EEG processor and averages the 192-dimensional tokens within each window. [Encoder source](https://github.com/facebookresearch/universal-brain/tree/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed) and [checkpoint](https://huggingface.co/facebook/universal-brain-tiny/tree/ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769) are pinned.
3. **Training target.** A Hann-windowed spectrum of the same signal supplies relative power in 4–8, 8–13 and 13–30 Hz bands, divided by total 4–30 Hz power. [Ridge regression](eeg/projection.py) learns 192 input weights plus an intercept for each band. This measures how well UBM features retain spectral information. Direct spectral estimation is already available from the EEG.
4. **Circuit calibration.** [Simulate nine pairs of current decay factors](eeg/calibrate.py) on seeds 2 and 7. After a one-second warm-up, compute the same band fractions from eight seconds of average net synaptic current over excitatory cells. For each training prediction, weight the pairs by a softmax of negative mean squared spectral distance divided by 0.005. Average the interpolated factors and apply them to all 300 neurons. An optional new pooled embedding can select per-window factors through `configure`. The service uses a fixed profile.
5. **Evaluation.** Compare the simulated spectrum with the mean held-out public EEG spectrum. Report mean absolute error across the three fractions. The sensitivity check compares default and fitted settings on seeds 31–40. Repeated simulation seeds quantify model sensitivity. All ten seeds share the same held-out target.

**Public P7 pilot, v4.** The UBM readout had 5.47 percentage points of mean absolute error across held-out windows versus 10.53 for predicting the training mean. The fitted current retention factors were 0.83860 excitatory and 0.81384 inhibitory. For the separate circuit comparison, profile error at seed 31 was 14.13 points versus 26.64 at default decay. Across ten seeds it averaged 9.42 points (SD 2.98) versus 21.95 (SD 4.65). The [v3 pilot](https://github.com/davenport22acc/artificial-robot-brain/blob/d65cb0b30b92ccd0c4bc25ab4a1764ccf7b4a6ae/README.md#train-the-eeg-projection-and-calibrate-the-circuit) had lower mean error at 8.17 points. The public holdout applies to the downstream fit. Overlap with Meta's pretraining corpus is unknown. A single-electrode spectrum provides no direct evidence of emotional understanding or cellular anatomy.

Use a separate Python 3.13 environment for the Meta dependencies. Run from the repository root in PowerShell.

```powershell
python -m venv data/eeg-env
$eeg = ".\data\eeg-env\Scripts\python.exe"
& $eeg -m pip install -r requirements-eeg.txt
& $eeg -m eeg.train --site P7 --out data/public-v4
& $eeg -m eeg.calibrate --out data/public-v4 --compare
```

These commands use only the public EDF files. Use `--model data/tiny` with `eeg.train` for an existing local copy of the pinned UBM Tiny checkpoint. V4 expects a public profile tagged with the matching circuit version. Keep fitted profiles, simulation checkpoints and participant histories under ignored `data/`. Personal EEG work is paused. The synchronized recording protocol below describes future experiments.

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
$env:BRAIN_PATH = "data/public-v4/robot.npz"
# Optional on first launch after local training
$env:BRAIN_CALIBRATION = "data/public-v4/public_circuit.npz"
.\.venv\Scripts\python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8010
```

Omit `BRAIN_CALIBRATION` for the default circuit or when resuming an existing `BRAIN_PATH`. In PowerShell, clear it with `Remove-Item Env:BRAIN_CALIBRATION -ErrorAction SilentlyContinue`. Each checkpoint stores its own calibration. Use a distinct path per participant. The [runtime](brain/runtime.py) advances 50 simulated milliseconds between short waits, even while the application awaits a reply. This is a soft clock. The 400 ms decision and 120 ms outcome simulations also advance model time. Use external synchronized timestamps for EEG experiments.

Authenticate requests with `Authorization: Bearer <BRAIN_TOKEN>`. The [HTTP contract](brain/service.py) also appears at `http://127.0.0.1:8010/docs`.

| Request | Contract |
| --- | --- |
| `POST /observe` | Send `{"distress":0.9}`. Read `action`, `decision_id`, rates and resources. The caller expresses the selected action. |
| `POST /outcome` | Send `{"decision_id":"<id>","after":0.3}` following a second measurement. Returns both errors, reward, modulation and synaptic change. Send `null` for the value of `after` if no measurement is available. |
| `GET /state` | Read rates, energy, fatigue, coupling, pending ID and model version. V3 and v4 report reserve and depleted cell count under `metabolism`. V4 adds mean ATP concentration, production and pump consumption. |
| `POST /coupling` | Send `{"value":0}` to disable coupling or a value up to 1 to restore it between decisions. |
| `GET /activity?after_ms=` | Spike windows since that simulated time, plus the latest decision or second feeling, for the live screen. |
| `POST /compare` | Run the same distress with coupling at 0 and at 1. Does not change the robot. |

The stage page is [demo.html](web/demo.html), and the steps are in the [demo runbook](docs/demo-runbook.md). Train the stage brain first with `python -m experiments.prepare_stage`. The lab screen at `/` shows the loaded model version and, on v4, mean cellular ATP. `GET /activity` also returns the latest decision or second feeling, so the stage page can follow a number that arrived from the voice worker. Bind the token-free demo to loopback only. For a local demo without a token:

```powershell
$env:DEMO_NO_AUTH = "1"
Remove-Item Env:BRAIN_TOKEN -ErrorAction SilentlyContinue
.\.venv\Scripts\python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8010
```

Only one decision can be outstanding. A stale ID or duplicate outcome returns 409. The service saves weights, random generator state, membrane and synaptic variables, pending credit, resources and the latest 256 structured episodes locally after each write and on clean shutdown. The history is an episode log. Learning uses recent spikes and remeasurement, without replaying the log.

### Learning in a scripted world

```powershell
.\.venv\Scripts\python -m experiments.intrinsic --calibration data/public-v4/public_circuit.npz --checkpoints data/public-v4/scenarios
```

[The experiment](experiments/intrinsic.py) runs seeds 200–209. Each condition has 20 initial frozen trials, 60 learning trials and 20 new frozen trials per seed. Half of each phase uses high cues (0.8–1), half low (0–0.2). Every trial starts at energy 0.85 and fatigue 0.10 to isolate the effect of learning. The script resets resources, retaining neural state and learned weights. The optional checkpoints capture the end of training before evaluation.

In separate simulated environments either offering help or listening reduces the next distress measurement by 70%. All outcomes receive Gaussian noise with standard deviation 0.03 and are clipped to [0, 1]. The robot receives only the measured outcome. The task therefore tests whether the circuit can learn a deliberately scripted contingency. Earlier prototypes generalized the effective action to low cues. The current version gates memory output and eligibility by the cue.

**V4 public P7 calibration, 100 trials per cue level in each frozen evaluation.** Values give the percentage of trials on which the robot chose the effective action. Local cell reserves and compartment state persist across trials. Only the global energy and fatigue reset.

| Effective action | Starting λ | High before | High after | Low before | Low after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Offer help | 0 | 24% | 39% | 27% | 31% |
| Offer help | 0.65 | 28% | 100% | 26% | 72% |
| Listen | 0 | 39% | 31% | 34% | 43% |
| Listen | 0.65 | 42% | 100% | 34% | 75% |

To reproduce the earlier point-cell baseline, pass `--version 2` to both calibration and the behavior test and use a separate output directory. The [v2 report](https://github.com/davenport22acc/artificial-robot-brain/blob/eba6a648a59773ee19ce5e11ce8cb1f96ddfbbaf/README.md#learning-in-a-scripted-world) records the historical comparison.

The coupled circuit also often chose the learned action at low distress. This is weaker discrimination than v3. Zero coupling changes both the neural projection and the reward definition, so the table alone cannot tell us which change mattered.

### Does the internal state guide behavior?

**The social pathway changed firing and left a metabolic trace. Disconnecting it at decision time changed none of the 20 high-cue choices we tested.** This limits what the successful behavior above can tell us about empathy.

```powershell
.\.venv\Scripts\python -m experiments.carryover --calibration data/public-v4/public_circuit.npz
.\.venv\Scripts\python -m experiments.pathway --checkpoints data/public-v4/scenarios
```

**Persistence without reward.** [The first experiment](experiments/carryover.py) uses ten untrained brains, seeds 300–309, after 500 ms of warm-up. For each seed, copies receive the same input and noise. One copy loses its social → affect projection for a one-second cue. The direct sensory input to memory and the reward coefficient stay fixed. No reward or training occurs. Restore the projection, give 500 ms of neutral input, then probe with a common cue of 0.5.

The table reports the intact-minus-disconnected difference for a cue of 0.9, minus the same difference at 0.0. SD measures variation across the ten seeds.

| Mean across the 60 affect cells | Paired effect | SD |
| --- | ---: | ---: |
| Firing during the cue | +54.82 Hz | 2.51 Hz |
| ATP at cue offset | −0.1863 mM | 0.0094 mM |
| ATP 500 ms later | −0.0184 mM | 0.0017 mM |

The temporary disconnection changed the later action in 0/10 high and 0/10 neutral trials. In a separate copy, replacing only ATP and excess sodium across the network with the disconnected copy's values also changed 0/10 choices in each condition. A detectable metabolic difference can coexist with identical behavior.

**Dependence after training.** [The second experiment](experiments/pathway.py) restores the 20 trained checkpoints that started with λ = 0.65. Each gets one low and one high probe with and without the projection. Every comparison starts from the same saved state, energy, fatigue and random sequence. Learning is frozen. No outcome is supplied.

| Scripted effective action | Cue | Effective choices intact | Effective choices disconnected | Choices changed | Mean firing difference in affect cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Offer help | 0.1 | 8/10 | 8/10 | 0/10 | 0 Hz |
| Offer help | 0.9 | 10/10 | 10/10 | 0/10 | +51.71 Hz |
| Listen | 0.1 | 10/10 | 10/10 | 0/10 | 0 Hz |
| Listen | 0.9 | 10/10 | 10/10 | 0/10 | +51.57 Hz |

The direct distress input to memory provides another route to action. These few probes leave open whether the projection matters during learning or under other conditions. A stronger test would independently switch the direct memory input, the social projection and the distress term in reward during training. Then test unfamiliar situations where different responses help different people. Check whether restoring the internal state restores appropriate choices. Even that would measure causal dependence, leaving felt experience an open question.

### Mazed Percept-1

For the **shared v4 stage brain**, see the [Sophie worker and setup guide](docs/mazed-v4.md). The optional worker calls the same service as the operator page. It uses two explicit distress ratings and supports skipping the second one.

[Percept-1 for LiveKit](https://percept.mazed.ai/) runs the English voice conversation. The worker's tools post to the shared brain service at `BRAIN_URL`, which defaults to `http://127.0.0.1:8765`. The stage page shows the same decision. The offline voice test exercises the pinned plugin's schema and dispatch code. A live call requires beta access and a reachable LiveKit project. The older v1 controller remains in [brain/controller.py](brain/controller.py).

1. Install the optional voice dependencies with `.\.venv\Scripts\python -m pip install -r requirements-voice.txt`. Rerun the tests to include the plugin test.
2. Set `MAZED_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` locally in the environment or an ignored `.env.local` file. Keep credentials and participant data out of Git.
3. Run `.\.venv\Scripts\python -m mazed.agent dev`. Dispatch the named agent `robot-brain` to a new single-speaker room in LiveKit. Use a room with microphone only and obtain consent before sharing audio with these services.
4. Try an explicit rating such as “nine out of ten”. Percept calls `observe(9)`, which posts distress 0.9 to the shared brain and returns an action, guidance and a decision ID. Ask how they feel now, from zero to ten. The agent calls `again` with that ID and the second number. `skip` closes the decision when there is no second number. Voice tool use follows model instructions and needs verification in a live room.

The voice worker uses the brain already running for the stage page. Start that service first. Set `DEMO_NO_AUTH=1` for the loopback demo, or `BRAIN_TOKEN` when the service requires it.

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

The scripted comparison tests a subset of Experiment A. Human-interaction studies remain proposed.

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
