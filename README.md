<div align="center">

# Artificial Robot Brain

**[Live Demo · artificial-robot-brain.vercel.app](https://artificial-robot-brain.vercel.app/)**

**Can one person’s brain activity change whether a robot offers help?**

[![Spiking circuit](https://img.shields.io/badge/spiking_neurons-300-14594d?style=flat-square)](brain/circuits.py)
[![OpenBCI](https://img.shields.io/badge/Cyton-8_channels_·_250_Hz-235c76?style=flat-square)](datasets/cyton-screened)
[![Encoder](https://img.shields.io/badge/Meta-UBM_Tiny-3150a2?style=flat-square)](eeg/stage_encoder.py)
[![Voice](https://img.shields.io/badge/Mazed-Sophie-a33e2b?style=flat-square)](mazed/stage_voice.py)

[**Watch the demo ↗**](https://youtube.com/shorts/q6grxS3aTek) &nbsp; · &nbsp; [Hosted experiment](https://artificial-robot-brain.vercel.app/) &nbsp; · &nbsp; [Run locally](#run-the-demo) &nbsp; · &nbsp; [EEG dataset](datasets/cyton-screened) &nbsp; · &nbsp; [Results](#what-happened-in-the-experiments)

<img src="mazed/brain3d/neuron.png" width="720" alt="Glass-like neuron with branching dendrites, a coral cell body and a long axon ending in synaptic terminals">

</div>

Artificial Robot Brain turns eight seconds of human EEG into a simulated distress signal that can change whether a robot listens, offers help or pauses. A circuit of **300 spiking neurons** makes the choice. **Mazed’s Sophie** gives it a voice.

In one run, the robot offered help. We replayed the same neural state with the same random noise and blocked the artificial signal’s receptors. **This time it chose to listen.** Across the full Cyton experiment, that happened just once in 132 paired simulations.

## What we mean by rudimentary empathy

We test three parts of an empathic response. Can a human signal change the robot’s internal state? Does that change cost the robot something? Does it affect what the robot does next?

1. **Sense.** A person reads an emotional scenario in German while an OpenBCI Cyton records scalp voltages. They rate their distress, concern and desire to help. We keep those ratings separate from the EEG driving the robot.
2. **Respond internally.** Meta’s Universal Brain Model converts the EEG into numerical features. A learned adapter turns them into pulses. During 300 simulated milliseconds, we compare the firing rates of 24 excitatory cells trained on empathic pain and 24 trained on calm.
3. **Spend energy.** If the first group fires faster, the model releases a chemical messenger and spends simulated ATP. Each affect cell pays a small, reversible cost. The messenger fades over time.
4. **Choose.** For 400 ms, the messenger increases current into the modulation and offer-help cells. Listening, helping and recharging compete. The winning action across 12 runs guides Sophie’s spoken response.

We designed the connection that favors helping. The tests show when it influences behavior. They leave open whether the machine has any subjective experience. The experiments also do not show whether the reply helped the human.

## Agent architecture

```mermaid
flowchart TD
    H["Human participant · German scenario"] --> C["Cyton EEG · 8 channels at 250 Hz"]
    H --> L["Empathy Lab · markers and ratings"]
    C --> S["Align samples to scene markers"]
    L -->|timing only| S
    S --> W["Reject unreliable windows · keep 8 seconds"]
    W --> U["Meta UBM Tiny · 192 values per token"]
    U --> A["Learned EEG adapter · electrical pulses"]
    T["Public EEG training"] -.-> A
    T -.-> B
    A --> B["300-neuron circuit · weights fixed in replay"]
    B --> V["12 votes · listen, offer help or recharge"]
    V --> M["Mazed Sophie · spoken reply"]
    B --> R["Compare simulated release with self-report"]
    L -->|ratings held aside| R
    M -.-> F["Future experiment · record EEG and ratings again"]
    F -.-> H
    classDef human fill:#ebf6f1,stroke:#367564,color:#132e25
    classDef model fill:#ffede7,stroke:#b14e38,color:#55291c
    class H,C,L human
    class B,V model
```

The Cyton recording contains 2,000 samples per channel in each window. The encoder excludes Fp1 because it was unreliable in this setup. Of the seven encoded sites, **P7, P8, O1 and O2** match the public training montage. We use 16 tokens per matching site and their temporal means and standard deviations. This gives the robot limited information about the participant. It cannot read the scenario or the person’s thoughts.

### Inside the circuit

```mermaid
flowchart LR
    I["Input pulses"] --> D["Dendrites · weighted inputs"]
    D --> S["Soma · sodium and potassium channels"]
    S --> X["Axon · 1–4 ms delay"]
    X --> P["Distress-trained cells"]
    X --> C["Calm-trained cells"]
    P --> G{"Distress rate above calm?"}
    C --> G
    G -->|Yes| N["Release messenger · spend ATP"]
    G -->|No| Z["No release"]
    N --> R["Receptor currents"]
    R --> V["Action competition"]
    Z --> V
    N -.-> K["Matched copy · receptors blocked"]
    K -.-> Q["Compare choices"]
    V --> Q
    classDef signal fill:#ffede7,stroke:#b14e38,color:#55291c
    class P,N,R signal
```

In a fresh replay, let **d** be the positive part of the distress rate minus the calm rate in hertz. The model releases **1 − exp(−d / 6)** on a 0–1 scale. The full-scale cost is up to 0.06 mM of simulated ATP per affect cell. The messenger decays with a 1.2-second time constant. We copy the circuit **after** it pays the cost, so the receptor test isolates the effect of those currents. It cannot tell us whether the ATP cost alone affected the choice.

[Neuron dynamics and population sizes](docs/technical-reference.md#inside-one-neuron) · [Mediator implementation](brain/mediator.py) · [Blender brain](mazed/brain3d/robot-brain.blend) · [Blender headset](mazed/brain3d/eeg-headset.blend)

## What happened in the experiments

### 1. Public EEG training and held-out replay

We trained the adapter and 570 synaptic weights using calm and empathic-pain recordings from 30 people in [EEGEmotions-27](https://github.com/huytungst/EEGEmotions-27/tree/4b8c590e227b2dee179741664acb623991d14f15). We evaluated 16 different participants with three simulation seeds per recording. Each row represents 48 decisions from 16 people.

| Video condition | Distress minus calm | Mean release | Offered help | Offered help with receptors blocked |
| --- | ---: | ---: | ---: | ---: |
| Empathic pain | +2.23 Hz | 0.301 | **36/48** | 14/48 |
| Calm | −1.37 Hz | 0.161 | **23/48** | 13/48 |
| Fear | +0.12 Hz | 0.181 | 26/48 | 15/48 |
| Sadness | −1.79 Hz | 0.132 | 26/48 | 16/48 |

The difference between empathic pain and calm fell from 13 offers to one when we blocked the receptors. The results are exploratory. We revised the model after an initial run saturated, and video content, attention and movement could also explain differences. These labels describe viewing conditions. They do not measure distress intensity.

[Methods, exclusions and limitations](docs/emotion.md) · [Aggregate results](web/emotion-results.json) · [Initial failed run](docs/emotion-initial.json)

### 2. OpenBCI Cyton experiment

One participant completed a session with 20 recorded scenes. **11 scenes passed screening** and had paired ratings. We replayed each accepted window with 12 seeds and fixed weights. We did not train on this participant. The [released dataset](datasets/cyton-screened) contains only the approved clips and ratings.

| Question | Observation |
| --- | --- |
| Did the model ever release a signal? | In 2 of 11 scenes, at least one run released it. |
| Did blocking receptors change a decision? | 1 of 132 paired runs. |
| Did mean release rise with reported distress? | No clear association. Spearman’s ρ was −0.007 across the 11 scenes. |

**Try Scene 15, run 2.** The participant rated distress 4/10. The simulated distress cells averaged 40.00 Hz and calm cells 39.03 Hz. That small gap released 0.14959 units and cost 0.00898 mM of ATP per affect cell. Blocking the receptors changed the choice from offering help to listening. We preselect this scene to illustrate the mechanism. Across its 12 runs the three actions tied 4–4–4, so the first matching vote broke the tie.

<details>
<summary>What do the other 300-cell activity plots show?</summary>

![Paired spike rasters under the same synthetic social input with coupling disabled and enabled](experiments/spikes.svg)

This earlier control uses a synthetic input. Each dot is a simulated spike. The interactive EEG demo instead plots a measured eight-second input beside the circuit response. Its 3D lights and raster replay run 1, while its firing-rate curves and release chart average all 12 runs.

</details>

## Run the demo

The [public website](https://artificial-robot-brain.vercel.app/) has a recorded replay of the 11 published scenes with saved neural activity and Mazed voice responses. Use the local app for new EEG input, fresh UBM inference and new replies. See [Fly and Vercel deployment](docs/deployment.md).

Use [the environment and checkpoint guide](docs/eeg-stage.md#setup) for the two Python environments, [UBM Tiny](https://huggingface.co/facebook/universal-brain-tiny/tree/ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769) and public training artifacts. From the repository root in PowerShell, with the environments installed and model files in `data/tiny`, run the training pipeline once, then start the app.

```powershell
.\.venv\Scripts\python -m experiments.public_pipeline --emotion --local --eeg-python .\data\eeg-env\Scripts\python.exe
.\.venv\Scripts\python -m mazed.stage
```

Open [the EEG demo](http://127.0.0.1:8770/), choose **Experiment dataset**, select **Simulation only** for offline inference and press **Start**. Select **New Mazed reply** with configured credentials to hear Sophie. **Upload EEG** accepts a Cyton TXT recording and optional event markers. **Live Cyton** reads a rolling OpenBCI GUI recording and still needs hardware verification.

To reproduce the session summary locally, run `python -m experiments.cyton_replay` in the core environment with the checkpoints prepared. Leave `EEG_DEMO_SESSION` unset for the included clips. Run `python -m pytest -q` for the Python tests.

| Component | Purpose |
| --- | --- |
| [EEG demo](docs/eeg-stage.md) | Local recording → model → spoken action on port 8770 |
| [Shared v4 stage](docs/demo-runbook.md) | Separate spoken-rating experiment and operator display on port 8765 |
| [Sophie worker](docs/mazed-v4.md) and [microphone lobby](voice/README.md) | LiveKit conversation with a second explicit rating |
| [Technical reference](docs/technical-reference.md) | Cell equations, calibration, earlier experiments, service API and physical robot plans |

## Credits

We used **Grok Bot credits** and **Mazed credits** during the hackathon. Mazed Percept-1 provides Sophie’s voice. The Python spiking circuit selects the action.

Thanks to OpenBCI, Meta’s Universal Brain Model team, and Phuong, Im, Oh and Gim for EEGEmotions-27. See the [data and model terms](docs/emotion.md#reproduce) before reuse. The public training data and model weights have noncommercial restrictions. Keep credentials, personal prompts and any additional participant recordings out of Git.
