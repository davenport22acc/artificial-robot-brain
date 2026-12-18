# Artificial Robot Brain

A research project to build a biologically inspired robot brain that develops empathy through experience. Mazed provides the conversational interface. Artificial neurons determine the robot's internal dynamics, action selection, and learning.

This README describes the proposed architecture and first prototype.

## 1. Artificial brain architecture

The initial design uses approximately 300 simulated spiking neurons, organized into seven interconnected populations.

| Neural population | Function |
| --- | --- |
| Interoception | Monitors the robot's own energy, physical integrity, and internal needs. |
| Social perception | Receives information about the person's emotional state. |
| Affective processing | Processes both the robot's own distress and distress originating from another person. |
| Regulation | Inhibits excessive activity and restores internal equilibrium. |
| Memory | Retains associations between experiences, actions, and outcomes. |
| Neuromodulation | Controls when connections strengthen or weaken through experience. |
| Action selection | Competing neural populations determine how the robot responds. |

The software prototype uses Izhikevich spiking neurons with excitatory and inhibitory connections, recurrent activity, and membrane recovery dynamics. [Neuron model paper](https://www.izhikevich.org/publications/spikes.pdf)

## 2. How empathy develops

The central hypothesis is **homeostatic coupling**. When the robot detects that a person is distressed, part of its own neural regulation circuit becomes active. Helping the person recover becomes one of the ways the robot can restore its own equilibrium.

```mermaid
flowchart TD
    human[Human distress] --> social[Social perception]
    robot[Robot's needs] --> self[Interoception]
    social --> affect[Affective processing]
    self --> affect
    affect --> regulation[Regulation and memory]
    regulation --> action[Action selection]
    action --> mazed[Mazed]
    mazed --> feedback[Human response]
    feedback --> learning[Synaptic learning]
    learning --> action
```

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

## 4. Proposed code structure

```text
artificial-robot-brain/
├── brain/
│   ├── neurons.py
│   ├── synapses.py
│   ├── circuits.py
│   ├── plasticity.py
│   └── homeostasis.py
├── sensors/
│   ├── eeg.py
│   └── body.py
├── experiments/
│   ├── calibration.py
│   └── empathy.py
├── mazed/
│   └── api.py
└── main.py
```

Mazed will call three proposed endpoints on the brain service.

| Endpoint | Function |
| --- | --- |
| `POST /observe` | Introduces information from the conversation into the sensory neurons and returns the selected action. |
| `GET /state` | Reads neural activity and the current internal state. |
| `POST /feedback` | Delivers feedback associated with a previous action to the learning circuit. |

Mazed supports API actions during conversations. The exact action configuration will be verified during integration. [Mazed](https://www.mazed.ai/) · [Mazed documentation](https://www.mazed.ai/docs)

## 5. First prototype

Build and demonstrate a brain that

- Generates its own neural activity continuously.
- Changes its internal state when a person expresses distress.
- Selects a response that Mazed delivers.
- Learns from the outcome and retains the changed synaptic weights.
- Produces neural activity that can be recorded alongside human EEG.

The first experiment compares the circuit with homeostatic coupling enabled and disabled under the same observations. It tests whether including another person's needs in the robot's internal regulation leads to learned helping behavior.

## 6. Path to a physical robot

The Prima-Lux platform documents neural populations, excitatory and inhibitory connections, reward-modulated plasticity, and neuron telemetry. The corresponding circuits can subsequently be implemented on its synthetic neurons and their dynamics recalibrated for the hardware. [Artificial Brains SDK](https://github.com/artificial-brains-inc/artificial_brains) · [Weight export](https://github.com/artificial-brains-inc/artificial_brains/blob/main/WEIGHTS.md)

Whether this architecture produces subjective feeling remains a research hypothesis. The initial prototype evaluates the measurable effects of coupling, learning, and neural regulation.
