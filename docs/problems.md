# Open problems

The [README](../README.md) describes the target architecture. This document lists the problems we still need to solve to build it, grouped by layer in build order. Each item is marked with its priority for the Grok Build Hackathon Vienna (December 18, 2026, 12:00–18:00).

Commit `acfdb5b` already addresses the brain core, coupling, action selection, a first learning rule and the Mazed tools. The remaining work is broken into tasks in [tasks.md](tasks.md).

## 1. Brain core (hackathon)

- **Stable spontaneous activity.** Simulating 300 Izhikevich neurons is computationally cheap. The difficulty is tuning connection strengths so the network generates its own activity without falling silent or running away.
- **Connectivity between the seven populations.** Decide the size of each population, which populations connect, the connection strengths, and which connections are excitatory or inhibitory.
- **State readout.** Reduce the network to a small set of values, such as each population's firing rate. `GET /state`, the demo screen, and the EEG comparison all depend on this readout.

## 2. Inputs (hackathon)

- **Conversation to neural input.** Mazed provides text. A Grok call that returns a distress score between 0 and 1 is the simplest way to drive the social perception population.
- **The robot's own needs.** Interoception requires a body signal. Until there is hardware, simulate energy or fatigue that drifts over time.

## 3. Homeostatic coupling (hackathon, central hypothesis)

- **A concrete drive.** For $D(t) = D_{\mathrm{self}}(t) + \lambda D_{\mathrm{human}}(t)$, define the robot's setpoints, how deviation from them is measured, and how the regulation population restores equilibrium.
- **Closing the loop.** $D_{\mathrm{human}}$ can only decrease if the person's state is measured again after the robot acts. Without that measurement, coupling has nothing to learn from.

## 4. Action selection (hackathon)

- **Action repertoire.** The README does not yet define what the robot can do. Proposal: four modes, *listen*, *comfort*, *give space*, and *offer help*. The brain selects the mode and Mazed or Grok produces the wording.
- **Decision timing.** Competing action populations need a rule for when a winner is selected, and the decision must fit within one conversational turn.

## 5. Learning (simple version at the hackathon)

- **Reward definition.** Either explicit feedback ("that helped") or a decrease in the person's distress score on the next turn. This choice shapes what the robot learns.
- **Delayed credit assignment.** Feedback arrives seconds after the action. Three-factor learning uses eligibility traces on recently active synapses. The trace decay time needs to be chosen.
- **Persistence.** Store synaptic weights between sessions so the robot accumulates experience.

## 6. Mazed integration (hackathon, highest risk)

- **API actions.** The way Mazed calls external endpoints is still unverified. Check this first, because the demo depends on it.
- **Reachability.** The brain service runs locally, so Mazed needs a tunnel to reach it.
- **Latency.** The round trip through `/observe` must be fast enough for a natural conversation.
- **Fallback.** If Mazed actions cannot be configured in time, use the demo screen with a text input and call Grok directly.

## 7. EEG (record at the hackathon, analyze later)

- **Recording pipeline.** Stream from the OpenBCI GUI over Lab Streaming Layer and timestamp EEG and brain events on a shared clock.
- **Calibration targets.** Alpha power, response onset, and recovery time, with separate sessions for tuning and testing.
- **Identifiability.** Different circuits can produce similar scalp EEG. One participant on one day demonstrates the pipeline, not the validity of the circuit.
- **Universal Brain Model.** The weights are licensed CC BY-NC 4.0, and the preprocessing for our eight-channel montage still needs to be verified.

## 8. Experiment design (frame at the hackathon, run later)

- **Controlled comparison.** Coupling enabled and disabled, given identical scripted conversations and fixed random seeds.
- **Outcome measures.** Probability of selecting a helping action and the human's distress recovery time, compared across many runs.

## 9. Physical robot (after the hackathon)

- **Hardware abstraction.** A driver layer so the same brain can control an on-screen body, a servo, and eventually Prima-Lux synthetic neurons.
- **Recalibration.** Retune the circuit dynamics for the hardware.

## Open decisions

1. The robot's action repertoire.
2. The reward signal.
3. Whether Mazed is required for the hackathon demo or the fallback is sufficient.

## Hackathon build order

1. Brain core and state readout.
2. Coupling switch and action selection.
3. Text-to-distress input.
4. `/observe`, `/state`, and `/feedback` endpoints.
5. Demo screen.
6. Mazed integration, if its API actions work.
7. EEG recording alongside the session.

Learning gets a minimal implementation during the hackathon and a full version afterwards.
