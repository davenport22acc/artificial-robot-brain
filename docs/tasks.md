# Hackathon tasks

What exists (commit `acfdb5b`): a 300-cell Izhikevich circuit with seven populations (`brain/circuits.py`), coupling as a constructor argument, three actions (`listen`, `offer_help`, `recharge`), reward-modulated memory-to-action learning (`brain/model.py`), a per-conversation `Controller` with checkpoints, the Mazed Percept-1 voice agent (`mazed/agent.py`) and a FastAPI adapter with `/observe`, `/state`, `/feedback` (`mazed/api.py`).

What is missing for the demo: anything a judge can see live, any use of Grok, the EEG link, and evidence that learning changes behavior.

Each task below owns its own files so tasks can run in parallel. Paste the prompt into a coding agent from the repo root. Run `python -m pytest -q` before every push.

| # | Task | Depends on | Priority |
| --- | --- | --- | --- |
| 1 | Live brain service | none | must |
| 2 | Demo dashboard | 1 | must |
| 3 | Grok conversation layer | none (uses `Controller`) | must |
| 4 | Learning experiment | none | must |
| 5 | EEG and brain on one timeline | none | should |
| 6 | Mazed live test | none | should |
| 7 | Physical body | 1 | stretch |
| 8 | Demo script and pitch | 2, 3, 4 | must |

## 1. Live brain service

**Files:** `brain/model.py`, `brain/controller.py`, `mazed/api.py`, `tests/test_api.py`

**Done when:** the dashboard can read a spike raster of the latest window and switch coupling at runtime without restarting.

```text
Extend the robot brain service in this repo.
1. In brain/circuits.py and brain/model.py, keep the social->affect projection mask drawn at coupling 1 and add Brain.set_coupling(value) that rescales only that block, so on/off compare the same random wiring. Validate 0..1.
2. In Brain.observe, keep the last window's spikes. Add Brain.trace() returning population rates in 20 ms bins per population and spikes as a compact list of [ms, neuron] pairs for the last window. Include the population slices and which cells are inhibitory.
3. In mazed/api.py add GET /trace, POST /coupling {"value": float}, and serve the static folder web/ at / (no auth on static files, keep bearer auth on the API). Add a DEMO_NO_AUTH=1 option for localhost demos.
4. Add tests for set_coupling, /trace shape and /coupling validation. Keep existing tests green.
```

## 2. Demo dashboard

**Files:** `web/index.html` (single file, no build step)

**Done when:** the whole loop runs by clicking: set distress, observe, see neurons fire and the action win, give feedback, see the memory weights change.

```text
Build web/index.html, a single-file dashboard (vanilla JS, no CDN) for the robot brain API from mazed/api.py (GET /state, GET /trace, POST /observe, POST /feedback, POST /coupling).
Layout for a projector, dark theme:
- Top bar: robot energy bar, chosen action as a large label, coupling switch ("Homeostatic coupling on/off").
- Center: spike raster of all 300 neurons for the last 400 ms window, rows grouped and labeled by population (body, social, affect, regulation, memory, modulation, action split into listen / offer_help / recharge), one colour per population.
- Right: firing rate bars per population and per action, highlighting the winning action.
- Bottom: distress slider 0-10 with an Observe button, and Helped / Neutral / Didn't help buttons that send feedback for the current decision_id. Show the returned weight_change in a small running chart.
Animate the raster drawing left to right over about one second after each observe so the audience sees the window unfold.
```

## 3. Grok conversation layer

**Files:** `grok/agent.py`, `grok/__init__.py`, `tests/test_grok.py`, `requirements.txt`

**Done when:** a typed or spoken message with an explicit rating triggers `observe`, Grok replies following the guidance, and a "that helped" triggers `feedback`.

```text
Add a Grok-based conversation layer as an alternative to the Mazed voice agent, using the xAI API (OpenAI-compatible endpoint https://api.x.ai/v1, key in XAI_API_KEY from .env.local, latest Grok model).
- Reuse INSTRUCTIONS and the observe/feedback tool semantics from mazed/agent.py, calling brain.controller.Controller directly.
- Implement a tool-calling loop: send the conversation with the two tools, execute tool calls against the Controller, return results, get the final reply.
- Expose POST /chat {"message": str} in mazed/api.py that keeps one conversation per process and returns {"reply", "decision"}; the dashboard will add a chat box.
- Never let the model invent a rating: only call observe for an explicit 0-10 number in the user message.
- Tests mock the HTTP client; no network in tests.
```

## 4. Learning experiment

**Files:** `experiments/learning.py`, `experiments/learning.svg`

**Done when:** one figure shows how action choice changes over repeated episodes with coupling on vs off, including a frozen-plasticity test.

```text
Write experiments/learning.py, a minimal version of Experiment A in the README.
- Simulated person: each episode draws distress high (0.8-1.0) or neutral (0-0.2). Reward: +1 for offer_help when distressed, +1 for listen when neutral, -1 otherwise, 0 for recharge unless energy < 0.3.
- Run 10 seeds x 60 episodes for coupling 0 and 1 using brain.model.Brain observe/feedback. Then freeze plasticity and test 20 new episodes.
- Plot helping rate on distressed episodes and on neutral episodes over training (moving average, mean and spread across seeds) for both conditions, plus the frozen test result. Save experiments/learning.svg with matplotlib (add to requirements-dev.txt).
- Print a table of final rates. Report what happened even if coupling makes no difference.
```

Note: the reward rule decides what is learned. State it next to the figure.

## 5. EEG and brain on one timeline

**Files:** `sensors/eeg.py`, `sensors/__init__.py`, `experiments/record_session.py`

**Done when:** one session file holds Cyton EEG, brain events and the population proxy on a shared LSL clock, and an eyes-open/eyes-closed check reports posterior alpha.

```text
Add EEG recording with pylsl (requirements-eeg.txt).
- sensors/eeg.py: resolve the OpenBCI GUI LSL time-series stream (8 channels, 250 Hz), pull chunks with LSL timestamps into a ring buffer. Also create an LSL marker outlet "robot-brain-events".
- Push markers from the Controller for observe (distress), action chosen and feedback (reward). Add an optional hook in brain/controller.py that defaults to no-op.
- experiments/record_session.py: record EEG, markers and the brain population proxy to data/sessions/<timestamp>.npz with timestamps.
- Add an alpha check: alternating 20 s eyes-open / eyes-closed blocks with spoken cues, compute 8-12 Hz relative power on O1/O2 (channels 7 and 8, configurable) per block and print the ratio.
- Raw recordings stay in data/ (gitignored).
```

## 6. Mazed live test

**Owner:** whoever has Mazed beta access. Not a coding task.

1. Get `MAZED_API_KEY` and a LiveKit project at the event. Put keys in `.env.local`.
2. Run `python -m mazed.agent dev` and dispatch `robot-brain` to a room.
3. Say "eight out of ten", check that `observe` fires, then say "that helped" and check `feedback` and the saved `data/jobs/<id>.npy`.
4. If tool calls do not fire reliably by 16:00, demo with Task 3 instead.

## 7. Physical body (stretch)

**Files:** `body/driver.py`, `body/arduino/breath.ino`

```text
Add a body driver interface: SimBody (prints/streams state) and SerialBody (pyserial to an Arduino). Map the brain state to a breathing rhythm: base 14 breaths/min, slow to 8 when offer_help wins, quicken when energy is low. Arduino sketch drives one servo and one LED with the received rate. Hook it into the Controller after each observe.
```

## 8. Demo script and pitch

**Done when:** a 3-minute run-through works twice in a row.

1. Show the circuit diagram and say what the neurons are.
2. Distress 8 with coupling off: the robot listens. Coupling on: affect fires and it offers help. Same wiring, same seed.
3. Give feedback a few times and show the weight change.
4. Show the learning figure from Task 4.
5. Show EEG streaming next to the brain raster and explain the comparison plan.
6. Close with the Prima-Lux path and what is and is not claimed.

## Timeline (Vienna time)

- 13:00–15:00: Tasks 1, 3, 4, 5 in parallel. Task 6 setup.
- 15:00–16:00: Task 2 on top of Task 1. Wire the chat box from Task 3.
- 16:00–17:00: Integration, Mazed decision, Task 7 if time.
- 17:00–18:00: Task 8, rehearse twice, submit.
