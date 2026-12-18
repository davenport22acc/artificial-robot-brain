# Demo runbook

Three minutes, two screens. The brain was trained before the room arrived. One person wears the Cyton. The stage page shows the artificial brain and the sentence to read aloud. OpenBCI GUI stays on the machine that has the dongle.

The headset records the wearer. It does not supply the feeling. The wearer says a number, and that number is what the trained brain receives. The voice, when it is connected, sends the same number to this brain. The stage page shows the answer either way.

## Roles

| Role | Does |
| --- | --- |
| Wearer | Headset, sits still, says the two numbers. |
| Operator | Stage page. Keys are below. |
| Voice | The [Sophie worker](mazed-v4.md) uses the same service as the stage. If voice is offline, the operator enters the rating and reads the response. |

## Train, then start

Train once before the audience. The script writes a frozen brain at full battery.

macOS, from the repo folder:

```bash
.venv/bin/python -m experiments.prepare_stage --out data/stage.npz
DEMO_NO_AUTH=1 BRAIN_PATH=data/stage.npz .venv/bin/python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8765
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python -m experiments.prepare_stage --out data/stage.npz
$env:DEMO_NO_AUTH = "1"
$env:BRAIN_PATH = "data/stage.npz"
Remove-Item Env:BRAIN_TOKEN -ErrorAction SilentlyContinue
.\.venv\Scripts\python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765/demo.html

The lab page is http://127.0.0.1:8765/

The page should say the brain was trained, battery about 85%, coupling 0.65. If the page says the service is unreachable, the command above is not running.

Voice, only when the keys are in `.env.local` and the brain server is already up:

```bash
BRAIN_URL=http://127.0.0.1:8765 DEMO_NO_AUTH=1 .venv/bin/python -m mazed.agent dev
```

Sophie, the microphone page on the other branch, dispatches this same worker named `robot-brain`. That branch still asks the older brain for helpfulness scores. Until it asks for a second feeling from 0 to 10, use the stage buttons or this worker.

## Headset, before the room

On the dongle machine, in OpenBCI GUI:

1. Dongle switch on GPIO_6. Board switch on PC. Battery powering the Cyton.
2. One ear clip on each earlobe, metal on skin. These are the reference and the bias.
3. Every channel says Not Railed while the wearer sits still. Part the hair and reseat any channel that stays yellow or red.
4. Leave the GUI visible. The stage page does not draw the headset.

## The run

The stage page explains itself to the room. These steps are for the operator only.

Keys: `0`–`9` set the feeling, `Enter` shows it, `R` records the second feeling, `S` skips the second feeling, `C` compares coupling, `L` toggles coupling, `Esc` closes the comparison. Compare is refused while a second feeling is still outstanding.

1. Before. The page says the brain was trained. Leave that sentence up.
2. Headset. Wearer sits still. Ear clips on the earlobes. Every channel says Not Railed. OpenBCI stays on the other screen.
3. Feeling. Wearer says a number, usually 8. The voice can hear it, or press that key and Enter. The heard rows thicken, then an answer appears.
4. Answer. Let the room read the sentence. Do not add that the robot feels the emotion or that the headset was decoded.
5. Second number. Wearer says how they feel now. The training stays frozen. This is a check.
6. Coupling. Press C. Same feeling, wire off and wire on. Esc returns to the live rows.

## Between audiences

Stop the server, train again with the command above, then start the server. Each room should see a trained brain at full battery. A brain left running spends its battery while it waits.

## If something breaks

| What you see | What to do |
| --- | --- |
| Page says the service is unreachable | Run the start command. Reload the page. |
| Heard rows never thicken | The number was not sent. Press `Enter` again, or check the voice worker. |
| Rest wins immediately | Battery is spent. Train and start again. |
| Feeling now does nothing | A decision is open only after a number was sent. |
| Compare is refused | Press `R` or `S` first, then `C`. |
| Spikes jump when the wearer turns their head | That is muscle and movement. Ask them to sit still and keep talking over the OpenBCI window. |
| Voice answers, screen stays still | The worker is not pointed at port 8765. Restart it with `BRAIN_URL=http://127.0.0.1:8765`. |

## What the demo is

Say this. We trained this brain before. The headset shows this person's brain waves. The person says a number. The trained brain answers.

Only describe Mazed as live when the voice worker has joined the room and successfully called the shared brain. In this version the wearer reports their own distress. The headset display is separate. To drive the circuit with EEG, use the [recorded Cyton demo](eeg-stage.md).
