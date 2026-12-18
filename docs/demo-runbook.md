# Demo runbook

Three minutes, two screens. One person wears the Cyton. The stage page shows the artificial brain and the sentence to read aloud. OpenBCI GUI stays on the machine that has the dongle.

The headset records the wearer. It does not supply the feeling. The wearer says a number, and that number is what the artificial brain receives. With coupling on, the number is added to the robot's own error. The voice reads the action the neurons picked.

## Roles

| Role | Does |
| --- | --- |
| Wearer | Headset, sits still, says the two numbers. |
| Operator | Stage page. Keys are below. |
| Voice | Reads the sentence on the page. Mazed is not connected to this brain. |

## Start fresh

Use a new checkpoint. An old file keeps spent battery and earlier learning, and a low battery makes the robot pick recharge.

macOS, from the repo folder:

```bash
rm -f data/stage.npz
DEMO_NO_AUTH=1 BRAIN_PATH=data/stage.npz .venv/bin/python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8765
```

Windows PowerShell:

```powershell
Remove-Item data\stage.npz -ErrorAction SilentlyContinue
$env:DEMO_NO_AUTH = "1"
$env:BRAIN_PATH = "data/stage.npz"
Remove-Item Env:BRAIN_TOKEN -ErrorAction SilentlyContinue
.\.venv\Scripts\python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765/demo.html

The lab page, with the full raster and population meters, is http://127.0.0.1:8765/

Battery should read about 85% and coupling 0.65. If the page says the service is unreachable, the command above is not running.

## Headset, before the room

On the dongle machine, in OpenBCI GUI:

1. Dongle switch on GPIO_6. Board switch on PC. Battery powering the Cyton.
2. One ear clip on each earlobe, metal on skin. These are the reference and the bias.
3. Every channel says Not Railed while the wearer sits still. Part the hair and reseat any channel that stays yellow or red.
4. Leave the GUI visible. The stage page does not draw the headset.

## The run

Keys: `0`–`9` set the number, `Enter` sends it, `R` records the new number, `S` skips learning, `C` compares coupling, `L` toggles coupling, `Esc` closes the comparison.

### 1. Headset

Voice reads the sentence on the page. Wearer sits still. Operator points at the OpenBCI window, then at the spike rows, and says they are different signals.

### 2. Number

Voice asks for a number from zero to ten. Wearer says eight. Operator presses `8`, then `Enter`.

Watch the social rows thicken for a short band. Then an action name appears: listen, offer help, or recharge. The three votes are often close. The winner includes a little randomness.

### 3. Reply

Voice reads the sentence under the action, and stops. Do not add a claim that the robot feels sad or has read the headset.

Offer help costs about four points of battery and raises fatigue. Listen is free. Recharge restores battery. If recharge wins while the battery is still high, the vote was close and the randomness broke the tie. Read the sentence anyway.

### 4. Again

Voice asks what number it is now. Wearer answers. Operator sets that number and presses `R`.

A lower number makes the robot's error fall. The page shows the reward and the wiring change. One positive reward means that pathway got stronger. It does not mean the robot learned an emotion.

If the wearer does not want to give a second number, press `S`. Nothing is learned.

### 5. Same moment

Press `C`. The page runs the same number twice, same neurons, same noise. Coupling off leaves the distress out of the robot's error. Coupling on includes it. `Esc` returns to the live rows.

This view is blocked while a decision is still waiting for a second number.

## Between audiences

Stop the server and delete `data/stage.npz`, then start again with the command above. Each room should see an unlearned brain at full battery.

## If something breaks

| What you see | What to do |
| --- | --- |
| Page says the service is unreachable | Run the start command. Reload the page. |
| Social rows never thicken | The number was not sent. Press `Enter` again. |
| Recharge wins immediately | Battery is spent. Start fresh. |
| Record does nothing | A decision is open only after a number was sent. |
| Compare is refused | Press `R` or `S` first, then `C`. |
| Spikes jump when the wearer turns their head | That is muscle and movement. Ask them to sit still and keep talking over the OpenBCI window. |

## What the demo is

Say this. The wearer reports a feeling as a number. Coupling adds that number to the robot's own error. The neurons vote on an action. A second number teaches the pathway that just fired, if the error fell.

Leave this out. The headset did not detect sadness or happiness. The robot does not feel the wearer's emotion. Mazed is not speaking for this brain. The public EEG used in training set two electrical time constants. It was not this person's recording.
