# Demo suggestion

Intelligence and physical work are being commoditized. Language models do the thinking and the talking. Robots do the moving. Feeling, and empathy, are not there yet. That is the work.

One part of empathy is already done by a language model. It understands what happened and answers kindly. Nothing inside it has to change. The other part is not. The person’s distress becomes a need inside the robot, the same way a low battery is a need. Helping costs the robot something. You can see that need, watch it fade, and block it. That is what this project works on.

Open [demo-suggestion.html](demo-suggestion.html) for the screen. This note is the runbook. The live-brain steps stay in [demo-runbook.md](demo-runbook.md).

## What the room should leave with

A kind reply is one kind of empathy. This robot is the other kind. We can see the person’s distress show up inside it. We have not shown that this inner need is why it chooses to help.

## The screen

Leave [demo-suggestion.html](demo-suggestion.html) up for the whole talk. About two minutes. Point at it. Do not click around.

The top line is the pitch. The left panel is the same distress with the link blocked. The right panel is the link open, with the project’s own measurements. The last line is the limit.

The figures are link-on minus link-off, across 60 affect cells, during the cue, from the v4 test in the README:

| What changed | Difference |
| --- | ---: |
| Shared neurons, during the cue | +54.82 Hz |
| Energy at the end of the cue | −0.1863 mM |
| Energy half a second later | −0.0184 mM |
| High-distress choices after the link was blocked | 0 of 20 |

## Before you speak

If the live brain is also on a laptop, restart it first. A brain left running spends its battery, and an empty battery makes it choose rest.

```bash
.venv/bin/python -m experiments.prepare_stage --out data/stage.npz
DEMO_NO_AUTH=1 BRAIN_PATH=data/stage.npz .venv/bin/python -m uvicorn brain.service:create_app --factory --host 127.0.0.1 --port 8765
```

The headset can stay on the other screen. It shows this person’s brain waves. It does not supply the distress. The distress is a score from 0 to 10.

## The talk

### 1. The split

Read the top line, then say:

“Language models and robots are making intelligence and physical work cheap. Feeling is not there yet. A language model can hear you and say the kind thing. Nothing inside it has to change. We built a robot brain of 300 artificial neurons for the other kind. Your distress becomes its own need, the same way a low battery is a need. Helping you costs it something.”

### 2. Link off

Point at the left panel. Ask someone to say a score out loud, like 8. Then say:

“That score is how bad it is, from 0 to 10. In practice the computer made up scores like this, many times, and the brain learned from them. This is one of those scores, said by a person. With the link blocked, the robot hears it. The distress stays outside.”

### 3. Link on

Point at the right panel. Same score. Say:

“Same score, link open. Now it is a need inside the robot. The shared neurons fire 54.82 Hz harder. The cells use 0.1863 mM more energy by the end of the cue. Half a second later that extra use is down to 0.0184 mM. The need shows up, and then it fades.”

### 4. Stop

Point at the last line. Say this and stop:

“We can see the need. When we blocked the link at the moment of the choice, the choice stayed the same. 0 of 20 high-distress choices changed. So we have not shown that this need is why the robot helps.”

## If someone asks

**Why not just use a language model?** It already does the kind reply. It cannot show one circuit, cut it, and watch the need disappear. That cut is the test. Intelligence is becoming cheap. This inner need is not.

**Why a number?** The brain learns from a score of how bad it is. Practice used scores the computer made up. Saying 8 is one example, not a new lesson.

**Does the headset read the feeling?** The headset shows their brain waves. The score they say is the distress the robot receives.

**Does the robot feel it?** Feeling stays open. What you can see is the inner need, the energy cost, and the fact that blocking the link did not change the choice.

**What about a story?** The neurons do not hear the story. The same score gives the same inner change, whatever was said.

## Leave out

The robot feeling the emotion. The headset detecting sadness or happiness. A sentence making the neurons fire like a human brain. Any claim that the inner change is what makes it choose to help.
