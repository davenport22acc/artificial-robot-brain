# Public EEG and simulated helping behavior

## What the pilot tests

Can a learned sensory pathway change the choices of a simulated robot, and does an intervention on its internal signal alter those choices? This is a replay of recordings from people who watched videos. We have no observations of a robot helping these people, no individual distress intensities and no evidence that the robot experiences feelings.

## Public source and exclusions

We used [EEGEmotions-27 at revision 4b8c590](https://github.com/huytungst/EEGEmotions-27/tree/4b8c590e227b2dee179741664acb623991d14f15) by Phuong, Im, Oh and Gim. See their [dataset paper](https://doi.org/10.1109/ACCESS.2025.3620677) and [review](https://doi.org/10.1109/ACCESS.2025.3610918). The public release retains trials with a target-emotion rating of 4 or 5 out of 5. We used the category attached to each trial. A response to an empathic-pain video is an imperfect proxy for a person's feelings.

[The downloader](../eeg/emotion_data.py) pins the manifest and checks Git blob hashes for 344 recordings. We selected people with all four conditions, calm (10), empathic pain (14), fear (17) and sadness (24). There were 86 complete sets. The authors report 256 Hz, but the file lengths form two groups with roughly a twofold difference. We did not infer a different sampling rate. We required at least 26 seconds at the documented rate for every condition. This excluded 40 complete sets and could introduce selection bias.

[The extractor](../eeg/emotion_windows.py) retains seconds 2–26 from each trial. It uses the published Emotiv channel order and real site names AF3, AF4, FC5, FC6, P7, P8, O1 and O2. This differs from the Cyton layout. We subtract the channel means and reflect 17 seconds on each side for the encoder's 33-second filter. Only the original three eight-second windows enter the encoder. No duration, file name, participant ID or video metadata enters the projection. No explicit eye or muscle artifact removal was applied. Video, attention, blink and movement effects remain plausible explanations.

The [frozen UBM Tiny checkpoint](https://huggingface.co/facebook/universal-brain-tiny/tree/ac2d45b0aa5da5dd93c96b5ae90b2204d1b9a769) produces 48 tokens of dimension 192 per channel. We split sorted participant IDs by a fixed random permutation (seed 2026), assigning 30 people to training and 16 to testing. All windows from one person remain together. Overlap with encoder pretraining is unknown. We reuse the public P7 calibration for the starting v4 dynamics. The eye-state classifier and its learned synapses are separate.

## Where learning ends and design begins

[The emotion adapter](../eeg/emotion.py) fits three projections per site. The features are the temporal mean, standard deviation and flattened deviations from the mean. For each view we compute a training midpoint and standardize by training variability. The ridge model maps half the within-person difference between empathic pain and calm to one, with a penalty equal to the mean squared length of the standardized contrasts. We normalize the result to unit mean training contrast. Inference uses only one recording at a time.

The first version converted each of the 24 scores independently to pulses and used the existing two-bank learning rule. Training increased total input to one bank until nearly every trial saturated the signal. [The initial aggregate report](emotion-initial.json) records 50% circuit accuracy and uniform offers of help. After seeing this failure we revised the circuit. Treat all revised results as exploratory.

The revised version averages left and right scores within each of four electrode pairs and each view, then combines the local and overall means equally. Every score produces two opposing rates of 40 ± 32 × tanh(score) Hz. The 24 input cells receive 300 ms of pulses. Three supervised passes adapt the existing excitatory synapses using [measured firing rates](../eeg/adapter.py). After each update we rescale each receiving cell's learned connections to preserve their original total strength. Training changes 570 connections. The two output groups of 24 cells represent calm and empathic pain for this task.

[The synthetic mediator](../brain/mediator.py) is dimensionless. Let g be the second bank's firing rate minus the first bank's rate in Hz. Its concentration decays exponentially with a 1.2 second time constant. At a new cue the additional release is (1 − current concentration) × (1 − exp(−max(g, 0) / 6)). Each affect cell pays up to 0.06 mM simulated ATP per unit of release, capped at 80% of its available ATP. Ordinary metabolism can replenish the pool. The signal has no claimed biological identity. The simulation makes no physical change to a robot.

During the 400 ms decision the concentration drives the modulation population and directly biases the offer-help population with gains of 16 and 12 model units. **We supplied this action preference.** The explicit distress input stays at zero. The normal spiking competition, exploration and energy constraints still apply. The experiment cannot show that the robot independently acquired a desire to help or that it acts to relieve an ATP deficit.

## Tests and interpretation

[The evaluation](../experiments/emotion.py) starts each matched trial from a 100 ms warm-up. It uses identical random noise across conditions for the same person and simulation seed. After secretion, we clone the entire circuit and block both receptor currents in one copy. Both copies already paid the same ATP cost. This isolates the effect of those currents on decisions. It does not isolate a causal effect of the ATP cost.

- For classification we average the firing gap across three seeds per person and condition, then use zero as the threshold. Ties predict calm. The raw amplitude baseline uses the same paired ridge procedure with eight log standard deviations. The adapter baseline uses the mean of the 24 scores.
- As a timing check added after inspecting adapter performance, rotating the three token windows by 8 or 16 seconds gave 78.1% and 84.4% adapter accuracy. This preserves means and standard deviations and cannot rule out video-specific effects.
- The trained firing gap was larger for empathic pain than fear in 10 of 16 people and larger than sadness in 11 of 16. The corresponding two-sided sign tests gave p = 0.454 and 0.210. Specificity remains uncertain.
- For intervals we average the repeats, compute paired differences and resample people 10,000 times with replacement. These exploratory percentile intervals omit model-selection uncertainty. The matched intervention and continuous run answer different questions. The continuous run shuffles all 64 trials, carries state across recordings, checks guidance for each chosen action and restores a saved checkpoint after 32 turns. It skips feedback because no robot outcomes were measured. It does not contact a voice provider.

## Reproduce

From the repository root, use the [core and EEG environments](public-adapter.md#reproduce-from-the-repository-root). With verified local UBM Tiny files, run the following command. Omit `--local` to use the pinned Hub model.

```powershell
.\.venv\Scripts\python -m experiments.public_pipeline --emotion --local --eeg-python .\data\eeg-env\Scripts\python.exe
```

The runner writes local artifacts to ignored `data/emotion/`. It generates the public P7 calibration if missing. To reproduce the initial failure with the cached features, run `.\.venv\Scripts\python -m eeg.emotion --initial` then `.\.venv\Scripts\python -m experiments.emotion`. These replace the working checkpoints and report. Run those two modules again without `--initial` to restore the balanced version.

[The interactive report](../web/emotion.html) reads the [committed aggregate snapshot](../web/emotion-results.json). Serve the `web` directory with `.\.venv\Scripts\python -m http.server 8767 --bind 127.0.0.1 --directory web` and open [the report](http://127.0.0.1:8767/emotion.html). The toggle displays measured results from the matched runs.

Both the dataset and UBM weights carry [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. Keep use noncommercial. Follow the [dataset privacy notice](https://github.com/huytungst/EEGEmotions-27/blob/4b8c590e227b2dee179741664acb623991d14f15/readme.md) and retain it with any data adaptation. Keep recordings, tokens and models local. Report only aggregates. Do not identify, contact, profile or monitor participants.
