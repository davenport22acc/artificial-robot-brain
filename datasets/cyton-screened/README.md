# OpenBCI Cyton · 11 screened scenes

These are the eight-second windows used in the robot replay. One participant approved publication of these 11 clips and their ratings. The full continuous recording, prompts, names, original timestamps and computer paths are excluded. EEG and ratings can remain sensitive even after removing those details.

## Files

- [recording.txt](recording.txt) contains 22,000 measured rows and 11 marker-only rows. The eight EEG columns are unchanged from the original OpenBCI GUI export, in microvolts. The channel order is Fp1, Fp2, C3, C4, P7, P8, O1, O2 on a Mark IV headset. Fp1 was unreliable and is excluded from inference.
- [events.jsonl](events.jsonl) contains one protocol header and three records per clip. The two confirmed markers identify byte offsets in the TXT file. The response gives the original scene number and three independent 0–10 self-ratings for distress, concern and desire to help.

Each clip contains 2,000 measured rows sampled at 250 Hz. Marker 1 is on the first measured row. Marker 2 is on a **synthetic zero row** after the last measured sample. Discard that row for analysis. The relative clock starts at zero and advances by 4 ms per row. The columns named `Timestamp` and `eeg_unix` hold this replacement clock. Original board sample counters wrap at 256. There is no continuity between scenes. The reserved columns contain zeros. Keep line endings unchanged so byte offsets remain valid.

## Selection and use

The experiment used German scenarios followed by self-reports. Of 20 scenes, 11 provided complete, synchronized eight-second windows that passed the [signal checks](../../eeg/stage_signal.py). The original scene numbers are retained. The export contains no other scenes or samples. The ratings are comparison targets, never model inputs. This single session cannot measure performance across people.

Choose **Experiment dataset** in [the local app](../../docs/eeg-stage.md), or select both files together under **Upload EEG**. To read the clips in Python from the repository root, run

```python
from eeg.stage_signal import load_screened

session = load_screened()
for trial, window in session.windows.items():
    print(trial, window.uv.shape, session.ratings[trial])
```

[Export code](../../experiments/export_cyton.py) · [Session-level evaluation](../../experiments/cyton_replay.py)

| File | SHA-256 |
| --- | --- |
| recording.txt | `f705c21d3ef746b6a06471f82714d283a31e49465bddf64c5ead6488de50e149` |
| events.jsonl | `26dd79ef70c16855ee4a92ea9cbc339b36ccfbb105458eebdab8051573b8a338` |
