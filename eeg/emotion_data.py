"""Fetch only the four public EEG conditions from the pinned EEGEmotions-27 tree."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

SOURCE = "huytungst/EEGEmotions-27"
COMMIT = "4b8c590e227b2dee179741664acb623991d14f15"
OUT = Path("data/emotion")
CONDITIONS = (10, 14, 17, 24)
NAMES = ("calm", "empathic_pain", "fear", "sadness")
SITES = ("AF3", "AF4", "FC5", "FC6", "P7", "P8", "O1", "O2")
COLUMNS = (0, 13, 3, 10, 5, 8, 6, 7)
FS = 256


def tree():
    path = OUT / "tree.json"
    if not path.exists():
        with urlopen(
            f"https://api.github.com/repos/{SOURCE}/git/trees/{COMMIT}?recursive=1",
            timeout=60,
        ) as response:
            result = json.load(response)
        if result["truncated"] or result["sha"] != COMMIT:
            raise ValueError("Invalid public tree")
        path.write_text(json.dumps(result["tree"]))
    entries = json.loads(path.read_text())
    files = {f["path"]: f["sha"] for f in entries}
    people = sorted(
        int(p.split("/")[1].split("_")[0])
        for p in files
        if p.startswith("eeg_raw/") and p.endswith("_14.0.txt")
    )
    records = []
    for s in people:
        paths = [filename(s, c) for c in CONDITIONS]
        if all(p in files for p in paths):
            records.append((s, [files[p] for p in paths]))
    if (
        hashlib.sha256(json.dumps(records).encode()).hexdigest()
        != "4b0ae80c1a04194d390a5338a2f49613f40a98e7f2574d0086a7d2eb8dd113ca"
    ):
        raise ValueError("Unexpected public file manifest")
    return records


def filename(subject, condition):
    return f"eeg_raw/{subject}_{condition}.0.txt"


def verified(name, digest):
    path = OUT / name
    for attempt in range(4):
        try:
            if path.exists():
                payload = path.read_bytes()
            else:
                with urlopen(
                    f"https://raw.githubusercontent.com/{SOURCE}/{COMMIT}/{name}",
                    timeout=60,
                ) as response:
                    payload = response.read()
            blob = b"blob " + str(len(payload)).encode() + b"\x00" + payload
            if path.is_symlink() or hashlib.sha1(blob).hexdigest() != digest:
                raise ValueError("Public EEG blob mismatch")
            if not path.exists():
                path.write_bytes(payload)
            return path
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def download():
    (OUT / "eeg_raw").mkdir(parents=True, exist_ok=True)
    records = tree()
    print("Complete participant sets", len(records), flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [
            pool.submit(verified, filename(s, c), sha)
            for s, hashes in records
            for c, sha in zip(CONDITIONS, hashes, strict=True)
        ]
        for i, task in enumerate(tasks, 1):
            task.result()
            if i % 40 == 0:
                print("Verified", i, flush=True)
    print("Verified total", len(tasks), flush=True)


if __name__ == "__main__":
    download()
