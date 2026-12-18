"""Train an EEG input projection using frozen UBM Tiny, then personalize it."""

import argparse
import os
from pathlib import Path
from urllib.request import urlretrieve

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mne
import numpy as np
import torch
from universal_brain import load_encoder, load_processor

from .features import SECONDS, SITES, cyton, runs, spectrum
from .projection import REVISION, fit


class Encoder:
    def __init__(self, path):
        torch.set_num_threads(2)
        options = {"device": "eeg", "revision": REVISION if path == "tiny" else None}
        self.model = load_encoder(path, **options).eval()
        self.process = load_processor(path, **options)

    @torch.inference_mode()
    def features(self, uv, fs, site):
        n = len(uv) // (fs * SECONDS)
        raw = mne.io.RawArray(
            uv.reshape(1, -1) * 1e-6, mne.create_info([site], fs, "eeg"), verbose=False
        )
        raw.set_montage("colin27_1020")
        inputs = self.process(
            raw, starts=list(range(0, n * SECONDS, SECONDS)), duration=SECONDS
        )
        z = self.model(**inputs).mean(dim=1).cpu().numpy().astype(float)
        y = spectrum(uv[: n * fs * SECONDS].reshape(n, -1), fs)[0]
        if not np.isfinite(z).all() or not np.isfinite(y).all():
            raise ValueError("Invalid training features")
        return np.column_stack((z, y))


def public(encoder, site):
    root = Path("data/physio")
    root.mkdir(exist_ok=True, parents=True)
    partitions = [[], []]
    for subject in range(1, 13):
        for run in (1, 2):
            stem = f"S{subject:03}"
            path = root / f"{stem}R{run:02}.edf"
            if not path.exists():
                urlretrieve(
                    f"https://physionet.org/files/eegmmidb/1.0.0/{stem}/{path.name}",
                    path,
                )
            raw = mne.io.read_raw_edf(path, verbose=False)
            mne.datasets.eegbci.standardize(raw)
            uv = raw.get_data(picks=[site], units="uV")[0]
            partitions[subject > 9].append(
                encoder.features(uv, int(raw.info["sfreq"]), site)
            )
        print("Encoded public subject", subject, flush=True)
    return [np.concatenate(part) for part in partitions]


def personal(encoder, site, path):
    x, quality = cyton(path)
    column = SITES.index(site)
    segments = runs(quality[:, column])
    if not segments or max(map(len, segments)) < 24:
        raise ValueError(
            "Need at least 24 contiguous passing windows. Record a cleaner baseline."
        )
    # Split before any filtering or scaling. Leave two windows between partitions.
    selected = max(segments, key=len)
    cut = int(len(selected) * 0.75)
    print("Selected contiguous block", selected[0], len(selected), flush=True)
    return [
        encoder.features(-x[g, column].reshape(-1), 250, site)
        for g in (selected[:cut], selected[cut + 2 :])
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tiny")
    parser.add_argument("--site", choices=SITES, default="P7")
    parser.add_argument("--cyton", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = Path("data/training" if args.cyton else "data/public-v4")
    if args.cyton and args.out.resolve() in (
        Path("data/public-v3").resolve(),
        Path("data/public-v4").resolve(),
    ):
        parser.error("Choose a separate output directory for the legacy Cyton workflow")
    args.out.mkdir(exist_ok=True, parents=True)
    if (args.out / "personal.npz").exists() and args.cyton is None:
        parser.error(
            "Choose a fresh --out folder to avoid mixing personal and public runs"
        )
    encoder = Encoder(args.model)
    first = args.out / "public.npz"
    fit(*public(encoder, args.site), first, args.site)
    if args.cyton:
        fit(
            *personal(encoder, args.site, args.cyton),
            args.out / "personal.npz",
            args.site,
            first,
        )
