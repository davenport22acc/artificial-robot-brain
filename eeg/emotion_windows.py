"""Verify the public source and extract equal-duration UBM features for all conditions."""

import argparse
import hashlib

from .emotion_data import (
    COLUMNS,
    COMMIT,
    CONDITIONS,
    FS,
    OUT,
    SITES,
    download,
    filename,
    tree,
    verified,
)
from .projection import REVISION
from .public_windows import MODEL_HASHES
from .train import Encoder, mne, np, torch


@torch.inference_mode()
def encode(encoder, signal):
    # Keep exactly the same interval for every clip. Ignore length, file names and metadata.
    uv = signal[2 * FS : 26 * FS, COLUMNS].T.copy()
    if (
        uv.shape != (8, 24 * FS)
        or not np.isfinite(uv).all()
        or np.any(uv.std(1) < 1e-6)
    ):
        raise ValueError("Bad public EEG interval")
    uv -= uv.mean(axis=1, keepdims=True)
    # UBM uses a 33 s FIR. Reflect 17 s on either side for filter context only.
    padded = np.pad(uv, ((0, 0), (17 * FS, 17 * FS)), mode="reflect")
    raw = mne.io.RawArray(
        padded * 1e-6, mne.create_info(list(SITES), FS, "eeg"), verbose=False
    )
    raw.set_montage("colin27_1020")
    inputs = encoder.process(raw, starts=[17, 25, 33], duration=8)
    z = encoder.model(**inputs)
    if tuple(z.shape) != (3, 128, 192) or not torch.isfinite(z).all():
        raise ValueError("Unexpected UBM token data")
    tokens = z.reshape(3, 8, 16, 192).transpose(0, 1).reshape(8, 48, 192)
    return tokens.cpu().numpy(), np.log(uv.std(axis=1))


def extract(local):
    download()
    if local:
        for name, digest in MODEL_HASHES.items():
            if (
                hashlib.sha256((OUT.parent / "tiny" / name).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError("Unexpected local UBM model")
    encoder = Encoder("data/tiny" if local else "tiny")
    people, features, amplitudes = [], [], []
    for person, hashes in tree():
        paths = [
            verified(filename(person, c), sha)
            for c, sha in zip(CONDITIONS, hashes, strict=True)
        ]
        # Exclude an entire participant if any trial is too short. The release
        # has two distinct sample-count groups despite a single documented rate.
        if min(len(p.read_bytes().splitlines()) for p in paths) < 26 * FS:
            continue
        trials = [encode(encoder, np.loadtxt(path)) for path in paths]
        features.append([z for z, _ in trials])
        amplitudes.append([a for _, a in trials])
        people.append(person)
        if len(people) % 10 == 0:
            print("Encoded complete quartets", len(people), flush=True)
    np.savez(
        OUT / "features.npz",
        sites=SITES,
        conditions=CONDITIONS,
        source=COMMIT,
        revision=REVISION,
        people=people,
        z=features,
        amplitude=amplitudes,
    )
    print("Saved complete quartets", len(people), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    extract(parser.parse_args().local)
