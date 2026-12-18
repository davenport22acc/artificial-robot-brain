"""Encode only the pinned public EEGMMIDB baseline recordings, eight sites together."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from .features import SECONDS, SITES, spectrum
from .projection import REVISION
from .train import Encoder, mne, np, torch

ROOT = Path("data/physio")
OUT = Path("data/public-adapter")
MANIFEST = Path(__file__).with_name("physionet.sha256")
MODEL_HASHES = {
    "config.json": "9536e5d5d472cd0af1983162c87916c95147444831162b947540f628f3e7abfa",
    "model.safetensors": "742cbbc2204b4439769296f3aa5e1081d295b8fcfd74ca369e690f3f6d9f100b",
}


def verified_edf(subject, run, hashes):
    stem = f"S{subject:03}"
    name = f"{stem}R{run:02}.edf"
    path = ROOT / name
    if not path.exists():
        url = f"https://physionet.org/files/eegmmidb/1.0.0/{stem}/{name}"
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != hashes[name]:
            raise ValueError(f"Unexpected download for {name}")
        path.write_bytes(payload)
    if (
        path.is_symlink()
        or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]
    ):
        raise ValueError(f"Public recording hash mismatch: {name}")
    return path


@torch.inference_mode()
def encode(encoder, path, verify_order):
    raw = mne.io.read_raw_edf(path, verbose=False)
    mne.datasets.eegbci.standardize(raw)
    raw.pick(list(SITES)).set_montage("colin27_1020")
    if raw.ch_names != list(SITES) or raw.info["sfreq"] != 160:
        raise ValueError("Unexpected montage or sample rate")
    n = raw.n_times // (160 * SECONDS)
    if n != 7:
        raise ValueError("Expected seven full windows per baseline")
    inputs = encoder.process(
        raw, starts=list(range(0, n * SECONDS, SECONDS)), duration=SECONDS
    )
    z = encoder.model(**inputs)
    if tuple(z.shape) != (n, 128, 192):
        raise ValueError("Unexpected UBM token layout")
    tokens = z.reshape(n, 8, 16, 192)
    if verify_order:
        # Reordering signals and positions together must reorder the same tokens.
        reverse = {k: v[:1].flip(1) for k, v in inputs.items()}
        reference = encoder.model(**reverse).reshape(1, 8, 16, 192).flip(1)
        torch.testing.assert_close(tokens[:1], reference, rtol=0.005, atol=0.001)
    uv = (
        raw.get_data(units="uV")[:, : n * 160 * SECONDS]
        .reshape(8, n, -1)
        .transpose(1, 0, 2)
    )
    bands = spectrum(uv, 160)[0]
    return tokens.mean(dim=2).cpu().numpy(), bands


def extract(local):
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {
        name: digest
        for digest, name in map(str.split, MANIFEST.read_text().splitlines())
    }
    if local:
        for name, digest in MODEL_HASHES.items():
            if (
                hashlib.sha256((Path("data/tiny") / name).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError(f"Unexpected UBM checkpoint: {name}")
    encoder = Encoder("data/tiny" if local else "tiny")
    zs, ys, ids = [], [], []
    for subject in range(1, 13):
        for run in (1, 2):
            path = verified_edf(subject, run, hashes)
            z, y = encode(encoder, path, not zs)
            zs.append(z)
            ys.append(y)
            ids.extend((subject, run, i * SECONDS) for i in range(len(z)))
        print("Verified and encoded public participant", subject, flush=True)
    np.savez_compressed(
        OUT / "windows.npz",
        z=np.concatenate(zs),
        target=np.concatenate(ys),
        index=np.array(ids),
        sites=SITES,
        source="physionet-eegmmidb-1.0.0",
        revision=REVISION,
    )
    print("Saved", len(ids), "public windows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Verify and use data/tiny")
    extract(parser.parse_args().local)
