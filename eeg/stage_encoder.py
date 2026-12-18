"""Long-lived offline encoder subprocess in the EEG environment. Only array data on stdout."""

import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        from .features import SITES
        from .public_windows import MODEL_HASHES
        from .train import Encoder, mne, np, torch

        for name, digest in MODEL_HASHES.items():
            if (
                hashlib.sha256((Path("data/tiny") / name).read_bytes()).hexdigest()
                != digest
            ):
                raise ValueError("Check local UBM Tiny files")
        encoder = Encoder("data/tiny")
        print("ready", file=out, flush=True)
        with torch.inference_mode():
            for line in sys.stdin:
                x = np.asarray(json.loads(line), dtype=float)
                if x.shape != (7, 2000) or not np.isfinite(x).all():
                    raise ValueError("Expected seven EEG channels")
                x = -x
                padded = np.pad(
                    x - x.mean(axis=1, keepdims=True),
                    ((0, 0), (4250, 4250)),
                    mode="reflect",
                )
                block = mne.io.RawArray(
                    padded * 1e-6,
                    mne.create_info(list(SITES[1:]), 250, "eeg"),
                    verbose=False,
                )
                block.set_montage("colin27_1020")
                z = encoder.model(**encoder.process(block, starts=[17], duration=8))
                if tuple(z.shape) != (1, 112, 192) or not torch.isfinite(z).all():
                    raise ValueError("Invalid UBM result")
                tokens = z.reshape(7, 16, 192)[-4:].cpu().numpy()
                print(
                    json.dumps(tokens.tolist(), allow_nan=False), file=out, flush=True
                )


if __name__ == "__main__":
    main()
