"""One electrode, 8 s, non-overlapping windows. Values in microvolts."""

import numpy as np

SITES = ("Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2")
SECONDS = 8


def spectrum(x, fs):
    x = x - x.mean(axis=-1, keepdims=True)
    taper = np.hanning(x.shape[-1])
    power = abs(np.fft.rfft(x * taper)) ** 2 * 2 / (len(taper) * np.sum(taper**2))
    freq = np.fft.rfftfreq(len(taper), 1 / fs)

    def band(lo, hi):
        return power[..., (freq >= lo) & (freq < hi)].sum(axis=-1)

    broad = band(1, 40)
    fractions = np.stack([band(4, 8), band(8, 13), band(13, 30)], axis=-1)
    return (
        fractions / np.maximum(band(4, 30)[..., None], 1e-12),
        np.sqrt(broad),
        band(49, 51) / np.maximum(broad, 1e-12),
    )


def cyton(path):
    with open(path, encoding="utf-8-sig") as file:
        header = [file.readline().strip() for _ in range(5)]
        if (
            "250 Hz" not in header[2]
            or "= 8" not in header[1]
            or "Cyton" not in header[3]
        ):
            raise ValueError("Expected 8-channel Cyton GUI text at 250 Hz")
        if [x.strip() for x in header[4].split(",")[1:9]] != [
            f"EXG Channel {i}" for i in range(8)
        ]:
            raise ValueError("Unexpected channel columns")
        data = np.loadtxt(file, delimiter=",", usecols=range(9), ndmin=2)
    n = 250 * SECONDS
    windows = data[: len(data) // n * n].reshape(-1, n, 9)
    continuous = (np.diff(windows[:, :, 0], axis=1) % 256 == 1).all(axis=1)
    x = windows[:, :, 1:].transpose(0, 2, 1)
    # Screen channels separately to keep peak memory low on a laptop.
    good = []
    for channel in x.transpose(1, 0, 2):
        _, rms, line = spectrum(channel, 250)
        good.append(
            continuous
            & (abs(channel).max(1) < 140625)
            & (np.ptp(channel, axis=1) < 600)
            & (rms > 1)
            & (rms < 40)
            & (line < 4)
        )
    return x, np.stack(good, axis=1)


def runs(mask):
    indexes = np.flatnonzero(mask)
    return [
        g
        for g in np.split(indexes, np.flatnonzero(np.diff(indexes) > 1) + 1)
        if len(g) >= 6
    ]
