"""Reproduce the README's controlled single-cell figure without external data."""

from pathlib import Path

import numpy as np

from brain.compartments import CompartmentNeurons


def probe(supply):
    cells = CompartmentNeurons(
        np.array([False, True, False, False]), np.random.default_rng(42)
    )
    weights = np.zeros((4, 4))
    weights[0, 3], weights[1, 3] = 9, -12
    data = np.zeros((5000, 6))
    for t, row in enumerate(data):
        cells.supply = supply if t < 3000 else 1.0
        drive = (
            np.array([40.0, 28.0 if t % 100 > 60 else 0.0, 0.0, 23.0])
            if t < 3000
            else np.zeros(4)
        )
        spike = cells.step(drive, weights)[3]
        row[:] = (
            cells.distal[3],
            cells.proximal[3],
            cells.v[3],
            spike,
            cells.release[3],
            cells.reserve[3],
        )
    return data.T


def figure():
    distal, proximal, soma, spikes, release, reserve = probe(0.1)
    reference = probe(1.0)[-1]
    fired = np.flatnonzero(spikes[:100])
    delivered = np.flatnonzero(release[:99]) + 1
    print("Soma", fired, "terminal", delivered)
    print("Spikes per 500 ms", spikes.reshape(10, -1).sum(axis=1))
    print("Reserve at 3 and 5 s", reserve[[2999, 4999]], reference[[2999, 4999]])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="660" viewBox="0 0 1060 660">',
        "<title>Simulation of dendrites, spikes, axon arrivals and per-cell energy</title>",
        '<rect width="1060" height="660" fill="#101c2a"/>',
        '<g font-family="Arial, sans-serif">',
    ]
    muted, teal, amber, blue = "#b5c6db", "#58dbc2", "#ffb65c", "#9abaff"

    def label(x, y, message, size=17, colour=muted):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{colour}">{message}</text>'
        )

    def line(x1, y1, x2, y2, colour="#31445e", width=1):
        svg.append(
            f'<path d="M{x1} {y1}L{x2} {y2}" stroke="{colour}" stroke-width="{width}"/>'
        )

    def curve(values, bottom, scale, colour):
        path = " ".join(
            f"{180 + i * 820 / len(values):.1f},{bottom - scale * y:.1f}"
            for i, y in enumerate(values)
        )
        svg.append(
            f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2.4"/>'
        )

    label(32, 44, "One neuron under sustained input", 29, "#ffffff")
    label(
        32,
        77,
        "First 100 ms    /    Branch and soma voltages share a scale. Spike marks show threshold crossings.",
    )
    for i in range(6):
        x = 180 + i * 164
        line(x, 102, x, 354)
        label(x - 7, 377, str(20 * i) + (" ms" if i == 5 else ""), 15)
        line(x, 460, x, 601)
        label(x - 6, 628, str(i) + (" s" if i == 5 else ""), 15)
    for y in (165, 250, 299, 337):
        line(180, y, 1000, y)
    label(32, 140, "Distal", 18, teal)
    label(32, 166, "Proximal", 18, blue)
    label(32, 253, "Soma", 18, muted)
    label(32, 304, "Spike", 18, amber)
    label(32, 342, "Axon arrival", 18, teal)
    for level in (165, 250):
        label(115, level + 4, "−65 mV", 14)
    for values, level, col in [
        (distal, 165, teal),
        (proximal, 165, blue),
        (soma, 250, muted),
    ]:
        curve(values[:100] + 65, level, 0.84, col)
    for t in fired:
        line(180 + t * 8.2, 288, 180 + t * 8.2, 310, amber, 4)
    for t in delivered:
        line(180 + t * 8.2, 326, 180 + t * 8.2, 348, teal, 4)
    label(32, 428, "Energy reserve over 5 seconds", 24, "#ffffff")
    label(32, 469, "Full supply", 17, blue)
    label(32, 498, "Low supply", 17, amber)
    label(32, 524, "until 3 s", 16, amber)
    label(137, 466, "1.0", 15)
    label(137, 605, "0.0", 15)
    line(180, 460, 1000, 460)
    line(180, 600, 1000, 600)
    line(672, 448, 672, 600, muted)
    label(689, 442, "Rest and full supply", 16)
    curve(reference[::20], 600, 140, blue)
    curve(reserve[::20], 600, 140, amber)
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    Path("experiments/cell.svg").write_bytes(figure().encode())
