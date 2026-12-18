"""Regenerate the README raster from two identical synthetic high-distress inputs."""

from pathlib import Path

import numpy as np

from brain.circuits import ACTIONS, POPULATIONS
from brain.model import Brain


def draw():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="650" viewBox="0 0 1180 650">',
        '<rect width="1180" height="650" fill="#101b2a"/>',
        '<g font-family="Arial, sans-serif" fill="#eef6ff">',
    ]

    def label(x, y, text, size=17, color="#eef6ff"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{text}</text>'
        )

    label(32, 46, "One social cue, two circuits", 30)
    label(
        32,
        78,
        "Each mark is one spike. Each row is one neuron. Both circuits start with 85% energy and the same random seed.",
        17,
        "#b8cbdc",
    )
    groups = {k: v for k, v in POPULATIONS.items() if k != "action"} | ACTIONS
    colors = [
        "#a6bdde",
        "#63dac8",
        "#ffb56f",
        "#a6bdde",
        "#a6bdde",
        "#a6bdde",
        "#c2a8ff",
        "#ffce62",
        "#87cfff",
    ]
    for column, coupling in enumerate((0, 1)):
        x = 200 + column * 494
        result, trace = Brain(coupling=coupling).observe(1, record=True)
        label(x, 124, "Social coupling " + ("on" if coupling else "off"), 22)
        label(x + 420, 124, "Hz", 16, "#b8cbdc")
        for i, (name, group) in enumerate(groups.items()):
            y = 145 + group.start + i * 12
            height = group.stop - group.start
            mid = y + height / 2 + 5
            if column == 0:
                label(32, mid, name.replace("_", " ").capitalize(), 17, colors[i])
            svg.append(
                f'<rect x="{x}" y="{y}" width="400" height="{height}" fill="#1c2b41"/>'
            )
            times, rows = np.nonzero(trace["spikes"][:, group])
            path = "".join(f"M{t} {r}v1" for t, r in zip(times, rows))
            svg.append(
                f'<path transform="translate({x} {y})" stroke="{colors[i]}" d="{path}"/>'
            )
            label(x + 415, mid, f"{result['rates_hz'][name]:.1f}", 16, colors[i])
        for ms in range(0, 401, 100):
            label(
                x + ms - 4, 570, f"{ms}" + (" ms" if ms == 400 else ""), 15, "#b8cbdc"
            )
        label(
            x,
            618,
            "Decision   /   " + result["action"].replace("_", " "),
            22,
            "#f5ce85",
        )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    Path("experiments/spikes.svg").write_text(draw(), encoding="utf-8")
