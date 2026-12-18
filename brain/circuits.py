"""Sparse projections. Each row is a presynaptic cell, each column a target."""

import numpy as np

POPULATIONS = {
    "body": slice(0, 40),
    "social": slice(40, 80),
    "affect": slice(80, 140),
    "regulation": slice(140, 170),
    "memory": slice(170, 220),
    "modulation": slice(220, 240),
    "action": slice(240, 300),
}
ACTIONS = {
    "listen": slice(240, 260),
    "offer_help": slice(260, 280),
    "recharge": slice(280, 300),
}
N = 300
INHIBITORY = np.arange(N) % 5 == 4
MEMORY = np.arange(170, 220)[~INHIBITORY[170:220]]
OUTPUT = POPULATIONS["action"]


def connect(rng):
    """Draw the circuit at coupling 1. Brain.set_coupling rescales social-to-affect."""
    w = np.zeros((N, N))

    def project(src, dst, strength, p=0.25):
        rows = np.arange(src.start, src.stop)
        rows = rows[INHIBITORY[rows] == (strength < 0)]
        block = rng.random((len(rows), dst.stop - dst.start)) < p
        w[rows, dst] = block * strength

    for group in POPULATIONS.values():
        project(group, group, 0.55)
        project(group, group, -1.6, 0.55)
    # Body and social use the same draw. Coupling only rescales the social block,
    # so switching it on and off compares one wiring rather than two random graphs.
    project(POPULATIONS["body"], POPULATIONS["affect"], 3.2, 0.5)
    project(POPULATIONS["social"], POPULATIONS["affect"], 3.2, 0.5)
    project(POPULATIONS["affect"], POPULATIONS["regulation"], 2.5, 0.45)
    project(POPULATIONS["regulation"], POPULATIONS["affect"], -2.4, 0.75)
    project(POPULATIONS["affect"], POPULATIONS["memory"], 2.2, 0.45)
    project(POPULATIONS["memory"], OUTPUT, 1.2, 0.5)
    project(POPULATIONS["affect"], ACTIONS["offer_help"], 2.8, 0.48)
    project(POPULATIONS["body"], ACTIONS["recharge"], 5.2, 0.6)
    for src in ACTIONS.values():
        for dst in ACTIONS.values():
            if src != dst:
                project(src, dst, -3.2, 0.9)
    np.fill_diagonal(w, 0)
    return w
