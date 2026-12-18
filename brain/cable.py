"""Geometry and voltage-gated currents for the fourth cell model."""

import numpy as np
from numba import njit

# Three asymmetric Y branches. Length and diameter in micrometers.
PARENT = np.array([-1, 0, 0, -1, 3, 3, -1, 6, 6])
LENGTH = np.array([150.0, 165.0, 125.0, 95.0, 115.0, 105.0, 110.0, 130.0, 90.0])
DIAMETER = np.array([2.6, 1.3, 1.1, 1.7, 1.0, 0.85, 1.6, 0.9, 0.8])
STEPS = 20
DT = 1.0 / STEPS


def geometry(inhibitory):
    """Axial nS and pF. Compact interneurons have shorter, thinner cables."""
    length = LENGTH * np.where(inhibitory, 0.8, 1.0)[:, None]
    diameter = DIAMETER * np.where(inhibitory, 0.85, 1.0)[:, None]
    soma = np.where(inhibitory, 18.0, 22.0)
    # Half-cylinder axial resistance in megohms at 150 ohm cm.
    half = 0.02 * 150 * length / (np.pi * diameter**2)
    parent_half = np.where(PARENT < 0, 0.0, half[:, PARENT])
    axial = 1000 / (half + parent_half)
    cap = 0.01 * np.pi * diameter * length
    soma_cap = 0.01 * np.pi * soma**2
    return axial, cap, soma_cap


def kinetics(dt=DT):
    """Gate steady states and exact relaxation fractions for fixed voltage."""
    v = np.arange(-1200, 1001) / 10.0

    def trap(x):
        # x/(1-exp(-x)) at the removable singularity.
        return np.divide(x, -np.expm1(-x), out=np.ones_like(x), where=x != 0)

    a = np.stack(
        (trap((v + 40) / 10), 0.07 * np.exp(-(v + 65) / 20), 0.1 * trap((v + 55) / 10))
    )
    b = np.stack(
        (
            4 * np.exp(-(v + 65) / 18),
            1 / (1 + np.exp(-(v + 35) / 10)),
            0.125 * np.exp(-(v + 65) / 80),
        )
    )
    return np.ascontiguousarray(np.vstack((a / (a + b), -np.expm1(-dt * (a + b)))).T)


@njit(cache=True)
def advance(
    voltage,
    gates,
    branches,
    axial,
    cap,
    soma_cap,
    external,
    exc,
    inh,
    reserve,
    table,
    spikes,
    sodium,
    potassium,
    peak,
    steps,
):
    """Integrate one network tick. Gates use a 0.1 mV lookup grid."""
    dt = 1.0 / steps
    currents = np.empty(9)
    for i in range(len(voltage)):
        v = voltage[i]
        m, h, n = gates[i, 0], gates[i, 1], gates[i, 2]
        dend = branches[i]
        fired = False
        na_sum = 0.0
        k_sum = 0.0
        high = v
        # Conductance in nS divided among six terminal tips and three stems.
        ge = 0.16 * exc[i]
        gi = -0.9 * inh[i]
        katp = 1.5 * max(0.0, 1.0 - reserve[i] / 0.7) ** 2
        for _ in range(steps):
            # Axial current leaving a child enters its parent unchanged.
            coupling = 0.0
            for j in range(9):
                parent = PARENT[j]
                u = dend[j]
                flux = axial[i, j] * ((v if parent < 0 else dend[parent]) - u)
                if parent < 0:
                    coupling -= flux
                    syn = gi * (-78 - u)
                else:
                    currents[parent] -= flux
                    syn = ge * (0 - u)
                currents[j] = flux + syn
            for j in range(9):
                u = dend[j]
                # Treat the local synaptic conductance implicitly at high input.
                gs = gi if PARENT[j] < 0 else ge
                dend[j] = u + dt * (currents[j] + 0.08 * cap[i, j] * (-65 - u)) / (
                    cap[i, j] + dt * gs
                )

            row = table[min(2200, max(0, int(v * 10 + 1200.5)))]
            m += (row[0] - m) * row[3]
            h += (row[1] - h) * row[4]
            n += (row[2] - n) * row[5]
            gna = 120 * m * m * m * h
            gk = 36 * n**4 + katp
            old = v
            # Semi-implicit voltage update, capacitance 1 uF/cm².
            v = (
                v
                + dt
                * (
                    external[i]
                    + coupling / soma_cap[i]
                    + 50 * gna
                    - 77 * gk
                    - 0.3 * 54.387
                )
            ) / (1 + dt * (gna + gk + 0.3))
            na_sum += gna * (50 - v) * dt
            k_sum += gk * (v + 77) * dt
            high = max(high, v)
            if old < 0 and v >= 0:
                fired = True
        voltage[i] = v
        gates[i, 0], gates[i, 1], gates[i, 2] = m, h, n
        spikes[i] = fired
        sodium[i] = na_sum
        potassium[i] = k_sum
        peak[i] = high
