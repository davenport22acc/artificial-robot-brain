"""Conductance-based soma, branched passive dendrites and ATP turnover."""

import numpy as np

from .cable import STEPS, advance, geometry, kinetics
from .compartments import CompartmentNeurons

POOL = 3.0  # assumed ATP + ADP pool in mM
TABLE = kinetics()


class ConductanceNeurons(CompartmentNeurons):
    """HH kinetics with a reduced metabolic model. One row per neuron."""

    trace_fields = (
        "v",
        "peak",
        "distal",
        "proximal",
        "release",
        "reserve",
        "atp",
        "adp",
        "glycolysis",
        "oxidation",
        "pump",
        "sodium",
        "potassium",
        "sodium_load",
        "m",
        "h",
        "n",
        "branches",
    )
    checkpoint_fields = (
        "v",
        "exc",
        "inh",
        "branches",
        "gates",
        "atp",
        "sodium_load",
        "oxygen",
        "glucose",
        "exc_queue",
        "inh_queue",
        "terminal_queue",
        "release",
        "peak",
        "sodium",
        "potassium",
        "glycolysis",
        "oxidation",
        "pump",
    )

    def __init__(self, inhibitory, rng):
        super().__init__(inhibitory, rng)
        count = len(inhibitory)
        self.axial, self.cap, self.soma_cap = geometry(inhibitory)
        self.branches = np.full((count, 9), -65.0)
        self.gates = TABLE[np.rint((self.v + 120) * 10).astype(int), :3].copy()
        self.atp = np.full(count, 2.7)
        self.sodium_load = np.zeros(count)
        self.oxygen = np.ones(count)
        self.glucose = np.ones(count)
        self.peak = self.v.copy()
        self.sodium = np.zeros(count)
        self.potassium = np.zeros(count)
        self.glycolysis = np.zeros(count)
        self.oxidation = np.zeros(count)
        self.pump = np.zeros(count)
        # 1 uA/cm² over 1 ms, converted to mM for a spherical soma.
        self.na_scale = 0.06 / (96.485 * np.where(inhibitory, 18.0, 22.0))
        self.refresh_state()

    def refresh_state(self):
        """Rebuild derived values and views after an intervention or restore."""
        self.reserve = self.atp / POOL
        self.adp = POOL - self.atp
        self.m, self.h, self.n = self.gates.T
        self.proximal = self.branches[:, 0]
        self.distal = self.branches[:, 1]

    def metabolism(self):
        # Substrate availability is normalized. ATP production is ADP limited.
        demand = (POOL - self.atp) / (0.25 + POOL - self.atp)
        self.glycolysis = 0.00045 * self.glucose * self.supply * demand
        self.oxidation = 0.0018 * self.glucose * self.oxygen * self.supply * demand
        available = self.atp + self.glycolysis + self.oxidation
        self.sodium_load += self.na_scale * np.maximum(self.sodium, 0)
        # Excess sodium only. Three Na+ removed per ATP spent.
        self.pump = np.minimum(
            0.0025
            * self.sodium_load
            / (0.20 + self.sodium_load)
            * available
            / (0.2 + available),
            np.minimum(self.sodium_load / 3, available),
        )
        self.sodium_load -= 3 * self.pump
        self.sodium_load.clip(0, None, out=self.sodium_load)
        self.atp = np.maximum(
            0.0, available - self.pump - 0.00012 - 0.0015 * self.release
        )
        self.refresh_state()

    def step(self, external, weights):
        fired = np.empty(len(self.v), dtype=np.bool_)
        advance(
            self.v,
            self.gates,
            self.branches,
            self.axial,
            self.cap,
            self.soma_cap,
            external,
            self.exc,
            self.inh,
            self.reserve,
            TABLE,
            fired,
            self.sodium,
            self.potassium,
            self.peak,
            STEPS,
        )
        self._axon(fired, weights)
        self.metabolism()
        return fired
