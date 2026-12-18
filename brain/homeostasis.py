"""Adaptive circuits. Symmetric action banks and within-episode drive reduction."""

from uuid import uuid4

import numpy as np

from .biophysics import ConductanceNeurons
from .circuits import ACTIONS, MEMORY, OUTPUT, POPULATIONS, balance_actions
from .compartments import CompartmentNeurons
from .model import COST, SpikingCore
from .neurons import Neurons

SOCIAL = POPULATIONS["social"]
AFFECT = POPULATIONS["affect"]
FATIGUE = {"listen": 0.005, "offer_help": 0.04, "recharge": -0.10}


class AdaptiveBrain(SpikingCore):
    def __init__(
        self,
        seed=7,
        coupling=0.65,
        energy=0.85,
        fatigue=0.1,
        plastic=True,
        *,
        version=4,
    ):
        cell_types = {2: Neurons, 3: CompartmentNeurons, 4: ConductanceNeurons}
        if version not in cell_types:
            raise ValueError("Select adaptive circuit version 2, 3 or 4")
        self.version = version
        super().__init__(seed, 1, energy, cell_type=cell_types[version])
        if not 0 <= fatigue <= 1:
            raise ValueError("Invalid fatigue")
        self.fatigue = fatigue
        self.plastic = plastic
        balance_actions(self.weights)
        self.social_edges = self.weights[SOCIAL, AFFECT].copy()
        self.pending = None
        self.history = []
        self.set_coupling(coupling)

    def set_coupling(self, value):
        if self.pending is not None or not 0 <= value <= 1:
            raise ValueError("Change coupling between decisions, within [0, 1]")
        self.coupling = float(value)
        self.weights[SOCIAL, AFFECT] = self.social_edges * value

    def drive(self, distress, modulation):
        if self.version >= 3:
            self.cells.supply = self.energy
        drive = super().drive(distress, modulation)
        drive[20:40] = 1 + 20 * self.fatigue
        # Opponent sensory coding. Both contexts project to all three action banks.
        context = 16 * (2 * distress - 1)
        drive[170:195] += context
        drive[195:220] -= context
        return drive

    def error(self, distress):
        return (1 - self.energy) ** 2 + self.fatigue**2 + self.coupling * distress**2

    def idle(self, ms):
        if ms <= 0:
            raise ValueError("Idle duration must be positive")
        # No new rating while waiting. Hold the most recent cue until remeasurement.
        cue = self.pending["before"] if self.pending else 0
        self.simulate(ms, distress=cue)
        self.energy = max(0, self.energy - ms * 0.000001)
        self.fatigue = max(0, self.fatigue - ms * 0.000002)

    def observe(self, distress, record=False, *, stimulus=None):
        if self.pending:
            raise ValueError("Remeasure or skip the pending decision first")
        if not 0 <= distress <= 1:
            raise ValueError("Distress must be in [0, 1]")
        # Gate transmission and later credit with the same cue. Every action receives
        # the same presynaptic gain, so the gate cannot specify which action wins.
        release = np.repeat([distress**2, (1 - distress) ** 2], len(MEMORY) // 2)[
            :, None
        ]
        stored = self.weights[MEMORY, OUTPUT]
        try:
            self.weights[MEMORY, OUTPUT] = stored * release
            spikes, trace = self.simulate(
                400, distress=distress, record=record, stimulus=stimulus
            )
        finally:
            self.weights[MEMORY, OUTPUT] = stored
        choices = [name for name in ACTIONS if COST[name] <= self.energy]
        rates = np.array([self.rates[name] for name in choices])
        # Gumbel exploration corresponds to softmax sampling with temperature 2 Hz.
        action = choices[int((rates + self.rng.gumbel(0, 2, len(rates))).argmax())]
        self.last_action = action
        self.mark(spikes, action)
        self.eligibility *= release
        self.pending = {
            "decision_id": uuid4().hex,
            "action": action,
            "ms": self.ms,
            "before": distress,
            "error_before": self.error(distress),
            "coupling": self.coupling,
            "energy_before": self.energy,
            "fatigue_before": self.fatigue,
            "rates": self.rates,
        }
        self.energy = min(1.0, self.energy - COST[action])
        self.fatigue = min(1.0, max(0.0, self.fatigue + FATIGUE[action]))
        return self.state(), trace

    def outcome(self, decision_id, after):
        event = self.pending
        if not event or event["decision_id"] != decision_id:
            raise ValueError("No matching pending decision")
        if after is not None and not 0 <= after <= 1:
            raise ValueError("Expected measured distress in [0, 1] or None")
        delay = self.ms - event["ms"]
        result = {"weight_change": 0.0, "gate": 0.0}
        error = reward = None
        coupling = self.coupling
        if after is not None:
            error = self.error(after)
            reward = event["error_before"] - error
            self.simulate(120, distress=after, modulation=min(abs(reward) * 2, 1.0))
            if self.plastic:
                self.eligibility *= np.exp(-delay / 30000)
                result = self.reinforce(reward, gain=1.2)
                if coupling > 0:
                    # Online least-squares gain from normalized social and affective firing.
                    x = min(event["rates"]["social"] / 50, 1.0)
                    y = min(event["rates"]["affect"] / 40, 1.0)
                    coupling = float(
                        np.clip(coupling + 0.04 * x * (y - coupling * x), 0.05, 1)
                    )
        self.eligibility = None
        self.pending = None
        self.set_coupling(coupling)
        event.update(
            result,
            after=after,
            error_after=error,
            reward=reward,
            delay_ms=delay,
            coupling_after=coupling,
            energy_after=self.energy,
            fatigue_after=self.fatigue,
        )
        self.history = (self.history + [event])[-256:]
        return event.copy()

    def state(self):
        return {
            **super().state(),
            "version": self.version,
            "metabolism": {
                "mean_reserve": float(self.cells.reserve.mean()),
                **(
                    {
                        "mean_atp_mM": float(self.cells.atp.mean()),
                        "mean_production_mM_ms": float(
                            (self.cells.glycolysis + self.cells.oxidation).mean()
                        ),
                        "mean_pump_mM_ms": float(self.cells.pump.mean()),
                    }
                    if self.version == 4
                    else {}
                ),
                "min_reserve": float(self.cells.reserve.min()),
                "depleted_cells": int((self.cells.reserve < 0.05).sum()),
            }
            if self.version >= 3
            else None,
            "fatigue": self.fatigue,
            "coupling": self.coupling,
            "decision_id": self.pending["decision_id"] if self.pending else None,
            "episodes": len(self.history),
        }
