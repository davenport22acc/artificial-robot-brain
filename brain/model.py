"""Event-driven simulation. Time is measured in simulated milliseconds."""

import numpy as np

from .circuits import ACTIONS, INHIBITORY, MEMORY, POPULATIONS, N, connect
from .neurons import Neurons

COST = {"listen": 0.0, "offer_help": 0.04, "recharge": -0.15}


class Brain:
    def __init__(self, seed=7, coupling=1.0, energy=0.85):
        if not (0 <= coupling <= 1 and 0 <= energy <= 1):
            raise ValueError("coupling and energy must be in [0, 1]")
        self.rng = np.random.default_rng(seed)
        self.weights = connect(self.rng)
        social, affect = POPULATIONS["social"], POPULATIONS["affect"]
        self._social_affect = self.weights[social, affect].copy()
        self.coupling = 1.0
        self.cells = Neurons(INHIBITORY, self.rng)
        self.energy = energy
        self.ms = 0
        self.last_action = None
        self.eligibility = None
        self.rates = {}
        self.last_spikes = None
        self.window_start_ms = None
        if coupling != 1.0:
            self.set_coupling(coupling)

    def simulate(self, duration, distress=0.0, modulation=0.0, record=False):
        drive = np.full(N, 4.2)
        drive[POPULATIONS["body"]] = 1.0 + 20 * (1 - self.energy)
        drive[POPULATIONS["social"]] = 1.0 + 21 * distress
        drive[POPULATIONS["modulation"]] += 20 * modulation
        drive[ACTIONS["listen"]] += 8.5
        spikes = np.empty((duration, N), dtype=bool)
        trace = {}
        if record:
            trace = {
                k: np.empty((duration, N), dtype=np.float32)
                for k in ("v", "exc", "inh")
            }
            trace["ms"] = self.ms + np.arange(1, duration + 1)
            trace["spikes"] = spikes
        for t in range(duration):
            if record:
                trace["exc"][t] = self.cells.exc
                trace["inh"][t] = self.cells.inh
            spikes[t] = self.cells.step(drive + self.rng.normal(0, 2, N), self.weights)
            if record:
                trace["v"][t] = self.cells.v
        self.ms += duration
        self.rates = {
            k: round(float(spikes[:, group].mean() * 1000), 3)
            for k, group in (POPULATIONS | ACTIONS).items()
        }
        if record:
            trace["proxy"] = (trace["exc"] + trace["inh"])[:, ~INHIBITORY].mean(axis=1)
        return spikes, trace

    def set_coupling(self, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.floating)
        ):
            raise TypeError("coupling must be a number in [0, 1]")
        value = float(value)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("coupling must be in [0, 1]")
        social, affect = POPULATIONS["social"], POPULATIONS["affect"]
        self.weights[social, affect] = self._social_affect * value
        self.coupling = value

    def observe(self, distress, record=False):
        if not 0 <= distress <= 1:
            raise ValueError("distress must be in [0, 1]")
        spikes, trace = self.simulate(400, distress=distress, record=record)
        self.last_spikes = spikes
        self.window_start_ms = self.ms - spikes.shape[0] + 1
        choices = [a for a in ACTIONS if COST[a] <= self.energy]
        action = max(choices, key=self.rates.get)
        self.last_action = action
        self.energy = min(1.0, self.energy - COST[action])
        # Credit memory spikes that preceded the selected action's spikes.
        pre = np.zeros(len(MEMORY))
        target = ACTIONS[action]
        eligibility = np.zeros((len(MEMORY), target.stop - target.start))
        for row in spikes:
            eligibility *= 0.998
            if row[target].any():
                eligibility[:, row[target]] += pre[:, None]
            pre *= 0.95
            pre += row[MEMORY]
        self.eligibility = np.minimum(eligibility / 12, 1.0)
        return self.state(), trace

    def feedback(self, reward):
        if not -1 <= reward <= 1:
            raise ValueError("reward must be in [-1, 1]")
        if self.eligibility is None:
            raise ValueError("no pending decision")
        self.simulate(120, modulation=abs(reward))
        gate = min(self.rates["modulation"] / 50, 1)
        target = ACTIONS[self.last_action]
        previous = self.weights[MEMORY, target]
        delta = 0.45 * reward * gate * self.eligibility
        updated = np.where(previous > 0, np.clip(previous + delta, 0.1, 4), 0)
        self.weights[MEMORY, target] = updated
        self.eligibility = None
        return {"weight_change": float((updated - previous).sum()), "gate": gate}

    def trace(self, bin_ms=20):
        populations = {name: [group.start, group.stop] for name, group in POPULATIONS.items()}
        actions = {name: [group.start, group.stop] for name, group in ACTIONS.items()}
        inhibitory = [int(i) for i in np.flatnonzero(INHIBITORY)]
        empty = {
            "bin_ms": bin_ms,
            "duration_ms": 0,
            "window_start_ms": None,
            "populations": populations,
            "actions": actions,
            "inhibitory": inhibitory,
            "rates_hz": {name: [] for name in POPULATIONS | ACTIONS},
            "spikes": [],
            "coupling": self.coupling,
        }
        if self.last_spikes is None:
            return empty
        spikes = self.last_spikes
        duration = int(spikes.shape[0])
        usable = duration - duration % bin_ms
        n_bins = usable // bin_ms
        rates = {}
        for name, group in (POPULATIONS | ACTIONS).items():
            window = spikes[:usable, group]
            binned = window.reshape(n_bins, bin_ms, -1)
            rates[name] = [round(float(v) * 1000, 3) for v in binned.mean(axis=(1, 2))]
        times, neurons = np.nonzero(spikes)
        return {
            "bin_ms": bin_ms,
            "duration_ms": duration,
            "window_start_ms": int(self.window_start_ms),
            "populations": populations,
            "actions": actions,
            "inhibitory": inhibitory,
            "rates_hz": rates,
            "spikes": [[int(t), int(n)] for t, n in zip(times, neurons)],
            "coupling": self.coupling,
        }

    def state(self):
        return {
            "action": self.last_action,
            "energy": round(self.energy, 5),
            "simulated_ms": self.ms,
            "coupling": self.coupling,
            "rates_hz": self.rates,
            "feedback_pending": self.eligibility is not None,
        }
