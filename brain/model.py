"""Event-driven simulation. Time is measured in simulated milliseconds."""

import numpy as np

from .circuits import ACTIONS, INHIBITORY, MEMORY, POPULATIONS, N, connect
from .neurons import Neurons

COST = {"listen": 0.0, "offer_help": 0.04, "recharge": -0.15}


class SpikingCore:
    def __init__(self, seed=7, coupling=1.0, energy=0.85, *, cell_type=Neurons):
        if not (0 <= coupling <= 1 and 0 <= energy <= 1):
            raise ValueError("coupling and energy must be in [0, 1]")
        self.rng = np.random.default_rng(seed)
        self.weights = connect(self.rng, coupling)
        self.cells = cell_type(INHIBITORY, self.rng)
        self.energy = energy
        self.ms = 0
        self.last_action = None
        self.eligibility = None
        self.rates = {}
        self.last_window = None

    def drive(self, distress, modulation):
        drive = np.full(N, 4.2)
        drive[POPULATIONS["body"]] = 1.0 + 20 * (1 - self.energy)
        drive[POPULATIONS["social"]] = 1.0 + 21 * distress
        drive[POPULATIONS["modulation"]] += 20 * modulation
        return drive

    def simulate(
        self, duration, distress=0.0, modulation=0.0, record=False, *, stimulus=None
    ):
        if duration < 1 or not 0 <= distress <= 1 or not 0 <= modulation <= 1:
            raise ValueError("Invalid simulation window or input")
        if stimulus is not None and (
            stimulus.shape != (duration, N) or not np.isfinite(stimulus).all()
        ):
            raise ValueError(
                "Expected finite per-tick stimulus currents for each neuron"
            )
        drive = self.drive(distress, modulation)
        spikes = np.empty((duration, N), dtype=bool)
        trace = {}
        # Terminal events at the end of each step drive presynaptic learning.
        self.memory_events = np.empty((duration, len(MEMORY)))
        proxy_only = record == "proxy"
        if proxy_only:
            trace["proxy"] = np.empty(duration, dtype=np.float32)
        elif record:
            trace = {
                k: np.empty((duration, *getattr(self.cells, k).shape), dtype=np.float32)
                for k in ("exc", "inh", *self.cells.trace_fields)
            }
            trace["ms"] = self.ms + np.arange(1, duration + 1)
            trace["spikes"] = spikes
        for t in range(duration):
            if proxy_only:
                trace["proxy"][t] = (
                    self.cells.exc.astype(np.float32)
                    + self.cells.inh.astype(np.float32)
                )[~INHIBITORY].mean()
            elif record:
                trace["exc"][t] = self.cells.exc
                trace["inh"][t] = self.cells.inh
            current = drive + self.rng.normal(0, 2, N)
            if stimulus is not None:
                current += stimulus[t]
            spikes[t] = self.cells.step(current, self.weights)
            self.memory_events[t] = getattr(self.cells, "release", spikes[t])[MEMORY]
            if record and not proxy_only:
                for key in self.cells.trace_fields:
                    trace[key][t] = getattr(self.cells, key)
        self.ms += duration
        self.last_window = (self.ms - duration, spikes)
        self.rates = {
            k: round(float(spikes[:, group].mean() * 1000), 3)
            for k, group in (POPULATIONS | ACTIONS).items()
        }
        if record and not proxy_only:
            trace["proxy"] = (trace["exc"] + trace["inh"])[:, ~INHIBITORY].mean(axis=1)
        return spikes, trace

    def mark(self, spikes, action):
        # Credit memory spikes that preceded the selected action's spikes.
        pre = np.zeros(len(MEMORY))
        target = ACTIONS[action]
        eligibility = np.zeros((len(MEMORY), target.stop - target.start))
        for row, arrivals in zip(spikes, self.memory_events, strict=True):
            eligibility *= 0.998
            if row[target].any():
                eligibility[:, row[target]] += pre[:, None]
            pre *= 0.95
            pre += arrivals
        self.eligibility = np.minimum(eligibility / 12, 1.0)

    def reinforce(self, reward, gain=0.45):
        gate = min(self.rates["modulation"] / 50, 1)
        target = ACTIONS[self.last_action]
        previous = self.weights[MEMORY, target]
        delta = gain * reward * gate * self.eligibility
        updated = np.where(previous > 0, np.clip(previous + delta, 0.1, 4), 0)
        self.weights[MEMORY, target] = updated
        self.eligibility = None
        return {"weight_change": float((updated - previous).sum()), "gate": gate}

    def state(self):
        return {
            "action": self.last_action,
            "energy": round(self.energy, 5),
            "simulated_ms": self.ms,
            "rates_hz": self.rates,
            "feedback_pending": self.eligibility is not None,
        }


class Brain(SpikingCore):
    """Original explicit-feedback baseline."""

    def drive(self, distress, modulation):
        drive = super().drive(distress, modulation)
        drive[ACTIONS["listen"]] += 8.5
        return drive

    def observe(self, distress, record=False):
        if not 0 <= distress <= 1:
            raise ValueError("distress must be in [0, 1]")
        spikes, trace = self.simulate(400, distress=distress, record=record)
        choices = [a for a in ACTIONS if COST[a] <= self.energy]
        action = max(choices, key=self.rates.get)
        self.last_action = action
        self.energy = min(1.0, self.energy - COST[action])
        self.mark(spikes, action)
        return self.state(), trace

    def feedback(self, reward):
        if not -1 <= reward <= 1:
            raise ValueError("reward must be in [-1, 1]")
        if self.eligibility is None:
            raise ValueError("no pending decision")
        self.simulate(120, modulation=abs(reward))
        return self.reinforce(reward)
