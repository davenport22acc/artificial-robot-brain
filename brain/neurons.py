"""Izhikevich cells, current-based synapses and one millisecond axonal delay."""

import numpy as np


class Neurons:
    checkpoint_fields = ("v", "u", "exc", "inh")
    trace_fields = ("v",)

    def __init__(self, inhibitory, rng):
        self.inhibitory = inhibitory
        self.exc_decay = 0.82
        self.inh_decay = 0.88
        n = len(inhibitory)
        self.a = np.where(inhibitory, 0.1, 0.02)
        self.d = np.where(inhibitory, 2.0, 8.0)
        self.v = rng.uniform(-70, -60, n)
        self.u = 0.2 * self.v
        self.exc = np.zeros(n)
        self.inh = np.zeros(n)

    def soma(self, current, blocked=None):
        v, u = self.v, self.u
        # Two half steps for voltage followed by one recovery update.
        for _ in range(2):
            v += 0.5 * ((0.04 * v + 5) * v + 140 - u + current)
        if blocked is not None:
            v[blocked] = -65
        u += self.a * (0.2 * v - u)
        fired = v >= 30
        v[fired] = -65
        u[fired] += self.d[fired]
        return fired

    def step(self, external, weights):
        fired = self.soma(external + self.exc + self.inh)
        self.exc *= self.exc_decay
        self.inh *= self.inh_decay
        if fired.any():
            self.exc += weights[fired & ~self.inhibitory].sum(axis=0)
            self.inh += weights[fired & self.inhibitory].sum(axis=0)
        return fired
