"""Reduced compartment model with per-cell energy and delayed transmission."""

import numpy as np

from .neurons import Neurons

MAX_DELAY = 4


class CompartmentNeurons(Neurons):
    """Two leaky dendrites coupled to an adapting soma and a delayed axon.

    Voltages use the soma model's scale. Reserves and synaptic costs are
    dimensionless engineering parameters, not measured ATP concentrations.
    """

    trace_fields = ("v", "distal", "proximal", "reserve", "release")
    checkpoint_fields = Neurons.checkpoint_fields + (
        "distal",
        "proximal",
        "reserve",
        "refractory",
        "release",
        "exc_queue",
        "inh_queue",
        "terminal_queue",
    )

    def __init__(self, inhibitory, rng):
        super().__init__(inhibitory, rng)
        n = len(inhibitory)
        self.distal = np.full(n, -65.0)
        self.proximal = np.full(n, -65.0)
        self.reserve = np.ones(n)
        self.supply = 1.0
        self.refractory = np.zeros(n, dtype=np.int16)
        # Repeated delay pattern keeps equivalent action banks symmetric.
        self.delay = 1 + np.arange(n) % MAX_DELAY
        self.exc_queue = np.zeros((MAX_DELAY, n))
        self.inh_queue = np.zeros_like(self.exc_queue)
        self.terminal_queue = np.zeros_like(self.exc_queue)
        self.release = np.zeros(n)

    def _axon(self, fired, weights):
        # Snapshot synaptic efficacy when a spike leaves the soma. Training or
        # context changes during transit must not rewrite spikes already sent.
        for j in np.flatnonzero(fired):
            slot = self.delay[j] - 1
            strength = min(1.0, self.reserve[j] / 0.45)
            self.terminal_queue[slot, j] = strength
            queue = self.inh_queue if self.inhibitory[j] else self.exc_queue
            queue[slot] += weights[j] * strength
        self.release[:] = self.terminal_queue[0]
        self.exc *= self.exc_decay
        self.inh *= self.inh_decay
        self.exc += self.exc_queue[0]
        self.inh += self.inh_queue[0]
        for queue in (self.terminal_queue, self.exc_queue, self.inh_queue):
            queue[:-1] = queue[1:]
            queue[-1].fill(0.0)

    def step(self, external, weights):
        # Coupling is evaluated at the start of the millisecond in both directions.
        outward_e = 0.12 * (self.distal - self.v)
        outward_i = 0.12 * (self.proximal - self.v)
        self.distal += 0.08 * (-65 - self.distal) - outward_e + 1.6 * self.exc
        self.proximal += 0.08 * (-65 - self.proximal) - outward_i + 1.6 * self.inh
        # Reversal bounds limit local depolarization and hyperpolarization.
        self.distal.clip(-90.0, 0.0, out=self.distal)
        self.proximal.clip(-90.0, 0.0, out=self.proximal)
        fatigue = 16 * np.maximum(0.0, 0.6 - self.reserve)
        blocked = (self.refractory > 0) | (self.reserve < 0.05)
        fired = self.soma(external + outward_e + outward_i - fatigue, blocked)
        self.refractory -= self.refractory > 0
        self.refractory[fired] = 2
        self._axon(fired, weights)
        # Basal maintenance, spiking, transmission and postsynaptic load.
        cost = 0.000015 + 0.004 * fired + 0.001 * self.release
        cost += 0.000012 * (self.exc - self.inh)
        self.reserve += 0.0015 * self.supply * (1 - self.reserve) - cost
        self.reserve.clip(0.0, 1.0, out=self.reserve)
        return fired
