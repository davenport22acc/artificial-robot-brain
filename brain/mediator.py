"""A synthetic, bounded neuromodulator and a reversible secretion cost."""

import numpy as np

from .circuits import ACTIONS, POPULATIONS, N
from .homeostasis import AFFECT

TAU_MS = 1200
MAX_COST = 0.06  # mM of simulated ATP per affect cell at full release


def concentration(brain):
    event = brain.pending or (brain.history[-1] if brain.history else {})
    state = event.get("mediator")
    if not state:
        return 0.0
    return float(state["peak"] * np.exp(-(brain.ms - state["time_ms"]) / TAU_MS))


def secrete(brain, rates):
    """Read two banks after the stimulus. No label, action or rating is available."""
    if brain.version != 4 or brain.pending:
        raise ValueError("Expected an idle v4 brain")
    if np.shape(rates) != (2,) or not np.isfinite(rates).all() or np.min(rates) < 0:
        raise ValueError("Invalid bank firing rates")
    previous = concentration(brain)
    margin = float(rates[1] - rates[0])
    released = float((1 - previous) * (-np.expm1(-max(0, margin) / 6)))
    cells = brain.cells
    # Charge a fraction of the available reserve. No permanent injury or
    # depletion below 20% of the current pool by this operation.
    cost = np.minimum(MAX_COST * released, 0.8 * cells.atp[AFFECT])
    cells.atp[AFFECT] -= cost
    cells.refresh_state()
    return {
        "time_ms": brain.ms,
        "margin_hz": margin,
        "released": released,
        "peak": previous + released,
        "atp_cost_mM": float(cost.mean()),
    }


def respond(brain, signal, *, blocked=False):
    """Engineered receptor sensitivity biases competition among spiking actions."""
    if brain.pending or signal["time_ms"] != brain.ms:
        raise ValueError("Expected a fresh signal")
    trace = signal["peak"] * np.exp(-np.arange(400) / TAU_MS)
    currents = np.zeros((400, N))
    if not blocked:
        currents[:, POPULATIONS["modulation"]] = 16 * trace[:, None]
        currents[:, ACTIONS["offer_help"]] = 12 * trace[:, None]
    # The existing explicit-rating channel stays at its baseline in all arms.
    state, _ = brain.observe(0.0, stimulus=currents)
    brain.pending["mediator"] = {**signal, "blocked": blocked}
    return state["action"]
