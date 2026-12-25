"""Analytical arithmetic-cost proxy (not electrical measurements).

The defaults correspond to illustrative FP32 45 nm arithmetic costs.
Dense nominal MACs include padding; effective ACs can use the exact valid
fan-out of spikes. Excludes memory, routing, pooling, BN and neuron state.
"""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Costs:
    mac_pj: float = 4.6
    ac_pj: float = 0.9

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in (self.mac_pj, self.ac_pj)):
            raise ValueError("Arithmetic costs must be positive and finite")

    def energy_uj(self, macs: float, acs: float = 0.0) -> float:
        if any(not math.isfinite(v) or v < 0 for v in (macs, acs)):
            raise ValueError("Operation counts must be nonnegative and finite")
        return (macs * self.mac_pj + acs * self.ac_pj) / 1e6

def standard_mlp_cost(steps: int, hidden_rate: float, cached: bool = False,
                      costs: Costs = Costs()) -> float:
    """Continuous first layer uses MACs, even if the next layer uses ACs."""
    if steps < 1 or not 0 <= hidden_rate <= 1:
        raise ValueError("Invalid steps or rate")
    return costs.energy_uj((1 if cached else steps) * 784 * 256,
                           steps * hidden_rate * 256 * 10)

def pareto_indices(points):
    """Non-dominated indices for (accuracy, energy); equal points are retained."""
    points = list(points)
    if any(not math.isfinite(a) or not math.isfinite(e) for a, e in points):
        raise ValueError("Non-finite Pareto point")
    return [i for i, (a, e) in enumerate(points)
            if not any(b >= a and f <= e and (b > a or f < e)
                       for j, (b, f) in enumerate(points) if i != j)]
