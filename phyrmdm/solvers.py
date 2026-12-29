"""Deterministic VP solvers on the exact discrete training grid.

DDIM (eta=0), DPM-Solver 2M (noise history) and DPM-Solver++ 2M
(data history). State lives in the training coordinates until the last step.
"""

import math
from dataclasses import dataclass

import torch


def grid(total, steps):
    if not 1 <= steps <= total:
        raise ValueError("Invalid number of VP steps")
    # Strictly descending training indices. The clean endpoint is separate.
    return tuple(round(total * i / steps) - 1 for i in range(steps, 0, -1))


@dataclass(frozen=True)
class Transition:
    index: int
    alpha: float
    sigma: float
    state_weight: float
    prediction_weight: float
    correction: float


class VPPlan:
    """Precompute coefficients on CPU. History belongs to one trajectory only."""

    def __init__(self, alpha_bar, solver, prediction, steps):
        if solver not in ("ddim", "dpm", "dpmpp") or prediction not in ("sample", "epsilon"):
            raise ValueError("Unknown deterministic VP solver or prediction")
        self.solver, self.prediction = solver, prediction
        self.indices = grid(len(alpha_bar), steps)
        cumulative = alpha_bar.detach().cpu().double().tolist()
        points = []
        for i in self.indices:
            v = cumulative[i]
            if not 0 < v < 1:
                raise ValueError("Expected cumulative alpha strictly between zero and one")
            a, b = math.sqrt(v), math.sqrt(1 - v)
            points.append((a, b, math.log(a) - math.log(b)))
        transitions = []
        previous_h = None
        for i, (a, b, lam) in enumerate(points[:-1]):
            next_a, next_b, next_lam = points[i + 1]
            h = next_lam - lam
            if h <= 0:
                raise ValueError("Half-log-SNR must increase on the reverse grid")
            # Equivalent first-order forms. expm1 avoids subtracting nearby ratios.
            data_weight = -next_a * math.expm1(-h)
            noise_weight = -next_b * math.expm1(h)
            if prediction == "sample":
                weights = next_b / b, data_weight
            else:
                weights = next_a / a, noise_weight
            correction = 0.0
            if previous_h is not None and solver != "ddim":
                weight = data_weight if solver == "dpmpp" else noise_weight
                correction = weight * h / (2 * previous_h)
            transitions.append(Transition(self.indices[i], a, b, *weights, correction))
            previous_h = h
        self.transitions = tuple(transitions)
        self.last = points[-1][:2]
        self._times = torch.tensor(self.indices, dtype=torch.long)

    def solve(self, state, predict):
        times = self._times.to(state.device).view(-1, 1).expand(-1, len(state)).unbind()
        previous = None
        for i, step in enumerate(self.transitions):
            out = predict(state, times[i]).to(state.dtype)
            new = torch.add(state * step.state_weight, out, alpha=step.prediction_weight)
            if self.solver != "ddim":
                value = out
                if self.solver == "dpmpp" and self.prediction == "epsilon":
                    value = torch.add(state, out, alpha=-step.sigma) / step.alpha
                elif self.solver == "dpm" and self.prediction == "sample":
                    value = torch.add(state, out, alpha=-step.alpha) / step.sigma
                if previous is not None:
                    new = torch.add(new, value - previous, alpha=step.correction)
                previous = value
            state = new
        # Avoid infinite log-SNR at sigma=0. Direct clean prediction is exact here.
        out = predict(state, times[-1]).to(state.dtype)
        a, b = self.last
        return out if self.prediction == "sample" else torch.add(state, out, alpha=-b) / a
