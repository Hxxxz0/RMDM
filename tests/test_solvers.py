import itertools
import math

import pytest
import torch
from diffusers import DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler

from phyrmdm.solvers import VPPlan, grid


@pytest.mark.parametrize("solver", ["ddim", "dpm", "dpmpp"])
@pytest.mark.parametrize("prediction", ["sample", "epsilon"])
@pytest.mark.parametrize("beta", ["linear", "squaredcos_cap_v2"])
def test_oracle_every_state(solver, prediction, beta):
    alpha = DDPMScheduler(beta_schedule=beta).alphas_cumprod.double()
    y = torch.tensor([-2.5, 0.8, 3.2], dtype=torch.float64)
    eps = torch.tensor([0.5, -1.3, 0.92], dtype=torch.float64)

    def state(i):
        return alpha[i].sqrt() * y + (1 - alpha[i]).sqrt() * eps

    for n in [1, 2, 3, 7, 10, 19, 64]:
        plan = VPPlan(alpha, solver, prediction, n)
        calls = []

        def predict(x, t, calls=calls):
            i = t[0].item()
            calls.append(i)
            torch.testing.assert_close(x, state(i), rtol=0, atol=3e-10)
            return y if prediction == "sample" else eps

        actual = plan.solve(state(999), predict)
        torch.testing.assert_close(actual, y, rtol=0, atol=3e-10)
        assert calls == list(grid(1000, n))


def test_grid_and_failure_modes():
    assert grid(1000, 3) == (999, 666, 332)
    assert grid(1000, 1000) == tuple(reversed(range(1000)))
    for n in range(1, 1001):
        t = grid(1000, n)
        assert len(set(t)) == n and max(t) == 999 and min(t) >= 0
    for v in (0, 1001):
        with pytest.raises(ValueError):
            grid(1000, v)
    with pytest.raises(ValueError):
        VPPlan(torch.ones(100), "ddim", "sample", 4)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::FutureWarning")
@pytest.mark.parametrize("solver", ["ddim", "dpm", "dpmpp"])
@pytest.mark.parametrize("prediction", ["epsilon", "sample"])
def test_nonlinear_trajectory_against_reference(solver, prediction):
    # DPM noise mode's reference stops at sigma_min. Compare every finite
    # transition, then compare its clean prediction at the final time instead.
    n = 10 if solver == "ddim" else 7
    if solver == "ddim":
        ref = DDIMScheduler(
            prediction_type=prediction, timestep_spacing="trailing", clip_sample=False
        )
        ref.set_timesteps(n)
    else:
        plus = solver == "dpmpp"
        ref = DPMSolverMultistepScheduler(
            algorithm_type="dpmsolver++" if plus else "dpmsolver",
            prediction_type=prediction,
            solver_type="midpoint",
            solver_order=2,
            final_sigmas_type="zero" if plus else "sigma_min",
        )
        ref.set_timesteps(timesteps=list(grid(1000, n)))
    initial = torch.linspace(-1.5, 1.5, 20).reshape(2, 1, 2, 5)

    def field(x, t):
        return 0.2 * torch.tanh(x) + torch.cos(t.float() * 0.005) * 0.24

    x = initial
    states = []
    for i, t in enumerate(ref.timesteps):
        states.append(x)
        pred = field(x, t)
        if solver == "dpm" and i == n - 1:
            a = ref.alphas_cumprod[t]
            x = pred if prediction == "sample" else (x - (1 - a).sqrt() * pred) / a.sqrt()
        else:
            x = ref.step(pred, t, x).prev_sample
    seen = []

    def record(z, t):
        seen.append(z)
        return field(z, t[0])

    plan = VPPlan(ref.alphas_cumprod, solver, prediction, n)
    out = plan.solve(initial, record)
    assert len(seen) == n
    for actual, expected in zip(seen + [out], states + [x]):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        plan.solve(initial, lambda x, t: field(x, t[0])), out, rtol=0, atol=0
    )


@pytest.mark.parametrize("mode", ["dpm", "dpmpp"])
def test_second_order_convergence(mode):
    # Manufacture a linear-in-lambda model. Integrate the exponential kernel
    # analytically up to the final finite node, independent of solver history.
    errors = []
    for n in (9, 17, 33, 65):
        lam = torch.linspace(-1.0, 1.0, n, dtype=torch.float64)
        alpha = torch.sigmoid(2 * lam).flip(0)
        plan = VPPlan(alpha, mode, "sample" if mode == "dpmpp" else "epsilon", n)
        seen = []

        def field(z, t, seen=seen, lam=lam, n=n):
            seen.append(float(z[0]))
            return lam[n - 1 - t].expand_as(z)

        plan.solve(torch.zeros(1, dtype=torch.float64), field)
        if mode == "dpmpp":
            # sigma_end * integral from -1 to 1 of exp(u)*u
            exact = math.sqrt(1 - alpha[0]) * 2 / math.e
        else:
            # -alpha_end * integral from -1 to 1 of exp(-u)*u
            exact = math.sqrt(alpha[0]) * 2 / math.e
        errors.append(abs(seen[-1] - exact))
    ratios = [a / b for a, b in itertools.pairwise(errors)]
    assert min(ratios) > 3.2 and max(ratios) < 5.0, errors
