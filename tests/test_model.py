import pytest
import torch

from phyrmdm.features import CHANNELS
from phyrmdm.model import DualUNet
from phyrmdm.physics import helmholtz


def inputs(n=2):
    torch.manual_seed(0)
    return torch.rand(n, CHANNELS, 32, 32)


def test_training_pass_reaches_both_networks():
    model = DualUNet("tiny").train()
    with torch.no_grad():
        # Open the zero-initialized outputs so gradients can flow back.
        model.generator.out[2].weight.normal_(0, 0.1)
        model.physics.head[-1].weight.normal_(0, 0.1)
    x = inputs()
    t = torch.tensor([10, 999])
    value, clean, alignment = model(x, lambda anchor: torch.randn_like(anchor), t)
    assert value.shape == clean.shape == (2, 1, 32, 32)
    (clean.square().mean() + value.mean() + alignment).backward()
    for part in (model.physics.stem, model.generator.stem[1], model.generator.enter[0].cond):
        assert part.weight.grad.abs().sum() > 0


def test_one_step_ddim_is_the_clean_prediction():
    model = DualUNet("tiny").eval()
    with torch.no_grad():
        model.generator.out[2].weight.normal_(0, 0.1)
    x, noise = inputs(), torch.randn(2, 1, 32, 32)
    final, first = model.sample(x, noise, steps=1)
    with torch.no_grad():
        features = model.physics(x)[1]
        z = model.generator.condition(features)
        clean = model.generator(noise, torch.tensor([999, 999]), first, x, z)[0]
    torch.testing.assert_close(final, (first + model.scale * clean).clamp(0, 1))


@pytest.mark.parametrize("solver", ["ddim", "dpm", "dpmpp"])
def test_multistep_sampling_is_deterministic(solver):
    model = DualUNet("tiny").eval()
    x, noise = inputs(), torch.randn(2, 1, 32, 32)
    a = model.sample(x, noise, steps=4, solver=solver)[0]
    torch.testing.assert_close(a, model.sample(x, noise, steps=4, solver=solver)[0])
    assert a.min() >= 0 and a.max() <= 1


def test_flow_and_single_network_variants():
    x, noise = inputs(), torch.randn(2, 1, 32, 32)
    flow = DualUNet("tiny", objective="flow").eval()
    assert flow.sample(x, noise, steps=3)[0].shape == (2, 1, 32, 32)
    clean, eps = torch.ones(2, 1, 4, 4), torch.zeros(2, 1, 4, 4)
    assert flow.corrupt(clean, eps, torch.tensor([499, 999]))[:, 0, 0, 0].tolist() == [0.5, 0.0]
    single = DualUNet("tiny", objective="none").eval()
    final, first = single.sample(x, noise)
    torch.testing.assert_close(final, first)


@pytest.mark.parametrize("kw", [{"rfsa": False}, {"anchor": False}])
def test_ablations_build_and_run(kw):
    model = DualUNet("tiny", **kw).train()
    value, clean, _ = model(inputs(), lambda a: torch.randn_like(a), torch.tensor([1, 2]))
    assert value.shape == clean.shape


def test_helmholtz_penalizes_an_empty_field_at_the_source():
    u = torch.zeros(1, 1, 16, 16)
    walls, tx = torch.zeros_like(u), torch.zeros_like(u)
    tx[0, 0, 8, 8] = 1
    assert helmholtz(u, walls, tx) == pytest.approx(0.2)
