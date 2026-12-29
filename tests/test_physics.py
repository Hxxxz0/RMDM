import pytest
import torch

from phyrmdm.features import build_inputs
from phyrmdm.physics import ray


@pytest.mark.parametrize("op", [0, 3, 5])
def test_ray_residual_vanishes_on_the_path_loss_law(op):
    cells = torch.zeros(1, 2, 64, 64)
    source = torch.zeros(1, 1, 64, 64)
    source[0, 0, 20, 27] = 1
    x = build_inputs("srm", cells, source, op)
    ty, tx = divmod(int(x[0, 8].flatten().argmax()), 64)
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    radius = torch.hypot(xx - tx, yy - ty)
    law = (1 - 0.3156 * torch.log10(radius.clamp_min(1)))[None, None]

    fits = ray(law, x)
    assert fits < 1e-6
    assert ray(torch.full_like(law, 0.5), x) > 20 * fits.clamp_min(1e-7)
    assert ray(1 - 2 * (1 - law), x) > 20 * fits.clamp_min(1e-7)

    # The pull on any pixel stays bounded however far the field is from the law.
    wild = (1000 * torch.rand_like(law)).requires_grad_(True)
    ray(wild, x).backward()
    assert wild.grad.abs().max() < 1e-4


def test_ray_residual_leaves_shadowed_and_built_pixels_free():
    cells = torch.zeros(1, 2, 64, 64)
    cells[0, 0] = 1
    source = torch.zeros(1, 1, 64, 64)
    source[0, 0, 32, 32] = 1
    x = build_inputs("srm", cells, source)

    assert ray(torch.rand(1, 1, 64, 64), x) == 0
