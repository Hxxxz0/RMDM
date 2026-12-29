import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phyrmdm.dataset import REGIONS, SIDE, observations
from phyrmdm.features import (
    CHANNELS,
    build_inputs,
    consistent_gain,
    quadrants,
    restore,
    rotate,
    rotate_quadrants,
)
from phyrmdm.train import training_mask


@pytest.mark.parametrize("op", range(8))
def test_restore_inverts_rotate(op):
    x = torch.rand(2, 3, 16, 16)
    torch.testing.assert_close(restore(rotate(x, op), op), x, rtol=0, atol=0)


def rotate_cells(cells, op):
    """Reference: rotate the cell raster about the receiver grid, then register it again."""
    a = rotate(cells, op)
    down, left = [(0, 0), (0, 1), (1, 1), (1, 0)][op % 4]
    if op >= 4:
        left = 1 - left
    out = F.pad(a, (0, left, down, 0), mode="replicate")
    return out[:, :, : a.shape[-2], left:]


@pytest.mark.parametrize("op", range(8))
def test_quadrants_follow_the_receiver_grid(op):
    cells = (torch.rand(2, 1, 32, 32) > 0.6).float()
    expected = quadrants(rotate_cells(cells, op))
    actual = rotate_quadrants(quadrants(cells), op)
    torch.testing.assert_close(actual[..., 2:-2, 2:-2], expected[..., 2:-2, 2:-2])


def test_quadrants_of_one_cell():
    cells = torch.zeros(1, 1, 6, 6)
    cells[0, 0, 3, 2] = 1
    q = quadrants(cells)[0]
    # Receiver (i, j) sees cells {i, i+1} x {j-1, j}.
    assert q.nonzero().tolist() == [[0, 3, 3], [1, 3, 2], [2, 2, 3], [3, 2, 2]]


@pytest.mark.parametrize("task", ["srm", "drm", "sparse"])
def test_input_layout(task):
    cells = (torch.rand(2, 2, 32, 32) > 0.7).float()
    source = torch.zeros(2, 1, 32, 32)
    source[:, 0, 5, 9] = 1
    mask = (torch.rand(2, 1, 32, 32) < 0.1).float()
    samples = torch.rand(2, 1, 32, 32) * mask
    x = build_inputs(task, cells, source, 3, mask=mask, samples=samples)
    assert x.shape == (2, CHANNELS, 32, 32)
    assert (x[:, 4:8].abs().sum() > 0) == (task == "drm")
    assert (x[:, 9:11].abs().sum() > 0) == (task == "sparse")
    assert x[:, 22:].sum((2, 3))[:, 3].tolist() == [1024.0, 1024.0]
    assert x[:, 22:].sum() == 2 * 1024


def test_consistent_gain_keeps_measurements():
    gain = torch.rand(1, 1, 16, 16)
    mask = (torch.rand(1, 1, 16, 16) < 0.2).float()
    samples = torch.rand(1, 1, 16, 16) * mask
    out = consistent_gain(gain, mask, samples)
    torch.testing.assert_close(out[mask > 0], samples[mask > 0])
    assert out.min() >= 0 and out.max() <= 1


def test_sparse_measurements_are_unbalanced_between_regions():
    def rates(mask):
        side = SIDE // REGIONS
        return mask.reshape(REGIONS, side, REGIONS, side).mean((1, 3))

    a = rates(observations(1, 0, 0, 42))
    assert a.min() >= 0.0099 and a.max() <= 0.1001 and a.max() - a.min() > 0.02
    assert (observations(1, 0, 0, 42) == observations(1, 0, 0, 42)).all()
    assert (observations(1, 0, 0, 42) != observations(1, 1, 0, 42)).any()
    np.testing.assert_allclose(rates(observations(1, 0, 0, 42, rate=0.01)), 0.01, atol=2e-4)

    # Training draws every pixel independently, so allow five standard deviations.
    torch.manual_seed(0)
    b = rates(training_mask(torch.zeros(1, 1, SIDE, SIDE))[0, 0].numpy())
    assert b.min() > 0.002 and b.max() < 0.124 and b.max() - b.min() > 0.02
