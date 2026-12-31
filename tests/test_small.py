import numpy as np
import pytest
import torch

from phyrmdm.features import CHANNELS, normalize_gain
from phyrmdm.fields import Joined, Synthetic
from phyrmdm.model import SIZES, DualUNet
from phyrmdm.synth import HALF, QUADRANTS, TX, gray, layout, quadrant_positions
from phyrmdm.train import parser, public_config


def count(model):
    return sum(p.numel() for p in model.parameters())


def test_small_sizes_have_their_budget():
    assert 0.95e6 < count(DualUNet("mini", objective="none")) < 1.1e6
    assert 7.8e6 < count(DualUNet("small", objective="none")) < 8.0e6


@pytest.mark.parametrize("size", ["mini", "small"])
def test_small_sizes_are_regression_only(size):
    with pytest.raises(ValueError):
        DualUNet(size, objective="diffusion")
    assert "second" not in SIZES[size]


def test_small_regression_trains_and_predicts():
    torch.manual_seed(0)
    model = DualUNet("mini", objective="none")
    with torch.no_grad():
        model.physics.head[-1].weight.normal_(0, 0.1)
    x = torch.rand(2, CHANNELS, 32, 32)
    value = model(x)[0]
    value.mean().backward()
    assert model.physics.stem.weight.grad.abs().sum() > 0
    field, first = model.sample(x, torch.zeros(2, 1, 32, 32))
    assert field.shape == (2, 1, 32, 32) and torch.equal(field, first)


def test_attention_levels_follow_the_size():
    mini, small = DualUNet("mini", objective="none"), DualUNet("small", objective="none")
    assert not any(hasattr(m, "attn") for m in mini.modules())
    assert sum(hasattr(m, "attn") for m in small.modules()) > 0


def test_additional_layouts_join_the_training_set(tmp_path):
    cells = np.zeros((3, 2, 256, 256), np.uint8)
    source = np.arange(6, dtype=np.int64).reshape(3, 2) * 1000 + 5
    gain = np.zeros((3, 2, 256, 256), np.uint8)
    for i in range(3):
        cells[i, 0, i] = 1
        for j in range(2):
            gain[i, j] = 100 + 10 * i + j
    for k, part in enumerate((slice(0, 2), slice(2, 3))):
        np.save(tmp_path / f"cells_{k:05d}.npy", cells[part])
        np.save(tmp_path / f"source_{k:05d}.npy", source[part])
        np.save(tmp_path / f"gain_{k:05d}.npy", gain[part])
    extra = Synthetic(tmp_path, "cpu")
    assert len(extra) == 6
    both = Joined(extra, extra)
    assert len(both) == 12
    got_cells, got_source, got_gain = both.batch(torch.tensor([11, 0, 7]))
    for row, field in enumerate((0, 5, 1)):
        i, j = divmod(field, 2)
        assert got_cells[row, 0, i].all() and got_cells[row, 0].sum() == 256
        assert got_source[row, 0].flatten().nonzero().item() == source[i, j]
        assert torch.allclose(got_gain[row], normalize_gain(torch.tensor(100.0 + 10 * i + j)))


def fake_maps():
    buildings = {m: np.full((256, 256), m % 2, np.uint8) for m in range(1, 9)}
    # every map has transmitters in each quadrant, flat pixel indices
    positions = {
        m: [
            np.array([(4 + 11 * i) * 256 + 7 + 9 * i for i in range(10)]) + offset
            for offset in (0, HALF, HALF * 256, HALF * 256 + HALF)
        ]
        for m in buildings
    }
    return buildings, positions


def test_layouts_take_quadrants_and_transmitters_from_their_maps():
    buildings, positions = fake_maps()
    train = np.arange(1, 9)
    raster, chosen, maps = layout(7, buildings.__getitem__, positions.__getitem__, train)
    again = layout(7, buildings.__getitem__, positions.__getitem__, train)
    assert np.array_equal(raster, again[0]) and np.array_equal(chosen, again[1])
    assert len(set(maps.tolist())) == 4 and set(maps.tolist()) <= set(train.tolist())
    for k, m in enumerate(maps):
        assert (raster[QUADRANTS[k]] == m % 2).all()
    assert len(chosen) == TX and len(set(chosen.tolist())) == TX


def test_quadrant_positions_group_transmitters():
    packed = np.zeros((4, 256, 32), np.uint8)
    spots = [(5, 5), (5, 200), (200, 5), (200, 200)]
    for t, (y, x) in enumerate(spots):
        packed[t, y, x // 8] = 128 >> (x % 8)
    grouped = quadrant_positions(packed)
    assert [g.tolist() for g in grouped] == [[y * 256 + x] for y, x in spots]


def test_gray_levels_invert_the_normalization():
    gain = torch.linspace(0, 1, 500)
    back = normalize_gain(gray(gain).float())
    assert (back - gain).abs().max() <= 0.5 / (255 * 0.8) + 1e-6
    assert gray(torch.tensor([0.0, 0.001])).tolist() == [0, 0]


def test_released_weights_carry_no_synthetic_data_path():
    args = parser().parse_args(["--data", "/a", "--out", "/b", "--synth", "/c", "--size", "mini"])
    assert "synth" not in public_config(vars(args))
