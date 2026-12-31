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
def test_small_sizes_have_no_second_network(size):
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


def test_single_network_flow_trains_and_samples():
    torch.manual_seed(0)
    model = DualUNet("mini-flow", objective="flow-single")
    assert model.generator is None and 0.95e6 < count(model) < 1.1e6
    with torch.no_grad():
        model.physics.head[-1].weight.normal_(0, 0.1)
    x, y = torch.rand(2, CHANNELS, 32, 32), torch.rand(2, 1, 32, 32)
    t = torch.tensor([10, 999])

    def scene():
        return model.corrupt((y - 0.15) / 0.2, torch.randn_like(y), t)

    value = model(x, scene, t)[0]
    value.square().mean().backward()
    assert model.physics.stem.weight.grad.abs().sum() > 0
    noise = torch.randn(2, 1, 32, 32)
    final, first = model.sample(x, noise, steps=1)
    assert torch.equal(final, first) and 0 <= final.min() and final.max() <= 1
    longer, same_first = model.sample(x, noise, steps=3)
    assert torch.equal(same_first, first) and not torch.equal(longer, first)


def test_diffusion_size_has_a_second_network_near_the_budget():
    model = DualUNet("mini-diffusion", objective="diffusion")
    assert model.generator is not None and 0.95e6 < count(model) < 1.1e6


def test_static_export_rays_match_cpu():
    from phyrmdm.export import bilinear
    from phyrmdm.features import build_inputs

    torch.manual_seed(42)
    cells = torch.randint(2, (1, 2, 256, 256)).float()
    tx = torch.zeros(1, 1, 256, 256)
    tx[0, 0, 101, 22] = 1
    ref = build_inputs("srm", cells, tx)
    actual = build_inputs("srm", cells, tx, sampler=bilinear)
    torch.testing.assert_close(actual, ref, rtol=0, atol=1e-6)


@pytest.mark.parametrize("task", ["srm", "drm", "sparse"])
def test_unobserved_labels_cannot_change_inputs(task):
    from phyrmdm.features import build_inputs, consistent_gain

    torch.manual_seed(42)
    cells = torch.randint(2, (1, 2, 32, 32)).float()
    tx = torch.zeros(1, 1, 32, 32)
    tx[0, 0, 21, 3] = 1
    mask = (torch.rand_like(tx) < 0.05).float() if task == "sparse" else torch.zeros_like(tx)
    y = torch.rand_like(tx)
    changed = torch.where(mask.bool(), y, torch.rand_like(y))
    for op in range(8):

        def planes(label, op=op):
            return build_inputs(task, cells, tx, op, mask=mask, samples=label * mask)

        assert torch.equal(planes(y), planes(changed))
    if task == "sparse":
        corrected = consistent_gain(torch.rand_like(y), mask, y * mask)
        assert torch.equal(corrected * mask, y * mask)


@pytest.mark.parametrize("size, expected", [("mini-diffusion", 0.01), ("tiny", 0.02)])
def test_residual_clipping_order(size, expected):
    model = DualUNet(size, objective="diffusion").eval()
    with torch.no_grad():
        model.physics.head[-1].bias.fill_(-0.01)
        model.generator.out[2].bias.fill_(1)
    pred, first = model.sample(torch.zeros(1, CHANNELS, 32, 32), torch.zeros(1, 1, 32, 32))
    assert torch.equal(first, torch.zeros_like(first))
    torch.testing.assert_close(pred, torch.full_like(pred, expected))


def test_reconstruction_ignores_samples_outside_the_mask():
    from phyrmdm.infer import reconstruct

    torch.manual_seed(7)
    model = DualUNet("mini", objective="none").eval()
    with torch.no_grad():
        model.physics.head[-1].weight.normal_(0, 0.03)
    cells = torch.zeros((1, 2, 32, 32))
    tx = torch.zeros_like(cells[:, :1])
    tx[:, :, 5, 8] = 1
    mask = (torch.rand_like(tx) < 0.05).float()
    label = torch.rand_like(tx)

    def predict(y):
        return reconstruct(model, "sparse", cells, tx, mask=mask, samples=y, keys=[0], views=1)[0]

    assert torch.equal(predict(label), predict(label * mask))
