import pytest
import torch

from phyrmdm.features import build_inputs
from phyrmdm.model import DualUNet
from phyrmdm.train import objective, parser, public_config, resolve_physics


@pytest.mark.parametrize("term", ["ray", "helmholtz"])
def test_physics_term_constrains_the_first_network(term):
    torch.manual_seed(0)
    model = DualUNet("tiny")
    with torch.no_grad():
        model.physics.head[-1].weight.normal_(0, 0.1)
    cells = torch.zeros(2, 2, 32, 32)
    cells[:, 0, 4:9, 4:9] = 1
    source = torch.zeros(2, 1, 32, 32)
    source[:, 0, 16, 16] = 1
    x = build_inputs("srm", cells, source)
    y = torch.rand(2, 1, 32, 32)

    def gradient(kind):
        argv = ["--data", "-", "--out", "-", "--pinn", kind, "--pinn-weight", "1"]
        args = resolve_physics(parser().parse_args(argv))
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        objective(model, model, x, y, args).backward()
        return model.physics.head[-1].weight.grad.clone()

    assert not torch.allclose(gradient(term), gradient("none"))


def test_physics_defaults_follow_the_task():
    def resolved(*argv):
        args = resolve_physics(parser().parse_args(["--data", "-", "--out", "-", *argv]))
        return args.pinn, args.pinn_weight

    assert resolved("--task", "srm") == ("ray", 1.0)
    assert resolved("--task", "sparse") == ("ray", 1.0)
    assert resolved("--task", "drm") == ("none", 0.02)
    assert resolved("--pinn", "helmholtz") == ("helmholtz", 0.02)
    with pytest.raises(SystemExit):
        resolved("--task", "drm", "--pinn", "ray")


def test_released_weights_carry_no_local_paths():
    args = parser().parse_args(["--data", "/a", "--out", "/c", "--init", "/d"])
    config = public_config(vars(args))
    assert {"task", "size", "objective", "rfsa", "anchor", "scale"} <= set(config)
    assert not {"data", "out", "init"} & set(config)
