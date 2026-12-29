import torch

from phyrmdm.muon import Muon, orthogonalize


def test_orthogonalize_makes_rows_nearly_orthonormal():
    x = torch.randn(3, 8, 32, generator=torch.Generator().manual_seed(0))
    u = orthogonalize(x, steps=12)
    singular = torch.linalg.svdvals(u)
    assert singular.min() > 0.6 and singular.max() < 1.3
    assert orthogonalize(x.mT, steps=12).shape == (3, 32, 8)


def test_muon_reduces_a_regression_loss():
    torch.manual_seed(0)
    target = torch.randn(16, 8)
    w = torch.nn.Parameter(torch.zeros(16, 8))
    opt = Muon([w], lr=0.05)
    first = (w - target).square().mean().item()
    for _ in range(50):
        opt.zero_grad()
        (w - target).square().mean().backward()
        opt.step()
    assert (w - target).square().mean().item() < 0.5 * first
