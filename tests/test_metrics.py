import pytest
import torch
from skimage.metrics import structural_similarity

from phyrmdm.metrics import scores, summarize


def test_ssim_matches_reference():
    image, target = torch.rand(2, 2, 1, 64, 64)
    pred = scores(image, target)["ssim"]
    for i, (x, y) in enumerate(zip(image, target)):
        expected = structural_similarity(x[0].numpy(), y[0].numpy(), data_range=1)
        assert pred[i].item() == pytest.approx(expected, abs=1e-6)


def test_nmse_is_averaged_per_field():
    target = torch.stack([torch.ones(1, 8, 8), torch.full((1, 8, 8), 0.5)])
    pred = target - 0.1
    rows = [{k: float(v[i]) for k, v in scores(pred, target).items()} for i in range(2)]
    summary = summarize(rows)
    assert summary["nmse"] == pytest.approx((0.01 + 0.04) / 2, rel=1e-4)
    assert summary["pooled_nmse"] == pytest.approx(0.01 / 0.625, rel=1e-4)
    assert summary["pooled_rmse"] == pytest.approx(0.1, rel=1e-4)
