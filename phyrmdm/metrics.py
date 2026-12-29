"""Per-image metrics in physical map [0, 1] coordinates, aggregated without batch bias."""

import math

import torch
from torch.nn import functional as F


def ssim(x, y):
    # The 7x7 valid, uniform window and sample covariance match skimage defaults.
    mx, my, xx, yy, xy = F.avg_pool2d(torch.cat([x, y, x * x, y * y, x * y], dim=1), 7, 1).chunk(
        5, 1
    )
    numerator = (2 * mx * my + 0.01**2) * (2 * (xy - mx * my) * (49 / 48) + 0.03**2)
    denominator = (mx.square() + my.square() + 0.01**2) * (
        (xx - mx * mx + yy - my * my) * (49 / 48) + 0.03**2
    )
    return (numerator / denominator).mean((1, 2, 3))


def scores(pred, target, mask=None):
    if pred.shape != target.shape:
        raise ValueError("Expected matching NCHW tensors")
    if not (torch.isfinite(pred).all() and torch.isfinite(target).all()):
        raise FloatingPointError("Non-finite prediction or target")
    dims = (1, 2, 3)
    err = (pred - target).square()
    mse = err.mean(dims)
    power = target.square().mean(dims)
    result = {
        "mse": mse,
        "power": power,
        "nmse": mse / power,
        "rmse": mse.sqrt(),
        "psnr": -10 * mse.log10(),
        "ssim": ssim(pred, target),
    }
    if mask is not None:
        held = 1 - mask.float()
        result.update(
            unobserved_nmse=(held * err).sum(dims) / (held * target.square()).sum(dims),
            unobserved_rmse=((held * err).sum(dims) / held.sum(dims)).sqrt(),
            rate=mask.mean(dims),
        )
    return result


def summarize(rows):
    """Mean of the per-field scores, which is the headline, plus the pooled convention."""
    if not rows:
        raise ValueError("Empty evaluation set")
    result = {"count": len(rows)}
    for name in rows[0]:
        if name in ("map", "tx"):
            continue
        values = [r[name] for r in rows if math.isfinite(r[name])]
        result[name] = sum(values) / len(values) if values else None
        if len(values) != len(rows):
            result[name + "_undefined"] = len(rows) - len(values)
    # Total error over total energy. It weights bright fields more than "nmse" does.
    result["pooled_nmse"] = result["mse"] / result["power"] if result["power"] else None
    result["pooled_rmse"] = result["mse"] ** 0.5
    return result
