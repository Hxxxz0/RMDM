"""Physical constraints that can be added to the training loss."""

import math

import torch
import torch.nn.functional as F


def masked_mean(field, mask):
    return (field * mask).sum((1, 2, 3)) / mask.sum((1, 2, 3)).clamp_min(1)


def helmholtz(u, occupancy, source, k=0.2):
    """Residual of the Helmholtz equation on free space, wall and source conditions."""
    laplacian = u.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
    cross = laplacian.ne(0).float()
    wall = occupancy > 0.5
    tx = source > 0.5
    interior = (F.conv2d((~wall).float(), cross, padding=1) == 5) & ~tx
    boundary = wall & (F.conv2d(wall.float(), cross, padding=1) < 5) & ~tx
    residual = F.conv2d(u, laplacian, padding=1) + k * k * u
    return (
        1.5 * masked_mean(residual.square(), interior)
        + 0.5 * masked_mean(u.square(), boundary)
        + 0.2 * masked_mean((u - 1).square(), tx)
    ).mean()


def ray(u, x, step=2, slope=0.3156, delta=0.005):
    """Transport relation of the high-frequency (ray) limit along a clear direct path.

    Where nothing blocks the direct segment, the simulator's gain decays radially as
    u = 1 - slope log10(r), so grad u = -(slope / (r ln 10)) r_hat. The mismatch is taken
    in gradient units (normalized gain per pixel) through a Huber penalty, so the pull on
    any pixel is bounded whatever the network currently outputs.
    x are the input planes: occupancy, then range and direction from the transmitter and
    the largest occupancy on the direct segment.
    """
    x = x.float()
    u = u.float()
    radius = torch.expm1(x[:, 11:12] * math.log1p(math.hypot(*x.shape[-2:])))
    unit = x[:, 12:14] * (radius + 1) / radius.clamp_min(1)
    clear = ((x[:, :4].amax(1, keepdim=True) == 0) & (x[:, 15:16] < 0.01)).float()
    inner = -F.max_pool2d(-clear, 2 * step + 1, 1, step)
    # Central differences; the border has no full stencil and stays unconstrained.
    p = F.pad(u, (step,) * 4, mode="replicate")
    mid = slice(step, -step)
    gradient = torch.cat(
        (
            p[..., mid, 2 * step :] - p[..., mid, : -2 * step],
            p[..., 2 * step :, mid] - p[..., : -2 * step, mid],
        ),
        1,
    ) / (2 * step)
    border = torch.zeros_like(inner)
    border[..., step:-step, step:-step] = 1
    mask = inner * border * (radius > 2 * step + 1)
    mismatch = gradient + unit * (slope / math.log(10)) / radius.clamp_min(1)
    value = F.huber_loss(mismatch, torch.zeros_like(mismatch), delta=delta, reduction="none")
    return masked_mean(value.sum(1, keepdim=True), mask).mean()
