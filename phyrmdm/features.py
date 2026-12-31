"""Network inputs: symmetries of the square and physical cues from the scene."""

import math

import torch
from torch.nn import functional as F

# Every task shares one layout, so a static model can initialize the other two:
# building cells 4, car cells 4, transmitter 1, mask and samples 2, geometry 11
# and the symmetry index 8.
CHANNELS = 30
# A receiver sits on a grid node shared by four building cells. Planes are laid
# out as [[upper left, upper right], [lower left, lower right]].
LAYOUT = torch.arange(4).view(2, 2)


def normalize_gain(a):
    """Dataset gray levels to gain in [0, 1], with the RadioUNet noise floor of 0.2."""
    return (a / 255 - 0.2).clamp_min_(0) / 0.8


def rotate(t, op):
    """One of the eight symmetries of the square, applied to the last two axes."""
    if not 0 <= op < 8:
        raise ValueError("Expected a symmetry index from 0 to 7")
    if op == 0:
        return t.contiguous()
    t = torch.rot90(t, op % 4, (-2, -1))
    return (t.flip(-1) if op >= 4 else t).contiguous()


def restore(t, op):
    """Undo rotate. Reflections are their own inverse."""
    return rotate(t, op if op >= 4 else (-op) % 4)


def quadrants(cells):
    """Return the four raster cells around every receiver node as separate planes."""
    p = F.pad(cells, (1, 0, 0, 1), mode="replicate")
    return torch.cat((p[..., :-1, :-1], p[..., :-1, 1:], p[..., 1:, :-1], p[..., 1:, 1:]), dim=1)


def rotate_quadrants(q, op):
    """Rotate node-centred planes and move each cell to its new direction."""
    if q.is_cuda and op == 0:
        return q
    return rotate(q[:, rotate(LAYOUT, op).flatten().to(q.device)], op)


def geometry_features(x, *, sampler=None):
    """Range, direction and obstruction along the direct segment, plus local sample averages.

    x holds occupancy, the transmitter pixel, the sample mask and the sampled gain.
    """
    b, _, h, w = x.shape
    tx = x[:, 1].flatten(1).argmax(1)
    xy = torch.stack([tx % w, tx // w], 1).float().view(b, 1, 1, 2)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij"
    )
    delta = torch.stack([xx, yy], -1) - xy
    radius = delta.square().sum(-1).sqrt()
    direction = delta / (radius.unsqueeze(-1) + 1)
    scale = 2 / (w - 1) if x.is_cuda and w == h else x.new_tensor([2 / (w - 1), 2 / (h - 1)])
    fractions = torch.arange(1, 65, device=x.device).view(1, 64, 1, 1, 1) / 65
    samples = (xy * scale - 1)[:, None] + (delta * scale)[:, None] * fractions
    if sampler is None:
        occupied = F.grid_sample(x[:, :1], samples.flatten(1, 2), align_corners=True).view(
            b, 64, h, w
        )
    else:
        occupied = sampler(x[:, :1], samples)
    blocked = (occupied > 0.5).float()
    # Where obstacles start and end along the segment; both are zero on a clear path.
    first = (blocked * (1 - fractions[..., 0])).amax(1)
    last = (blocked * fractions[..., 0]).amax(1)
    fields = [
        torch.log1p(radius) / math.log1p(math.hypot(h, w)),
        direction[..., 0],
        direction[..., 1],
        occupied.mean(1),
        occupied.amax(1),
        first,
        last,
    ]
    for k in (5, 13):
        density, signal = F.avg_pool2d(x[:, 2:4], k, 1, k // 2).unbind(1)
        fields.extend([density, signal / density.clamp_min(1 / (k * k))])
    return torch.stack(fields, 1)


def build_inputs(task, cells, source, op=0, *, mask=None, samples=None, sampler=None):
    """Assemble the 30 input planes of a batch in symmetry op.

    cells: building and car rasters (B, 2, H, W). source: transmitter pixel (B, 1, H, W).
    mask and samples: sparse measurements in gain units. All arguments are given in the native orientation.
    """
    buildings = rotate_quadrants(quadrants(cells[:, :1].float()), op)
    cars = (
        rotate_quadrants(quadrants(cells[:, 1:2].float()), op)
        if task == "drm"
        else torch.zeros_like(buildings)
    )
    source = rotate(source, op)
    if task == "sparse":
        mask, samples = rotate(mask, op), rotate(samples, op)
    else:
        mask = samples = torch.zeros_like(source)
    geometry = torch.cat((buildings.mean(1, keepdim=True), source, mask, samples), 1)
    onehot = source.new_zeros((len(source), 8, *source.shape[-2:]))
    onehot[:, op] = 1
    planes = (
        buildings,
        cars,
        source,
        mask,
        samples,
        geometry_features(geometry, sampler=sampler),
        onehot,
    )
    return torch.cat(planes, 1)


def consistent_gain(gain, mask, samples):
    """Sparse task: keep measured pixels and spread a damped residual around them."""
    measured = mask > 0
    residual = torch.where(measured, samples - gain, 0.0)
    density = F.avg_pool2d(measured.float(), 7, 1, 3)
    correction = F.avg_pool2d(residual, 7, 1, 3) / density.clamp_min(0.1)
    return torch.where(measured, samples, gain + 0.25 * correction).clamp(0, 1)
