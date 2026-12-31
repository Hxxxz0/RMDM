"""Dual U-Net: a physics network, then residual diffusion conditioned on its representations."""

import math
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn

from .features import CHANNELS
from .solvers import VPPlan

# Channel widths and blocks per resolution of the first and second U-Net, and how many of
# the deepest levels of the first one use attention (default 2).
SIZES = {
    "base": {
        "widths": (64, 128, 256, 384, 512),
        "depths": (2, 2, 3, 3, 4),
        "second": (64, 128, 192, 256),
        "second_depths": (2, 2, 3, 4),
    },
    "slim": {
        "widths": (48, 96, 192, 384, 512),
        "depths": (2, 2, 3, 3, 3),
        "second": (48, 96, 192, 256),
        "second_depths": (2, 2, 3, 3),
    },
    # regression only (objective none): one network, no second U-Net
    "mini": {  # 1.0M parameters
        "widths": (16, 32, 48, 64, 96),
        "depths": (2, 2, 2, 2, 2),
        "attention": 0,
    },
    "small": {  # 7.9M parameters
        "widths": (40, 80, 120, 160, 192),
        "depths": (2, 2, 2, 2, 3),
    },
    # about 1M parameters like mini, for the generative objectives
    "mini-flow": {  # flow-single: one network that also takes the noisy field and the time
        "widths": (16, 32, 48, 64, 80),
        "depths": (2, 2, 2, 2, 2),
        "attention": 0,
    },
    "mini-diffusion": {  # diffusion: the physics network and a small second network
        "widths": (12, 24, 36, 48, 72),
        "depths": (2, 2, 2, 2, 3),
        "second": (16, 32, 48, 64),
        "second_depths": (1, 1, 1, 1),
        "attention": 0,
    },
    "tiny": {
        "widths": (8, 16, 24, 32),
        "depths": (1, 1, 1, 1),
        "second": (8, 16, 24),
        "second_depths": (1, 1, 1),
    },
}


def norm(width):
    return nn.GroupNorm(math.gcd(8, width), width)


def time_embedding(t, dim):
    freq = torch.arange(dim // 2, device=t.device, dtype=torch.float32)
    phase = t[:, None] * torch.exp((-math.log(10000) / (dim // 2)) * freq)
    return torch.cat([phase.sin(), phase.cos()], dim=1)


class Residual(nn.Module):
    """Pre-activation block. A diffusion time, if present, scales and shifts the features."""

    def __init__(self, width, time_dim=0):
        super().__init__()
        self.inp = nn.Sequential(norm(width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.norm = norm(width)
        self.affine = nn.Linear(time_dim, 2 * width) if time_dim else None
        self.out = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, x, emb=None):
        h = self.norm(self.inp(x))
        if self.affine is not None:
            scale, bias = self.affine(emb)[:, :, None, None].chunk(2, 1)
            h = h * (1 + scale) + bias
        return x + self.out(h)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = max(c // 64, 1)
        self.qkv = nn.Sequential(norm(c), nn.Conv2d(c, 3 * c, 1))
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = (
            self.qkv(x)
            .flatten(2)
            .transpose(1, 2)
            .contiguous()
            .view(b, h * w, 3, self.heads, c // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        a = F.scaled_dot_product_attention(q, k, v)
        attended = a.transpose(1, 2).reshape(b, h * w, c).transpose(1, 2).reshape_as(x)
        return x + self.out(attended.contiguous())


class SpatialTransformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn = Attention(width)
        self.ff = nn.Sequential(
            norm(width), nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, width, 1)
        )

    def forward(self, x):
        x = self.attn(x)
        return x + self.ff(x)


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.reduce = nn.Conv2d(cin, cout, 1)
        self.mix = nn.Conv2d(2 * cout, cout, 1)

    def forward(self, x, skip):
        x = F.interpolate(
            self.reduce(x), size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.mix(torch.cat([x, skip], 1))


class RFSA(nn.Module):
    """Radio frequency-spatial attention: a phase-preserving spectral gate on a projection."""

    def __init__(self, c):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(c, c // 4, 1), nn.SiLU(), nn.Conv2d(c // 4, c, 1), nn.Sigmoid()
        )
        self.spatial = nn.Conv2d(c, c, 1)

    def forward(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            values = torch.fft.rfft2(z.float(), norm="ortho")
            gated = self.gate(torch.log1p(values.abs())) * values
            filtered = torch.fft.irfft2(gated, s=z.shape[-2:], norm="ortho")
        return z + self.spatial(z) * filtered.to(z.dtype)


class Anchor(nn.Module):
    """Anchor condition: physics features enter the denoiser through a learned gate."""

    def __init__(self, c, z):
        super().__init__()
        self.gate = nn.Conv2d(c, c, 1)
        self.cond = nn.Conv2d(z, c, 1)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, h, z):
        return h + self.out(self.gate(h).sigmoid() * F.silu(self.cond(z)))


class Level(nn.Module):
    def __init__(self, width, depth, attention, time_dim=0):
        super().__init__()
        self.blocks = nn.ModuleList(Residual(width, time_dim) for _ in range(depth))
        self.attention = nn.ModuleList(
            SpatialTransformer(width) if attention else nn.Identity() for _ in range(depth)
        )

    def forward(self, h, emb=None):
        for layer, attention in zip(self.blocks, self.attention):
            h = attention(layer(h, emb))
        return h


class UNet(nn.Module):
    """Residual encoder and decoder. A hook lets conditions enter at each level."""

    def __init__(self, widths, depths, attention, time_dim=0):
        super().__init__()
        self.enc = nn.ModuleList(
            Level(c, d, i in attention, time_dim) for i, (c, d) in enumerate(zip(widths, depths))
        )
        self.dec = nn.ModuleList(
            Level(c, d, i in attention, time_dim)
            for i, (c, d) in enumerate(zip(widths[:-1], depths[:-1]))
        )
        self.down = nn.ModuleList(
            nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in pairwise(widths)
        )
        self.up = nn.ModuleList(Up(b, a) for a, b in pairwise(widths))

    def forward(self, h, emb=None, enter=None):
        skips = []
        for i, level in enumerate(self.enc):
            if i:
                h = self.down[i - 1](h)
            if enter is not None:
                h = enter(h, i, False)
            h = level(h, emb)
            skips.append(h)
        decoded = {len(self.up): h}
        for i in reversed(range(len(self.up))):
            h = self.up[i](h, skips[i])
            if enter is not None:
                h = enter(h, i, True)
            h = self.dec[i](h, emb)
            decoded[i] = h
        return h, skips, decoded


class PhysicsNet(nn.Module):
    """First U-Net: an initial field and multiscale physical representations."""

    def __init__(self, inputs, widths, depths, attention):
        super().__init__()
        self.stem = nn.Conv2d(inputs, widths[0], 3, padding=1)
        self.body = UNet(widths, depths, attention)
        self.head = nn.Sequential(norm(widths[0]), nn.SiLU(), nn.Conv2d(widths[0], 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, 0.15)

    def forward(self, x):
        h, _, decoded = self.body(self.stem(x))
        return self.head(h), decoded


class SingleNet(nn.Module):
    """One U-Net that draws the whole field from noise, conditioned on the inputs and time."""

    def __init__(self, inputs, widths, depths, attention, time_dim=64):
        super().__init__()
        self.time = nn.Sequential(
            nn.Linear(time_dim // 2, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim), nn.SiLU()
        )
        self.stem = nn.Conv2d(inputs + 1, widths[0], 3, padding=1)
        self.body = UNet(widths, depths, attention, time_dim)
        self.head = nn.Sequential(norm(widths[0]), nn.SiLU(), nn.Conv2d(widths[0], 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, noisy, t):
        emb = self.time(time_embedding(t.float(), self.time[0].in_features))
        h = self.body(self.stem(torch.cat((noisy, x), 1)), emb)[0]
        return self.head(h)


class DiffusionNet(nn.Module):
    """Second U-Net at half resolution, conditioned through RF-SA and Anchor gates."""

    def __init__(self, inputs, physics, widths, depths, *, rfsa=True, anchor=True):
        super().__init__()
        self.dim = widths[0]
        tdim = 4 * widths[0]
        self.time = nn.Sequential(
            nn.Linear(self.dim, tdim), nn.SiLU(), nn.Linear(tdim, tdim), nn.SiLU()
        )
        self.stem = nn.Sequential(
            nn.PixelUnshuffle(2), nn.Conv2d(4 * (inputs + 2), self.dim, 3, padding=1)
        )
        self.body = UNet(widths, depths, (len(widths) - 1,), tdim)
        # Physics features at strides 2, 4 and 8 meet the first levels.
        self.strides = min(3, len(physics) - 1, len(widths)) if anchor else 0
        self.rfsa = nn.ModuleList(
            RFSA(physics[i + 1]) if rfsa and i else nn.Identity() for i in range(self.strides)
        )
        self.enter = nn.ModuleList(Anchor(widths[i], physics[i + 1]) for i in range(self.strides))
        self.leave = nn.ModuleList(
            Anchor(widths[i], physics[i + 1]) for i in range(min(self.strides, len(widths) - 1))
        )
        self.align = nn.ModuleList(
            nn.Conv2d(widths[i], physics[i + 1], 1) for i in range(self.strides)
        )
        self.out = nn.Sequential(
            norm(self.dim), nn.SiLU(), nn.Conv2d(self.dim, 4, 3, padding=1), nn.PixelShuffle(2)
        )
        nn.init.zeros_(self.out[2].weight)
        nn.init.zeros_(self.out[2].bias)

    def condition(self, features):
        return tuple(layer(features[i + 1]) for i, layer in enumerate(self.rfsa))

    def forward(self, noisy, t, initial, x, z):
        emb = self.time(time_embedding(t.float(), self.dim))

        def enter(h, i, decoding):
            gates = self.leave if decoding else self.enter
            return gates[i](h, z[i]) if i < len(gates) else h

        h = self.stem(torch.cat((noisy, initial * 2 - 1, x), 1))
        h, skips, _ = self.body(h, emb, enter)
        alignment = noisy.new_zeros(())
        if self.training:
            # Representation alignment: denoiser features point toward the physics features.
            for i, project in enumerate(self.align):
                value = F.cosine_similarity(project(skips[i]).float(), z[i].detach().float(), dim=1)
                alignment = alignment + (1 - value).mean() / self.strides
        return self.out(h), alignment


# The single-network objective generates (field - SINGLE_MEAN) / SINGLE_STD.
SINGLE_MEAN, SINGLE_STD = 0.15, 0.2


class DualUNet(nn.Module):
    """objective: 'diffusion' (VP, sampled by DDIM or DPM-Solver), 'flow', 'none', or
    'flow-single', where one network replaces the pair and a flow draws the field from noise.
    """

    def __init__(self, size="base", *, objective="diffusion", rfsa=True, anchor=True, scale=0.02):
        super().__init__()
        if objective not in ("diffusion", "flow", "none", "flow-single"):
            raise ValueError("Unknown objective")
        kw = SIZES[size]
        if objective in ("diffusion", "flow") and "second" not in kw:
            raise ValueError(f"Size {size} has no second network (objectives none, flow-single)")
        self.objective, self.scale = objective, scale
        widths = kw["widths"]
        attention = tuple(range(len(widths) - kw.get("attention", 2), len(widths)))
        # v2 clips its anchor before denoising. The mini diffusion experiments
        # conditioned on the raw anchor and clipped only after adding the residual.
        self.clip_anchor = size != "mini-diffusion"
        self.single = objective == "flow-single"
        if self.single:
            # the only network, kept under this name so that checkpoints agree
            self.physics = SingleNet(CHANNELS, widths, kw["depths"], attention)
            self.generator = None
        else:
            self.physics = PhysicsNet(CHANNELS, widths, kw["depths"], attention)
            self.generator = (
                DiffusionNet(
                    CHANNELS, widths, kw["second"], kw["second_depths"], rfsa=rfsa, anchor=anchor
                )
                if objective != "none"
                else None
            )
        betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
        self.register_buffer("alpha", torch.cumprod(1 - betas, 0).float(), persistent=False)

    def corrupt(self, clean, noise, t):
        """Forward process. t is a training index in [0, 999]."""
        if self.objective in ("flow", "flow-single"):
            a = (t.float() + 1) / 1000
            return (1 - a[:, None, None, None]) * clean + a[:, None, None, None] * noise
        a = self.alpha[t][:, None, None, None]
        return a.sqrt() * clean + (1 - a).sqrt() * noise

    def forward(self, x, state=None, t=None):
        """Training pass. state is a callable of the detached initial field, or None. For
        'flow-single' it is a callable without argument that returns the noisy field."""
        if self.single:
            return SINGLE_MEAN + SINGLE_STD * self.physics(x, state(), t).float(), None, None
        value, features = self.physics(x)
        if self.generator is None or state is None:
            return value, None, None
        anchor = value.detach().float()
        z = self.generator.condition(features)
        clean, alignment = self.generator(state(anchor), t, anchor, x, z)
        return value, clean, alignment

    def sample_single(self, x, noise, steps):
        def predict(state, index):
            t = torch.full((len(x),), index, device=x.device)
            return self.physics(x, state, t).float()

        def field(clean):
            return (SINGLE_MEAN + SINGLE_STD * clean).clamp(0, 1)

        clean = first = predict(noise, 999)
        state = noise
        for i in range(1, steps):  # Euler steps of the flow from noise to the field
            now, later = 1 - (i - 1) / steps, 1 - i / steps
            state = state - (now - later) * (state - clean) / now
            clean = predict(state, round(1000 * later) - 1)
        return field(clean), field(first)

    @torch.no_grad()
    def sample(self, x, noise, *, steps=1, solver="ddim"):
        """Return the sampled field and the first network's estimate, both in [0, 1]."""
        if self.single:
            return self.sample_single(x, noise, steps)
        value, features = self.physics(x)
        value = value.float()
        initial = value.clamp(0, 1)
        if self.generator is None:
            return initial, initial
        if self.clip_anchor:
            value = initial
        z = self.generator.condition(features)

        def predict(state, t):
            return self.generator(state, t, value, x, z)[0].float()

        if self.objective == "flow":
            state = noise
            times = [1 - i / steps for i in range(steps + 1)]
            for now, later in pairwise(times):
                t = torch.full((len(x),), round(1000 * now) - 1, device=x.device)
                clean = predict(state, t)
                state = clean if later == 0 else state - (now - later) * (state - clean) / now
        else:
            state = VPPlan(self.alpha, solver, "sample", steps).solve(noise, predict)
        return (value + self.scale * state).clamp(0, 1), initial
