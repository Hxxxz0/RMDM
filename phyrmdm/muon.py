"""Momentum SGD with orthogonalized matrix updates (Muon) for the weight tensors."""

from collections import defaultdict

import torch


@torch.no_grad()
def orthogonalize(x, steps=5):
    """Newton-Schulz iteration toward the nearest semi-orthogonal matrix, batched."""
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.mT
    x = x / (x.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    for _ in range(steps):
        a = x @ x.mT
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.95, weight_decay=1e-4):
        super().__init__(params, {"lr": lr, "momentum": momentum, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            shapes = defaultdict(list)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p, memory_format=torch.contiguous_format)
                buf = state["momentum"]
                buf.lerp_(p.grad, 1 - group["momentum"])
                update = p.grad.lerp(buf, group["momentum"]).reshape(len(p), -1)
                shapes[update.shape].append((p, update))
            for shape, items in shapes.items():
                batch = orthogonalize(torch.stack([u for _, u in items]).float())
                batch *= 0.2 * max(shape) ** 0.5
                for (p, _), u in zip(items, batch):
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(u.reshape(p.shape), alpha=-group["lr"])
