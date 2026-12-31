"""Reconstruction shared by validation, testing and single-scene prediction."""

import torch

from .features import build_inputs, consistent_gain, restore


def load(checkpoint, device):
    """Return the model in evaluation mode and the training configuration."""
    from .model import DualUNet

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    model = DualUNet(
        config["size"],
        objective=config["objective"],
        rfsa=config["rfsa"],
        anchor=config["anchor"],
        scale=config["scale"],
    )
    model.load_state_dict(state["ema"])
    return model.to(device, memory_format=torch.channels_last).eval(), config


@torch.inference_mode()
def reconstruct(
    model,
    task,
    cells,
    source,
    *,
    keys,
    mask=None,
    samples=None,
    views=8,
    steps=1,
    solver="ddim",
    seed=42,
):
    """Average the registered symmetries. keys (one integer per field) fix the noise.

    Returns the final field and the first network's estimate, both (B, 1, H, W).
    """
    if task == "sparse":
        if mask is None or samples is None:
            raise ValueError("Sparse reconstruction requires a mask and samples")
        samples = torch.where(mask > 0, samples, 0.0)
    device = cells.device
    total = first = 0
    for op in range(views):
        x = build_inputs(task, cells, source, op, mask=mask, samples=samples).to(
            memory_format=torch.channels_last
        )
        noise = torch.stack(
            [
                torch.randn(
                    (1, *x.shape[-2:]),
                    generator=torch.Generator(device).manual_seed(seed * 1000003 + key * 8 + op),
                    device=device,
                )
                for key in keys
            ]
        )
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            value, initial = model.sample(x, noise, steps=steps, solver=solver)
        total = total + restore(value.float(), op)
        first = first + restore(initial.float(), op)
    total, first = total / views, first / views
    if task == "sparse":
        total = consistent_gain(total, mask, samples)
        first = consistent_gain(first, mask, samples)
    return total, first
