"""Reconstruct the radio map of one scene from PNG inputs.

    python -m phyrmdm.predict --checkpoint ema.pt --buildings b.png --tx tx.png --out map.png

Cars are needed by drm weights, samples and their mask by sparse weights. Images are
256 x 256 in the RadioMapSeer conventions. The output uses the dataset gray coding.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .dataset import SIDE
from .features import normalize_gain
from .infer import load, reconstruct


def read(path):
    with Image.open(path) as im:
        if im.size != (SIDE, SIDE):
            raise ValueError(f"{path} must be 256x256")
        return np.array(im.convert("L"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--buildings", type=Path, required=True)
    p.add_argument("--tx", type=Path, required=True, help="antenna image with one set pixel")
    p.add_argument("--cars", type=Path)
    p.add_argument("--samples", type=Path, help="measured gain image (sparse task)")
    p.add_argument("--sample-mask", type=Path, help="nonzero where measured (sparse task)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--views", type=int, choices=[1, 8], default=8)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--solver", choices=["ddim", "dpm", "dpmpp"], default="ddim")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load(args.checkpoint, device)
    task = config["task"]
    if task == "drm" and args.cars is None:
        p.error("These weights need --cars")
    if task == "sparse" and (args.samples is None or args.sample_mask is None):
        p.error("These weights need --samples and --sample-mask")

    buildings = (read(args.buildings) > 0).astype(np.uint8)
    cars = (read(args.cars) > 0).astype(np.uint8) if args.cars else np.zeros_like(buildings)
    y, x = np.nonzero(read(args.tx))
    if len(x) != 1:
        p.error("The transmitter image must contain exactly one set pixel")

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    cells = tensor(np.stack([buildings, cars])[None]).float()
    source = torch.zeros((1, 1, SIDE, SIDE), device=device)
    source[0, 0, y[0], x[0]] = 1
    mask = samples = None
    if task == "sparse":
        mask = tensor((read(args.sample_mask) > 0)[None, None]).float()
        samples = normalize_gain(tensor(read(args.samples)[None, None]).float()) * mask
    field, _ = reconstruct(
        model,
        task,
        cells,
        source,
        keys=[0],
        mask=mask,
        samples=samples,
        views=args.views,
        steps=args.steps,
        solver=args.solver,
        seed=args.seed,
    )
    gain = field[0, 0].cpu().numpy()
    # The dataset stores gain g in [0, 1] as gray 255 (0.2 + 0.8 g), zero below the floor.
    gray = np.where(gain > 0, np.round(255 * (0.2 + 0.8 * gain)), 0).astype(np.uint8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(gray).save(args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
