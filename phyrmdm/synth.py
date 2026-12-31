"""Additional labelled layouts: quadrants of training maps, recombined and labelled by a model.

python -m phyrmdm.synth --data DIR --teacher srm.pt --out DIR --count 2000

Each layout takes its four quadrants from four training maps. Its transmitters are transmitter
positions of the maps that own the quadrants. Only training maps are read. The label of every
field is the 8-view prediction of the teacher. Shards from several processes can share one
directory when their first indices differ, for example 0 and 1000.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from .dataset import SPLITS
from .infer import load, reconstruct

SEED = 2026
TX = 20  # transmitters per layout
HALF = 128  # a quadrant is 128 x 128 pixels
QUADRANTS = [
    (slice(0, HALF), slice(0, HALF)),
    (slice(0, HALF), slice(HALF, 2 * HALF)),
    (slice(HALF, 2 * HALF), slice(0, HALF)),
    (slice(HALF, 2 * HALF), slice(HALF, 2 * HALF)),
]


def quadrant_positions(packed):
    """Flat pixel indices of the transmitters of one map, grouped by quadrant."""
    t, y, x = np.nonzero(np.unpackbits(packed, axis=2))
    if not np.array_equal(t, np.arange(len(packed))):
        raise ValueError("Expected one transmitter pixel per field")
    quadrant = (y >= HALF) * 2 + (x >= HALF)
    return [(y * 2 * HALF + x)[quadrant == k] for k in range(4)]


def layout(index, buildings, positions, train, tx=TX):
    """Building raster, transmitter pixels and source maps of layout number index.

    buildings(m) returns the (256, 256) building raster of map m and positions(m) the
    transmitter pixels of m grouped by quadrant.
    """
    rng = np.random.default_rng([SEED, index])
    maps = rng.choice(train, 4, replace=False)
    raster = np.zeros((2 * HALF, 2 * HALF), np.uint8)
    for k, m in enumerate(maps):
        raster[QUADRANTS[k]] = buildings(int(m))[QUADRANTS[k]]
    chosen = []
    while len(chosen) < tx:
        k = int(rng.integers(4))
        pixel = int(rng.choice(positions(int(maps[k]))[k]))
        if pixel not in chosen:
            chosen.append(pixel)
    return raster, np.array(chosen, np.int64), maps


def gray(gain):
    """Gain in [0, 1] as dataset gray levels: zero below the noise floor."""
    floor = 0.5 / (255 * 0.8)
    return torch.where(gain > floor, (255 * (0.2 + 0.8 * gain)).round(), 0.0).to(torch.uint8)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True, help="packed dataset directory")
    p.add_argument("--teacher", type=Path, required=True, help="weights of the labelling model")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first", type=int, default=0, help="index of the first layout")
    p.add_argument("--count", type=int, default=2000, help="number of layouts")
    p.add_argument("--chunk", type=int, default=2, help="layouts labelled at once")
    p.add_argument("--compile", action="store_true")
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    masks = np.load(args.data / "masks.npy", mmap_mode="r")
    packed = np.load(args.data / "tx.npy", mmap_mode="r")
    train = np.array(SPLITS["train"])
    cache = {}

    def positions(m):
        if m not in cache:
            cache[m] = quadrant_positions(packed[m - 1])
        return cache[m]

    model, config = load(args.teacher, device)
    if config["task"] != "srm" or config["objective"] != "diffusion":
        p.error("Expected the v2 SRM diffusion teacher")
    # Reproduce the synthetic training labels. This differs from v2 evaluation,
    # which clips the initial field before residual denoising.
    model.clip_anchor = False
    if args.compile:
        for part in (model.physics, model.generator):
            if part is not None:
                part.compile()

    n, side = args.count, 2 * HALF
    cells_out = np.zeros((n, 2, side, side), np.uint8)
    source_out = np.zeros((n, TX), np.int64)
    maps_out = np.zeros((n, 4), np.int32)
    tag = f"{args.first:05d}"
    gain_out = np.lib.format.open_memmap(
        args.out / f"gain_{tag}.npy", "w+", np.uint8, (n, TX, side, side)
    )
    for a in range(0, n, args.chunk):
        items = [
            layout(args.first + i, lambda m: masks[m - 1, 0], positions, train)
            for i in range(a, min(a + args.chunk, n))
        ]
        cells = torch.zeros((len(items) * TX, 2, side, side), device=device)
        source = torch.zeros((len(items) * TX, side * side), device=device)
        for j, (raster, chosen, maps) in enumerate(items):
            cells_out[a + j, 0], source_out[a + j], maps_out[a + j] = raster, chosen, maps
            cells[j * TX : (j + 1) * TX, 0] = torch.from_numpy(raster).to(device)
            source[j * TX : (j + 1) * TX].scatter_(
                1, torch.from_numpy(chosen).to(device)[:, None], 1.0
            )
        keys = [(args.first + a) * TX + k for k in range(len(cells))]
        predicted, _ = reconstruct(model, "srm", cells, source.view(-1, 1, side, side), keys=keys)
        labels = gray(predicted.clamp(0, 1)[:, 0])
        gain_out[a : a + len(items)] = labels.view(len(items), TX, side, side).cpu().numpy()
        if a % 100 == 0:
            print(f"{a + len(items)}/{n} layouts", flush=True)
    gain_out.flush()
    np.save(args.out / f"cells_{tag}.npy", cells_out)
    np.save(args.out / f"source_{tag}.npy", source_out)
    np.save(args.out / f"maps_{tag}.npy", maps_out)


if __name__ == "__main__":
    main()
