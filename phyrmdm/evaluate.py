"""Score a trained model on the validation or test maps.

python -m phyrmdm.evaluate --checkpoint ema.pt --data DIR --split test --out DIR
"""

import argparse
import json
from pathlib import Path

import torch

from .dataset import digest
from .fields import Fields
from .infer import load
from .train import evaluate, write_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--views", type=int, choices=[1, 8], default=8)
    p.add_argument("--steps", type=int, default=1, help="solver steps of the second network")
    p.add_argument("--solver", choices=["ddim", "dpm", "dpmpp"], default="ddim")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rate", type=float, help="fixed sampling rate of the sparse task, e.g. 0.01")
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load(args.checkpoint, device)
    data = Fields(args.data, config["task"], args.split, device)
    args.out.mkdir(parents=True, exist_ok=False)
    rows, metrics = evaluate(
        model,
        data,
        config,
        views=args.views,
        steps=args.steps,
        solver=args.solver,
        seed=args.seed,
        rate=args.rate,
    )
    run = {
        "checkpoint": digest(args.checkpoint),
        "task": config["task"],
        "split": args.split,
        "fields": len(rows),
        "views": args.views,
        "steps": args.steps,
        "solver": args.solver,
        "seed": args.seed,
        "rate": args.rate,
    }
    write_rows(args.out / "samples.csv", rows)
    (args.out / "metrics.json").write_text(json.dumps({"run": run, "metrics": metrics}, indent=2))
    print(json.dumps({"run": run, "metrics": metrics}))


if __name__ == "__main__":
    main()
