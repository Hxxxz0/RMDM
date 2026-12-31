"""Train the dual U-Net from scratch.

    python -m phyrmdm.train --task srm --data DIR --out runs/srm
    torchrun --nproc_per_node 4 -m phyrmdm.train ...      (several devices)

A run writes events.jsonl, last.pt (resumable) and ema.pt (for evaluation).
"""

import argparse
import copy
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from .dataset import REGIONS
from .features import build_inputs, rotate
from .fields import Fields, Joined, Synthetic
from .infer import reconstruct
from .metrics import scores, ssim, summarize
from .model import SINGLE_MEAN, SINGLE_STD, SIZES, DualUNet
from .muon import Muon
from .physics import helmholtz, ray


def field_loss(pred, y, ssim_weight):
    """Per-field relative error, the quantity the benchmark averages, plus structure."""
    power = y.square().mean((1, 2, 3)).clamp_min(0.01)
    loss = ((pred - y).square().mean((1, 2, 3)) * (0.056 / power)).mean()
    if ssim_weight:
        loss = loss + ssim_weight * (1 - ssim(pred, y)).mean()
    return loss


@torch.inference_mode()
def evaluate(model, data, config, *, views=1, steps=1, solver="ddim", seed=42, batch=16, rate=None):
    """Score a partition. Noise follows the seed. Sparse measurements are the same in every run."""
    model.eval()
    task, rows = config["task"], []
    for index in torch.arange(len(data), device=data.device).split(batch):
        cells, source, y = data.batch(index)
        mask = data.measurements(index, rate=rate) if task == "sparse" else None
        pred, initial = reconstruct(
            model,
            task,
            cells,
            source,
            keys=index.tolist(),
            mask=mask,
            samples=y * mask if task == "sparse" else None,
            views=views,
            steps=steps,
            solver=solver,
            seed=seed,
        )
        result = scores(pred, y, mask)
        result["initial_nmse"] = (initial - y).square().mean((1, 2, 3)) / result["power"]
        for i, values in zip(index.tolist(), torch.stack(list(result.values()), 1).cpu().tolist()):
            record = {"map": data.ids[i // data.count], "tx": i % data.count}
            rows.append(record | dict(zip(result, values)))
    return rows, summarize(rows)


def training_mask(y):
    """Random sparse measurements: every region of every map draws its own 1-10% rate."""
    rate = torch.rand((len(y), 1, REGIONS, REGIONS), device=y.device) * 0.09 + 0.01
    return (torch.rand_like(y) < F.interpolate(rate, y.shape[-2:], mode="nearest")).float()


def objective(net, model, x, y, args):
    """Loss of one batch: the network or networks, the alignment term and the optional physics term."""
    value_only = args.objective == "none"
    with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda"):
        if value_only:
            value = net(x)[0].float()
            loss = field_loss(value, y, args.ssim)
        else:
            t = torch.randint(1000, (len(x),), device=x.device)
            end = torch.rand(len(x), device=x.device) < 0.5
            t = torch.where(end, 999, t)

            def state(anchor):
                clean = (y - anchor) / args.scale
                noise = torch.randn_like(clean)
                # Half of the batch starts from pure noise, as at inference.
                mixed = model.corrupt(clean, noise, t)
                return torch.where(end[:, None, None, None], noise, mixed)

            if args.objective == "flow-single":

                def scene():
                    clean = (y - SINGLE_MEAN) / SINGLE_STD
                    noise = torch.randn_like(clean)
                    mixed = model.corrupt(clean, noise, t)
                    return torch.where(end[:, None, None, None], noise, mixed)

                value = net(x, scene, t)[0].float()
                loss = field_loss(value, y, args.ssim)
            else:
                value, clean, alignment = net(x, state, t)
                value = value.float()
                final = value.detach() + args.scale * clean.float()
                loss = (
                    field_loss(value, y, args.ssim)
                    + field_loss(final, y, args.ssim)
                    + args.align * alignment.float()
                )
    # The physics term constrains the first network, whose representations
    # condition the second one.
    if args.pinn == "helmholtz":
        walls = torch.maximum(x[:, :4].mean(1, keepdim=True), x[:, 4:8].mean(1, keepdim=True))
        loss = loss + args.pinn_weight * helmholtz(value, walls.float(), x[:, 8:9].float())
    elif args.pinn == "ray":
        loss = loss + args.pinn_weight * ray(value, x)
    return loss


def resolve_physics(args):
    """Fill in the physics defaults. The ray term knows buildings only, not vehicle shadows."""
    if args.pinn is None:
        args.pinn = "none" if args.task == "drm" else "ray"
    if args.pinn == "ray" and args.task == "drm":
        raise SystemExit("The ray term does not describe vehicle shadows")
    if args.pinn_weight is None:
        args.pinn_weight = 1.0 if args.pinn == "ray" else 0.02
    return args


def public_config(config):
    """The configuration stored with released weights, without machine-local paths."""
    return {k: v for k, v in config.items() if k not in ("data", "out", "init", "synth")}


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=["srm", "drm", "sparse"], default="srm")
    p.add_argument("--data", type=Path, required=True, help="packed dataset directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, help="start from the weights of another run")
    p.add_argument("--size", choices=SIZES, default="base")
    p.add_argument(
        "--objective", choices=["diffusion", "flow", "flow-single", "none"], default="diffusion"
    )
    p.add_argument("--steps", type=int, default=80000)
    p.add_argument("--batch", type=int, default=16, help="samples per device")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--ssim", type=float, default=0.002, help="weight of the structural term")
    p.add_argument("--align", type=float, default=2e-5, help="representation alignment weight")
    p.add_argument(
        "--pinn",
        choices=["ray", "helmholtz", "none"],
        help="physics loss of the first network; default ray, none for drm",
    )
    p.add_argument("--pinn-weight", type=float, help="default 1 for ray, 0.02 for helmholtz")
    p.add_argument("--scale", type=float, default=0.02, help="residual standard unit")
    p.add_argument("--no-rfsa", dest="rfsa", action="store_false")
    p.add_argument("--no-anchor", dest="anchor", action="store_false")
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--val-every", type=int, default=2000)
    p.add_argument("--val-tx", type=int, default=8)
    p.add_argument("--synth", type=Path, help="directory of additional labelled layouts")
    p.add_argument("--final-views", type=int, choices=[1, 8], default=8)
    p.add_argument("--compile", action="store_true", help="compile the networks (needs triton)")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv=None):
    args = resolve_physics(parser().parse_args(argv))
    expected = {
        "mini-flow": "flow-single",
        "mini-diffusion": "diffusion",
        "mini": "none",
        "small": "none",
    }
    if args.size in expected and args.objective != expected[args.size]:
        raise SystemExit(f"Use --objective {expected[args.size]} for --size {args.size}")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)

    def log(event, **values):
        if rank:
            return
        line = json.dumps({"event": event, "time": time.time()} | values)
        print(line, flush=True)
        with (args.out / "events.jsonl").open("a") as f:
            f.write(line + "\n")

    train = Fields(args.data, args.task, "train", device)
    if args.synth:
        if args.task == "drm":
            raise SystemExit("Additional layouts carry no cars")
        train = Joined(train, Synthetic(args.synth, device))
    val = Fields(args.data, args.task, "val", device, tx=args.val_tx)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    model = DualUNet(
        args.size,
        objective=args.objective,
        rfsa=args.rfsa,
        anchor=args.anchor,
        scale=args.scale,
    ).to(device, memory_format=torch.channels_last)
    if args.init:
        state = torch.load(args.init, map_location="cpu", weights_only=True)["ema"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        log("init", source=str(args.init), missing=len(missing), unexpected=len(unexpected))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    if args.compile:
        # In-place compilation keeps parameter names, so checkpoints are unchanged.
        for net_ in (model, ema):
            for part in (net_.physics, net_.generator):
                if part is not None:
                    part.compile()
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    if args.optimizer == "muon":
        optimizers = [
            Muon(matrices, lr=2 * args.lr),
            torch.optim.AdamW(vectors, lr=args.lr, weight_decay=0, fused=True),
        ]
    else:
        optimizers = [
            torch.optim.AdamW(
                [{"params": matrices}, {"params": vectors, "weight_decay": 0}],
                lr=args.lr,
                weight_decay=0.01,
                betas=(0.9, 0.95),
                fused=True,
            )
        ]
    bases = [[g["lr"] for g in o.param_groups] for o in optimizers]
    start = 0
    last = args.out / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Cannot resume with changed training arguments. Choose a new --out.")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        for o, s in zip(optimizers, state["optimizers"]):
            o.load_state_dict(s)
        start = state["step"]
    net = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    total = args.batch * world
    per_epoch = len(train) // total
    parameters = sum(p.numel() for p in model.parameters())
    log("start", step=start, world=world, parameters=parameters, config=config)
    order, tick, seen = None, time.perf_counter(), 0
    for step in range(start, args.steps):
        epoch, offset = divmod(step, per_epoch)
        if order is None or offset == 0:
            order = np.random.default_rng([args.seed, epoch]).permutation(len(train))
        index = torch.from_numpy(order[offset * total : (offset + 1) * total][rank::world].copy())
        index = index.to(device)
        op = int(np.random.default_rng([args.seed, step, rank]).integers(8))
        torch.manual_seed(args.seed * 1000003 + step * world + rank)
        cells, source, label = train.batch(index)
        mask = samples = None
        if args.task == "sparse":
            mask = training_mask(label)
            samples = label * mask
        x = build_inputs(
            args.task,
            cells,
            source,
            op,
            mask=mask,
            samples=samples,
        ).to(memory_format=torch.channels_last)
        y = rotate(label, op)
        warm = max(1, min(1000, args.steps // 20))
        progress = max(step - warm, 0) / max(args.steps - warm, 1)
        factor = (
            (step + 1) / warm if step < warm else 0.01 + 0.495 * (1 + math.cos(math.pi * progress))
        )
        for o, base in zip(optimizers, bases):
            for group, lr in zip(o.param_groups, base):
                group["lr"] = lr * factor
        model.train()
        loss = objective(net, model, x, y, args)
        for o in optimizers:
            o.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch._assert_async(torch.isfinite(norm), "Nonfinite update")
        for o in optimizers:
            o.step()
        with torch.no_grad():
            decay = min(args.ema, (step + 1) / (step + 100))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
        seen += total
        done = step + 1
        if done % 200 == 0:
            log(
                "train",
                step=done,
                loss=float(loss.detach()),
                samples_s=round(seen / (time.perf_counter() - tick), 1),
                epochs=round(done / per_epoch, 2),
            )
        if done % args.val_every == 0 or done == args.steps:
            if rank == 0:
                _, metrics = evaluate(ema, val, config)
                log("validation", step=done, **metrics)
                checkpoint = {
                    "step": done,
                    "config": config,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizers": [o.state_dict() for o in optimizers],
                }
                torch.save(checkpoint, last.with_suffix(".tmp"))
                os.replace(last.with_suffix(".tmp"), last)
            if world > 1:
                dist.barrier()
            tick, seen = time.perf_counter(), 0
    if rank == 0:
        weights = {"config": public_config(config), "ema": ema.state_dict()}
        torch.save(weights, args.out / "ema.pt")
        full = Fields(args.data, args.task, "val", device)
        rows, metrics = evaluate(ema, full, config, views=args.final_views)
        write_rows(args.out / "samples.csv", rows)
        log("complete", step=args.steps, views=args.final_views, **metrics)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
