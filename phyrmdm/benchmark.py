"""Benchmark one static map, including feature construction and excluding file I/O."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .export import StaticMap, examples
from .infer import load


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--backend", choices=["cpu", "cuda", "graph", "onnx"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--runs", type=int, default=100)
    args = p.parse_args(argv)
    if min(args.threads, args.warmup, args.runs) < 1:
        p.error("Thread, warmup and run counts must be positive")
    torch.set_num_threads(args.threads)
    gpu = args.backend in ("cuda", "graph")
    device = torch.device("cuda" if gpu else "cpu")
    a, b = (x.to(device) for x in next(examples()))
    version = str(torch.__version__)
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16, enabled=gpu):
        if args.backend == "onnx":
            import onnxruntime as ort

            opt = ort.SessionOptions()
            opt.intra_op_num_threads = args.threads
            session = ort.InferenceSession(
                str(args.checkpoint), opt, providers=["CPUExecutionProvider"]
            )
            inputs = {"buildings": a.numpy(), "tx": b.numpy()}
            version = ort.__version__

            def predict():
                return session.run(["gain"], inputs)[0]

        else:
            model, cfg = load(args.checkpoint, device)
            if cfg["task"] != "srm" or cfg["objective"] != "none":
                p.error("Expected a static regression checkpoint")
            module = StaticMap(model).eval()

            def predict():
                return module(a, b)

        if args.backend == "graph":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    predict()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = predict()
            graph.replay()
            torch.testing.assert_close(result, predict(), rtol=0.01, atol=0.002)
            predict = graph.replay
        for _ in range(args.warmup):
            predict()
        if gpu:
            torch.cuda.synchronize()
        times = []
        for _ in range(args.runs):
            start = time.perf_counter()
            predict()
            if gpu:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
    print(
        json.dumps(
            {
                "backend": args.backend,
                "version": version,
                "views": 1,
                "batch": 1,
                "device": torch.cuda.get_device_name() if gpu else "cpu",
                "dtype": "bf16 autocast" if gpu else "fp32",
                "threads": args.threads,
                "warmup": args.warmup,
                "runs": args.runs,
                "median_ms": float(np.median(times)),
                "p95_ms": float(np.percentile(times, 95)),
            }
        )
    )


if __name__ == "__main__":
    main()
