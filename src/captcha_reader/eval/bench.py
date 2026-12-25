"""Latency of decoding and of inference, measured separately on this machine."""

import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from captcha_reader.data.contract import DatasetError, load_spec, read_split
from captcha_reader.data.preprocess import load_pixels, normalise
from captcha_reader.train.checkpoint import load_model

BATCHES = (1, 32)


def hardware() -> str:
    if sys.platform == "darwin":
        name = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        if name:
            return name
    return platform.processor() or platform.machine()


def percentiles(call, rounds: int, warm_up: int = 5) -> dict:
    for _ in range(warm_up):
        call()
    times = []
    for _ in range(rounds):
        started = time.perf_counter()
        call()
        times.append((time.perf_counter() - started) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def peak_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)  # bytes on macOS, KB on Linux


def bench(run: Path, data: Path, threads: int = 1, rounds: int = 50) -> dict:
    torch.set_num_threads(threads)
    model, trained = load_model(run)
    size = trained.config.input_size
    rows, problems = read_split(data, "test", load_spec(data))
    if problems:
        raise DatasetError("\n".join(problems))
    paths = [Path(data) / r.image for r in rows]
    result = {"hardware": hardware(), "threads": threads, "runtime": "torch CPU"}
    result["decode_and_resize_one"] = percentiles(lambda: load_pixels(paths[0], *size), rounds)
    for batch in BATCHES:
        pixels = np.stack([load_pixels(paths[i % len(paths)], *size) for i in range(batch)])
        x = torch.from_numpy(normalise(pixels))
        with torch.no_grad():
            result[f"inference_batch_{batch}"] = percentiles(lambda x=x: model(x), rounds)
    result["peak_rss_mb"] = round(peak_rss_mb())
    return result
