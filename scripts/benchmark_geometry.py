"""Measure CPU tool generation, validation, and point-cloud sampling."""

import argparse
import json
import time

import numpy as np

from effector_geometry import generate
from effector_geometry.geometry import sample_surface
from effector_geometry.validation import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--points", type=int, default=1024)
    args = parser.parse_args()
    if args.count <= 0 or args.seed < 0 or args.points <= 0:
        parser.error("count and points must be positive; seed must be non-negative")
    timings = {"generate_seconds": [], "validate_seconds": [], "surface_seconds": []}
    attempts = []
    for seed in range(args.seed, args.seed + args.count):
        start = time.perf_counter()
        tool = generate(seed)
        generated = time.perf_counter()
        validate(tool)
        validated = time.perf_counter()
        sample_surface(tool, args.points, seed + 1_000_003)
        finished = time.perf_counter()
        timings["generate_seconds"].append(generated - start)
        timings["validate_seconds"].append(validated - generated)
        timings["surface_seconds"].append(finished - validated)
        attempts.append(tool.attempt)
    summary = {
        key: {"mean": float(np.mean(value)), "p95": float(np.quantile(value, 0.95))}
        for key, value in timings.items()
    }
    summary.update(
        count=args.count,
        first_seed=args.seed,
        points=args.points,
        resampled=sum(attempt > 0 for attempt in attempts),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
