"""Freeze paired straight/curve path scenarios for scripted checks or evaluation.

Each straight path shares its start and end with the curve of the same index.
Use a seed reserved for evaluation, never one used for training, and keep the
file with the run artifacts. Existing files are never overwritten.
"""

import argparse
from pathlib import Path

from effector_geometry.paths import paired_scenarios, save_scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=32, help="Scenarios per family")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    scenarios = paired_scenarios(args.count, args.seed)
    save_scenarios(scenarios, args.out)
    print(f"Wrote {args.count} straight and {args.count} curve scenarios to {args.out}")


if __name__ == "__main__":
    main()
