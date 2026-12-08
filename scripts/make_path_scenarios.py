"""Freeze paired straight/curve path scenarios for scripted checks or evaluation.

Each straight path shares its start and end with the curve of the same index. With
--new-paths, write protocol v14's new kinds of path (``paths.NEW_PATHS``) instead, made
from the paths the same seed and count give without it.
Use a seed reserved for evaluation, never one used for training, and keep the
file with the run artifacts. Existing files are never overwritten.
"""

import argparse
from pathlib import Path

from effector_geometry.paths import new_path_scenarios, paired_scenarios, save_scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=32, help="Scenarios per family")
    parser.add_argument("--new-paths", action="store_true", help="Protocol v14's kinds of path")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    make = new_path_scenarios if args.new_paths else paired_scenarios
    scenarios = make(args.count, args.seed)
    save_scenarios(scenarios, args.out)
    print(f"Wrote {args.count} scenarios each of {', '.join(scenarios['families'])} to {args.out}")


if __name__ == "__main__":
    main()
