"""How far is each protocol v12 tool from the training tools, as a shape?

A tool's shape is summarised by the distances between random pairs of its surface
points (the D2 shape distribution), which does not depend on where or how the shape is
held. The distance between two tools is the mean difference of their sorted pair
distances (cm); a tool's novelty is its distance to the nearest of the 384 tools of the
two 256-tool training banks (natural and stretched). Coarse on purpose: it sees size and
layout, not details such as the spikes of a star. The earlier 48 test tools are measured
too, for comparison. Descriptive only: no tool is chosen or left out by it.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

POINTS, PAIRS = 1024, 40000


def pair_distances(points) -> np.ndarray:
    """Sorted distances (cm) of the same random point pairs for every tool."""
    i, j = np.random.default_rng(0).integers(0, len(points), (2, PAIRS))
    return np.sort(np.linalg.norm(points[i] - points[j], axis=1)) * 100


def describe(seed: int) -> np.ndarray:
    from effector_geometry.geometry import sample_surface
    from effector_geometry.mjlab_scene import mesh_parts
    from effector_geometry.protocol import protocol_tool

    return pair_distances(sample_surface(mesh_parts(protocol_tool(seed)), POINTS, seed)[0])


def main():
    from effector_geometry.protocol import (
        NOVEL_EVAL_TOOLS,
        NOVEL_GROUPS,
        SCALING_BANK,
        SCALING_STRETCH_BANK,
        SCALING_TEST_TOOLS,
    )

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")
    training = sorted(set(SCALING_BANK[:256]) | set(SCALING_STRETCH_BANK))
    tested = SCALING_TEST_TOOLS + NOVEL_EVAL_TOOLS
    with ProcessPoolExecutor(args.workers) as pool:
        curves = list(pool.map(describe, [*training, *tested], chunksize=4))
    bank = np.array(curves[: len(training)])
    novelty = {
        seed: float(np.abs(bank - curve).mean(axis=1).min())
        for seed, curve in zip(tested, curves[len(training) :])
    }
    for name, tools in {"Earlier test tools": SCALING_TEST_TOOLS, **NOVEL_GROUPS}.items():
        values = [novelty[t] for t in tools]
        print(f"{name:<19s} median {np.median(values):.2f} cm, "
              f"range {min(values):.2f}-{max(values):.2f}")  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(novelty, indent=2) + "\n")


if __name__ == "__main__":
    main()
