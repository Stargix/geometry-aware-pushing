"""Describe and time a protocol v5 training bank, or list the stretched bank's seeds.

``--bank tools1024`` (any key of ``SCALING_ARMS``) builds every tool as training
does and prints the time of each per-tool step (generation, mesh conversion,
surface samples, augmentation bank, start posture with ``--panda-xml``), the
bank's length and lever-arm range, and how many tools lie beyond the 16 training
tools' range. ``--stretch`` lists the first 128 generator seeds from 3000 up whose
length or lever arm exceeds that range: the list frozen in
``SCALING_STRETCH_SEEDS``.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from effector_geometry.descriptors import tool_descriptors
from effector_geometry.geometry import sample_surface
from effector_geometry.geometry_encoder import AUGMENT_BANK_POINTS, tool_point_cloud_features
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.protocol import (
    SCALING_ARMS,
    SCALING_RANGE_LENGTH,
    SCALING_RANGE_LEVER,
    protocol_tool,
)

STRETCH_START, STRETCH_COUNT = 3000, 128


def beyond_range(descriptors) -> bool:
    return (
        descriptors["length"] > SCALING_RANGE_LENGTH
        or descriptors["lever_arm"] > SCALING_RANGE_LEVER
    )


def stretch_seeds(start=STRETCH_START, count=STRETCH_COUNT):
    """The first ``count`` generator seeds from ``start`` beyond the 16-tool range."""
    seeds, seed = [], start
    while len(seeds) < count:
        if beyond_range(tool_descriptors(protocol_tool(seed))):
            seeds.append(seed)
        seed += 1
    return tuple(seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", choices=SCALING_ARMS)
    parser.add_argument("--panda-xml", type=Path, help="Also time the start postures")
    parser.add_argument("--stretch", action="store_true", help="List the stretched seeds")
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Also report length and lever-arm ranges (~2 s/tool)",
    )
    args = parser.parse_args()
    if args.stretch:
        print(list(stretch_seeds()))
        return
    if args.bank is None:
        parser.error("give --bank or --stretch")

    seeds = SCALING_ARMS[args.bank]
    times = {"generate": 0.0, "mesh parts": 0.0, "surface samples": 0.0, "augmentation bank": 0.0}
    if args.panda_xml:
        from effector_geometry.mjlab_scene import start_posture

        times["start posture"] = 0.0
    lengths, levers = [], []
    for seed in seeds:
        t = time.perf_counter()
        tool = protocol_tool(seed)
        times["generate"] += time.perf_counter() - t
        t = time.perf_counter()
        mesh = mesh_parts(tool)
        times["mesh parts"] += time.perf_counter() - t
        t = time.perf_counter()
        sample_surface(mesh, count=128, seed=mesh.seed)
        times["surface samples"] += time.perf_counter() - t
        t = time.perf_counter()
        tool_point_cloud_features(mesh, count=AUGMENT_BANK_POINTS)
        times["augmentation bank"] += time.perf_counter() - t
        if args.panda_xml:
            t = time.perf_counter()
            start_posture(args.panda_xml, mesh)
            times["start posture"] += time.perf_counter() - t
        if args.describe:
            d = tool_descriptors(tool)
            lengths.append(d["length"])
            levers.append(d["lever_arm"])
    print(f"bank {args.bank}: {len(seeds)} tools")
    for name, total in times.items():
        print(f"  {name:18s} {total:8.1f} s total, {1000 * total / len(seeds):7.1f} ms per tool")
    if not args.describe:
        return
    lengths, levers = np.array(lengths), np.array(levers)
    beyond = (lengths > SCALING_RANGE_LENGTH) | (levers > SCALING_RANGE_LEVER)
    print(
        f"  length {100 * lengths.min():.1f}-{100 * lengths.max():.1f} cm, "
        f"lever arm {100 * levers.min():.1f}-{100 * levers.max():.1f} cm"
    )
    print(
        f"  beyond the 16 training tools' range: {int(beyond.sum())} ({100 * beyond.mean():.1f} %)"
    )


if __name__ == "__main__":
    main()
