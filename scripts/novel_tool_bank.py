"""Choose protocol v12's new tools: the first seeds of each family that can push.

No policy is involved. Candidates are taken in seed order (``NOVEL_FIRST_SEEDS``), and
a tool is kept if

1. it has a start posture (``start_posture``: clear of the floor and the disk), and
2. the scripted push of ``check_tool_contacts.py`` (native MuJoCo, the tool moved 12 cm
   towards the disk in three directions, without the arm) moves the disk at least
   ``MIN_PUSH`` in at least one direction. Every earlier test tool checked for this
   rule (200-207, 300-307, 402, 405, 600-607) passes it.

Everyday tools are single designs, so one that fails stops the script. Prints each
candidate's outcome and the lists to copy into ``protocol.NOVEL_TOOLS``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from effector_geometry.mjlab_scene import mesh_parts, start_posture  # noqa: E402
from effector_geometry.protocol import (  # noqa: E402
    NOVEL_FIRST_SEEDS,
    NOVEL_PER_FAMILY,
    NOVEL_TOOLS,
    novel_tool,
)

MIN_PUSH = 0.08


def push_distances(tool, quat) -> list[float]:
    """Disk displacement (m) in native MuJoCo for each direction the tool can push."""
    import mujoco
    from check_tool_contacts import (
        DISTANCE,
        HOLD,
        SPEED,
        TIMESTEP,
        placements,
        run_native,
        scene,
        trajectory,
    )

    cases = [p for p in placements(tool, quat) if p is not None]
    if not cases:
        return []
    model = scene(tool, quat)
    disk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "disk_geom")
    geoms = {i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("tool_")}
    steps = int(round((DISTANCE / SPEED + HOLD) / TIMESTEP))
    paths = [trajectory(offset, direction, height, steps) for offset, height, direction in cases]
    return [float(np.linalg.norm(r["xy"])) for r in run_native(model, paths, geoms, disk)]


def check(panda_xml, tool, quat) -> tuple[bool, str]:
    try:
        start_posture(panda_xml, tool)
    except ValueError as error:
        return False, f"no start posture ({error})"
    moved = push_distances(tool, quat)
    text = "pushes " + (" / ".join(f"{100 * m:.1f}" for m in moved) or "none") + " cm"
    return max(moved, default=0.0) >= MIN_PUSH, text


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panda-xml", type=Path, required=True)
    args = parser.parse_args()
    from check_tool_contacts import mount_pose

    quat = mount_pose(args.panda_xml)
    chosen = {}
    for family, first in NOVEL_FIRST_SEEDS.items():
        seeds, seed = [], first
        while len(seeds) < NOVEL_PER_FAMILY[family]:
            ok, text = check(args.panda_xml, mesh_parts(novel_tool(seed)), quat)
            name = novel_tool(seed).topology
            print(f"{family:<9s} {seed} {name:<28s} {'ok  ' if ok else 'FAIL'} {text}", flush=True)
            if ok:
                seeds.append(seed)
            elif family == "everyday":
                raise SystemExit(f"Everyday tool {name} cannot push: change its design")
            seed += 1
        chosen[family] = tuple(seeds)
    print("\nNOVEL_TOOLS =", chosen)
    print("Matches protocol.NOVEL_TOOLS:", chosen == NOVEL_TOOLS)


if __name__ == "__main__":
    main()
