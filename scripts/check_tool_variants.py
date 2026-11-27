"""Verify that every world of a multi-tool model simulates exactly its own tool (issue #4).

Builds the batched multi-tool task (one mjlab mesh variant per tool, worlds in
equal blocks) and compares each world's tool against a native MuJoCo compile of
that tool alone (``panda_model`` of the ``mesh_parts`` tool, the geometry
multi-tool training uses):

- inertial properties of the tool body: mass, centre of mass (body_ipos) and
  principal moments of inertia (body_inertia);
- collision geometry on the tool body: the active geoms (type, bounding radius,
  axis-aligned box in the geom frame, mesh vertex count) and their placement
  (geom_pos, geom_quat), matched as sorted lists.

Any difference above the tolerances is printed and the script exits with an error.
The conversion to meshes itself is deliberate and documented (``mesh_parts``); this
check is about the batched model not silently changing anything on top of it.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REL_TOL = 1e-4
ABS_TOL = 1e-6  # m, kg m^2


def close(a, b, rel=REL_TOL, abs_=ABS_TOL):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= abs_ + rel * np.abs(b)))


def rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=float)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def geom_signature(types, rbound, aabb, vertnum, pos, quat):
    """Sorted, comparable description of a body's collision geoms.

    Each geom: type, bounding radius, mesh vertex count, and its bounding box
    expressed in the body frame (centre and half-extents). MuJoCo places a mesh in
    its principal-axis frame, whose axis signs are arbitrary (mirrored parts can get
    differently signed frames), so the geom's own position, orientation and local
    box are not compared directly; the body-frame box is the same either way.
    """
    rows = []
    for i in range(len(types)):
        box = np.asarray(aabb[i], dtype=float).reshape(2, 3)  # centre, half-size (geom frame)
        r = rotation(quat[i])
        centre = np.asarray(pos[i], dtype=float) + r @ box[0]
        half = np.abs(r) @ box[1]
        rows.append(
            (
                int(types[i]),
                round(float(rbound[i]), 6),
                int(vertnum[i]),
                *np.round(centre, 6),
                *np.round(half, 6),
            )
        )
    return np.array(sorted(rows), dtype=float)


def collision_geoms(model, body):
    """Geoms of ``body`` that take part in collisions."""
    return [
        g
        for g in range(model.ngeom)
        if model.geom_bodyid[g] == body and model.geom_contype[g] | model.geom_conaffinity[g]
    ]


def native_tool(panda_xml, tool):
    import mujoco

    from effector_geometry.panda import panda_model

    m = panda_model(panda_xml, tool)
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "tool")
    geoms = collision_geoms(m, body)
    vert = [int(m.mesh_vertnum[m.geom_dataid[g]]) if m.geom_dataid[g] >= 0 else 0 for g in geoms]
    return {
        "mass": m.body_mass[body],
        "ipos": m.body_ipos[body],
        "inertia": m.body_inertia[body],
        "geoms": geom_signature(
            m.geom_type[geoms],
            m.geom_rbound[geoms],
            m.geom_aabb[geoms],
            vert,
            m.geom_pos[geoms],
            m.geom_quat[geoms],
        ),
    }


def world_tool(env, world, body, geoms):
    model, mj = env.sim.model, env.sim.mj_model

    def field(name, index):
        """This world's value of a model field (per-world fields have a leading world axis)."""
        value = getattr(model, name)
        value = value.numpy() if hasattr(value, "numpy") else np.asarray(value)
        per_world = value.ndim and value.shape[0] == env.num_envs
        return value[world][index] if per_world else value[index]

    dataid = field("geom_dataid", geoms)
    active = [
        g for g, d in zip(geoms, dataid) if not (mj.geom_type[g] == 7 and d < 0)
    ]  # mesh slots unused in this world
    data = field("geom_dataid", active)
    vert = [int(mj.mesh_vertnum[d]) if d >= 0 else 0 for d in data]
    return {
        "mass": field("body_mass", body),
        "ipos": field("body_ipos", body),
        "inertia": field("body_inertia", body),
        "geoms": geom_signature(
            mj.geom_type[active],
            field("geom_rbound", active),
            field("geom_aabb", active),
            vert,
            field("geom_pos", active),
            field("geom_quat", active),
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument(
        "--tool-seeds",
        type=int,
        nargs="+",
        help="Generator seeds (default: the protocol's 24 tools)",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import mujoco
    import torch  # noqa: F401  (import before mjlab)
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.mjlab_scene import mesh_parts
    from effector_geometry.protocol import HELD_OUT_TOOLS, TRAINING_TOOLS, protocol_tool
    from effector_geometry.pushing_task import pushing_cfg, tool_index

    seeds = args.tool_seeds or [*TRAINING_TOOLS, *HELD_OUT_TOOLS]
    tools = [protocol_tool(s) for s in seeds]
    cfg = pushing_cfg(args.panda_xml, num_envs=len(tools), task="path", tools=tools)
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    mj = env.sim.mj_model
    body = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "robot/tool")
    geoms = collision_geoms(mj, body)
    index = tool_index(env).cpu().tolist()

    failures = 0
    print("world tool  mass(g) native  com  inertia  geoms(n)  geometry")
    for world in range(env.num_envs):
        tool = mesh_parts(tools[index[world]])
        expected = native_tool(args.panda_xml, tool)
        got = world_tool(env, world, body, geoms)
        checks = {
            "mass": close(got["mass"], expected["mass"]),
            "com": close(got["ipos"], expected["ipos"]),
            "inertia": close(np.sort(got["inertia"]), np.sort(expected["inertia"])),
            "geoms": close(got["geoms"], expected["geoms"]),
        }
        ok = all(checks.values())
        failures += not ok
        mark = {k: "ok" if v else "DIFF" for k, v in checks.items()}
        counts = f"{len(got['geoms']):3d}/{len(expected['geoms']):<3d}"
        print(
            f"{world:5d} {seeds[index[world]]:4d} {got['mass'] * 1000:8.2f} "
            f"{expected['mass'] * 1000:6.2f}  {mark['com']:4s} {mark['inertia']:8s} "
            f"{counts}  {mark['geoms']}"
        )
    env.close()
    print(f"{env.num_envs - failures}/{env.num_envs} worlds match their tool's native compile")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
