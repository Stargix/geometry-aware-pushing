"""Geometry/physics checks with explicit scope: NOT task-feasibility certificates."""

from __future__ import annotations

import mujoco
import numpy as np

from .geometry import bounds, local_mesh
from .mjcf import tool_xml
from .model import Tool


def validate(tool: Tool, *, steps: int = 20) -> dict:
    tool.config.validate()
    if not tool.parts:
        raise ValueError("Tool must have components")
    names = set()
    for p in tool.parts:
        if p.name in names or (p.parent is not None and p.parent not in names):
            raise ValueError(f"Duplicate part or non-topological parent: {p.name}")
        names.add(p.name)
        if not np.isfinite([*p.pos, *p.quat, *p.size, p.density]).all():
            raise ValueError(f"Nonfinite part {p.name}")
        if not np.isclose(np.linalg.norm(p.quat), 1, atol=1e-7):
            raise ValueError(f"Nonunit quaternion: {p.name}")
        if p.density <= 0 or (p.size and min(p.size) <= 0):
            raise ValueError(f"Nonpositive geometry/density: {p.name}")
        mesh = local_mesh(p)
        if not mesh.is_watertight or mesh.volume <= 1e-10:
            raise ValueError(f"Invalid closed solid: {p.name}")
    m = mujoco.MjModel.from_xml_string(tool_xml(tool, free=True))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    if m.nbody != 2 or m.njnt != 1 or m.nv != 6:
        raise ValueError("Export must contain exactly one free rigid body")
    distances = {}
    for p in tool.parts:
        if p.parent is None:
            continue
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"tool_{p.name}")
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"tool_{p.parent}")
        distance = float(mujoco.mj_geomDistance(m, d, a, b, 0.5, None))
        distances[p.name] = distance
        if distance > 2e-5:
            raise ValueError(f"Disconnected component {p.name} from {p.parent}: {distance:.6g}m")
    initial = d.qpos.copy()
    for _ in range(steps):
        mujoco.mj_step(m, d)
    if not np.isfinite(d.qpos).all() or not np.allclose(initial, d.qpos, atol=1e-9):
        raise ValueError("Unforced zero-gravity rigid body must remain stationary")
    if any(w.number for w in d.warning):
        raise ValueError("MuJoCo emitted numerical warnings")
    return {
        "seed": tool.seed,
        "digest": tool.digest,
        "topology": tool.topology,
        "parts": len(tool.parts),
        "head_geoms": sum(p.role.startswith("head:") for p in tool.parts),
        "head_types": sorted(
            {p.role.split(":")[-1] for p in tool.parts if p.role.startswith("head:")}
        ),
        "bounds_m": bounds(tool).tolist(),
        "compound_mass_kg": float(m.body_mass[1]),
        "principal_inertia_kg_m2": m.body_inertia[1].tolist(),
        "max_parent_gap_m": max(distances.values(), default=0),
        "physics_steps": steps,
        "scope": "convex components, parent connectivity, compilation, unforced stability; not push feasibility",
    }
