"""Simple shape descriptors of a tool, for analysing when a policy succeeds.

The evaluation protocol asks for which tools a policy works; these numbers are
what per-tool results are compared against. They are computed from the tool as
simulated in multi-tool training (``mesh_parts``), in the mount frame, where the
tool extends along +z from the mount (the arm holds it pointing down, so the tip
is the end with the largest z).

- ``length``: how far the tool reaches along the mount axis (m);
- ``lever_arm``: largest horizontal distance of the surface from the mount axis (m);
- ``tip_offset``: horizontal distance of the tip region's centre from the axis (m),
  i.e. how far off-axis the pushing end sits;
- ``tip_width``: horizontal size of the tip region (m), the pushing face;
- ``mass``: mass (kg) from part volumes and densities, mount included (what the
  arm carries; within 0.3 g of MuJoCo's tool body mass for the converted tool);
- ``parts``, ``bends``, ``route`` and ``head`` from the generator's topology.

The tip region is the surface within ``TIP_DEPTH`` of the tip.
"""

import numpy as np

from .geometry import local_mesh, sample_surface
from .mjlab_scene import mesh_parts
from .model import Tool

TIP_DEPTH = 0.01
SURFACE_POINTS = 4096


def tool_descriptors(tool: Tool) -> dict:
    tool = mesh_parts(tool)
    points, _, _ = sample_surface(tool, count=SURFACE_POINTS, seed=tool.seed)
    horizontal = np.linalg.norm(points[:, :2], axis=1)
    tip = points[points[:, 2] >= points[:, 2].max() - TIP_DEPTH]
    centre = tip[:, :2].mean(axis=0)
    route, bends, head = tool.topology.split(":")
    body = [p for p in tool.parts if p.role != "mount"]
    return {
        "seed": tool.seed,
        "route": route,
        "bends": int(bends.removesuffix("bends")),
        "head": head,
        "parts": len(body),
        "length": float(points[:, 2].max()),
        "lever_arm": float(horizontal.max()),
        "tip_offset": float(np.linalg.norm(centre)),
        "tip_width": float(2.0 * np.linalg.norm(tip[:, :2] - centre, axis=1).max()),
        "mass": float(sum(local_mesh(p).volume * p.density for p in tool.parts)),
    }
