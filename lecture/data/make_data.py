"""Real tool geometry for the lecture's 3D scenes (run from the repo root with src on the path)."""
import json
import sys
from pathlib import Path

import numpy as np

from effector_geometry.descriptors import tool_descriptors
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.probes import surface_regions
from effector_geometry.protocol import (
    SCALING_BANK, SCALING_STRETCH_SEEDS, SCALING_TEST_TOOLS, TRAINING_TOOLS, protocol_tool,
)

out = {"clouds": {}, "tools": []}
for seed in (206, 300, 105, 304):
    tool = mesh_parts(protocol_tool(seed))
    f, head, tip = surface_regions(tool, 768)
    out["clouds"][seed] = {
        "topology": tool.topology,
        "xyz": np.round(f[:, :3] * 100, 2).tolist(),  # cm, mount frame (+z = along the tool)
        "head": head.astype(int).tolist(),
        "tip": tip.astype(int).tolist(),
    }
    print("cloud", seed, tool.topology, file=sys.stderr)
groups = [("training", TRAINING_TOOLS), ("bank64", SCALING_BANK[16:64]),
          ("bank256", SCALING_BANK[64:256]), ("stretch", SCALING_STRETCH_SEEDS),
          ("test", SCALING_TEST_TOOLS)]
for name, seeds in groups:
    for s in seeds:
        d = tool_descriptors(protocol_tool(s))
        out["tools"].append({"seed": s, "group": name, "length": round(d["length"] * 100, 2),
                             "lever": round(d["lever_arm"] * 100, 2),
                             "tip": round(d["tip_offset"] * 100, 2), "head": d["head"]})
    print("group", name, len(seeds), file=sys.stderr)
Path("lecture/data/geometry.json").write_text(json.dumps(out))
