"""The 48 protocol v12 tools for the lecture's gallery (run from the repo root, src on the path).

Writes data/novel.json: per tool its name, group, surface points (mm, mount frame), shape distance
from the training tools (tool_novelty.py JSON, first argument) and a small WebP picture.
"""
import base64
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from effector_geometry.geometry import sample_surface
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.preview import render
from effector_geometry.protocol import NOVEL_GROUPS, protocol_tool

novelty = json.loads(Path(sys.argv[1]).read_text())
out = []
with tempfile.TemporaryDirectory() as folder:
    for group, seeds in NOVEL_GROUPS.items():
        for seed in seeds:
            tool = protocol_tool(seed)
            points = sample_surface(mesh_parts(tool), 600, seed)[0]
            file = Path(folder) / f"{seed}.png"
            render(tool, file, width=480, height=480)
            buffer = io.BytesIO()
            with Image.open(file) as image:
                image.convert("RGB").resize((132, 132), Image.LANCZOS).save(buffer, "WEBP", quality=72)
            out.append({
                "seed": seed, "group": group,
                "name": tool.topology.split(":")[-1].replace("_", " "),
                "distance": round(novelty[str(seed)], 2),
                "xyz": np.round(points * 1000).astype(int).ravel().tolist(),
                "img": base64.b64encode(buffer.getvalue()).decode(),
            })
            print(seed, out[-1]["name"], file=sys.stderr)
Path("lecture/data/novel.json").write_text(json.dumps(out, separators=(",", ":")))
