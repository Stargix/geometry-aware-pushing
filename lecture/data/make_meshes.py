"""Solid shapes of every tool the lecture shows as a point cloud, and pictures of the tools it
compares one by one (run from the repo root with src on the path).

Writes data/meshes.json: {"meshes": {seed: {"v", "f", "r"}}, "pictures": {seed: WebP}}, all base64.
v: vertices as int16 in 0.1 mm, mount frame, mount left out; f: triangles as uint16; r: one uint8
per triangle, 1 = on the head, 2 = in the last 2 cm at the tip (added up), as probes.surface_regions.
"""
import base64
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from trimesh.intersections import slice_faces_plane

from effector_geometry.geometry import local_mesh, matrix
from effector_geometry.preview import render
from effector_geometry.probes import TIP_REGION_DEPTH
from effector_geometry.protocol import NOVEL_EVAL_TOOLS, protocol_tool

CLOUDS = (206, 304)  # data/geometry.json clouds that a scene shows
PICTURES = (105, 200, 202, 203, 204, 206, 304)  # the "tool by tool" tabs


def b64(array, dtype):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode()


def solid(tool):
    """Vertices (m), triangles and regions, with every triangle cut at the start of the tip."""
    parts = []
    for part in tool.parts:
        if part.role != "mount":
            mesh = local_mesh(part)
            parts.append((mesh.vertices @ matrix(part).T + np.asarray(part.pos), mesh.faces,
                          part.role.startswith("head")))
    cut = max(v[:, 2].max() for v, _, _ in parts) - TIP_REGION_DEPTH
    vertices, faces, regions, start = [], [], [], 0
    for v, f, head in parts:
        for tip, normal in ((0, (0, 0, -1)), (2, (0, 0, 1))):
            sv, sf = slice_faces_plane(v, f, normal, (0, 0, cut))[:2]
            if len(sf):
                vertices.append(sv)
                faces.append(sf + start)
                regions.append(np.full(len(sf), head + tip))
                start += len(sv)
    return np.concatenate(vertices), np.concatenate(faces), np.concatenate(regions)


def picture(tool, folder):
    file = Path(folder) / f"{tool.seed}.png"
    render(tool, file, width=480, height=480)
    buffer = io.BytesIO()
    with Image.open(file) as image:
        image.convert("RGB").resize((240, 240), Image.LANCZOS).save(buffer, "WEBP", quality=74)
    return base64.b64encode(buffer.getvalue()).decode()


out = {"meshes": {}, "pictures": {}}
for seed in (*CLOUDS, *NOVEL_EVAL_TOOLS):
    v, f, r = solid(protocol_tool(seed))
    out["meshes"][seed] = {"v": b64(np.round(v * 1e4), "<i2"), "f": b64(f, "<u2"), "r": b64(r, "u1")}
with tempfile.TemporaryDirectory() as folder:
    for seed in PICTURES:
        out["pictures"][seed] = picture(protocol_tool(seed), folder)
file = Path("lecture/data/meshes.json")
file.write_text(json.dumps(out, separators=(",", ":")))
print(len(out["meshes"]), "meshes,", len(out["pictures"]), "pictures,", file.stat().st_size // 1024, "KB")
