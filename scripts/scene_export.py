"""Record an episode's 3D motion for the demo page's rotatable view.

A ``SceneRecorder`` is handed to ``render_rollouts.rollout``: it reads the compiled MuJoCo
model once and, at every video frame, the world pose of each body that carries a visible geom.
``write`` saves the clip for a page opened from disk (file://, where a page may load scripts
but not fetch files), as JavaScript calls:

- ``3d/mesh_<hash>.js``: ``DEMO3D.mesh(hash, vertices, faces)``, float32 and uint32 arrays in
  base64, written once per distinct mesh (the arm's links are shared by every clip);
- ``3d/<clip>.js``: ``DEMO3D.clip(key, data)`` with the geoms (body, local pose, colour, mesh
  hash or primitive and size), the bodies' poses per frame (float32 in base64: frames x bodies
  x 7, position and quaternion w x y z), the reference path, its checkpoints and the object's
  trail (points, and how many of them exist at each frame).

Visible means what MuJoCo's viewer shows by default: geom groups 0-2 with some opacity. Planes
and height fields are left out (the page draws its own floor). Poses are MuJoCo's world frame
(z up, metres); the page converts them. Nothing here changes the simulation.
"""

import base64
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np

PLANE, HFIELD, MESH = 0, 1, 7  # mujoco.mjtGeom values
PRIMITIVES = {2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box"}


def b64(array, dtype):
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


def write_text(path: Path, text: str):
    """Write through a temporary file and a rename (several jobs may share the folder)."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class SceneRecorder:
    """Collects one episode; ``rollout`` calls ``start``, ``add`` per frame and ``finish``."""

    def __init__(self):
        self.geoms, self.meshes, self.bodies, self.frames = [], {}, [], []
        self.path = self.marks = None
        self.trail, self.trail_count, self.z = [], [], 0.0

    def start(self, model):
        visible = [
            g for g in range(model.ngeom)
            if model.geom_group[g] <= 2 and model.geom_type[g] not in (PLANE, HFIELD)
            and self._rgba(model, g)[3] > 0.01
        ]  # fmt: skip
        self.bodies = sorted({int(model.geom_bodyid[g]) for g in visible})
        slot = {b: i for i, b in enumerate(self.bodies)}
        for g in visible:
            kind = int(model.geom_type[g])
            geom = {
                "body": slot[int(model.geom_bodyid[g])],
                "pos": [round(float(x), 6) for x in model.geom_pos[g]],
                "quat": [round(float(x), 6) for x in model.geom_quat[g]],
                "rgba": [round(float(x), 3) for x in self._rgba(model, g)],
            }
            if kind == MESH:
                geom["mesh"] = self._mesh(model, int(model.geom_dataid[g]))
            elif kind in PRIMITIVES:
                geom["type"] = PRIMITIVES[kind]
                geom["size"] = [round(float(x), 6) for x in model.geom_size[g]]
            else:
                continue
            self.geoms.append(geom)

    @staticmethod
    def _rgba(model, g):
        mat = model.geom_matid[g]
        return model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]

    def _mesh(self, model, m):
        v0, nv = model.mesh_vertadr[m], model.mesh_vertnum[m]
        f0, nf = model.mesh_faceadr[m], model.mesh_facenum[m]
        vertices = np.asarray(model.mesh_vert[v0:v0 + nv], dtype=np.float32)
        faces = np.asarray(model.mesh_face[f0:f0 + nf], dtype=np.uint32)
        digest = hashlib.sha1(vertices.tobytes() + faces.tobytes()).hexdigest()[:16]
        self.meshes[digest] = (vertices, faces)
        return digest

    def add(self, data, trail_count):
        """Body poses of this frame; ``trail_count``: trail points recorded so far."""
        b = self.bodies
        self.frames.append(np.concatenate([data.xpos[b], data.xquat[b]], axis=1).astype(np.float32))
        self.trail_count.append(int(trail_count))

    def finish(self, path, marks, trail, z):
        self.path = np.asarray(path, dtype=np.float32)
        self.marks = np.asarray(marks, dtype=np.float32)
        self.trail = np.asarray(trail, dtype=np.float32).reshape(-1, 2)
        self.z = float(z)

    def write(self, folder: Path, key: str, fps: float) -> int:
        """Write the clip (and any mesh not yet in ``folder/3d``); returns the clip file's bytes."""
        out = folder / "3d"
        out.mkdir(parents=True, exist_ok=True)
        for digest, (vertices, faces) in self.meshes.items():
            target = out / f"mesh_{digest}.js"
            if not target.exists():
                write_text(target, f'DEMO3D.mesh("{digest}","{b64(vertices, "<f4")}","{b64(faces, "<u4")}");\n')
        data = {
            "fps": fps,
            "bodies": len(self.bodies),
            "frames": len(self.frames),
            "geoms": self.geoms,
            "poses": b64(np.stack(self.frames), "<f4"),
            "path": b64(self.path, "<f4"),
            "marks": b64(self.marks, "<f4"),
            "trail": b64(self.trail, "<f4"),
            "trail_count": self.trail_count,
            "z": self.z,
        }
        text = f"DEMO3D.clip({json.dumps(key)},{json.dumps(data, separators=(',', ':'))});\n"
        write_text(out / f"{key}.js", text)
        return len(text)
