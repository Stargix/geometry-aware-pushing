"""Convex component geometry, transforms and exposed-union surface sampling."""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .model import Part, Tool


def frame(direction: np.ndarray, roll: float = 0.0) -> np.ndarray:
    z = np.asarray(direction, dtype=float)
    z /= np.linalg.norm(z)
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack((x, y, z)) @ Rotation.from_rotvec([0, 0, roll]).as_matrix()


def quaternion(matrix: np.ndarray) -> tuple[float, float, float, float]:
    q = Rotation.from_matrix(matrix).as_quat()  # XYZW -> WXYZ
    return tuple(float(v) for v in q[[3, 0, 1, 2]])


def matrix(part: Part) -> np.ndarray:
    q = np.asarray(part.quat)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def local_mesh(p: Part) -> trimesh.Trimesh:
    if p.kind == "mesh":
        vertices = np.asarray(p.vertices)
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        tri = vertices[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        backwards = np.einsum("ij,ij->i", cross, hull.equations[:, :3]) < 0
        faces[backwards] = faces[backwards, ::-1]
        # Qhull supplies outward plane normals; align face winding explicitly.
        m = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    elif p.kind == "sphere":
        m = trimesh.creation.icosphere(subdivisions=3, radius=p.size[0])
    elif p.kind == "ellipsoid":
        m = trimesh.creation.icosphere(subdivisions=3)
        # Positive axis scaling preserves winding. trimesh.apply_scale uses a
        # random winding test in some versions, so update vertices directly.
        m.vertices = m.vertices * np.asarray(p.size)
    elif p.kind == "box":
        m = trimesh.creation.box(extents=2 * np.asarray(p.size))
    elif p.kind in ("cylinder", "capsule"):
        if p.kind == "capsule":
            m = trimesh.creation.capsule(height=2 * p.size[1], radius=p.size[0], count=[16, 16])
            m.apply_translation(-m.bounds.mean(axis=0))
        else:
            m = trimesh.creation.cylinder(radius=p.size[0], height=2 * p.size[1], sections=24)
    else:
        raise ValueError(f"Unsupported primitive {p.kind}")
    return m


def world_mesh(p: Part) -> trimesh.Trimesh:
    mesh = local_mesh(p)
    mesh.vertices = mesh.vertices @ matrix(p).T + np.asarray(p.pos)
    return mesh


def inside(p: Part, points: np.ndarray, epsilon: float = 1e-7) -> np.ndarray:
    """Strict interior, analytic for primitives; half-spaces for convex meshes."""
    q = (points - np.asarray(p.pos)) @ matrix(p)
    s = np.asarray(p.size)
    if p.kind in ("sphere", "ellipsoid"):
        return ((q / s) ** 2).sum(axis=1) < 1 - epsilon
    if p.kind == "box":
        return (np.abs(q) < s - epsilon).all(axis=1)
    if p.kind == "cylinder":
        return ((q[:, :2] ** 2).sum(axis=1) < s[0] ** 2 - epsilon**2) & (
            np.abs(q[:, 2]) < s[1] - epsilon
        )
    if p.kind == "capsule":
        delta = q.copy()
        delta[:, 2] -= np.clip(q[:, 2], -s[1], s[1])
        return (delta**2).sum(axis=1) < (s[0] - epsilon) ** 2
    eq = ConvexHull(np.asarray(p.vertices)).equations
    return (q @ eq[:, :3].T + eq[:, 3] < -epsilon).all(axis=1)


def bounds(tool: Tool) -> np.ndarray:
    # Tessellation is used for inspection bounds, not MuJoCo primitive collision.
    vertices = np.concatenate([world_mesh(p).vertices for p in tool.parts])
    return np.stack((vertices.min(axis=0), vertices.max(axis=0)))


def sample_surface(tool: Tool, count: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area-weighted component surfaces; reject internal seams of the rigid union.

    Includes supports and heads, excludes the standard flange. Ellipsoid and capsule
    tessellation approximates their analytic surface; point clouds are NOT collision meshes.
    """
    if count <= 0:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(seed)
    parts = [p for p in tool.parts if p.role != "mount"]
    meshes = [world_mesh(p) for p in parts]
    areas = np.asarray([m.area for m in meshes])
    probs = areas / areas.sum()
    accepted, normals, labels = [], [], []
    total = 0
    for _ in range(40):
        n = max(512, (count - total) * 3)
        ids = rng.choice(len(parts), size=n, p=probs)
        for i, mesh in enumerate(meshes):
            n_i = int((ids == i).sum())
            if not n_i:
                continue
            face_ids = rng.choice(len(mesh.faces), size=n_i, p=mesh.area_faces / mesh.area)
            tri = mesh.triangles[face_ids]
            uv = rng.random((n_i, 2))
            uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
            pts = (
                tri[:, 0]
                + uv[:, :1] * (tri[:, 1] - tri[:, 0])
                + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
            )
            face_normals = mesh.face_normals[face_ids]
            # Strict point-in-solid alone keeps shared endcaps between touching
            # sweep spans. Step outward: an internal seam enters its neighbor.
            outward_probe = pts + face_normals * 1e-6
            visible = np.ones(n_i, dtype=bool)
            for j, other in enumerate(parts):
                if i != j:
                    visible &= ~inside(other, pts)
                    visible &= ~inside(other, outward_probe, epsilon=1e-9)
            accepted.append(pts[visible])
            normals.append(face_normals[visible])
            labels.append(np.full(visible.sum(), i, dtype=np.int32))
            total += int(visible.sum())
        if total >= count:
            order = rng.permutation(total)[:count]
            return (
                np.concatenate(accepted)[order],
                np.concatenate(normals)[order],
                np.concatenate(labels)[order],
            )
    raise RuntimeError("Insufficient exposed surface; inspect overlapping geometry")
