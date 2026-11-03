"""Geometry helpers for swept supports and open spoon shells.

Every swept span and spoon shell triangle is a small convex collider. The same
pieces are rendered: no visual-only concavity or hidden whole-tool convex hull.
"""

from __future__ import annotations

import itertools
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import quaternion
from .model import GeneratorConfig, Part


def bezier(control: np.ndarray, steps: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps + 1)[:, None]
    return (
        (1 - t) ** 3 * control[0]
        + 3 * (1 - t) ** 2 * t * control[1]
        + 3 * (1 - t) * t * t * control[2]
        + t**3 * control[3]
    )


def transported_frames(points: np.ndarray) -> list[np.ndarray]:
    """Minimal-rotation transport prevents independent cross-section twists."""
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    z = tangent[0]
    x = np.array([1.0, 0.0, 0.0]) - z * z[0]
    if np.linalg.norm(x) < 0.1:
        x = np.array([0.0, 1.0, 0.0]) - z * z[1]
    x /= np.linalg.norm(x)
    frames = []
    previous = z
    for z in tangent:
        cross = np.cross(previous, z)
        sine = np.linalg.norm(cross)
        cosine = np.clip(np.dot(previous, z), -1.0, 1.0)
        if sine > 1e-10:
            x = Rotation.from_rotvec(cross / sine * np.arctan2(sine, cosine)).apply(x)
        x -= z * np.dot(x, z)
        x /= np.linalg.norm(x)
        frames.append(np.column_stack((x, np.cross(z, x), z)))
        previous = z
    return frames


class ShapeBuilder:
    def __init__(self, rng: np.random.Generator, config: GeneratorConfig):
        self.rng, self.cfg = rng, config
        self.parts = [
            Part(
                "mount",
                None,
                "mount",
                "cylinder",
                (0.0, 0.0, -0.009),
                (1.0, 0.0, 0.0, 0.0),
                (0.025, 0.009),
                density=700.0,
            )
        ]

    def convex(
        self, vertices: np.ndarray, parent: str, role: str, *, pos=None, rotation=None
    ) -> str:
        name = f"part_{len(self.parts):02d}"
        if pos is None:
            pos = vertices.mean(axis=0)
            vertices = vertices - pos
        if rotation is None:
            rotation = np.eye(3)
        self.parts.append(
            Part(
                name,
                parent,
                role,
                "mesh",
                tuple(pos),
                quaternion(rotation),
                vertices=tuple(map(tuple, vertices)),
                density=self.cfg.density,
            )
        )
        return name

    def sweep(
        self,
        points: np.ndarray,
        parent: str,
        radius: float,
        *,
        taper=0.8,
        aspect=0.8,
        role="support:curved",
    ) -> tuple[str, np.ndarray]:
        frames = transported_frames(points)
        theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        rings = []
        for i, (p, rotation) in enumerate(zip(points, frames, strict=True)):
            r = radius * (1 + (taper - 1) * i / (len(points) - 1))
            local = np.column_stack((r * np.cos(theta), r * aspect * np.sin(theta), np.zeros(12)))
            rings.append(local @ rotation.T + p)
        for a, b in itertools.pairwise(rings):
            parent = self.convex(np.vstack((a, b)), parent, role)
        return parent, frames[-1]

    def spoon(
        self,
        anchor: np.ndarray,
        parent: str,
        rotation: np.ndarray,
        *,
        sectors=16,
        profile_power=2.0,
        outline_power=1.0,
    ):
        """Open elliptical paraboloid wall, triangulated into convex prisms.

        Bowl coordinates: X is width, +Y is the open side, Z is length.
        The rear rim is at (0,0,0), exactly at the support endpoint.
        """
        width = float(self.rng.uniform(0.028, 0.043))
        half_length = width * float(self.rng.uniform(1.20, 1.55))
        depth = width * float(self.rng.uniform(0.35, 0.70))
        thickness = self.cfg.shell_thickness
        verts = [np.array([0.0, -depth, half_length])]
        for r in (0.5, 1.0):
            for i in range(sectors):
                angle = -np.pi / 2 + i * 2 * np.pi / sectors
                c, s = np.cos(angle), np.sin(angle)
                verts.append(
                    np.array(
                        [
                            width * r * np.sign(c) * abs(c) ** outline_power,
                            depth * (r**profile_power - 1),
                            half_length + half_length * r * np.sign(s) * abs(s) ** outline_power,
                        ]
                    )
                )
        triangles = []
        for i in range(sectors):
            j = (i + 1) % sectors
            triangles.extend(
                [
                    (0, 1 + i, 1 + j),
                    (1 + i, 1 + sectors + i, 1 + sectors + j),
                    (1 + i, 1 + sectors + j, 1 + j),
                ]
            )
        # An adjacency traversal keeps every parent connection geometrically real.
        edges: dict[tuple[int, int], list[int]] = {}
        for i, tri in enumerate(triangles):
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                edges.setdefault(tuple(sorted((a, b))), []).append(i)
        adjacent = {i: set() for i in range(len(triangles))}
        for ids in edges.values():
            for i in ids:
                adjacent[i].update(j for j in ids if j != i)
        root = next(i for i, tri in enumerate(triangles) if 1 + sectors in tri)
        queue = deque([(root, parent)])
        visited = {root}
        while queue:
            i, part_parent = queue.popleft()
            top = np.asarray([verts[j] for j in triangles[i]])
            prism = np.vstack((top, top - [0.0, thickness, 0.0]))
            name = self.convex(prism, part_parent, "head:spoon", pos=anchor, rotation=rotation)
            for neighbor in sorted(adjacent[i]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, name))
