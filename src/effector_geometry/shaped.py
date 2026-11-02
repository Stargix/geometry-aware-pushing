"""Correlated shape recipes: smooth supports, aligned tines and open spoon shells.

Every swept span and spoon shell triangle is a small convex collider. The same
pieces are rendered: no visual-only concavity or hidden whole-tool convex hull.
"""

from __future__ import annotations

import itertools
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from .generator import _Builder
from .geometry import bounds, quaternion
from .model import GeneratorConfig, Part, Tool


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


class ShapeBuilder(_Builder):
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

    def support(self, *, radius: float, length: float, style: str = "curved"):
        lateral = self.rng.uniform(-0.055, 0.055, 2)
        if style == "straight":
            points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, length]])
        elif style == "angled":
            # Start at the mounting face, then bend toward an off-axis contact.
            offset = self.rng.uniform(-0.08, 0.08, 2)
            points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, length * 0.3], [*offset, length]])
        else:
            control = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, length * 0.33],
                    [lateral[0] * 0.55, lateral[1] * 0.35, length * 0.70],
                    [lateral[0], lateral[1], length],
                ]
            )
            points = bezier(control, self.cfg.curve_segments)
        parent, rotation = self.sweep(points, "mount", radius)
        return points[-1], parent, rotation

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

    def paddle(self, anchor, parent, rotation):
        width = self.rng.uniform(0.025, 0.040)
        length = self.rng.uniform(0.060, 0.095)
        thickness = self.rng.uniform(0.003, 0.006)
        # Narrow neck -> broad rounded paddle outline. Curved profile, finite wall.
        theta = -np.pi / 2 + np.linspace(0, 2 * np.pi, 14, endpoint=False)
        x = width * np.cos(theta)
        z = length * 0.5 * (1 + np.sin(theta))
        y = -0.007 * (z / length) ** 2
        outline = np.column_stack((x, y, z))
        vertices = np.vstack((outline, outline + [0.0, thickness, 0.0]))
        self.convex(vertices, parent, "head:paddle", pos=anchor, rotation=rotation)

    def fork(self, anchor, parent, rotation, radius):
        n = int(self.rng.integers(2, min(4, self.cfg.max_branches) + 1))
        spacing = float(self.rng.uniform(0.018, 0.027))
        span = spacing * (n - 1)
        # Curved crossbar, aligned to the support's transported frame.
        x = np.linspace(-span / 2, span / 2, 9)
        local = np.column_stack((x, -0.005 * (x / (span / 2)) ** 2, np.full(9, 0.008)))
        neck = np.array(
            [[-0.007, -0.005, 0], [0.007, -0.005, 0], [-0.007, 0.005, 0], [0.007, 0.005, 0]]
        )
        connector = self.convex(
            np.vstack(
                (
                    local @ rotation.T + anchor,
                    (local + [0, 0.010, -0.008]) @ rotation.T + anchor,
                    neck @ rotation.T + anchor,
                )
            ),
            parent,
            "support:fork_carrier",
        )
        common_length = float(self.rng.uniform(0.065, 0.095))
        for offset in np.linspace(-span / 2, span / 2, n):
            length = common_length * float(self.rng.uniform(0.92, 1.08))
            start = np.array([offset, -0.005 * (offset / (span / 2)) ** 2, 0.008])
            control = np.array(
                [
                    start,
                    start + [0, -0.005, length * 0.33],
                    start + [0, -0.014, length * 0.70],
                    start + [0, -0.014, length],
                ]
            )
            pts = bezier(control, 7) @ rotation.T + anchor
            self.sweep(
                pts,
                connector,
                min(radius * 0.65, spacing * 0.20),
                taper=0.45,
                aspect=0.75,
                role="head:fork",
            )


def generate_coherent(seed: int, cfg: GeneratorConfig) -> Tool:
    for attempt in range(cfg.max_attempts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 2]))
        family = (
            str(rng.choice(["curved", "spoon", "fork", "paddle"]))
            if cfg.family == "mixed"
            else cfg.family
        )
        b = ShapeBuilder(rng, cfg)
        radius = float(rng.uniform(0.009, 0.020))
        style = str(rng.choice(["straight", "angled", "curved"]))
        length = float(rng.uniform(0.025, 0.16))
        anchor, parent, rotation = b.support(radius=radius, length=length, style=style)
        rotation = (
            rotation
            @ Rotation.from_euler(
                "xyz", rng.uniform([-0.6, -0.6, -np.pi], [0.6, 0.6, np.pi])
            ).as_matrix()
        )
        if family == "spoon":
            b.spoon(anchor, parent, rotation)
        elif family == "fork":
            b.fork(anchor, parent, rotation, radius)
        elif family == "paddle":
            b.paddle(anchor, parent, rotation)
        else:
            # Reuse the tested end-primitive constructor, with a bounded ratio
            # between support radius and head radius instead of independent scales.
            b.head(anchor, parent, rotation[:, 2])
        tool = Tool(seed, family, tuple(b.parts), cfg, attempt)
        bb = bounds(tool)
        if (
            bb[1, 2] <= cfg.max_reach
            and bb[0, 2] >= -0.023
            and np.max(bb[1, :2] - bb[0, :2]) <= cfg.max_width
        ):
            return tool
    raise RuntimeError("Could not generate a bounded coherent tool; relax envelope")
