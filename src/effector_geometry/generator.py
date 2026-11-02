"""A small seeded rigid-assembly grammar, not a catalogue of fixed tools."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .geometry import bounds, frame, quaternion
from .model import GeneratorConfig, Part, Tool


class _Builder:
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

    def shaft(self, a, b, parent, radius=None) -> str:
        a, b = np.asarray(a), np.asarray(b)
        d = b - a
        length = float(np.linalg.norm(d))
        r = float(radius or self.rng.uniform(*self.cfg.shaft_radius))
        # A tube may be rounded or rectangular, independently of its graph role.
        kind = str(self.rng.choice(["capsule", "box"], p=[0.35, 0.65]))
        size = (
            (r, length / 2)
            if kind == "capsule"
            else (r, r * float(self.rng.uniform(0.8, 1.3)), length / 2 + r * 0.25)
        )
        name = f"part_{len(self.parts):02d}"
        self.parts.append(
            Part(
                name,
                parent,
                "shaft",
                kind,
                tuple((a + b) / 2),
                quaternion(frame(d)),
                size,
                density=self.cfg.density,
            )
        )
        return name

    def direction(self, previous=None, spread=0.65) -> np.ndarray:
        base = np.array([0.0, 0.0, 1.0]) if previous is None else previous
        v = base + self.rng.normal(0, spread, 3)
        v[2] = max(v[2], 0.15)  # growth stays in front of the mounting plane
        return v / np.linalg.norm(v)

    def chain(self, start, parent, n, direction=None):
        p = np.asarray(start, dtype=float)
        d = self.direction() if direction is None else direction
        for _ in range(n):
            q = p + d * self.rng.uniform(*self.cfg.segment_length)
            parent = self.shaft(p, q, parent)
            p = q
            d = self.direction(d, 0.9)
        return p, parent, d

    def head(self, anchor, parent, direction, max_radius=None):
        rng = self.rng
        shape = str(rng.choice(self.cfg.heads))
        lo, hi = self.cfg.head_radius
        if max_radius is not None:
            hi = min(hi, max_radius)
            lo = min(lo, hi * 0.7)
        radius = rng.uniform(lo, hi)
        rotation = frame(direction, rng.uniform(-np.pi, np.pi))
        rotation = rotation @ Rotation.from_rotvec(rng.normal(0, 0.38, 3)).as_matrix()
        quat = quaternion(rotation)
        # Base of convex polygonal heads is at anchor; primitive heads overlap
        # the terminal shaft locally. All components remain in one rigid body.
        pos = np.asarray(anchor)
        vertices, size = (), ()
        if shape == "sphere":
            kind, size = "sphere", (float(radius),)
        elif shape == "ellipsoid":
            kind, size = "ellipsoid", tuple(radius * rng.uniform(0.65, 1.4, 3))
        elif shape == "box":
            kind, size = "box", tuple(radius * rng.uniform(0.5, 1.4, 3))
        else:
            kind = "mesh"
            n = int(rng.integers(3, 8))
            angles = np.arange(n) * 2 * np.pi / n + rng.uniform(-0.18, 0.18, n) * 2 * np.pi / n
            # Shared convex cross section for prism/frustum, irregularity per seed.
            xy = np.column_stack((np.cos(angles), np.sin(angles)))
            xy *= radius * rng.uniform(0.75, 1.3, (n, 1))
            height = radius * float(rng.uniform(1.0, 2.4))
            base = np.column_stack((xy, np.zeros(n)))
            offset = rng.uniform(-0.3, 0.3, 2) * radius
            ratio = (
                0.0
                if shape == "pyramid"
                else float(rng.uniform(0.12, 0.65))
                if shape == "frustum"
                else 1.0
            )
            top = np.column_stack((xy * ratio + offset, np.full(n, height)))
            verts = np.vstack((base, top))
            if shape == "polyhedron":
                directions = rng.normal(size=(int(rng.integers(9, 18)), 3))
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                verts = directions * radius * rng.uniform(0.7, 1.3, (len(directions), 1))
                # Convex hull contains the attaching anchor in its interior.
                verts = np.vstack((verts, np.eye(3) * radius * 0.4, -np.eye(3) * radius * 0.4))
            hull = ConvexHull(verts)
            vertices = tuple(tuple(float(x) for x in v) for v in verts[hull.vertices])
        name = f"part_{len(self.parts):02d}"
        self.parts.append(
            Part(
                name,
                parent,
                f"head:{shape}",
                kind,
                tuple(pos),
                quat,
                size,
                vertices,
                self.cfg.density,
            )
        )

    def build(self, topology):
        origin = np.array([0.0, 0.0, 0.0])
        if topology == "chain":
            p, parent, d = self.chain(
                origin, "mount", int(self.rng.integers(1, self.cfg.max_segments + 1))
            )
            self.head(p, parent, d)
        elif topology == "fork":
            p, parent, d = self.chain(
                origin, "mount", int(self.rng.integers(1, min(2, self.cfg.max_segments) + 1))
            )
            basis = frame(d, self.rng.uniform(-np.pi, np.pi))
            transverse = basis[:, 0]
            n = int(self.rng.integers(2, self.cfg.max_branches + 1))
            width = float(self.rng.uniform(0.07, 0.15))
            a, b = p - transverse * width / 2, p + transverse * width / 2
            crossbar = self.shaft(a, b, parent)
            for u in np.linspace(-0.5, 0.5, n):
                start = p + transverse * width * u
                direction = self.direction(d, 0.13)
                end = start + direction * self.rng.uniform(0.045, 0.10)
                tine = self.shaft(
                    start, end, crossbar, radius=float(self.rng.uniform(0.006, 0.009))
                )
                self.head(end, tine, direction, max_radius=width / (n - 1) * 0.25)
        else:
            p, parent, d = self.chain(
                origin, "mount", int(self.rng.integers(1, min(2, self.cfg.max_segments) + 1))
            )
            n = int(self.rng.integers(2, self.cfg.max_branches + 1))
            basis = frame(d)
            for i in range(n):
                angle = i * 2 * np.pi / n + self.rng.uniform(-0.18, 0.18)
                radial = basis[:, 0] * np.cos(angle) + basis[:, 1] * np.sin(angle)
                direction = d * 0.75 + radial * self.rng.uniform(0.6, 1.1)
                direction[2] = max(direction[2], 0.12)
                direction /= np.linalg.norm(direction)
                end = p + direction * self.rng.uniform(0.065, 0.13)
                branch = self.shaft(p, end, parent)
                if self.rng.random() < 0.4 and self.cfg.max_segments > 1:
                    end, branch, direction = self.chain(
                        end, branch, 1, self.direction(direction, 0.35)
                    )
                self.head(end, branch, direction)


def generate(seed: int, config: GeneratorConfig | None = None) -> Tool:
    """Deterministic, bounded rejection sampling; never mutates global RNG state."""
    cfg = config or GeneratorConfig()
    cfg.validate()
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if cfg.mode == "composed" and cfg.family == "mixed":
        from .composed import generate_composed

        return generate_composed(seed, cfg)
    if cfg.mode == "composed":
        from .shaped import generate_coherent

        return generate_coherent(seed, cfg)
    if cfg.mode == "coherent":
        from .shaped import generate_coherent

        return generate_coherent(seed, cfg)
    for attempt in range(cfg.max_attempts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
        topology = (
            str(rng.choice(["chain", "fork", "tree"])) if cfg.topology == "mixed" else cfg.topology
        )
        b = _Builder(rng, cfg)
        b.build(topology)
        tool = Tool(seed, topology, tuple(b.parts), cfg, attempt)
        bb = bounds(tool)
        if bb[1, 2] > cfg.max_reach or np.max(bb[1, :2] - bb[0, :2]) > cfg.max_width:
            continue
        if min(bb[0, :2]) < -cfg.max_width or bb[0, 2] < -0.023:
            continue
        return tool
    raise RuntimeError(f"No bounded tool accepted after {cfg.max_attempts} attempts; relax bounds")
