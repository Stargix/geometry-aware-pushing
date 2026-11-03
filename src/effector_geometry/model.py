"""Serializable design model, independent of rendering and MuJoCo."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SHAPES = ("sphere", "ellipsoid", "box", "pyramid", "frustum", "polyhedron", "prism")
COMPOSED_SHAPES = SHAPES + ("cross", "diamond", "cylinder", "plate", "scoop")


@dataclass(frozen=True)
class GeneratorConfig:
    heads: tuple[str, ...] = SHAPES
    max_segments: int = 4
    segment_length: tuple[float, float] = (0.045, 0.105)
    shaft_radius: tuple[float, float] = (0.007, 0.012)
    head_radius: tuple[float, float] = (0.018, 0.043)
    max_reach: float = 0.44
    max_width: float = 0.34
    density: float = 650.0
    max_attempts: int = 80
    curve_segments: int = 12
    shell_thickness: float = 0.003

    def validate(self) -> None:
        if not 5 <= self.curve_segments <= 24:
            raise ValueError("curve_segments must be 5..24")
        if not 0.001 <= self.shell_thickness <= 0.008:
            raise ValueError("shell_thickness must be 1..8 mm")
        allowed = COMPOSED_SHAPES
        if not self.heads or set(self.heads) - set(allowed):
            raise ValueError(f"heads must be a nonempty subset of {allowed}")
        for name in ("segment_length", "shaft_radius", "head_radius"):
            lo, hi = getattr(self, name)
            if not (np.isfinite([lo, hi]).all() and 0 < lo <= hi):
                raise ValueError(f"Invalid range {name}")
        if not 1 <= self.max_segments <= 10:
            raise ValueError("max_segments must be 1..10")
        if not np.isfinite([self.max_reach, self.max_width, self.density]).all():
            raise ValueError("Bounds and density must be finite")
        if min(self.max_reach, self.max_width, self.density, self.max_attempts) <= 0:
            raise ValueError("Bounds, density and max_attempts must be positive")


@dataclass(frozen=True)
class Part:
    name: str
    parent: str | None
    role: str
    kind: str
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]  # MuJoCo WXYZ
    size: tuple[float, ...] = ()  # MuJoCo half-sizes / radii
    vertices: tuple[tuple[float, float, float], ...] = ()  # local convex hull
    density: float = 650.0


@dataclass(frozen=True)
class Tool:
    seed: int
    topology: str
    parts: tuple[Part, ...]
    config: GeneratorConfig
    attempt: int = 0
    schema_version: int = 2

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Tool:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("schema_version") not in (1, 2):
            raise ValueError("Unsupported tool schema")
        cfg = dict(d.pop("config"))
        if cfg.get("mode", "composed") != "composed" or cfg.get("family", "mixed") != "mixed":
            raise ValueError("Legacy generator designs are not supported")
        for old_field in ("mode", "family", "topology", "max_branches"):
            cfg.pop(old_field, None)
        for key in ("heads", "segment_length", "shaft_radius", "head_radius"):
            cfg[key] = tuple(cfg[key])
        parts = []
        for p in d.pop("parts"):
            for key in ("pos", "quat", "size"):
                p[key] = tuple(p[key])
            p["vertices"] = tuple(tuple(v) for v in p["vertices"])
            parts.append(Part(**p))
        return cls(parts=tuple(parts), config=GeneratorConfig(**cfg), **d)
