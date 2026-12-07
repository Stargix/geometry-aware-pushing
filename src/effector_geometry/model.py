"""Serializable design model, independent of rendering and MuJoCo."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SHAPES = ("sphere", "ellipsoid", "box", "pyramid", "frustum", "polyhedron", "prism")
COMPOSED_SHAPES = SHAPES + ("cross", "diamond", "cylinder", "plate", "scoop")
TRAIN_SHAPES = COMPOSED_SHAPES
UNSEEN_SHAPES = ("hammer", "hook")
# Protocol v4's confirmation family: added after every design decision so far, and
# used only for the final confirmation evaluation (never trained on or tuned with).
CONFIRMATION_SHAPES = ("fork",)
# Protocol v12's new head families: evaluation only, as above.
NOVEL_SHAPES = ("ring", "rake", "notch", "star")
ALL_SHAPES = COMPOSED_SHAPES + UNSEEN_SHAPES + CONFIRMATION_SHAPES + NOVEL_SHAPES


@dataclass(frozen=True)
class GeneratorConfig:
    heads: tuple[str, ...] = COMPOSED_SHAPES
    max_segments: int = 4
    head_radius: tuple[float, float] = (0.018, 0.043)
    max_reach: float = 0.44
    max_width: float = 0.34
    density: float = 650.0
    max_attempts: int = 80
    shell_thickness: float = 0.003

    def validate(self) -> None:
        if not 0.001 <= self.shell_thickness <= 0.008:
            raise ValueError("shell_thickness must be 1..8 mm")
        allowed = ALL_SHAPES
        if not self.heads or set(self.heads) - set(allowed):
            raise ValueError(f"heads must be a nonempty subset of {allowed}")
        for name in ("head_radius",):
            lo, hi = getattr(self, name)
            if not (np.isfinite([lo, hi]).all() and 0 < lo <= hi):
                raise ValueError(f"Invalid range {name}")
        if not 1 <= self.max_segments <= 4:
            raise ValueError("max_segments must be 1..4")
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
        if "mode" in cfg and cfg.get("heads") == list(SHAPES):
            cfg["heads"] = list(COMPOSED_SHAPES)
        for old_field in (
            "mode",
            "family",
            "topology",
            "max_branches",
            "segment_length",
            "shaft_radius",
            "curve_segments",
        ):
            cfg.pop(old_field, None)
        for key in ("heads", "head_radius"):
            cfg[key] = tuple(cfg[key])
        parts = []
        for p in d.pop("parts"):
            for key in ("pos", "quat", "size"):
                p[key] = tuple(p[key])
            p["vertices"] = tuple(tuple(v) for v in p["vertices"])
            parts.append(Part(**p))
        return cls(parts=tuple(parts), config=GeneratorConfig(**cfg), **d)
