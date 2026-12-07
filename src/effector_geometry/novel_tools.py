"""Protocol v12 tools that the generator's "one support, one head" program cannot make.

- ``generate_structure(seed, kind)``: random tools with another structure: two arms
  from one stem (``two_arms``), a side arm with its own head (``side_arm``), or a
  support that splits and closes again (``loop``). The heads are ordinary training
  heads, so the structure is what is new.
- ``everyday_tool(seed, name)``: simplified everyday tools modelled by hand from
  convex pieces, scaled to what the arm can hold. Only the turn about the mount axis
  is drawn from the seed.

Like every tool they are compounds of convex pieces in the mount frame: the mount is
at the origin and the tool extends along +z. Used for evaluation only.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .composed import AssemblyBuilder
from .geometry import bounds, matrix, quaternion
from .model import SHAPES, GeneratorConfig, Tool
from .shaped import bezier

STRUCTURES = ("two_arms", "side_arm", "loop")


def _accepted(tool: Tool) -> bool:
    """The generator's own acceptance: inside its envelope and connected."""
    from .validation import validate

    cfg, box = tool.config, bounds(tool)
    if (
        box[1, 2] > cfg.max_reach
        or box[0, 2] < -0.023
        or np.max(box[1, :2] - box[0, :2]) > cfg.max_width
    ):
        return False
    try:
        validate(tool, steps=0)
    except ValueError as error:
        if not str(error).startswith("Disconnected component"):
            raise
        return False
    return True


class StructureBuilder(AssemblyBuilder):
    def arm(self, start, end, parent, radius, role="support:arm"):
        """Curved arm that leaves ``start`` outwards and arrives at ``end`` pointing down."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        drop = end[2] - start[2]
        control = np.array(
            [start, [*(start + 0.55 * (end - start))[:2], start[2] + 0.15 * drop],
             [*end[:2], start[2] + 0.5 * drop], end]
        )  # fmt: skip
        return self.sweep(bezier(control, 6), parent, radius, taper=0.9, role=role)

    def head(self, anchor, parent, basis):
        shape = str(self.rng.choice(SHAPES))
        rotation = basis @ Rotation.random(random_state=self.rng).as_matrix()
        self.attach_contact(np.asarray(anchor), parent, basis, rotation, shape)

    def stem(self, length, radius):
        points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, length / 2], [0.0, 0.0, length]])
        return self.sweep(points, "mount", radius, taper=1.0, role="support:stem")

    def two_arms(self):
        rng = self.rng
        radius = float(rng.uniform(0.008, 0.012))
        top = float(rng.uniform(0.02, 0.06))
        parent, _ = self.stem(top, radius)
        azimuth = float(rng.uniform(-np.pi, np.pi))
        spread = float(rng.uniform(2.1, np.pi))  # angle between the arms
        for angle in (azimuth, azimuth + spread):
            out = float(rng.uniform(0.035, 0.07))
            end = [out * np.cos(angle), out * np.sin(angle), top + rng.uniform(0.05, 0.10)]
            tip, basis = self.arm([0, 0, top - 0.004], end, parent, radius)
            self.head(end, tip, basis)

    def side_arm(self):
        rng = self.rng
        radius = float(rng.uniform(0.008, 0.012))
        length = float(rng.uniform(0.09, 0.16))
        points = np.column_stack((np.zeros((5, 2)), np.linspace(0, length, 5)))
        parent, basis = self.sweep(points, "mount", radius, taper=1.0, role="support:stem")
        middle = self.parts[2].name  # second of the stem's four spans
        self.head(points[-1], parent, basis)
        angle = float(rng.uniform(-np.pi, np.pi))
        out = float(rng.uniform(0.05, 0.085))
        end = [out * np.cos(angle), out * np.sin(angle), length * rng.uniform(0.8, 1.15)]
        tip, basis = self.arm([0, 0, length * 0.35], end, middle, radius * 0.9)
        self.head(end, tip, basis)

    def loop(self):
        rng = self.rng
        radius = float(rng.uniform(0.006, 0.010))
        top = float(rng.uniform(0.02, 0.05))
        parent, _ = self.stem(top, radius)
        angle = float(rng.uniform(-np.pi, np.pi))
        axis = np.array([np.cos(angle), np.sin(angle), 0.0])
        depth = float(rng.uniform(0.06, 0.12))
        ends = []
        for sign in (-1, 1):
            end = sign * axis * rng.uniform(0.03, 0.06) + [0, 0, top + depth]
            tip, _ = self.arm([0, 0, top - 0.004], end, parent, radius)
            ends.append(end)
        # A straight bar between the two arm ends closes the loop.
        first, second = ends
        direction = (second - first) / np.linalg.norm(second - first)
        side = np.cross([0.0, 0.0, 1.0], direction)
        rotation = np.column_stack((direction, side, np.cross(direction, side)))
        size = (np.linalg.norm(second - first) / 2 + radius,
                rng.uniform(0.006, 0.014), rng.uniform(0.006, 0.012))  # fmt: skip
        self.primitive("box", size, (first + second) / 2, rotation, tip, "head:loop")


def generate_structure(seed: int, kind: str) -> Tool:
    if kind not in STRUCTURES:
        raise ValueError(f"Unknown structure {kind!r}: one of {STRUCTURES}")
    cfg = GeneratorConfig()
    for attempt in range(cfg.max_attempts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 12]))
        builder = StructureBuilder(rng, cfg)
        getattr(builder, kind)()
        tool = Tool(seed, f"branched:0bends:{kind}", tuple(builder.parts), cfg, attempt)
        if _accepted(tool):
            return tool
    raise RuntimeError(f"Could not sample a {kind} tool within the envelope")


def turn(axis: str, degrees: float) -> np.ndarray:
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


class EverydayBuilder(AssemblyBuilder):
    """Hand-modelled tools; lengths in metres, the tip at the largest z."""

    def handle(self, length, radius, aspect=0.8, taper=1.0):
        points = np.column_stack((np.zeros((4, 2)), np.linspace(0, length, 4)))
        return self.sweep(points, "mount", radius, taper=taper, aspect=aspect,
                          role="support:handle")[0]  # fmt: skip

    def block(self, size, pos, parent, rotation=None, role="head:everyday"):
        return self.primitive("box", size, pos, np.eye(3) if rotation is None else rotation,
                              parent, role)  # fmt: skip

    def ring(self, centre, radius, width, thickness, parent, start=0.0, stop=360.0, count=16,
             stretch=1.0, rotation=None):  # fmt: skip
        """Ring (or arc) of convex segments in the local x-z plane, from angle ``start``
        (degrees from -z, towards the mount) to ``stop``."""
        rotation = np.eye(3) if rotation is None else rotation
        angles = np.radians(np.linspace(start, stop, count + 1))
        for a, b in zip(angles, angles[1:]):
            vertices = [
                [(radius + dr) * np.sin(t), y, -(radius + dr) * np.cos(t) * stretch]
                for t in (a, b) for dr in (-width, width) for y in (-thickness, thickness)
            ]  # fmt: skip
            parent = self.convex(np.array(vertices) @ rotation.T + centre, parent, "head:everyday")
        return parent

    def spatula(self):
        neck = self.handle(0.12, 0.008)
        tilt = turn("x", 25)
        self.block((0.035, 0.002, 0.045), np.array([0, 0, 0.115]) + tilt @ [0, 0, 0.043],
                   neck, tilt)  # fmt: skip

    def wrench(self):
        neck = self.handle(0.12, 0.011, aspect=0.5)
        # Open jaw: an arc of 260 degrees, open towards the tip.
        for stop in (130, -130):
            self.ring([0, 0, 0.141], 0.018, 0.007, 0.006, neck, 0, stop, 7)

    def cane(self):
        neck = self.handle(0.10, 0.009)
        angles = np.radians(np.linspace(0, 200, 11))
        points = np.column_stack((0.032 * (1 - np.cos(angles)), np.zeros(11),
                                  0.098 + 0.032 * np.sin(angles)))  # fmt: skip
        self.sweep(points, neck, 0.009, taper=1.0, role="head:everyday")

    def brush(self):
        neck = self.handle(0.10, 0.009)
        back = self.block((0.011, 0.045, 0.008), (0, 0, 0.106), neck)
        for y in np.linspace(-0.038, 0.038, 6):
            for x in (-0.006, 0.006):
                self.block((0.003, 0.004, 0.014), (x, y, 0.127), back)

    def ladle(self):
        neck = self.handle(0.12, 0.007)
        # A deep cup opening sideways: a base plate and a wall of twelve planks.
        rotation = turn("y", 90)
        centre = np.array([0.0, 0.0, 0.147])
        base = self.primitive("cylinder", (0.030, 0.002), centre, rotation, neck, "head:everyday")
        for k in range(12):
            spin = turn("x", 30 * k)
            self.block((0.014, 0.0085, 0.002), centre + spin @ [0.0135, 0, 0.0295], base, spin)

    def squeegee(self):
        neck = self.handle(0.11, 0.010)
        bar = self.block((0.085, 0.009, 0.008), (0, 0, 0.116), neck)
        self.block((0.085, 0.002, 0.012), (0, 0, 0.135), bar)

    def paint_roller(self):
        neck = self.handle(0.05, 0.010)
        points = np.array([[0, 0, 0.048], [0.030, 0, 0.062], [0.060, 0, 0.076], [0.066, 0, 0.100],
                           [0.066, 0, 0.130]])  # fmt: skip
        rod, _ = self.sweep(points, neck, 0.005, taper=1.0, role="support:rod")
        self.primitive("cylinder", (0.020, 0.052), (0.012, 0, 0.130), turn("y", 90), rod,
                       "head:everyday")  # fmt: skip

    def hoe(self):
        neck = self.handle(0.15, 0.009)
        tilt = turn("y", 70)
        self.block((0.002, 0.040, 0.035), np.array([0, 0, 0.148]) + tilt @ [0, 0, 0.030],
                   neck, tilt)  # fmt: skip

    def racket(self):
        neck = self.handle(0.07, 0.010)
        self.ring([0, 0, 0.120], 0.042, 0.004, 0.005, neck, stretch=1.2, count=20)
        for x in (-0.018, 0.0, 0.018):  # strings along the handle, meeting the frame
            half = 1.2 * np.sqrt(0.042**2 - x**2)
            self.block((0.0015, 0.0015, half), (x, 0, 0.120), self.nearest_segment(x))

    def nearest_segment(self, x):
        """Frame segment of the racket that the string at ``x`` ends in."""
        frame = [p for p in self.parts if p.role == "head:everyday" and p.kind == "mesh"]
        target = np.array([x, 0, 0.120 - 1.2 * np.sqrt(0.042**2 - x**2)])
        return min(frame, key=lambda p: np.linalg.norm(np.asarray(p.pos) - target)).name

    def key(self):
        # Held at the bow; the bit (three teeth of different length) is at the tip.
        self.ring([0, 0, 0.026], 0.022, 0.005, 0.005, "mount", count=16)
        shaft = self.block((0.006, 0.005, 0.050), (0, 0, 0.099),
                           self.parts[len(self.parts) - 8].name)  # fmt: skip
        for z, length in ((0.142, 0.016), (0.126, 0.010), (0.110, 0.014)):
            self.block((length, 0.005, 0.005), (0.004 + length, 0, z), shaft)

    def tongs(self):
        bridge = self.block((0.030, 0.010, 0.006), (0, 0, 0.005), "mount", role="support:bridge")
        for sign in (-1, 1):
            points = np.array([[sign * 0.024, 0, 0.006], [sign * 0.034, 0, 0.060],
                               [sign * 0.030, 0, 0.120], [sign * 0.022, 0, 0.150]])  # fmt: skip
            arm, _ = self.sweep(points, bridge, 0.007, taper=0.9, role="support:arm")
            self.block((0.003, 0.014, 0.016), (sign * 0.021, 0, 0.160), arm)

    def mug(self):
        # Held at its base, the open rim pointing down; the handle is on the side.
        base = self.primitive("cylinder", (0.036, 0.003), (0, 0, 0.002), np.eye(3), "mount",
                              "support:base")  # fmt: skip
        for k in range(16):
            spin = turn("z", 22.5 * k)
            self.block((0.002, 0.0075, 0.040), spin @ [0.035, 0, 0.041], base, spin)
        wall = next(p for p in self.parts if p.role == "head:everyday")  # the one at +x
        self.ring([0.036, 0, 0.042], 0.021, 0.004, 0.005, wall.name, 0, 180, 10)


EVERYDAY = ("spatula", "wrench", "cane", "brush", "ladle", "squeegee", "paint_roller", "hoe",
            "racket", "key", "tongs", "mug")  # fmt: skip


def everyday_tool(seed: int, name: str) -> Tool:
    if name not in EVERYDAY:
        raise ValueError(f"Unknown everyday tool {name!r}: one of {EVERYDAY}")
    cfg = GeneratorConfig()
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0, 12]))
    builder = EverydayBuilder(rng, cfg)
    getattr(builder, name)()
    spin = turn("z", float(rng.uniform(-180, 180)))
    parts = tuple(
        p if p.role == "mount"
        else replace(p, pos=tuple(float(v) for v in spin @ np.asarray(p.pos)),
                     quat=quaternion(spin @ matrix(p)))
        for p in builder.parts
    )  # fmt: skip
    tool = Tool(seed, f"everyday:0bends:{name}", parts, cfg)
    if not _accepted(tool):
        raise RuntimeError(f"Everyday tool {name} is disconnected or outside the envelope")
    return tool
