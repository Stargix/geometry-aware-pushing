"""Independent support programs and contact solids, in the mounting frame.

Sections are lofted into convex spans. Nonconvex terminals retain separate
collision components (e.g. a cross is two intersecting bars, not its hull).
No learned shape prior or utensil classification is used.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import bounds, inside, quaternion
from .model import CONFIRMATION_SHAPES, NOVEL_SHAPES, UNSEEN_SHAPES, GeneratorConfig, Part, Tool
from .shaped import ShapeBuilder, bezier


def extrude(xy, half_thickness):
    """Vertices of the prism over a planar polygon, centred on z = 0."""
    xy = np.asarray(xy, dtype=float)
    return np.vstack(
        [np.column_stack((xy, np.full(len(xy), z))) for z in (-half_thickness, half_thickness)]
    )


class AssemblyBuilder(ShapeBuilder):
    def primitive(self, kind, size, pos, rotation, parent, role):
        name = f"part_{len(self.parts):02d}"
        self.parts.append(
            Part(
                name,
                parent,
                role,
                kind,
                tuple(pos),
                quaternion(rotation),
                tuple(size),
                density=self.cfg.density,
            )
        )
        return name

    def contact(self, anchor, parent, rotation, shape):
        rng = self.rng
        r = float(rng.uniform(*self.cfg.head_radius))
        dimensions = r * rng.uniform([0.7, 0.55, 0.7], [1.5, 1.2, 1.6])
        role = f"head:{shape}"
        # The attachment port lies inside the solid; orientation changes do not
        # move that port away from the support endpoint.
        center = np.asarray(anchor)
        if shape in ("sphere", "ellipsoid", "box"):
            size = (r,) if shape == "sphere" else tuple(dimensions)
            return self.primitive(shape, size, center, rotation, parent, role)
        if shape == "scoop":
            standard = rng.random() < 0.2
            self.spoon(
                center,
                parent,
                rotation,
                sectors=24,
                profile_power=2.0 if standard else float(rng.uniform(1.5, 3.0)),
                outline_power=1.0 if standard else float(rng.uniform(0.75, 1.35)),
            )
            return self.parts[-1].name
        if shape == "cross":
            # One shared frame; arm aspect, thickness and skew remain variable.
            arm = float(rng.uniform(0.25, 0.5)) * r
            thickness = float(rng.uniform(0.25, 0.65)) * r
            left, right = dimensions[0] * rng.uniform(0.9, 1.8, 2)
            first = self.primitive(
                "box",
                ((left + right) / 2, arm, thickness),
                center + rotation @ np.array([(right - left) / 2, 0.0, 0.0]),
                rotation,
                parent,
                role,
            )
            # Clip oblique parallelogram arms against the centre bar's two
            # faces; the three convex pieces have disjoint interiors.
            angle = 0.0 if rng.random() < 0.2 else float(rng.uniform(-0.55, 0.55))
            direction = np.array([np.sin(angle), np.cos(angle)])
            side = np.array([np.cos(angle), -np.sin(angle)]) * arm
            for sign in (-1, 1):
                length = float(dimensions[1] * rng.uniform(1.6, 2.5))
                d = sign * direction
                poly = [-side, side, d * length + side, d * length - side]
                clipped = []
                for a, b in zip(poly, poly[1:] + poly[:1]):
                    va, vb = sign * a[1] - arm, sign * b[1] - arm
                    if va >= 0:
                        clipped.append(a)
                    if (va >= 0) != (vb >= 0):
                        clipped.append(a + (b - a) * va / (va - vb))
                xy = np.asarray(clipped)
                vertices = np.vstack(
                    (
                        np.column_stack((xy, np.full(len(xy), -thickness))),
                        np.column_stack((xy, np.full(len(xy), thickness))),
                    )
                )
                self.convex(vertices, first, role, pos=center, rotation=rotation)
            return self.parts[-1].name
        if shape == "hammer":
            # Transverse hammer head with a central neck hub, a wider striking
            # bell on -X, and a tapered wedge peen on +X; all three convex
            # pieces have disjoint interiors separated by x = -hub_x and +hub_x.
            hub_x = float(rng.uniform(0.75, 1.25)) * dimensions[0]
            hub_y = float(rng.uniform(0.30, 0.48)) * r
            hub_z = float(rng.uniform(0.30, 0.48)) * r
            hub = self.primitive(
                "box",
                (hub_x, hub_y, hub_z),
                center,
                rotation,
                parent,
                role,
            )
            bell_len = float(rng.uniform(0.55, 0.95)) * r
            bell_y = hub_y * float(rng.uniform(1.5, 2.15))
            bell_z = hub_z * float(rng.uniform(1.45, 2.05))
            face_scale = float(rng.uniform(0.85, 1.15))
            bell_vertices = np.array(
                [
                    [-hub_x, -bell_y, -bell_z],
                    [-hub_x, bell_y, -bell_z],
                    [-hub_x, -bell_y, bell_z],
                    [-hub_x, bell_y, bell_z],
                    [-hub_x - bell_len, -bell_y * face_scale, -bell_z * face_scale],
                    [-hub_x - bell_len, bell_y * face_scale, -bell_z * face_scale],
                    [-hub_x - bell_len, -bell_y * face_scale, bell_z * face_scale],
                    [-hub_x - bell_len, bell_y * face_scale, bell_z * face_scale],
                ]
            )
            self.convex(bell_vertices, hub, role, pos=center, rotation=rotation)
            peen_len = float(rng.uniform(0.70, 1.25)) * r
            flange_y = hub_y * float(rng.uniform(1.35, 1.85))
            flange_z = hub_z * float(rng.uniform(1.35, 1.85))
            tip_y = hub_y * float(rng.uniform(0.18, 0.42))
            tip_z = flange_z * float(rng.uniform(0.70, 1.0))
            skew_y = float(rng.uniform(-0.25, 0.25)) * hub_y
            peen_vertices = np.array(
                [
                    [hub_x, -flange_y, -flange_z],
                    [hub_x, flange_y, -flange_z],
                    [hub_x, -flange_y, flange_z],
                    [hub_x, flange_y, flange_z],
                    [hub_x + peen_len, skew_y - tip_y, -tip_z],
                    [hub_x + peen_len, skew_y + tip_y, -tip_z],
                    [hub_x + peen_len, skew_y - tip_y, tip_z],
                    [hub_x + peen_len, skew_y + tip_y, tip_z],
                ]
            )
            return self.convex(peen_vertices, hub, role, pos=center, rotation=rotation)
        if shape == "hook":
            # Three convex spans (shank, arch bend, returning bill) with
            # disjoint interiors separated across y = shank_y and the open throat.
            w = float(rng.uniform(0.26, 0.42)) * r
            shank_y = float(rng.uniform(0.65, 1.05)) * dimensions[1]
            t = float(rng.uniform(0.30, 0.50)) * r
            shank = self.primitive(
                "box",
                (w, shank_y, t),
                center,
                rotation,
                parent,
                role,
            )
            gap = float(rng.uniform(0.90, 1.45)) * r
            tip_w = float(rng.uniform(0.24, 0.40)) * r
            bend_h = float(rng.uniform(0.55, 0.90)) * r
            outer_x = w + gap + 2.0 * tip_w
            bevel = float(rng.uniform(0.10, 0.28)) * r
            bend_xy = np.array(
                [
                    [-w, shank_y],
                    [outer_x, shank_y],
                    [outer_x - bevel, shank_y + bend_h],
                    [-w + bevel, shank_y + bend_h],
                ]
            )
            bend_vertices = np.vstack(
                (
                    np.column_stack((bend_xy, np.full(len(bend_xy), -t))),
                    np.column_stack((bend_xy, np.full(len(bend_xy), t))),
                )
            )
            bend = self.convex(bend_vertices, shank, role, pos=center, rotation=rotation)
            drop = float(rng.uniform(1.15, 1.85)) * shank_y
            inward = float(rng.uniform(0.65, 0.95))
            tip_taper = float(rng.uniform(0.75, 1.0))
            bill_xy = np.array(
                [
                    [w + gap, shank_y],
                    [outer_x, shank_y],
                    [w + gap * inward + tip_w * 1.35, shank_y - drop * 0.92],
                    [w + gap * inward, shank_y - drop],
                ]
            )
            bill_vertices = np.vstack(
                (
                    np.column_stack((bill_xy, np.full(len(bill_xy), -t * tip_taper))),
                    np.column_stack((bill_xy, np.full(len(bill_xy), t * tip_taper))),
                )
            )
            return self.convex(bill_vertices, bend, role, pos=center, rotation=rotation)
        if shape == "fork":
            # A crossbar with two to four parallel prongs on +Y, separated by open
            # gaps; the prongs touch the bar's +Y face, so all convex pieces have
            # disjoint interiors.
            prongs = int(rng.integers(2, 5))
            bar_x = float(rng.uniform(0.8, 1.3)) * dimensions[0]
            bar_y = float(rng.uniform(0.25, 0.40)) * r
            t = float(rng.uniform(0.30, 0.50)) * r
            bar = self.primitive("box", (bar_x, bar_y, t), center, rotation, parent, role)
            # Prong half-width: together the prongs cover 40-60 % of the bar.
            prong_w = bar_x / (prongs * float(rng.uniform(1.6, 2.6)))
            length = float(rng.uniform(1.2, 2.2)) * r
            taper = float(rng.uniform(0.4, 1.0))
            last = bar
            for x in np.linspace(-bar_x + prong_w, bar_x - prong_w, prongs):
                tip = bar_y + length * float(rng.uniform(0.85, 1.15))
                xy = np.array(
                    [
                        [x - prong_w, bar_y],
                        [x + prong_w, bar_y],
                        [x + prong_w * taper, tip],
                        [x - prong_w * taper, tip],
                    ]
                )
                vertices = np.vstack(
                    (
                        np.column_stack((xy, np.full(len(xy), -t))),
                        np.column_stack((xy, np.full(len(xy), t))),
                    )
                )
                last = self.convex(vertices, bar, role, pos=center, rotation=rotation)
            return last
        if shape in NOVEL_SHAPES:
            return self.novel_contact(center, parent, rotation, shape, r)
        if shape == "diamond":
            symmetric = rng.random() < 0.2
            positive = np.ones(3) if symmetric else rng.uniform(0.7, 1.3, 3)
            negative = np.ones(3) if symmetric else rng.uniform(0.7, 1.3, 3)
            vertices = np.vstack(
                (np.eye(3) * dimensions * positive, -np.eye(3) * dimensions * negative)
            )
        elif shape == "plate":
            # Four joined convex strips model a shallow bend in the actual
            # collision geometry as well as its rendered surface.
            width, extent = dimensions[0] * 1.6, dimensions[1] * 1.6
            half_thickness = dimensions[2] * 0.108
            bow = 0.0 if rng.random() < 0.2 else float(rng.uniform(-0.22, 0.22)) * width
            sections = []
            for x in np.linspace(-1.0, 1.0, 5):
                y = extent * (0.45 + 0.55 * np.sqrt(max(0.0, 1 - x * x)))
                z = bow * x * x
                sections.append(
                    np.array(
                        [
                            [width * x, -y, z - half_thickness],
                            [width * x, y, z - half_thickness],
                            [width * x, -y, z + half_thickness],
                            [width * x, y, z + half_thickness],
                        ]
                    )
                )
            names = {}
            for i in (1, 0, 2, 3):
                part_parent = parent if i == 1 else names[1 if i in (0, 2) else 2]
                names[i] = self.convex(
                    np.vstack((sections[i], sections[i + 1])),
                    part_parent,
                    role,
                    pos=center,
                    rotation=rotation,
                )
            return names[3]
        else:
            n = 24 if shape == "cylinder" else int(rng.integers(3, 9))
            angles = np.arange(n) * 2 * np.pi / n
            # Correlated polygon profile with clipped corners, rather than
            # unrelated random 3D vertices. Convex spans use their true hull.
            xy = np.column_stack((np.cos(angles), np.sin(angles))) * dimensions[:2]
            if shape == "polyhedron":
                cut = float(rng.uniform(0.05, 0.4))
                xy = np.vstack(
                    (
                        xy * (1 - cut) + np.roll(xy, 1, axis=0) * cut,
                        xy * (1 - cut) + np.roll(xy, -1, axis=0) * cut,
                    )
                )
            height = dimensions[2]
            standard = rng.random() < 0.2
            ratio = (
                (0.0 if standard else float(rng.uniform(0.0, 0.25)))
                if shape == "pyramid"
                else float(rng.uniform(0.25, 1.0))
                if shape in ("frustum", "polyhedron", "prism", "cylinder")
                else 1.0
            )
            if standard and shape in ("prism", "cylinder"):
                ratio = 1.0
            offset = np.zeros(2) if standard else dimensions[:2] * rng.uniform(-0.25, 0.25, 2)
            # A small back section includes the port even for a pointed tip.
            bottom = np.column_stack((xy, np.full(len(xy), -height * 0.2)))
            top = np.column_stack((xy * ratio + offset, np.full(len(xy), height)))
            vertices = np.vstack((bottom, top))
        return self.convex(vertices, parent, role, pos=center, rotation=rotation)

    def novel_contact(self, center, parent, rotation, shape, r):
        """Protocol v12's head families (``NOVEL_SHAPES``), flat in the local x-y plane.

        The first piece holds the port at the local origin; the rest lies towards +Y.
        """
        rng = self.rng
        role = f"head:{shape}"
        t = float(rng.uniform(0.004, 0.009))  # half-thickness

        def piece(xy, parent):
            return self.convex(extrude(xy, t), parent, role, pos=center, rotation=rotation)

        if shape == "ring":
            # A closed ring of 16 segments with an open middle; the port is in its rim.
            radius = float(rng.uniform(0.028, 0.050))
            width = float(rng.uniform(0.004, 0.008))
            stretch = float(rng.uniform(0.7, 1.3))
            angles = (np.arange(17) - 0.5) * 2 * np.pi / 16
            for a, b in zip(angles, angles[1:]):
                xy = [
                    ((radius + d) * np.sin(v) * stretch, radius - (radius + d) * np.cos(v))
                    for v, d in ((a, -width), (a, width), (b, width), (b, -width))
                ]
                parent = piece(xy, parent)
            return parent
        if shape == "rake":
            # A long bar with five to eight short teeth.
            half = float(rng.uniform(0.050, 0.090))
            bar_y = float(rng.uniform(0.005, 0.009))
            teeth = int(rng.integers(5, 9))
            length = float(rng.uniform(0.012, 0.028))
            width = half / teeth * float(rng.uniform(0.3, 0.5))
            bar = piece([(-half, -bar_y), (half, -bar_y), (half, bar_y), (-half, bar_y)], parent)
            for x in np.linspace(-half + width, half - width, teeth):
                last = piece(
                    [(x - width, bar_y), (x + width, bar_y),
                     (x + 0.6 * width, bar_y + length), (x - 0.6 * width, bar_y + length)],
                    bar,
                )  # fmt: skip
            return last
        if shape == "notch":
            # A V opening towards +Y, on a small block that holds the port.
            block = 0.35 * r
            hub = piece(
                [(-block, -block), (block, -block), (block, block), (-block, block)], parent
            )
            angle = float(rng.uniform(0.45, 1.0))  # half the opening angle (rad)
            width = float(rng.uniform(0.004, 0.008))
            apex = width / np.sin(angle)
            for sign in (-1, 1):
                length = float(rng.uniform(0.045, 0.080))
                along = length * np.array([np.sin(angle), np.cos(angle)])
                across = width * np.array([np.cos(angle), -np.sin(angle)])
                xy = np.array([(0, -apex), along + across, along - across, (0, apex)])
                xy[:, 0] *= sign
                last = piece(xy + [0, block], hub)
            return last
        # Star: five to seven pointed spikes around a polygonal hub.
        spikes = int(rng.integers(5, 8))
        inner = float(rng.uniform(0.010, 0.017))
        angles = (np.arange(spikes + 1) - 0.5) * 2 * np.pi / spikes
        corners = inner * np.column_stack((np.sin(angles), np.cos(angles)))
        hub = piece(corners[:-1], parent)
        for a, b in zip(corners, corners[1:]):
            middle = (a + b) / np.linalg.norm(a + b)
            tip = middle * float(rng.uniform(0.035, 0.065))
            last = piece([a, b, tip + 0.1 * (b - a), tip - 0.1 * (b - a)], hub)
        return last

    def attach_contact(self, anchor, parent, basis, rotation, shape):
        """Move the terminal along the support axis until its surface meets the port."""
        start = len(self.parts)
        self.contact(anchor, parent, rotation, shape)
        if shape == "scoop":
            # The existing shell's attachment is already on its rim.
            return
        # Multi-piece heads of the held-out families attach by their first piece
        # (hub, shank, crossbar or rim), which holds the port.
        first_only = shape in UNSEEN_SHAPES + CONFIRMATION_SHAPES + NOVEL_SHAPES
        heads = self.parts[start : start + 1] if first_only else self.parts[start:]
        direction = basis[:, 2]

        def contained(distance):
            point = (np.asarray(anchor) - direction * distance)[None, :]
            return any(inside(part, point)[0] for part in heads)

        low, high = 0.0, 0.25
        for _ in range(36):
            middle = (low + high) * 0.5
            if contained(middle):
                low = middle
            else:
                high = middle
        shift = direction * low * 0.97
        for i in range(start, len(self.parts)):
            self.parts[i] = replace(self.parts[i], pos=tuple(np.asarray(self.parts[i].pos) + shift))

    def route(self, style, radius):
        rng = self.rng
        if style == "direct":
            return np.zeros(3), "mount", np.eye(3), 0
        length = float(rng.uniform(0.045, 0.18))
        if style == "curved":
            lateral = rng.uniform(-0.075, 0.075, 2)
            points = bezier(
                np.array(
                    [[0, 0, 0], [0, 0, length * 0.3], [*lateral, length * 0.7], [*lateral, length]]
                ),
                8,
            )
            parent, basis = self.sweep(points, "mount", radius, taper=rng.uniform(0.7, 1.1))
            return points[-1], parent, basis, 0
        count = int(rng.integers(1, min(4, self.cfg.max_segments) + 1))
        lengths = rng.uniform(0.035, 0.075, count)
        point = np.zeros(3)
        corners = [point.copy()]
        direction = np.array([0.0, 0.0, 1.0])
        for i, distance in enumerate(lengths):
            if i:
                azimuth = rng.uniform(-np.pi, np.pi)
                tilt = rng.uniform(0.4, 1.15)
                direction = np.array(
                    [np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth), np.cos(tilt)]
                )
            point = point + direction * distance
            corners.append(point.copy())
        # Round only a short portion of each corner, retaining the overall
        # route and its changes in direction. Shared rings keep colliders joined.
        points = [corners[0]]
        for i in range(1, len(corners) - 1):
            before, corner, after = corners[i - 1 : i + 2]
            fraction = float(rng.uniform(0.12, 0.30))
            entry = corner + (before - corner) * fraction
            exit = corner + (after - corner) * fraction
            points.append(entry)
            for t in (0.25, 0.5, 0.75):
                points.append((1 - t) ** 2 * entry + 2 * (1 - t) * t * corner + t * t * exit)
            points.append(exit)
        points.append(corners[-1])
        parent, basis = self.sweep(
            np.asarray(points), "mount", radius, taper=1.0, role="support:segment"
        )
        return corners[-1], parent, basis, count - 1


def generate_composed(seed: int, cfg: GeneratorConfig) -> Tool:
    shapes = cfg.heads
    for attempt in range(cfg.max_attempts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 3]))
        b = AssemblyBuilder(rng, cfg)
        style = str(rng.choice(["direct", "segmented", "curved"], p=[0.2, 0.6, 0.2]))
        shape = str(rng.choice(shapes))
        anchor, parent, basis, bends = b.route(style, float(rng.uniform(0.008, 0.016)))
        if shape == "scoop" and style == "direct":
            # Give the bowl a short mounting neck instead of fixing its rim to
            # the middle of the flange.
            anchor = np.array([0.0, 0.0, 0.025])
            parent, basis = b.sweep(
                np.array([[0.0, 0.0, 0.0], anchor]), parent, 0.009, taper=1.0, role="support:neck"
            )
            style = "short-neck"
        # Independent terminal orientation: face-on, sideways and tilted crosses
        # are all possible, even on the same support program.
        rotation = basis @ Rotation.random(random_state=rng).as_matrix()
        if shape in ("scoop", *NOVEL_SHAPES) and np.dot(rotation[:, 1], basis[:, 2]) < 0:
            rotation = rotation @ Rotation.from_euler("z", np.pi).as_matrix()
        b.attach_contact(anchor, parent, basis, rotation, shape)
        tool = Tool(seed, f"{style}:{bends}bends:{shape}", tuple(b.parts), cfg, attempt)
        bb = bounds(tool)
        if (
            bb[1, 2] <= cfg.max_reach
            and bb[0, 2] >= -0.023
            and np.max(bb[1, :2] - bb[0, :2]) <= cfg.max_width
        ):
            # Bounds alone do not guarantee that compound pieces are connected.
            # Reject disconnected assemblies and resample with the next attempt.
            from .validation import validate

            try:
                validate(tool, steps=0)
            except ValueError as error:
                if not str(error).startswith("Disconnected component"):
                    raise
                continue
            return tool
    raise RuntimeError("Could not sample a bounded assembly; relax envelope")
