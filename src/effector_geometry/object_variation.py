"""Training disks that differ from world to world (protocol v13).

Every policy up to v12 was trained on one disk (3 cm radius, 100 g, friction 1.0
with the floor and 0.7 with the tool) and lost most on a smaller or more slippery
one (v11). Here each simulated world keeps its own disk for the whole run, as it
keeps its own tool. The policy is not told which one it has. Height (3 cm) and
shape stay those of the training disk, so the v11 boxes and the hexagon remain
unseen.

This module is batched PyTorch only; ``pushing_task.vary_objects`` writes the
sampled disks into the simulation.
"""

import math
from dataclasses import dataclass

import torch

# Columns of an object table (N, 4), in metres, kilograms and sliding friction.
OBJECT_COLUMNS = ("radius", "mass", "floor_friction", "tool_friction")
# The disk of protocols v1-v12 (mjlab's floor: 1.0; tool parts: 0.7).
STANDARD_OBJECT = (0.03, 0.1, 1.0, 0.7)


@dataclass(frozen=True)
class ObjectRanges:
    """Sampling ranges; their ends are the size and physics probes of protocol v11.

    The radius is uniform, mass and friction are log-uniform (halving and doubling
    are equally likely). Floor and tool friction are drawn separately: the training
    disk has two different values, the v11 probes one common value, and both lie
    inside these ranges.
    """

    radius: tuple[float, float] = (0.02, 0.04)
    mass: tuple[float, float] = (0.05, 0.3)
    floor_friction: tuple[float, float] = (0.4, 1.5)
    tool_friction: tuple[float, float] = (0.4, 1.5)


def sample_objects(
    count: int,
    ranges: ObjectRanges = ObjectRanges(),
    max_radius: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    device="cpu",
) -> torch.Tensor:
    """Draw ``count`` disks, shape (count, 4) (``OBJECT_COLUMNS``).

    ``max_radius`` (count,) lowers the upper end of the radius range per world, for
    a tool whose start leaves less room around the disk.
    """
    u = torch.rand(count, len(OBJECT_COLUMNS), generator=generator, device=device)
    low, high = ranges.radius
    top = torch.full((count,), high, device=device)
    if max_radius is not None:
        top = torch.minimum(top, max_radius.to(top))
        if bool((top < low).any()):
            raise ValueError("A maximum radius lies below the sampled range")
    columns = [low + (top - low) * u[:, 0]]
    for i, name in enumerate(OBJECT_COLUMNS[1:], start=1):
        low, high = (math.log(v) for v in getattr(ranges, name))
        columns.append(torch.exp(low + (high - low) * u[:, i]))
    return torch.stack(columns, dim=-1)


def disk_constants(radius: torch.Tensor, mass: torch.Tensor, half_height: float) -> dict:
    """What MuJoCo derives from a free cylinder's size and mass when it compiles it.

    ``inertia`` (N, 3) about the principal axes (z is the cylinder's axis), the
    inverse weights ``invweight`` (N, 2) (translation, rotation) that scale the
    contact softness, the bounding sphere's radius ``rbound`` (N,) and the
    half-extents ``half`` (N, 3) for the collision broadphase.
    """
    height = 2.0 * half_height
    side = mass * (3.0 * radius**2 + height**2) / 12.0
    axis = mass * radius**2 / 2.0
    rotation = (2.0 / side + 1.0 / axis) / 3.0
    return {
        "inertia": torch.stack((side, side, axis), dim=-1),
        "invweight": torch.stack((1.0 / mass, rotation), dim=-1),
        "rbound": torch.sqrt(radius**2 + half_height**2),
        "half": torch.stack((radius, radius, torch.full_like(radius, half_height)), dim=-1),
    }
