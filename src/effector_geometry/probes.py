"""Diagnostic probes for evaluation (protocol v4): change what a policy observes or remembers.

A probe evaluates an existing checkpoint with one input changed, so comparing it
with the same checkpoint's normal evaluation (paired by training seed) shows what
the policy relies on. The physical tool, paths and simulation are unchanged.
Every probe and its parameters are fixed before its runs (``protocol.DIAGNOSTIC_RUNS``).

Cloud probes replace each world's observed point cloud for PointNet policies (all
in the mount frame; one draw per world, fixed for the episode, seeded by
``PROBE_SEED`` and the tool's seed). ``memory_reset`` clears a recurrent policy's
state before every step.

Protocol v6 adds two families (``protocol.ANALYSIS_PROBES``):

- memory windows (``memory_window<k>``): the recurrent state is cleared every k
  steps, so the policy remembers at most the last k steps; ``memory_reset`` is k = 1;
- tool regions: the cloud is drawn only from one region of the dense surface
  sample (the head, the support, the tip, or all but the tip), against
  ``cloud_resample``, a draw from the whole surface. PointNet max-pools over the
  points, so a cloud drawn from one region is the policy's view of that region alone.
  A tool without the region (``cloud_support`` on a head mounted directly on the
  flange: held-out 200 and 203, unseen-family 305) is not evaluated under that probe,
  and the probe is compared with the normal evaluation on the remaining tools.

Protocol v7 adds ``start_shared``: every tool starts from one shared arm posture
instead of its own (a tool too long for the standard posture normally starts with
the mount raised just enough, which shows the policy its length).

Protocol v9 adds start-offset probes (``OFFSET_PROBES``): a tool whose own start is
the standard posture starts raised by 3, 6 or 9 cm, or moved back by as much at the
same height, to separate reading the length from the start height from a general
sensitivity to an unfamiliar start.

Protocol v11 adds object probes (``OBJECT_PROBES``): the policy pushes another
object than the training disk (other size, mass, friction or shape). Unlike the
other probes these change the physical task, not an input: the policy's
observations have the same layout, but nothing in them says the object changed.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import sample_surface
from .geometry_encoder import (
    AUGMENT_BANK_POINTS,
    SURFACE_SEED_OFFSET,
    tool_point_cloud_features,
)
from .mjlab_scene import DISK, PushedObject
from .model import Tool

PROBE_SEED = 4004
# cloud_fixed shows every tool as this training tool: a real, familiar shape that
# carries no information about the tool actually mounted.
FIXED_CLOUD_TOOL = 100
NOISE_STD = 0.005  # metres; training augmentation uses 0.002
POSE_ROTATION_DEG = 5.0
POSE_TRANSLATION_M = 0.005

PROBES = {
    "cloud_fixed": f"every tool is observed as training tool {FIXED_CLOUD_TOOL}'s canonical "
    "cloud (the shape input carries no information about the mounted tool)",
    "memory_reset": "the recurrent state is cleared before every step (no memory of the "
    "interaction; every step looks like an episode's first)",
    "cloud_noise": f"Gaussian noise of {NOISE_STD * 1000:g} mm on every observed point "
    "(training: 2 mm)",
    "cloud_pose": f"the cloud is rotated by {POSE_ROTATION_DEG:g} degrees about a random axis "
    f"through the mount and shifted by {POSE_TRANSLATION_M * 1000:g} mm in a random "
    "direction (a mount calibration error)",
    "cloud_partial": "only surface points facing a random horizontal viewing direction (the "
    "side one camera sees; self-occlusion ignored), drawn from the dense surface sample",
}
STEP_S = 0.02  # control step (0.005 s physics step x decimation 4)
MEMORY_WINDOWS = (5, 10, 25, 50, 100)
MEMORY_WINDOW_PROBES = tuple(f"memory_window{k}" for k in MEMORY_WINDOWS)
PROBES |= {
    f"memory_window{k}": f"the recurrent state is cleared every {k} steps ({k * STEP_S:g} s): "
    f"the policy remembers at most its last {k} steps"
    for k in MEMORY_WINDOWS
}
# The tip region: surface points within this distance of the tip (the largest z in
# the mount frame), i.e. the end that pushes.
TIP_REGION_DEPTH = 0.02
REGION_PROBES = ("cloud_resample", "cloud_head", "cloud_support", "cloud_tip", "cloud_no_tip")
PROBES |= {
    "cloud_resample": "a new draw from the whole dense surface sample (the region probes' "
    "control: the same draw, no region left out)",
    "cloud_head": "only the head's surface points, drawn from the dense surface sample",
    "cloud_support": "only the support's surface points (neck and segments), drawn from the "
    "dense surface sample",
    "cloud_tip": f"only surface points within {TIP_REGION_DEPTH * 100:g} cm of the tip, drawn "
    "from the dense surface sample",
    "cloud_no_tip": f"every surface point except those within {TIP_REGION_DEPTH * 100:g} cm of "
    "the tip, drawn from the dense surface sample",
}
CLOUD_PROBES = ("cloud_fixed", "cloud_noise", "cloud_pose", "cloud_partial", *REGION_PROBES)
MEMORY_PROBES = ("memory_reset", *MEMORY_WINDOW_PROBES)
# Protocol v7: every tool starts from one shared arm posture (scripts/shared_start_posture.py
# writes it; evaluate_path.py --start-posture reads it), so the start no longer shows
# how long the tool is. Applies to every policy. Protocol v8 adds start_shared_in_range:
# the shared posture is raised no higher than any training tool's start, and the tools
# that need more (listed in the posture JSON as "excluded") are not evaluated.
POSTURE_PROBES = ("start_shared", "start_shared_in_range")
PROBES |= {
    "start_shared": "every tool starts from one shared arm posture, raised so that every probe "
    "tool clears the disk (normally a long tool starts raised, which shows its length)",
    "start_shared_in_range": "every tool starts from one shared arm posture, raised no higher "
    "than any training tool starts; tools needing a higher start are not evaluated",
}
# Protocol v9: each tool whose own start is the standard posture starts with the mount
# raised by k cm (start_raise<k>: what a policy reading the start takes for a longer
# tool) or moved k cm back towards the robot base at the same height (start_back<k>:
# as far from the usual start, but in a direction that never went with the tool in
# training). Orientation is kept; evaluate_path.py builds the posture
# (mjlab_scene.offset_posture), and a tool whose own start is raised is not evaluated.
START_OFFSETS_CM = (3, 6, 9)
OFFSET_DIRECTIONS = {"raise": (0.0, 0.0, 1.0), "back": (-1.0, 0.0, 0.0)}
OFFSET_PROBES = tuple(f"start_{d}{k}" for d in OFFSET_DIRECTIONS for k in START_OFFSETS_CM)
PROBES |= {
    f"start_raise{k}": f"the tool starts with the mount raised {k} cm above its own (standard) "
    "start posture; tools whose own start is raised are not evaluated"
    for k in START_OFFSETS_CM
}
PROBES |= {
    f"start_back{k}": f"the tool starts with the mount moved {k} cm back towards the robot base, "
    "at its own (standard) start height; tools whose own start is raised are not evaluated"
    for k in START_OFFSETS_CM
}


# Protocol v11: push another object than the training disk (3 cm radius, 3 cm tall,
# 100 g). The policy observes only the object's centre (distance from the mount and to
# the goal, velocity), never its shape, size or mass, so it can notice a different
# object only through how it moves. One property changes per probe; the shapes keep
# the disk's footprint area (28.3 cm²) and height, so shape is the only change.
_AREA = np.pi * DISK.size[0] ** 2
OBJECTS = {
    "object_disk_small": PushedObject(size=(0.02,)),
    "object_disk_large": PushedObject(size=(0.04,)),
    "object_light": PushedObject(mass=0.05),
    "object_heavy": PushedObject(mass=0.3),
    "object_slippery": PushedObject(friction=0.4),
    "object_grippy": PushedObject(friction=1.5),
    "object_square": PushedObject("box", (np.sqrt(_AREA) / 2,) * 2),
    "object_rectangle": PushedObject("box", (np.sqrt(2 * _AREA) / 2, np.sqrt(_AREA / 2) / 2)),
    "object_hexagon": PushedObject("hexagon", (np.sqrt(2 * _AREA / (3 * np.sqrt(3))),)),
}
OBJECT_PROBES = tuple(OBJECTS)
OBJECT_GROUPS = {
    "size": ("object_disk_small", "object_disk_large"),
    "physics": ("object_light", "object_heavy", "object_slippery", "object_grippy"),
    "shape": ("object_square", "object_rectangle", "object_hexagon"),
}
PROBES |= {
    "object_disk_small": "push a disk of 2 cm radius (training: 3 cm)",
    "object_disk_large": "push a disk of 4 cm radius (training: 3 cm); tools whose start "
    "would touch it are not evaluated",
    "object_light": "push a 50 g disk (training: 100 g)",
    "object_heavy": "push a 300 g disk (training: 100 g)",
    "object_slippery": "the disk's friction is 0.4 against the floor and the tool (training: "
    "1.0 and 0.7)",
    "object_grippy": "the disk's friction is 1.5 against the floor and the tool (training: "
    "1.0 and 0.7)",
    "object_square": "push a square box of the disk's footprint area and height (5.3 cm side)",
    "object_rectangle": "push a 2:1 rectangular box of the disk's footprint area and height "
    "(7.5 x 3.8 cm, long side along x at the start); tools whose start would touch it are "
    "not evaluated",
    "object_hexagon": "push a hexagonal prism of the disk's footprint area and height "
    "(3.3 cm circumradius)",
}


def probe_object(probe: str | None) -> PushedObject | None:
    """The pushed object of an object probe, else None (the training disk)."""
    return OBJECTS.get(probe)


def start_offset(probe: str | None) -> tuple[float, float, float] | None:
    """The mount offset (x, y, z metres, world frame) of a start-offset probe, else None."""
    if probe not in OFFSET_PROBES:
        return None
    for direction, unit in OFFSET_DIRECTIONS.items():
        if probe.startswith(f"start_{direction}"):
            k = int(probe.removeprefix(f"start_{direction}")) / 100.0
            return tuple(float(u * k) for u in unit)
    raise AssertionError(probe)


def memory_reset_interval(probe: str | None) -> int | None:
    """Steps between clears of the recurrent state under ``probe`` (None: never cleared)."""
    if probe == "memory_reset":
        return 1
    if probe in MEMORY_WINDOW_PROBES:
        return int(probe.removeprefix("memory_window"))
    return None


def surface_regions(tool: Tool, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``tool_point_cloud_features(tool, count)`` with each point's region.

    Returns the ``(count, 6)`` features and two boolean masks: on a head part (the
    rest lies on the support: neck and segments), and within ``TIP_REGION_DEPTH`` of
    the tip.
    """
    features = tool_point_cloud_features(tool, count=count)
    points, _, labels = sample_surface(tool, count=count, seed=tool.seed + SURFACE_SEED_OFFSET)
    if not np.allclose(points, features[:, :3], atol=1e-6):
        raise AssertionError("Surface sample and point-cloud features disagree")
    body = [p for p in tool.parts if p.role != "mount"]
    head = np.array([body[i].role.startswith("head") for i in labels], dtype=bool)
    tip = points[:, 2] >= points[:, 2].max() - TIP_REGION_DEPTH
    return features, head, tip


def region_mask(probe: str, head: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """The points a region probe keeps."""
    masks = {
        "cloud_resample": np.ones_like(head),
        "cloud_head": head,
        "cloud_support": ~head,
        "cloud_tip": tip,
        "cloud_no_tip": ~tip,
    }
    if probe not in masks:
        raise ValueError(f"Not a region probe: {probe!r}; expected one of {REGION_PROBES}")
    return masks[probe]


def region_is_empty(probe: str | None, tool: Tool) -> bool:
    """True if ``tool`` has no surface in ``probe``'s region (e.g. no support: a head
    mounted directly on the flange). Such a tool is not evaluated under that probe."""
    if probe not in REGION_PROBES:
        return False
    _, head, tip = surface_regions(tool, AUGMENT_BANK_POINTS)
    return not region_mask(probe, head, tip).any()


def probe_clouds(
    probe: str,
    tool: Tool,
    worlds: int,
    count: int,
    channels: int,
    fixed_tool: Tool | None = None,
) -> np.ndarray:
    """Observed clouds under a cloud probe, shape ``(worlds, count, channels)``.

    ``tool`` is the mounted tool (as simulated, e.g. with mesh parts) and
    ``fixed_tool`` the tool shown by ``cloud_fixed``. The unprobed observation is
    ``tool_point_cloud_features(tool, count)[:, :channels]`` in every world.
    """
    if probe not in CLOUD_PROBES:
        raise ValueError(f"Not a cloud probe: {probe!r}; expected one of {CLOUD_PROBES}")
    if channels not in (3, 6):
        raise ValueError("channels must be 3 (positions) or 6 (positions and normals)")
    rng = np.random.default_rng([PROBE_SEED, tool.seed])
    if probe == "cloud_fixed":
        if fixed_tool is None:
            raise ValueError("cloud_fixed needs fixed_tool")
        cloud = tool_point_cloud_features(fixed_tool, count=count)
        clouds = np.repeat(cloud[None], worlds, axis=0)
    elif probe == "cloud_partial":
        bank = tool_point_cloud_features(tool, count=AUGMENT_BANK_POINTS)
        clouds = np.empty((worlds, count, bank.shape[1]), dtype=np.float32)
        for world in range(worlds):
            angle = rng.uniform(0.0, 2.0 * np.pi)
            # Horizontal in the mount frame: perpendicular to the flange axis (+Z).
            view = np.array([np.cos(angle), np.sin(angle), 0.0])
            visible = bank[bank[:, 3:] @ view > 0]
            pick = rng.choice(len(visible), count, replace=len(visible) < count)
            clouds[world] = visible[pick]
    elif probe in REGION_PROBES:
        bank, head, tip = surface_regions(tool, AUGMENT_BANK_POINTS)
        kept = bank[region_mask(probe, head, tip)]
        if not len(kept):
            raise ValueError(f"Tool {tool.seed} has no surface points for {probe}")
        clouds = np.empty((worlds, count, bank.shape[1]), dtype=np.float32)
        for world in range(worlds):
            clouds[world] = kept[rng.choice(len(kept), count, replace=len(kept) < count)]
    else:
        cloud = tool_point_cloud_features(tool, count=count)
        clouds = np.repeat(cloud[None], worlds, axis=0)
        if probe == "cloud_noise":
            clouds[..., :3] += rng.normal(0.0, NOISE_STD, clouds[..., :3].shape)
        else:  # cloud_pose
            for world in range(worlds):
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                rotation = Rotation.from_rotvec(np.radians(POSE_ROTATION_DEG) * axis).as_matrix()
                shift = rng.normal(size=3)
                shift *= POSE_TRANSLATION_M / np.linalg.norm(shift)
                clouds[world, :, :3] = clouds[world, :, :3] @ rotation.T + shift
                clouds[world, :, 3:] = clouds[world, :, 3:] @ rotation.T
    return np.ascontiguousarray(clouds[..., :channels], dtype=np.float32)
