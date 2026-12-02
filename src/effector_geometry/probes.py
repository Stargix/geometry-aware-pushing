"""Diagnostic probes for evaluation (protocol v4): change what a policy observes or remembers.

A probe evaluates an existing checkpoint with one input changed, so comparing it
with the same checkpoint's normal evaluation (paired by training seed) shows what
the policy relies on. The physical tool, paths and simulation are unchanged.
Every probe and its parameters are fixed before its runs (``protocol.DIAGNOSTIC_RUNS``).

Cloud probes replace each world's observed point cloud for PointNet policies (all
in the mount frame; one draw per world, fixed for the episode, seeded by
``PROBE_SEED`` and the tool's seed). ``memory_reset`` clears a recurrent policy's
state before every step.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry_encoder import AUGMENT_BANK_POINTS, tool_point_cloud_features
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
CLOUD_PROBES = ("cloud_fixed", "cloud_noise", "cloud_pose", "cloud_partial")
MEMORY_PROBES = ("memory_reset",)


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
