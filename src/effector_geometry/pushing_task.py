"""Single-tool Panda pushing baseline for mjlab 1.6."""

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import DifferentialIKActionCfg
from mjlab.envs.mdp.actions.differential_ik import DifferentialIKAction
from mjlab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation.mdp import LiftingCommandCfg
from mjlab.tasks.manipulation.mdp import observations as manipulation_obs
from mjlab.tasks.manipulation.mdp.commands import LiftingCommand
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from . import generate  # noqa: F401
from .contact_starts import (
    choose_contact_starts,
    choose_tool_starts,
    load_contact_starts,
    shift_for_radius,
)
from .descriptors import tool_descriptors
from .geometry import sample_surface
from .geometry_encoder import (
    AUGMENT_BANK_POINTS,
    AUGMENT_NOISE_STD,
    GEOMETRY_OBS_MODES,
    MLP_GEOMETRY_POINTS,
    POINT_CLOUD_LAYOUTS,
    tool_point_cloud_features,
)
from .mjlab_scene import (
    DISK,
    PushedObject,
    disk_spec,
    mesh_parts,
    panda_entity,
    panda_variant_entity,
    start_posture,
    validate_start,
)
from .model import Tool
from .object_variation import STANDARD_OBJECT, ObjectRanges, disk_constants, sample_objects
from .paths import (
    VARIED_PATHS,
    PathRanges,
    PathTaskCfg,
    PathTracker,
    arc_lengths,
    lookahead_points,
    path_points,
    point_at,
    project,
    sample_paths,
)
from .protocol import protocol_tool

DISK_HEIGHT = 0.015
# Protocol step 4. The termination limit of each world's tolerance level: one level
# tighter after a success, one looser after a failure (per-world, after Rudin et al.,
# CoRL 2021). Level 0 is the limit reward's 3.5 cm; the top level is the 2.5 cm rule.
TOLERANCE_LEVELS = (0.035, 0.0325, 0.030, 0.0275, 0.025)
# Path points ahead of the disk that only the privileged critic sees (2-16 cm).
CRITIC_LOOKAHEAD = tuple(round(0.02 * k, 2) for k in range(1, 9))
# Tool descriptors the privileged critic sees (descriptors.tool_descriptors).
CRITIC_DESCRIPTORS = ("length", "lever_arm", "tip_offset", "tip_width", "mass")


def limit_orientation(reference, desired, max_angle):
    """Project unit quaternions onto the shortest rotation from a reference."""
    dot = (reference * desired).sum(dim=-1, keepdim=True)
    desired = torch.where(dot < 0, -desired, desired)
    angle = 2.0 * torch.acos(dot.abs().clamp(0.0, 1.0))
    fraction = (max_angle / angle.clamp_min(1e-6)).clamp(max=1.0)
    half_angle = angle * 0.5
    denominator = torch.sin(half_angle).clamp_min(1e-6)
    blended = (
        torch.sin((1.0 - fraction) * half_angle) / denominator * reference
        + torch.sin(fraction * half_angle) / denominator * desired
    )
    return torch.where(angle < 1e-5, desired, blended)


class LimitedOrientationIK(DifferentialIKAction):
    """Limit commanded orientation to a cone around the episode's starting pose."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reference_quat = torch.zeros_like(self._desired_quat)
        self.reference_pending = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        points = torch.tensor(cfg.surface_points, device=self.device)
        if points.ndim == 3:
            # One point set per tool: give each world its own tool's points.
            points = points[env.sim.world_to_variant["robot"].to(self.device).long()]
        else:
            points = points.unsqueeze(0).expand(self.num_envs, -1, -1)
        self.surface_points = points

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.reference_pending[env_ids if env_ids is not None else slice(None)] = True

    def process_actions(self, actions):
        _, current = self._get_frame_pose()
        self.reference_quat[self.reference_pending] = current[self.reference_pending]
        self.reference_pending[:] = False
        super().process_actions(actions)
        self._desired_quat[:] = limit_orientation(
            self.reference_quat, self._desired_quat, self.cfg.max_orientation_angle
        )
        points = self.surface_points
        rotation = self._desired_quat.unsqueeze(1).expand(-1, points.shape[1], -1)
        world_offsets = quat_apply(rotation.reshape(-1, 4), points.reshape(-1, 3))
        lowest = world_offsets.reshape(self.num_envs, -1, 3)[:, :, 2].amin(dim=1)
        minimum_z = self._env.scene.env_origins[:, 2] + self.cfg.floor_clearance - lowest
        self._desired_pos[:, 2] = torch.maximum(self._desired_pos[:, 2], minimum_z)


@dataclass(kw_only=True)
class LimitedOrientationIKCfg(DifferentialIKActionCfg):
    max_orientation_angle: float = 0.35
    floor_clearance: float = 0.02
    surface_points: list = field(default_factory=list)

    def build(self, env):
        return LimitedOrientationIK(self, env)


def disk_velocity(env):
    """Disk linear velocity in world axes."""
    return env.scene["disk"].data.root_link_lin_vel_w


def mount_pose(env):
    """Mount position and orientation relative to the environment origin."""
    robot = env.scene["robot"]
    site_id = robot.find_sites("tool_mount")[0][0]
    position = robot.data.site_pos_w[:, site_id] - env.scene.env_origins
    return torch.cat((position, robot.data.site_quat_w[:, site_id]), dim=-1)


def tool_index(env):
    """Each world's tool index in a multi-tool task (mjlab mesh variants), shape (B,)."""
    cache = env.__dict__.setdefault("_effector_cache", {})
    if "tool_index" not in cache:
        cache["tool_index"] = env.sim.world_to_variant["robot"].to(env.device).long()
    return cache["tool_index"]


def per_world(env, values):
    """A configuration table (nested lists or an array) as a cached tensor on the device.

    Tables are converted once per object; pass the same persistent object (a
    term's params) each step, not a new list.
    """
    cache = env.__dict__.setdefault("_effector_cache", {})
    key = id(values)
    if key not in cache:
        cache[key] = torch.as_tensor(values, device=env.device, dtype=torch.float32)
    return cache[key]


def tool_points_local(env, points):
    """Mount-frame tool points per world (B, P, 3), for one tool (P, 3) or per tool (K, P, 3)."""
    table = per_world(env, points)
    if table.ndim == 3:
        return table[tool_index(env)]
    return table.unsqueeze(0).expand(env.num_envs, -1, -1)


def tool_geometry(env, points):
    """Observation: each world's tool surface points in the mount frame, flattened."""
    return tool_points_local(env, points).reshape(env.num_envs, -1)


def world_tool_geometry(env, clouds):
    """Observation: one fixed cloud per world, (B, P, C) flattened (evaluation probes)."""
    table = per_world(env, clouds)
    if table.ndim != 3 or table.shape[0] != env.num_envs:
        raise ValueError(f"Expected one cloud per world ({env.num_envs}), got {tuple(table.shape)}")
    return table.reshape(env.num_envs, -1)


def replace_tool_clouds(cfg, clouds):
    """Observe ``clouds`` (one per world) instead of the tool's own cloud (evaluation probes).

    The term keeps its place in every observation group, so PointNet models still
    find the cloud in the trailing entries.
    """
    clouds = np.asarray(clouds, dtype=np.float32)
    if clouds.ndim != 3 or clouds.shape[0] != cfg.scene.num_envs:
        raise ValueError(f"Expected one cloud per world ({cfg.scene.num_envs}), got {clouds.shape}")
    term = ObservationTermCfg(func=world_tool_geometry, params={"clouds": clouds.tolist()})
    for group in cfg.observations.values():
        if "tool_geometry" not in group.terms:
            raise ValueError("The task has no tool geometry observation to replace")
        group.terms["tool_geometry"] = term


class AugmentedToolCloud:
    """Observation: each world's tool point cloud, drawn anew at every reset (training).

    With one fixed cloud per tool, 16 training tools give the policy only 16
    distinct inputs, which it can use as tool labels instead of shapes. Here each
    episode sees ``count`` points drawn without replacement from a larger surface
    sample of its own tool (``bank``: mount-frame positions and unit normals, one
    table per tool), with Gaussian noise of ``noise_std`` metres on the positions;
    normals are kept. With ``sort_by_height`` the drawn points are ordered by
    height, as the geometry MLP's fixed cloud is. The cloud stays fixed within an
    episode. Actor and critic get separate copies of this term (mjlab copies terms
    per group), so the first instance draws and every instance reads that shared
    draw.
    """

    _CACHE_KEY = "augmented_tool_cloud"

    def __init__(self, cfg, env):
        self.env = env
        self.count = int(cfg.params["count"])
        self.noise_std = float(cfg.params["noise_std"])
        self.sort_by_height = bool(cfg.params.get("sort_by_height", False))
        cache = env.__dict__.setdefault("_effector_cache", {})
        self.owner = self._CACHE_KEY not in cache
        if self.owner:
            bank = torch.as_tensor(cfg.params["bank"], device=env.device, dtype=torch.float32)
            if bank.ndim == 2:
                bank = bank.unsqueeze(0)
            if self.count > bank.shape[1]:
                raise ValueError(f"Cannot draw {self.count} of {bank.shape[1]} bank points")
            cloud = torch.zeros(env.num_envs, self.count, bank.shape[-1], device=env.device)
            cache[self._CACHE_KEY] = {"bank": bank, "cloud": cloud}
        self.state = cache[self._CACHE_KEY]
        if self.owner:
            self._draw(torch.arange(env.num_envs, device=env.device))

    def _draw(self, ids):
        bank = self.state["bank"]
        if bank.shape[0] > 1:
            tools = tool_index(self.env)[ids]
        else:
            tools = torch.zeros(len(ids), dtype=torch.long, device=bank.device)
        choice = torch.rand(len(ids), bank.shape[1], device=bank.device).argsort(dim=1)
        cloud = bank[tools.unsqueeze(1), choice[:, : self.count]]  # (n, count, 6), a copy
        cloud[..., :3] += self.noise_std * torch.randn_like(cloud[..., :3])
        if self.sort_by_height:
            order = cloud[..., 2].argsort(dim=1)
            cloud = torch.gather(cloud, 1, order.unsqueeze(-1).expand_as(cloud))
        self.state["cloud"][ids] = cloud

    def reset(self, env_ids=None):
        if not self.owner:
            return
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.env.num_envs, device=self.env.device)
        else:
            ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long).reshape(-1)
        if len(ids):
            self._draw(ids)

    def __call__(self, env, bank, count, noise_std, sort_by_height=False):
        del env, bank, count, noise_std, sort_by_height  # used at construction
        cloud = self.state["cloud"]
        return cloud.reshape(cloud.shape[0], -1)


def set_start_postures(env, env_ids, postures):
    """Startup event: give each world the start posture of its tool.

    ``postures`` holds one joint-name-to-angle dict per tool. Joint resets read the
    per-world default joint positions, so later resets keep each tool's posture.
    """
    robot = env.scene["robot"]
    table = torch.tensor(
        [[posture[name] for name in robot.joint_names] for posture in postures],
        device=env.device,
        dtype=robot.data.default_joint_pos.dtype,
    )
    positions = table[tool_index(env)]
    robot.data.default_joint_pos[:] = positions
    robot.write_joint_state_to_sim(positions, torch.zeros_like(positions))


def object_table(env):
    """Each world's disk (N, 4) (``OBJECT_COLUMNS``), or None when all have the standard one."""
    return env.__dict__.setdefault("_effector_cache", {}).get("objects")


@requires_model_fields(
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "geom_friction",
    "body_mass",
    "body_inertia",
    "body_subtreemass",
    "body_invweight0",
    "dof_invweight0",
)
def vary_objects(env, env_ids, ranges, max_radius):
    """Startup event (training, protocol v13): give each world its own disk for the run.

    ``max_radius`` holds each tool's largest disk (``largest_start_radius``). MuJoCo
    takes the larger friction of two touching surfaces, so the sampled floor and tool
    frictions are written to the floor and the tool, and the disk gets the smaller of
    the two. The constants MuJoCo derives from size and mass are written with them
    (``disk_constants``), so no recomputation over the whole robot is needed.
    """
    if env_ids is not None and len(env_ids) != env.num_envs:
        raise ValueError("vary_objects sets every world at once, at startup")
    limits = per_world(env, max_radius)
    tools = tool_index(env) if len(limits) > 1 else torch.zeros(env.num_envs, dtype=torch.long)
    objects = sample_objects(
        env.num_envs, ranges, limits[tools.to(limits.device)], device=env.device
    )
    radius, mass, floor_friction, tool_friction = objects.unbind(-1)
    constants = disk_constants(radius, mass, DISK_HEIGHT)
    disk, robot = env.scene["disk"], env.scene["robot"]
    model, mj = env.sim.model, env.sim.mj_model

    geom, body = int(disk.indexing.geom_ids[0]), int(disk.indexing.root_body_id)
    model.geom_size[:, geom, 0] = radius
    model.geom_rbound[:, geom] = constants["rbound"]
    model.geom_aabb[:, geom, 1] = constants["half"]
    model.body_subtreemass[:, 0] += mass - model.body_mass[:, body]  # the world's total
    model.body_subtreemass[:, body] = mass
    model.body_mass[:, body] = mass
    model.body_inertia[:, body] = constants["inertia"]
    model.body_invweight0[:, body] = constants["invweight"]
    dofs = disk.indexing.free_joint_v_adr.long()
    model.dof_invweight0[:, dofs] = constants["invweight"].repeat_interleave(3, dim=1)

    floor = np.flatnonzero(mj.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    tool_body = int(robot.indexing.body_ids[robot.find_bodies("tool")[0][0]])
    parts = np.flatnonzero(mj.geom_bodyid == tool_body)
    if len(floor) != 1 or len(parts) == 0:
        raise RuntimeError(f"Expected one floor and the tool's parts, got {floor} and {parts}")
    model.geom_friction[:, int(floor[0]), 0] = floor_friction
    for part in parts:
        model.geom_friction[:, int(part), 0] = tool_friction
    model.geom_friction[:, geom, 0] = torch.minimum(floor_friction, tool_friction)
    env.__dict__.setdefault("_effector_cache", {})["objects"] = objects


def object_properties(env):
    """Privileged critic: each world's disk, relative to the standard one."""
    standard = torch.tensor(STANDARD_OBJECT, device=env.device)
    objects = object_table(env)
    if objects is None:  # while the managers are built, before the startup event
        return torch.ones(env.num_envs, len(standard), device=env.device)
    return objects / standard


def largest_start_radius(panda_xml, tool, posture, ranges, step: float = 0.0025):
    """The largest disk radius in ``ranges`` that ``tool``'s start leaves room for.

    Larger disks need a wider free region around the start (``validate_start``). The
    standard disk always fits; 255 of the 256 tools of the stretched bank have room
    for the 4 cm disk too.
    """
    radius = ranges.radius[1]
    while radius > DISK.size[0] + 1e-9:
        try:
            validate_start(panda_xml, tool, posture, PushedObject(size=(radius,)))
            return radius
        except ValueError:
            radius -= step
    return min(DISK.size[0], ranges.radius[1])


def tool_points_world(env, points):
    """Tool surface points given in the mount frame, in world coordinates (B, P, 3)."""
    robot = env.scene["robot"]
    site_id = robot.find_sites("tool_mount")[0][0]
    position = robot.data.site_pos_w[:, site_id]
    orientation = robot.data.site_quat_w[:, site_id]
    local = tool_points_local(env, points).to(position.dtype)
    rotation = orientation.unsqueeze(1).expand(-1, local.shape[1], -1)
    world = quat_apply(rotation.reshape(-1, 4), local.reshape(-1, 3))
    return world.reshape(env.num_envs, -1, 3) + position.unsqueeze(1)


def _tool_to_disk(env, points):
    """Offset from the closest sampled tool surface point to the disk, and its length."""
    world = tool_points_world(env, points)
    disk = env.scene["disk"].data.root_link_pos_w.unsqueeze(1)
    offsets = disk - world
    distance, index = torch.linalg.vector_norm(offsets, dim=-1).min(dim=-1)
    rows = torch.arange(env.num_envs, device=distance.device)
    return offsets[rows, index], distance


def approach_disk(env, points):
    """Reward proximity of any sampled tool surface to the disk."""
    _, distance = _tool_to_disk(env, points)
    return 1.0 - torch.tanh(distance / 0.2)


def stable_at_goal(env):
    """Shared success predicate for the reward and the end-of-episode evaluation."""
    disk = env.scene["disk"].data
    goal = env.command_manager.get_term("goal").target_pos
    error = torch.linalg.vector_norm((disk.root_link_pos_w - goal)[:, :2], dim=-1)
    speed = torch.linalg.vector_norm(disk.root_link_lin_vel_w, dim=-1)
    height = disk.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    axis = torch.zeros_like(disk.root_link_pos_w)
    axis[:, 2] = 1.0
    upright = quat_apply(disk.root_link_quat_w, axis)[:, 2].abs() > 0.95
    return (error < 0.02) & (speed < 0.02) & (torch.abs(height - 0.015) < 0.01) & upright


def stable_goal_reward(env):
    return stable_at_goal(env).float()


def velocity_toward_goal(env):
    """Reward disk motion toward the goal and penalize motion away from it."""
    disk = env.scene["disk"].data
    goal = env.command_manager.get_term("goal").target_pos
    delta = (goal - disk.root_link_pos_w)[:, :2]
    direction = delta / torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(1e-6)
    speed = (disk.root_link_lin_vel_w[:, :2] * direction).sum(dim=-1)
    return (speed / 0.1).clamp(-1.0, 1.0)


def goal_proximity(env):
    """Reward goal proximity, with the strongest speed penalty near the goal."""
    disk = env.scene["disk"].data
    goal = env.command_manager.get_term("goal").target_pos
    error = torch.linalg.vector_norm((disk.root_link_pos_w - goal)[:, :2], dim=-1)
    speed = torch.linalg.vector_norm(disk.root_link_lin_vel_w, dim=-1)
    height = disk.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    axis = torch.zeros_like(disk.root_link_pos_w)
    axis[:, 2] = 1.0
    upright = quat_apply(disk.root_link_quat_w, axis)[:, 2].abs().clamp(0.0, 1.0)
    return (
        (1.0 - torch.tanh(error / 0.15))
        * torch.exp(-(speed / 0.1) * torch.exp(-torch.square(error / 0.04)))
        * torch.exp(-torch.square((height - 0.015) / 0.02))
        * upright
    )


class PushingGoalCommand(LiftingCommand):
    def _update_metrics(self):
        position = self.object.data.root_link_pos_w
        self.metrics["object_height"] = position[:, 2]
        self.metrics["position_error"] = torch.linalg.vector_norm(
            self.target_pos - position, dim=-1
        )
        at_goal = stable_at_goal(self._env).float()
        self.episode_success = torch.maximum(self.episode_success, at_goal)
        self.metrics["at_goal"] = at_goal
        self.metrics["episode_success"] = self.episode_success

    def compute_success(self):
        return stable_at_goal(self._env)


@dataclass(kw_only=True)
class PushingGoalCfg(LiftingCommandCfg):
    def build(self, env):
        return PushingGoalCommand(self, env)


class PathCommand(PushingGoalCommand):
    """Reference path starting at the disk's reset position; the goal is its endpoint.

    The goal position is kept in ``target_pos`` so the stable-finish check, goal
    observations and goal rewards of the point-goal task apply to the endpoint.
    Success is latched once the path rule in ``paths.PathTracker`` is met; an
    episode that times out without it is a failure.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        task = cfg.path
        self.task = task
        # Frozen scenarios may have a sixth value, the number of bends (paths.path_points).
        width = len(cfg.scenarios[0]) if cfg.scenarios else 5
        self.params = torch.zeros(self.num_envs, width, device=self.device)
        self.points = torch.zeros(self.num_envs, task.resolution, 2, device=self.device)
        self.lengths = torch.zeros(self.num_envs, task.resolution, device=self.device)
        self.tracker = PathTracker(self.num_envs, task.success, device=self.device)
        self.scenarios = (
            torch.tensor(cfg.scenarios, device=self.device, dtype=torch.float32)
            if cfg.scenarios
            else None
        )
        names = ("cross_track", "max_cross_track", "checkpoints", "path_success", "contact_start",
                 "tolerance_level")  # fmt: skip
        for name in names:
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        # Tolerance curriculum (training only): each world's level indexes the limits.
        self.curriculum = cfg.tolerance_levels is not None and self.scenarios is None
        self.tolerance_limits = torch.tensor(
            cfg.tolerance_levels or TOLERANCE_LEVELS[:1], device=self.device
        )
        self.tolerance_level = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.starts = None
        if cfg.contact_starts is not None and self.scenarios is None:
            files, digests = cfg.contact_starts, cfg.contact_starts_digest
            if isinstance(files, str):
                files, digests = (files,), (digests,)
            # One file per tool, stored back to back; tool k's starts begin at offsets[k].
            loaded = [load_contact_starts(f, d) for f, d in zip(files, digests, strict=True)]
            self.starts = {
                key: torch.cat([s[key] for s in loaded]).to(self.device)
                for key in ("params", "joint_pos", "joint_vel")
            }
            counts = torch.tensor([len(s["params"]) for s in loaded], device=self.device)
            if int(counts.sum()) == 0:
                raise ValueError("The contact start files hold no starts")
            self.start_counts = counts
            self.start_offsets = torch.cumsum(counts, 0) - counts

    @property
    def breach_limit(self):
        """Each world's current termination limit for the cross-track error (m)."""
        return self.tolerance_limits[self.tolerance_level]

    def update_tolerance_levels(self, env_ids):
        """One level tighter for each world whose episode just succeeded, one looser
        otherwise. Called on reset, before the tracker forgets the episode."""
        if not self.curriculum:
            return
        step = self.tracker.succeeded[env_ids].long() * 2 - 1
        top = len(self.tolerance_limits) - 1
        self.tolerance_level[env_ids] = (self.tolerance_level[env_ids] + step).clamp(0, top)

    def _resample_command(self, env_ids):
        n = len(env_ids)
        self.update_tolerance_levels(env_ids)
        self.episode_success[env_ids] = 0.0
        use_start = None
        if self.scenarios is not None:
            # Frozen evaluation: environment i always runs scenario i.
            params = self.scenarios[env_ids % len(self.scenarios)]
        else:
            params = sample_paths(
                n,
                self.task.ranges,
                self.task.curve_probability,
                device=self.device,
                curve_ranges=self.task.curve_ranges,
            )
            if self.starts is not None and len(self.start_counts) > 1:
                # Each world draws from the starts recorded with its own tool.
                use_start, index = choose_tool_starts(
                    tool_index(self._env)[env_ids],
                    self.cfg.contact_start_probability,
                    self.start_offsets,
                    self.start_counts,
                )
            elif self.starts is not None:
                use_start, index = choose_contact_starts(
                    n,
                    self.cfg.contact_start_probability,
                    len(self.starts["params"]),
                    device=self.device,
                )
            if use_start is not None:
                # A contact start brings the path it was recorded for.
                recorded = self.starts["params"][index]
                objects = object_table(self._env)
                if objects is not None:
                    recorded = shift_for_radius(recorded, objects[env_ids, 0])
                params = torch.where(use_start[:, None], recorded, params)
                self.metrics["contact_start"][env_ids] = use_start.float()
        origins = self._env.scene.env_origins[env_ids]
        points = path_points(params, self.task.resolution) + origins[:, None, :2]
        self.params[env_ids] = params
        self.points[env_ids] = points
        self.lengths[env_ids] = arc_lengths(points)
        self.tracker.reset(env_ids)
        self.target_pos[env_ids, :2] = points[:, -1]
        self.target_pos[env_ids, 2] = origins[:, 2] + DISK_HEIGHT

        position = torch.cat((points[:, 0], origins[:, 2:] + DISK_HEIGHT + 1e-4), dim=-1)
        quat = torch.zeros(n, 4, device=self.device)
        quat[:, 0] = 1.0
        self.object.write_root_link_pose_to_sim(torch.cat((position, quat), -1), env_ids=env_ids)
        self.object.write_root_link_velocity_to_sim(
            torch.zeros(n, 6, device=self.device), env_ids=env_ids
        )
        if use_start is not None and use_start.any():
            # Commands reset after the reset events, so this replaces the fixed arm pose.
            chosen = index[use_start]
            self._env.scene["robot"].write_joint_state_to_sim(
                self.starts["joint_pos"][chosen],
                self.starts["joint_vel"][chosen],
                env_ids=env_ids[use_start],
            )
        self._pending_forward = True

    def compute(self, dt, env_ids=None):
        # Advance the tracker once per environment step only. mjlab also calls
        # compute on the reset path (env_ids given), where no time has passed;
        # on auto-reset steps freshly reset environments receive dt = 0.
        if env_ids is None:
            planar = self.object.data.root_link_pos_w[:, :2]
            stable = stable_at_goal(self._env)
            self.tracker.update(planar, self.points, self.lengths, stable, dt)
        super().compute(dt, env_ids)

    def _update_metrics(self):
        position = self.object.data.root_link_pos_w
        stable = stable_at_goal(self._env)
        _, cross_track, _ = project(position[:, :2], self.points, self.lengths)
        # Every metric must be its own tensor: on reset, mjlab logs each metric and
        # then zeroes it in place, so a shared tensor is logged as 0 after the first
        # read (path_success shared episode_success and always logged 0), and an
        # alias of tracker state would be zeroed with it.
        self.episode_success = self.tracker.succeeded.float()
        self.metrics["object_height"] = position[:, 2]
        self.metrics["position_error"] = torch.linalg.vector_norm(
            self.target_pos - position, dim=-1
        )
        self.metrics["at_goal"] = stable.float()
        self.metrics["episode_success"] = self.episode_success
        self.metrics["cross_track"] = cross_track
        self.metrics["max_cross_track"] = self.tracker.max_cross_track.clone()
        self.metrics["checkpoints"] = (
            self.tracker.next_checkpoint.float() / self.tracker.num_checkpoints
        )
        self.metrics["path_success"] = self.episode_success.clone()
        self.metrics["tolerance_level"] = self.tolerance_level.float()

    def compute_success(self):
        return self.tracker.succeeded


@dataclass(kw_only=True)
class PathCommandCfg(PushingGoalCfg):
    path: PathTaskCfg = field(default_factory=PathTaskCfg)
    scenarios: tuple | None = None
    """Frozen path parameter rows for evaluation; None samples paths per episode."""
    contact_starts: str | tuple[str, ...] | None = None
    """Contact start file, or one per tool in tool order (training only; ignored
    with ``scenarios``)."""
    contact_starts_digest: str | tuple[str, ...] | None = None
    contact_start_probability: float = 0.0
    tolerance_levels: tuple[float, ...] | None = None
    """Termination limits of the tolerance curriculum (training only; ignored with
    ``scenarios``); None keeps one fixed limit."""

    def build(self, env):
        return PathCommand(self, env)


def _path_state(env):
    command = env.command_manager.get_term("goal")
    planar = env.scene["disk"].data.root_link_pos_w[:, :2]
    progress, cross_track, tangent = project(planar, command.points, command.lengths)
    return command, planar, progress, cross_track, tangent


def path_lookahead(env):
    """Path points ahead of the disk's projection, relative to the disk, world axes."""
    command, planar, progress, _, _ = _path_state(env)
    ahead = lookahead_points(
        planar, command.points, command.lengths, progress, command.task.lookahead
    )
    return ahead.reshape(env.num_envs, -1)


def path_progress(env, gate: float = 0.05, speed: float = 0.1):
    """Reward new arc-length progress, only while the disk stays near the path.

    Progress is measured against the best progress recorded so far, so moving back
    and forth along the path earns nothing. Rewards are computed before the
    command updates its tracker in each step.
    """
    command, _, progress, cross_track, _ = _path_state(env)
    gain = (progress - command.tracker.best_progress).clamp_min(0.0)
    return (gain / (speed * env.step_dt)).clamp(max=1.0) * (cross_track < gate)


def velocity_along_path(env, gate: float = 0.05):
    """Disk velocity along the local path tangent, zero when far from the path."""
    _, _, _, cross_track, tangent = _path_state(env)
    velocity = env.scene["disk"].data.root_link_lin_vel_w[:, :2]
    speed = (velocity * tangent).sum(dim=-1)
    return (speed / 0.1).clamp(-1.0, 1.0) * (cross_track < gate)


def cross_track_penalty(env, scale: float = 0.025):
    """Squared cross-track error in units of the success tolerance, capped."""
    _, _, _, cross_track, _ = _path_state(env)
    return torch.square(cross_track / scale).clamp(max=4.0)


def path_finish(env):
    """Goal proximity, but only once every checkpoint has been passed in order."""
    command = env.command_manager.get_term("goal")
    return goal_proximity(env) * command.tracker.all_checkpoints()


def path_stable_finish(env):
    command = env.command_manager.get_term("goal")
    return (stable_at_goal(env) & command.tracker.all_checkpoints()).float()


def cross_track_limit_penalty(env, start: float = 0.02, limit: float = 0.025):
    """Per-step penalty that is zero below ``start`` and 1 at the success limit.

    It grows quadratically beyond the limit and is capped at 4, so staying just
    inside 2.5 cm is cheap and drifting just outside it is not.
    """
    _, _, _, cross_track, _ = _path_state(env)
    return torch.square((cross_track - start).clamp_min(0.0) / (limit - start)).clamp(max=4.0)


def worst_cross_track_increase(env, floor: float = 0.015, scale: float = 0.005):
    """Penalize each new episode maximum of the cross-track error above ``floor``.

    The success rule fails an episode on its worst moment, so this charges exactly
    that: summed over an episode it equals ``(max cross-track - floor) / scale``.
    The value is divided by the step duration because mjlab scales rewards by it;
    the weight is therefore the episode-return cost per ``scale`` metres.
    Rewards run before the tracker update, so the tracker holds the previous maximum.
    """
    command, _, _, cross_track, _ = _path_state(env)
    previous = command.tracker.max_cross_track.clamp_min(floor)
    increase = (cross_track.clamp_min(floor) - previous).clamp_min(0.0)
    return increase / scale / env.step_dt


def path_success_bonus(env):
    """One-time bonus on the step after the path success rule is first met.

    Divided by the step duration, so the weight is the bonus in episode return.
    """
    command = env.command_manager.get_term("goal")
    return command.tracker.newly_succeeded.float() / env.step_dt


def push_pose(env, points, scale: float = 0.2):
    """Reward pushing the disk forward along the path from behind it.

    Approach alone lets a policy hover next to the disk without ever pushing it
    (one limit seed never reached a checkpoint). This is the approach reward times
    how well the tool-to-disk direction matches the path tangent, times the disk's
    forward speed along the path (as in ``velocity_along_path``, negatives clipped).
    It pays nothing for holding a pose: the first version did, and was switched off
    at the first checkpoint, so policies learned to sit behind the disk (job 6).
    """
    _, _, _, _, tangent = _path_state(env)
    offset, distance = _tool_to_disk(env, points)
    planar = offset[:, :2]
    direction = planar / torch.linalg.vector_norm(planar, dim=-1, keepdim=True).clamp_min(1e-6)
    alignment = (direction * tangent).sum(dim=-1).clamp_min(0.0)
    forward = velocity_along_path(env).clamp_min(0.0)
    return (1.0 - torch.tanh(distance / scale)) * alignment * forward


def path_finish_distance(env, radius: float = 0.025):
    """Distance-to-end reward after the last checkpoint, with no speed penalty.

    The last checkpoint is reached within 2.5 cm, but a stable finish needs the
    disk within 2 cm of the end. ``goal_proximity`` barely changes over that range
    and penalizes motion near the goal, so policies stop 2.0-2.2 cm short. This
    term is linear in the remaining distance: 0 at ``radius``, 1 at the end point.
    """
    command, planar, _, _, _ = _path_state(env)
    error = torch.linalg.vector_norm(planar - command.points[:, -1], dim=-1)
    closeness = (1.0 - error / radius).clamp(0.0, 1.0)
    return closeness * command.tracker.all_checkpoints()


def cross_track_breach(env, limit: float = 0.035):
    """Terminate once the disk is clearly off the path (beyond the 2.5 cm rule)."""
    _, _, _, cross_track, _ = _path_state(env)
    return cross_track > limit


def cross_track_breach_curriculum(env):
    """Terminate beyond each world's tolerance-curriculum limit (3.5 down to 2.5 cm)."""
    command, _, _, cross_track, _ = _path_state(env)
    return cross_track > command.breach_limit


def path_tracking_state(env):
    """Privileged critic: the state the success rule is decided on.

    Signed cross-track error and the episode's worst one (in units of the 2.5 cm
    tolerance), progress and best progress as shares of the path, the share of
    checkpoints passed, the stable-finish time as a share of the hold time, the
    success latch, and the world's termination limit (tolerance units).
    """
    command, planar, progress, cross_track, tangent = _path_state(env)
    tracker = command.tracker
    tolerance = tracker.cfg.max_cross_track
    closest = point_at(command.points, command.lengths, progress[:, None])[:, 0]
    away = planar - closest
    side = torch.sign(tangent[:, 0] * away[:, 1] - tangent[:, 1] * away[:, 0])
    total = command.lengths[:, -1].clamp_min(1e-6)
    return torch.stack(
        (
            side * cross_track / tolerance,
            tracker.max_cross_track / tolerance,
            progress / total,
            tracker.best_progress / total,
            tracker.next_checkpoint.float() / tracker.num_checkpoints,
            tracker.stable_time / tracker.cfg.hold_time,
            tracker.succeeded.float(),
            command.breach_limit / tolerance,
        ),
        dim=-1,
    )


def episode_time_left(env):
    """Privileged critic: the share of the episode still to run."""
    elapsed = env.episode_length_buf.float() / env.max_episode_length
    return (1.0 - elapsed).unsqueeze(-1)


def critic_path_lookahead(env, distances: tuple[float, ...] = CRITIC_LOOKAHEAD):
    """Privileged critic: path points 2-16 cm ahead of the disk's projection."""
    command, planar, progress, _, _ = _path_state(env)
    ahead = lookahead_points(planar, command.points, command.lengths, progress, distances)
    return ahead.reshape(env.num_envs, -1)


def tool_descriptor_obs(env, table):
    """Privileged critic: each world's tool descriptors (``CRITIC_DESCRIPTORS``)."""
    values = per_world(env, table)
    if values.ndim == 2:
        return values[tool_index(env)]
    return values.unsqueeze(0).expand(env.num_envs, -1)


def tool_disk_offset(env, points):
    """Privileged critic: offset from the closest tool surface point to the disk, and
    its length."""
    offset, distance = _tool_to_disk(env, points)
    return torch.cat((offset, distance[:, None]), dim=-1)


TASKS = ("goal", "path")
PATH_REWARDS = ("base", "limit", "limit3", "limit4")
# limit4 trains on bends of 0-4.5 cm (evaluation: 3.5-4.5 cm) with more curves, so
# there are gentle bends between straight paths and the evaluated curves.
LIMIT4_BEND_OFFSET = (0.0, 0.045)
LIMIT4_CURVE_PROBABILITY = 0.75


def training_path_cfg(path_reward: str = "base", vary_paths: bool = False) -> PathTaskCfg:
    """Path sampling for training. Frozen evaluation scenarios do not use it.

    ``vary_paths`` (protocol v16) samples ``paths.VARIED_PATHS``: other directions, longer
    paths and sharper bends.

    In job 11, a limit3 seed learned straight paths and then stopped exploring:
    straight paths all start along +x, while 3.5-4.5 cm bends start 30-50 degrees
    off it, with nothing in between to learn from. limit4 samples bend sizes from
    zero so a straight-pushing policy can learn to steer step by step. More curves
    keep the share of evaluation-sized bends from falling too far.
    """
    if vary_paths:
        if path_reward == "limit4":
            raise ValueError("limit4 samples its own bends; it does not combine with vary_paths")
        return VARIED_PATHS
    if path_reward == "limit4":
        return PathTaskCfg(
            ranges=PathRanges(offset=LIMIT4_BEND_OFFSET),
            curve_probability=LIMIT4_CURVE_PROBABILITY,
        )
    return PathTaskCfg()


def pushing_cfg(
    panda_xml: Path,
    tool_seed: int = 15,
    num_envs: int = 128,
    tool: Tool | None = None,
    task: str = "goal",
    path: PathTaskCfg | None = None,
    scenarios=None,
    path_reward: str = "base",
    contact_starts=None,
    contact_start_probability: float = 0.5,
    tools: list[Tool] | None = None,
    geometry_obs: bool | str = False,
    mesh_tools: bool = False,
    nan_reset: bool = False,
    point_augmentation: bool = False,
    shared_posture: dict[str, float] | None = None,
    privileged_critic: bool = False,
    tolerance_curriculum: bool = False,
    pushed_object: PushedObject | None = None,
    object_ranges: ObjectRanges | None = None,
    vary_paths: bool = False,
):
    """Build a fixed-disk pushing task with one tool, or several tools across worlds.

    Protocol step 4 (training only; the actor's observations are unchanged, so
    evaluation needs neither): ``privileged_critic`` gives the critic, besides the
    actor's observations, the tracking state the success rule is decided on
    (``path_tracking_state``), the share of the episode left, the path 2-16 cm
    ahead, the tool's descriptors (``CRITIC_DESCRIPTORS``) and the offset from the
    tool to the disk. ``tolerance_curriculum`` (limit and limit4 rewards) ends each
    world's episodes beyond its own cross-track limit, from 3.5 cm down to the
    2.5 cm rule (``TOLERANCE_LEVELS``): one level tighter after a success, one
    looser after a failure.

    ``shared_posture`` (evaluation probe ``start_shared``) starts every tool from this
    one arm posture instead of its own (``mjlab_scene.shared_start_posture``).

    ``pushed_object`` (evaluation, the protocol v11 object probes) replaces the
    training disk with another object (``mjlab_scene.PushedObject``); the entity and
    every observation, reward and success term stay the same.

    ``object_ranges`` (training, protocol v13) gives each world its own disk for the
    whole run (``vary_objects``): another radius, mass and friction with the floor and
    the tool. The actor is not told; a privileged critic is (``object_properties``).
    Contact starts are moved so the tool is as close to the rim as it was recorded.

    ``vary_paths`` (training, protocol v16) samples ``paths.VARIED_PATHS`` instead of the
    protocol paths. Its contact starts must be recorded for these paths too
    (``make_contact_starts.py --vary-paths``), because a start brings its path.

    ``task="goal"`` pushes the disk to a point goal. ``task="path"`` pushes it along
    a reference path from its reset position (issue #10); pass ``scenarios`` (path
    parameter rows) to evaluate frozen paths instead of sampling them.

    ``path_reward="limit"`` adds terms aimed at the 2.5 cm cross-track rule: a
    steep penalty from 2 cm, a cost for each new episode maximum, a one-time
    success bonus, and termination beyond 3.5 cm. ``"limit3"`` trains the same
    terms with a 5 mm margin (penalty from 1.5 cm, 1 at 2 cm; worst-error cost
    from 1 cm), rewards closing the last 2.5 cm to the end point once every
    checkpoint is passed, and rewards pushing the disk forward from behind.
    ``"limit4"`` uses the limit terms and the end-point reward, and samples
    training bends of 0-4.5 cm with 75 % curves (``training_path_cfg``).
    Use these for training only; evaluation and scripted checks use the base
    task so no episode ends early.

    ``contact_starts`` (a file from ``scripts/make_contact_starts.py``, recorded
    with this tool) starts a share ``contact_start_probability`` of training
    episodes with the tool just behind the disk, on the path it was recorded for.
    Frozen ``scenarios`` never use them.

    ``tools`` (two or more) trains on several tools in one batched simulation:
    worlds are split into equal blocks, one tool each (mjlab mesh variants). Their
    non-mesh parts are converted to convex meshes (``mesh_parts``), as with
    ``mesh_tools=True`` for a single tool, which evaluating a multi-tool policy on
    another tool needs. ``contact_starts`` then lists one file per tool, recorded
    with the converted tool. Every tool starts from its own posture
    (``start_posture``: the standard one when the tool fits it, else raised).
    ``geometry_obs`` adds the tool's 64 surface points (mount frame, sorted by
    height) to the observations, for the geometry-aware policy; a mode of
    ``POINT_CLOUD_LAYOUTS`` instead appends the point cloud of that PointNet
    policy (positions, and normals where the layout has six channels).

    ``nan_reset`` (training) ends and resets any world whose physics state turned
    NaN or Inf (mjlab ``nan_detection``; the reset rebuilds that world's data), so
    one diverging world among thousands does not stop training. Its rate is logged
    as ``Episode_Termination/physics_nan``.

    ``point_augmentation`` (training, any ``geometry_obs`` but False) draws each
    episode's point cloud anew (``AugmentedToolCloud``); without it every episode
    of a tool sees the same canonical cloud, as evaluation does. For the geometry
    MLP the drawn points are positions only, sorted by height.
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}")
    if path_reward not in PATH_REWARDS:
        raise ValueError(f"Unknown path reward {path_reward!r}; expected {PATH_REWARDS}")
    if path_reward != "base" and task != "path":
        raise ValueError("path_reward applies to the path task only")
    if geometry_obs not in GEOMETRY_OBS_MODES:
        raise ValueError(f"Unknown geometry_obs {geometry_obs!r}; expected {GEOMETRY_OBS_MODES}")
    if point_augmentation and geometry_obs is False:
        raise ValueError("point_augmentation needs a geometry observation")
    if privileged_critic and task != "path":
        raise ValueError("privileged_critic applies to the path task only")
    if tolerance_curriculum and (path_reward not in ("limit", "limit4") or scenarios is not None):
        raise ValueError("tolerance_curriculum needs path training with the limit or limit4 reward")
    if object_ranges is not None and (
        task != "path" or scenarios is not None or pushed_object is not None
    ):
        raise ValueError("object_ranges applies to path training with the standard disk only")
    if vary_paths and (task != "path" or scenarios is not None or path is not None):
        raise ValueError("vary_paths applies to path training only, without other paths")
    robot = SceneEntityCfg("robot", site_names=("tool_mount",))
    if tools is None:
        tools = [tool if tool is not None else protocol_tool(tool_seed)]
    multi = len(tools) > 1
    if multi and task != "path":
        raise ValueError("Several tools apply to the path task only")
    if multi or mesh_tools:
        tools = [mesh_parts(t) for t in tools]
    tool = tools[0]
    if contact_starts is not None:
        if task != "path" or scenarios is not None:
            raise ValueError("contact_starts applies to path training only, not frozen scenarios")
        if not 0.0 < contact_start_probability <= 1.0:
            raise ValueError("contact_start_probability must be in (0, 1]")
        files = [contact_starts] if isinstance(contact_starts, (str, Path)) else contact_starts
        if len(files) != len(tools):
            raise ValueError("contact_starts needs one file per tool, in tool order")
        for file, each in zip(files, tools):
            # Fail before building the scene.
            info = load_contact_starts(file, each.digest)["info"]
            if info.get("vary_paths", False) != vary_paths:
                raise ValueError(
                    f"Contact starts in {file} were recorded for "
                    f"{'protocol' if vary_paths else 'varied'} paths"
                )
        if multi:
            contact_starts = tuple(str(f) for f in files)
        else:
            contact_starts = str(files[0])
    if shared_posture is not None:  # evaluation probe: one start posture for every tool
        for t in tools:
            validate_start(panda_xml, t, shared_posture)
        postures = [dict(shared_posture) for _ in tools]
    else:
        postures = [start_posture(panda_xml, t) for t in tools]
    start_joints = postures[0]
    # Per-tool tables have a leading tool axis only with several tools, so the
    # single-tool configuration is unchanged.
    tool_points = [sample_surface(t, count=128, seed=t.seed)[0].tolist() for t in tools]
    points = tool_points if multi else tool_points[0]
    observations = {
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
        "mount": ObservationTermCfg(func=mount_pose),
        "mount_to_disk": ObservationTermCfg(
            func=manipulation_obs.ee_to_object_distance,
            params={"object_name": "disk", "asset_cfg": robot},
        ),
        "disk_to_goal": ObservationTermCfg(
            func=manipulation_obs.object_to_goal_distance,
            params={"object_name": "disk", "command_name": "goal"},
        ),
        "disk_velocity": ObservationTermCfg(func=disk_velocity),
        "previous_action": ObservationTermCfg(func=mdp.last_action),
    }
    if (geometry_obs is True or geometry_obs == "xyz") and point_augmentation:
        banks = [
            tool_point_cloud_features(t, count=AUGMENT_BANK_POINTS)[:, :3].tolist() for t in tools
        ]
        observations["tool_geometry"] = ObservationTermCfg(
            func=AugmentedToolCloud,
            params={
                "bank": banks if multi else banks[0],
                "count": MLP_GEOMETRY_POINTS,
                "noise_std": AUGMENT_NOISE_STD,
                "sort_by_height": True,
            },
        )
    elif geometry_obs is True or geometry_obs == "xyz":
        shape = []
        for t in tools:
            sampled = sample_surface(t, count=MLP_GEOMETRY_POINTS, seed=t.seed)[0]
            shape.append(sampled[np.argsort(sampled[:, 2])].tolist())
        observations["tool_geometry"] = ObservationTermCfg(
            func=tool_geometry, params={"points": shape if multi else shape[0]}
        )
    command_args = dict(
        entity_name="disk",
        success_threshold=0.02,
        resampling_time_range=(1.0e9, 1.0e9),
        difficulty="dynamic",
        target_position_range=LiftingCommandCfg.TargetPositionRangeCfg(
            x=(0.58, 0.66), y=(-0.08, 0.08), z=(0.015, 0.015)
        ),
        object_pose_range=LiftingCommandCfg.ObjectPoseRangeCfg(
            x=(0.50, 0.54), y=(-0.04, 0.04), z=(0.0151, 0.0151), yaw=(0, 0)
        ),
    )
    approach = RewardTermCfg(func=approach_disk, weight=0.15, params={"points": points})
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01)
    if task == "goal":
        goal = PushingGoalCfg(**command_args)
        rewards = {
            "approach": approach,
            "goal": RewardTermCfg(func=goal_proximity, weight=1.0),
            "stable_goal": RewardTermCfg(func=stable_goal_reward, weight=2.0),
            "goal_velocity": RewardTermCfg(func=velocity_toward_goal, weight=0.5),
            "action_rate": action_rate,
        }
    else:
        # Initial weights, not tuned: check them with the scripted controller and
        # short PPO runs, then freeze them with the success rule before training.
        goal = PathCommandCfg(
            **command_args,
            path=path or training_path_cfg(path_reward, vary_paths),
            scenarios=tuple(map(tuple, scenarios)) if scenarios is not None else None,
            contact_starts=contact_starts,
            contact_starts_digest=tuple(t.digest for t in tools) if multi else tool.digest,
            contact_start_probability=contact_start_probability if contact_starts else 0.0,
            tolerance_levels=TOLERANCE_LEVELS if tolerance_curriculum else None,
        )
        observations["path_lookahead"] = ObservationTermCfg(func=path_lookahead)
        rewards = {
            "approach": approach,
            "progress": RewardTermCfg(func=path_progress, weight=1.0),
            "path_velocity": RewardTermCfg(func=velocity_along_path, weight=0.5),
            "cross_track": RewardTermCfg(func=cross_track_penalty, weight=-0.5),
            "finish": RewardTermCfg(func=path_finish, weight=1.0),
            "stable_finish": RewardTermCfg(func=path_stable_finish, weight=2.0),
            "action_rate": action_rate,
        }
    if geometry_obs in POINT_CLOUD_LAYOUTS:
        # Append the (points x channels) cloud, e.g. 128 x [x, y, z, nx, ny, nz],
        # last so PointNetModel slices the trailing entries after all state terms
        # (including path_lookahead).
        count, channels = POINT_CLOUD_LAYOUTS[geometry_obs]
        if point_augmentation:
            banks = [
                tool_point_cloud_features(t, count=AUGMENT_BANK_POINTS)[:, :channels].tolist()
                for t in tools
            ]
            observations["tool_geometry"] = ObservationTermCfg(
                func=AugmentedToolCloud,
                params={
                    "bank": banks if multi else banks[0],
                    "count": count,
                    "noise_std": AUGMENT_NOISE_STD,
                },
            )
        else:
            clouds = [
                tool_point_cloud_features(t, count=count)[:, :channels].tolist() for t in tools
            ]
            observations["tool_geometry"] = ObservationTermCfg(
                func=tool_geometry, params={"points": clouds if multi else clouds[0]}
            )
    terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
    if nan_reset:
        terminations["physics_nan"] = TerminationTermCfg(func=mdp.nan_detection)
    if path_reward in ("limit", "limit3", "limit4"):
        # Initial weights, not tuned. Impulse terms are in episode-return units.
        # limit3 trains with a 5 mm margin below the 2.5 cm evaluation rule, since
        # the remaining limit failures were brief excursions to 2.5-3.3 cm.
        margin = path_reward == "limit3"
        limit_params = {"start": 0.015, "limit": 0.02} if margin else {}
        worst_params = {"floor": 0.01} if margin else {}
        rewards |= {
            "cross_track_limit": RewardTermCfg(
                func=cross_track_limit_penalty, weight=-0.5, params=limit_params
            ),
            "worst_cross_track": RewardTermCfg(
                func=worst_cross_track_increase, weight=-1.0, params=worst_params
            ),
            "success_bonus": RewardTermCfg(func=path_success_bonus, weight=5.0),
        }
        terminations["cross_track_breach"] = TerminationTermCfg(
            func=cross_track_breach_curriculum if tolerance_curriculum else cross_track_breach
        )
    if path_reward in ("limit3", "limit4"):
        rewards["finish_distance"] = RewardTermCfg(func=path_finish_distance, weight=2.0)
    if path_reward == "limit3":
        rewards["push_pose"] = RewardTermCfg(func=push_pose, weight=0.3, params={"points": points})
    events = {
        "reset_robot_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "reset_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (0, 0),
                "velocity_range": (0, 0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }
    if multi:
        events["tool_start_postures"] = EventTermCfg(
            func=set_start_postures, mode="startup", params={"postures": postures}
        )
    if object_ranges is not None:
        limits = [largest_start_radius(panda_xml, t, p, object_ranges)
                  for t, p in zip(tools, postures, strict=True)]  # fmt: skip
        events["objects"] = EventTermCfg(
            func=vary_objects,
            mode="startup",
            params={"ranges": object_ranges, "max_radius": limits},
        )
    critic = dict(observations)
    if privileged_critic:
        # The PointNet models read the cloud from the trailing entries, so it stays last.
        cloud = critic.pop("tool_geometry", None)
        descriptors = [[tool_descriptors(t)[k] for k in CRITIC_DESCRIPTORS] for t in tools]
        critic |= {
            "path_tracking": ObservationTermCfg(func=path_tracking_state),
            "time_left": ObservationTermCfg(func=episode_time_left),
            "path_ahead": ObservationTermCfg(func=critic_path_lookahead),
            "tool_descriptors": ObservationTermCfg(
                func=tool_descriptor_obs,
                params={"table": descriptors if multi else descriptors[0]},
            ),
            "tool_to_disk": ObservationTermCfg(func=tool_disk_offset, params={"points": points}),
        }
        if object_ranges is not None:
            critic["object"] = ObservationTermCfg(func=object_properties)
        if cloud is not None:
            critic["tool_geometry"] = cloud
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.0,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": (
                    panda_variant_entity(panda_xml, tools, start_joints)
                    if multi
                    else panda_entity(panda_xml, tool, joint_positions=start_joints)
                ),
                "disk": EntityCfg(spec_fn=partial(disk_spec, pushed_object)),
            },
        ),
        observations={
            "actor": ObservationGroupCfg(terms=observations),
            "critic": ObservationGroupCfg(terms=critic),
        },
        actions={
            "pose": LimitedOrientationIKCfg(
                entity_name="robot",
                actuator_names=("joint.*",),
                frame_type="site",
                frame_name="tool_mount",
                use_relative_mode=True,
                delta_pos_scale=0.015,
                delta_ori_scale=0.06,
                surface_points=points,
            ),
        },
        commands={"goal": goal},
        events=events,
        rewards=rewards,
        terminations=terminations,
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, impratio=10)),
        decimation=4,
        episode_length_s=10.0,
    )
