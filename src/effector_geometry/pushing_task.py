"""Single-tool Panda pushing baseline for mjlab 1.6."""

from dataclasses import dataclass, field
from pathlib import Path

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
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.manipulation.mdp import LiftingCommandCfg
from mjlab.tasks.manipulation.mdp import observations as manipulation_obs
from mjlab.tasks.manipulation.mdp.commands import LiftingCommand
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from . import generate
from .contact_starts import choose_contact_starts, load_contact_starts
from .geometry import sample_surface
from .mjlab_scene import disk_spec, panda_entity, validate_start
from .model import Tool
from .panda import PUSHING_START_JOINTS
from .paths import (
    PathRanges,
    PathTaskCfg,
    PathTracker,
    arc_lengths,
    lookahead_points,
    path_points,
    project,
    sample_paths,
)

DISK_HEIGHT = 0.015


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
        self.surface_points = torch.tensor(cfg.surface_points, device=self.device)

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
        points = self.surface_points.unsqueeze(0).expand(self.num_envs, -1, -1)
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


def tool_points_world(env, points):
    """Tool surface points given in the mount frame, in world coordinates (B, P, 3)."""
    robot = env.scene["robot"]
    site_id = robot.find_sites("tool_mount")[0][0]
    position = robot.data.site_pos_w[:, site_id]
    orientation = robot.data.site_quat_w[:, site_id]
    local = torch.as_tensor(points, device=env.device, dtype=position.dtype)
    local = local.unsqueeze(0).expand(env.num_envs, -1, -1)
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
        self.params = torch.zeros(self.num_envs, 5, device=self.device)
        self.points = torch.zeros(self.num_envs, task.resolution, 2, device=self.device)
        self.lengths = torch.zeros(self.num_envs, task.resolution, device=self.device)
        self.tracker = PathTracker(self.num_envs, task.success, device=self.device)
        self.scenarios = (
            torch.tensor(cfg.scenarios, device=self.device, dtype=torch.float32)
            if cfg.scenarios
            else None
        )
        names = ("cross_track", "max_cross_track", "checkpoints", "path_success", "contact_start")
        for name in names:
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        self.starts = None
        if cfg.contact_starts is not None and self.scenarios is None:
            starts = load_contact_starts(cfg.contact_starts, cfg.contact_starts_digest)
            self.starts = {
                key: starts[key].to(self.device) for key in ("params", "joint_pos", "joint_vel")
            }

    def _resample_command(self, env_ids):
        n = len(env_ids)
        self.episode_success[env_ids] = 0.0
        use_start = None
        if self.scenarios is not None:
            # Frozen evaluation: environment i always runs scenario i.
            params = self.scenarios[env_ids % len(self.scenarios)]
        else:
            params = sample_paths(
                n, self.task.ranges, self.task.curve_probability, device=self.device
            )
            if self.starts is not None:
                # A contact start brings the path it was recorded for.
                use_start, index = choose_contact_starts(
                    n,
                    self.cfg.contact_start_probability,
                    len(self.starts["params"]),
                    device=self.device,
                )
                params = torch.where(use_start[:, None], self.starts["params"][index], params)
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

    def compute_success(self):
        return self.tracker.succeeded


@dataclass(kw_only=True)
class PathCommandCfg(PushingGoalCfg):
    path: PathTaskCfg = field(default_factory=PathTaskCfg)
    scenarios: tuple | None = None
    """Frozen path parameter rows for evaluation; None samples paths per episode."""
    contact_starts: str | None = None
    """File of contact starts (training only; ignored with ``scenarios``)."""
    contact_starts_digest: str | None = None
    contact_start_probability: float = 0.0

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


TASKS = ("goal", "path")
PATH_REWARDS = ("base", "limit", "limit3", "limit4")
# limit4 trains on bends of 0-4.5 cm (evaluation: 3.5-4.5 cm) with more curves, so
# there are gentle bends between straight paths and the evaluated curves.
LIMIT4_BEND_OFFSET = (0.0, 0.045)
LIMIT4_CURVE_PROBABILITY = 0.75


def training_path_cfg(path_reward: str = "base") -> PathTaskCfg:
    """Path sampling for training. Frozen evaluation scenarios do not use it.

    In job 11, a limit3 seed learned straight paths and then stopped exploring:
    straight paths all start along +x, while 3.5-4.5 cm bends start 30-50 degrees
    off it, with nothing in between to learn from. limit4 samples bend sizes from
    zero so a straight-pushing policy can learn to steer step by step. More curves
    keep the share of evaluation-sized bends from falling too far.
    """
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
    contact_starts: Path | None = None,
    contact_start_probability: float = 0.5,
):
    """Build a fixed-tool, fixed-disk pushing task.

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
    """
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}")
    if path_reward not in PATH_REWARDS:
        raise ValueError(f"Unknown path reward {path_reward!r}; expected {PATH_REWARDS}")
    if path_reward != "base" and task != "path":
        raise ValueError("path_reward applies to the path task only")
    robot = SceneEntityCfg("robot", site_names=("tool_mount",))
    tool = tool if tool is not None else generate(tool_seed)
    if contact_starts is not None:
        if task != "path" or scenarios is not None:
            raise ValueError("contact_starts applies to path training only, not frozen scenarios")
        if not 0.0 < contact_start_probability <= 1.0:
            raise ValueError("contact_start_probability must be in (0, 1]")
        load_contact_starts(contact_starts, tool.digest)  # Fail before building the scene.
    start_joints = dict(PUSHING_START_JOINTS)
    validate_start(panda_xml, tool, start_joints)
    points, _, _ = sample_surface(tool, count=128, seed=tool.seed)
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
    approach = RewardTermCfg(func=approach_disk, weight=0.15, params={"points": points.tolist()})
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
            path=path or training_path_cfg(path_reward),
            scenarios=tuple(map(tuple, scenarios)) if scenarios is not None else None,
            contact_starts=str(contact_starts) if contact_starts is not None else None,
            contact_starts_digest=tool.digest,
            contact_start_probability=contact_start_probability if contact_starts else 0.0,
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
    terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)}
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
        terminations["cross_track_breach"] = TerminationTermCfg(func=cross_track_breach)
    if path_reward in ("limit3", "limit4"):
        rewards["finish_distance"] = RewardTermCfg(func=path_finish_distance, weight=2.0)
    if path_reward == "limit3":
        rewards["push_pose"] = RewardTermCfg(
            func=push_pose, weight=0.3, params={"points": points.tolist()}
        )
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=2.0,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": panda_entity(
                    panda_xml,
                    tool,
                    joint_positions=start_joints,
                ),
                "disk": EntityCfg(spec_fn=disk_spec),
            },
        ),
        observations={
            "actor": ObservationGroupCfg(terms=observations),
            "critic": ObservationGroupCfg(terms=observations),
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
                surface_points=points.tolist(),
            ),
        },
        commands={"goal": goal},
        events={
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
        },
        rewards=rewards,
        terminations=terminations,
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, impratio=10)),
        decimation=4,
        episode_length_s=10.0,
    )
