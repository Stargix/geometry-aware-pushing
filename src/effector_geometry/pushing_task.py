"""Single-tool Panda pushing baseline for mjlab 1.6."""

from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import DifferentialIKActionCfg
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
from .geometry import sample_surface
from .mjlab_scene import disk_spec, panda_entity, validate_start
from .model import Tool


def disk_velocity(env):
    """Disk linear velocity in world axes."""
    return env.scene["disk"].data.root_link_lin_vel_w


def mount_pose(env):
    """Mount position and orientation relative to the environment origin."""
    robot = env.scene["robot"]
    site_id = robot.find_sites("tool_mount")[0][0]
    position = robot.data.site_pos_w[:, site_id] - env.scene.env_origins
    return torch.cat((position, robot.data.site_quat_w[:, site_id]), dim=-1)


def approach_disk(env, points):
    """Reward proximity of any sampled tool surface to the disk."""
    robot = env.scene["robot"]
    site_id = robot.find_sites("tool_mount")[0][0]
    position = robot.data.site_pos_w[:, site_id]
    orientation = robot.data.site_quat_w[:, site_id]
    local = torch.as_tensor(points, device=env.device, dtype=position.dtype)
    local = local.unsqueeze(0).expand(env.num_envs, -1, -1)
    rotation = orientation.unsqueeze(1).expand(-1, local.shape[1], -1)
    world = quat_apply(rotation.reshape(-1, 4), local.reshape(-1, 3))
    world = world.reshape(env.num_envs, -1, 3) + position.unsqueeze(1)
    disk = env.scene["disk"].data.root_link_pos_w.unsqueeze(1)
    distance = torch.linalg.vector_norm(world - disk, dim=-1).amin(dim=-1)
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


def goal_proximity(env):
    """Give a smooth goal signal that favours a slow, upright disk on the table."""
    disk = env.scene["disk"].data
    goal = env.command_manager.get_term("goal").target_pos
    error = torch.linalg.vector_norm((disk.root_link_pos_w - goal)[:, :2], dim=-1)
    speed = torch.linalg.vector_norm(disk.root_link_lin_vel_w, dim=-1)
    height = disk.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    axis = torch.zeros_like(disk.root_link_pos_w)
    axis[:, 2] = 1.0
    upright = quat_apply(disk.root_link_quat_w, axis)[:, 2].abs().clamp(0.0, 1.0)
    return (
        torch.exp(-torch.square(error / 0.08))
        * torch.exp(-speed / 0.1)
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


def pushing_cfg(
    panda_xml: Path, tool_seed: int = 15, num_envs: int = 128, tool: Tool | None = None
):
    """Build a fixed-tool, fixed-disk goal-pushing task."""
    robot = SceneEntityCfg("robot", site_names=("tool_mount",))
    tool = tool if tool is not None else generate(tool_seed)
    start_joints = {
        "joint1": 0.0,
        "joint2": 0.1964,
        "joint3": 0.0,
        "joint4": -2.5944,
        "joint5": 0.0,
        "joint6": 2.7907,
        "joint7": -0.7853,
    }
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
    goal = PushingGoalCfg(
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
            "pose": DifferentialIKActionCfg(
                entity_name="robot",
                actuator_names=("joint.*",),
                frame_type="site",
                frame_name="tool_mount",
                use_relative_mode=True,
                delta_pos_scale=0.015,
                delta_ori_scale=0.06,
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
        rewards={
            "approach": RewardTermCfg(
                func=approach_disk,
                weight=0.15,
                params={"points": points.tolist()},
            ),
            "goal": RewardTermCfg(
                func=goal_proximity,
                weight=1.0,
            ),
            "stable_goal": RewardTermCfg(func=stable_goal_reward, weight=2.0),
            "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
        },
        terminations={"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True)},
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.005, impratio=10)),
        decimation=4,
        episode_length_s=10.0,
    )
