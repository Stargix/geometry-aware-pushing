"""Evaluate a single-tool checkpoint on newly sampled disk positions and goals."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.manipulation.config.yam.rl_cfg import yam_lift_cube_ppo_runner_cfg
from mjlab.utils.lab_api.math import quat_apply

from effector_geometry.model import Tool
from effector_geometry.pushing_task import pushing_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--design", type=Path, help="Use the tool design from training")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    tool = Tool.load(args.design) if args.design else None
    cfg = pushing_cfg(args.panda_xml, args.tool_seed, args.num_envs, tool=tool)
    cfg.seed = args.seed
    cfg.episode_length_s = 11.0
    raw = ManagerBasedRlEnv(cfg, device=args.device)
    agent = yam_lift_cube_ppo_runner_cfg()
    agent.clip_actions = 1.0
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    if args.checkpoint:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=args.device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
    else:

        def policy(obs):
            del obs
            return torch.rand(args.num_envs, 6, device=args.device) * 2 - 1

    observations = env.get_observations()
    initial = raw.scene["disk"].data.root_link_pos_w.clone()
    relative_disk = initial - raw.scene["robot"].data.root_link_pos_w
    if not bool((torch.linalg.vector_norm(relative_disk, dim=-1) < 1.0).all()):
        raise RuntimeError("Panda and disk are not positioned in the same environment")
    goal = raw.command_manager.get_term("goal").target_pos
    initial_error = torch.linalg.vector_norm((initial - goal)[:, :2], dim=-1)
    with torch.inference_mode():
        for _ in range(500):
            observations, _, _, _ = env.step(policy(observations))
    disk = raw.scene["disk"].data
    goal = raw.command_manager.get_term("goal").target_pos
    error = torch.linalg.vector_norm((disk.root_link_pos_w - goal)[:, :2], dim=-1)
    speed = torch.linalg.vector_norm(disk.root_link_lin_vel_w, dim=-1)
    displacement = torch.linalg.vector_norm((disk.root_link_pos_w - initial)[:, :2], dim=-1)
    height = disk.root_link_pos_w[:, 2] - raw.scene.env_origins[:, 2]
    axis = torch.zeros(args.num_envs, 3, device=args.device)
    axis[:, 2] = 1.0
    vertical_axis = quat_apply(disk.root_link_quat_w, axis)[:, 2].abs()
    on_table = (torch.abs(height - 0.015) < 0.01) & (vertical_axis > 0.95)
    success = (error < 0.02) & (speed < 0.02) & on_table
    print(f"mean initial error: {initial_error.mean().item():.4f} m")
    print(f"mean final error: {error.mean().item():.4f} m")
    print(f"mean disk displacement: {displacement.mean().item():.4f} m")
    print(f"success (<2 cm, <2 cm/s and on table): {success.float().mean().item():.1%}")
    env.close()


if __name__ == "__main__":
    main()
