"""Check scripted goal-directed pushes with the default spherical tool."""

import argparse
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from effector_geometry import generate
from effector_geometry.pushing_task import pushing_cfg, stable_at_goal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    cfg = pushing_cfg(args.panda_xml, 15, args.num_envs)
    cfg.seed = args.seed
    cfg.episode_length_s = 30.0
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    robot, disk = env.scene["robot"], env.scene["disk"]
    head = next(part for part in generate(15).parts if part.role.startswith("head:"))
    head_id = robot.find_geoms(f"tool_{head.name}")[0][0]
    initial = disk.data.root_link_pos_w.clone()
    goal = env.command_manager.get_term("goal").target_pos.clone()
    reached = torch.zeros(args.num_envs, dtype=torch.bool, device=args.device)
    for step in range(750):
        position = disk.data.root_link_pos_w
        direction = goal[:, :2] - position[:, :2]
        distance = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        if step >= 250:
            reached |= distance[:, 0] < 0.015
        direction = direction / distance.clamp_min(1e-6)
        target = position.clone()
        target[:, :2] -= direction * (0.075 if step < 250 else 0.05)
        target[:, 2] = env.scene.env_origins[:, 2] + (0.15 if step < 100 else 0.04)
        target[reached] = robot.data.geom_pos_w[reached, head_id]
        target[reached, 2] = env.scene.env_origins[reached, 2] + 0.16
        action = torch.zeros(args.num_envs, 6, device=args.device)
        action[:, :3] = ((target - robot.data.geom_pos_w[:, head_id]) / 0.015).clamp(-0.5, 0.5)
        env.step(action)
    final = disk.data.root_link_pos_w
    initial_error = torch.linalg.vector_norm((initial - goal)[:, :2], dim=-1)
    final_error = torch.linalg.vector_norm((final - goal)[:, :2], dim=-1)
    success = stable_at_goal(env)
    print(
        f"Initial error {initial_error.mean().item():.4f} m, final error {final_error.mean().item():.4f} m"
    )
    print(f"Stable goal success {success.sum().item()}/{args.num_envs}")
    print("Final errors (m)", final_error.tolist())
    env.close()
    if int(success.sum()) < min(2, args.num_envs):
        raise RuntimeError("Fewer than two scripted pushes reached the stable goal")


if __name__ == "__main__":
    main()
