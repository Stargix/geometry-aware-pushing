"""Check scripted goal-directed pushes with the default spherical tool."""

import argparse
import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply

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
    # Keep the same physical horizon as training while avoiding an automatic
    # reset on the last measured step.
    cfg.episode_length_s = 10.02
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    robot, disk = env.scene["robot"], env.scene["disk"]
    head = next(part for part in generate(15).parts if part.role.startswith("head:"))
    head_id = robot.find_geoms(f"tool_{head.name}")[0][0]
    geom_id = int(robot.indexing.geom_ids[head_id])
    head_radius = float(env.sim.mj_model.geom_size[geom_id, 0])
    disk_geom_id = int(disk.indexing.geom_ids[0])
    disk_radius = float(env.sim.mj_model.geom_size[disk_geom_id, 0])
    disk_height = 2.0 * float(env.sim.mj_model.geom_size[disk_geom_id, 1])
    clearance = env.action_manager.get_term("pose").cfg.floor_clearance
    height_difference = max(0.0, head_radius + clearance - disk_height)
    if height_difference >= head_radius:
        raise ValueError("The tool cannot reach the disk at the configured floor clearance")
    contact_offset = disk_radius + math.sqrt(head_radius**2 - height_difference**2) - 0.004
    initial = disk.data.root_link_pos_w.clone()
    goal = env.command_manager.get_term("goal").target_pos.clone()
    reached = torch.zeros(args.num_envs, dtype=torch.bool, device=args.device)
    retreat_target = torch.zeros_like(initial)
    retreat_steps = torch.zeros(args.num_envs, dtype=torch.long, device=args.device)
    control = env.action_manager.get_term("pose")
    mount_id = robot.find_sites("tool_mount")[0][0]
    min_height = torch.full((args.num_envs,), float("inf"), device=args.device)
    for step in range(500):
        position = disk.data.root_link_pos_w
        direction = goal[:, :2] - position[:, :2]
        distance = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        direction = direction / distance.clamp_min(1e-6)
        newly_reached = ~reached & (distance[:, 0] < 0.015) & (step >= 100)
        reached |= newly_reached
        retreat_target[newly_reached] = robot.data.geom_pos_w[newly_reached, head_id]
        retreat_target[newly_reached, :2] -= 0.05 * direction[newly_reached]
        retreat_steps += reached
        target = position.clone()
        target[:, :2] -= direction * (
            head_radius + disk_radius + 0.01 if step < 100 else contact_offset
        )
        target[:, 2] = env.scene.env_origins[:, 2] + (0.15 if step < 50 else 0.04)
        target[reached] = retreat_target[reached]
        lifted = reached & (retreat_steps > 75)
        target[lifted, 2] = env.scene.env_origins[lifted, 2] + 0.12
        action = torch.zeros(args.num_envs, 6, device=args.device)
        limit = (0.3 + 0.4 * (distance / 0.08).clamp(max=1.0)).expand(-1, 3)
        delta = (target - robot.data.geom_pos_w[:, head_id]) / 0.015
        action[:, :3] = torch.maximum(torch.minimum(delta, limit), -limit)
        env.step(action)
        mount_pos = robot.data.site_pos_w[:, mount_id]
        mount_quat = robot.data.site_quat_w[:, mount_id]
        points = control.surface_points  # one point set per world: (num_envs, P, 3)
        quats = mount_quat.unsqueeze(1).expand(-1, points.shape[1], -1)
        heights = quat_apply(quats.reshape(-1, 4), points.reshape(-1, 3))
        heights = heights.reshape(args.num_envs, -1, 3)[:, :, 2]
        lowest = mount_pos[:, 2] - env.scene.env_origins[:, 2] + heights.amin(dim=1)
        min_height = torch.minimum(min_height, lowest)
    final = disk.data.root_link_pos_w
    initial_error = torch.linalg.vector_norm((initial - goal)[:, :2], dim=-1)
    final_error = torch.linalg.vector_norm((final - goal)[:, :2], dim=-1)
    success = stable_at_goal(env)
    print(
        f"Initial error {initial_error.mean().item():.4f} m, final error {final_error.mean().item():.4f} m"
    )
    print(f"Stable goal success {success.sum().item()}/{args.num_envs}")
    print(f"Minimum sampled tool height: {min_height.min().item():.4f} m")
    print("Final errors (m)", final_error.tolist())
    env.close()
    if not bool(success.all()):
        raise RuntimeError("Not all scripted pushes reached the stable goal")
    if bool((min_height < 0).any()):
        raise RuntimeError("Sampled tool surface penetrated the floor")


if __name__ == "__main__":
    main()
