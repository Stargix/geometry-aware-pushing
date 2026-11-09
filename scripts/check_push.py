"""Try a scripted straight push through the training environment's IK action."""

import argparse
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from effector_geometry import generate
from effector_geometry.pushing_task import pushing_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cfg = pushing_cfg(args.panda_xml, args.tool_seed, 1)
    cfg.episode_length_s = 30.0
    cfg.seed = 123
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    robot, disk = env.scene["robot"], env.scene["disk"]
    head = next(part for part in generate(args.tool_seed).parts if part.role.startswith("head:"))
    head_id = robot.find_geoms(f"tool_{head.name}")[0][0]
    disk_start = disk.data.root_link_pos_w[0].clone()
    initial_head = robot.data.geom_pos_w[0, head_id].clone()
    print("initial disk", disk_start.tolist(), "head", initial_head.tolist(), flush=True)

    targets = [
        (disk_start + torch.tensor([-0.07, 0.0, 0.12], device=args.device), 150),
        (disk_start + torch.tensor([-0.07, 0.0, 0.025], device=args.device), 150),
        (disk_start + torch.tensor([0.08, 0.0, 0.025], device=args.device), 200),
    ]
    for target, steps in targets:
        for _ in range(steps):
            head_pos = robot.data.geom_pos_w[0, head_id]
            action = torch.zeros(1, 6, device=args.device)
            action[0, :3] = ((target - head_pos) / 0.015).clamp(-0.5, 0.5)
            env.step(action)
        print(
            "head",
            robot.data.geom_pos_w[0, head_id].tolist(),
            "disk",
            disk.data.root_link_pos_w[0].tolist(),
            flush=True,
        )
    displacement = disk.data.root_link_pos_w[0] - disk_start
    print("disk displacement", displacement.tolist(), flush=True)
    env.close()
    if displacement[0] < 0.02:
        raise RuntimeError("The scripted push did not move the disk 2 cm in the intended direction")


if __name__ == "__main__":
    main()
