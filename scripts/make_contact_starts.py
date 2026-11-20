"""Record contact starts: arm states with the tool just behind the disk.

Samples training paths (the base training ranges; never an evaluation seed),
runs the approach of the scripted path controller (``check_path_push.py``: over
the disk, then down behind it at a clearance distance) and closes in to a small
gap behind the disk, facing the start of the path. The disk is not touched.
Starts where the disk stayed put and the tool reached its place are saved with
their path parameters and the tool digest; training with ``--contact-starts``
then begins a share of episodes from them. Existing files are never overwritten.
"""

import argparse
import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from effector_geometry import generate
from effector_geometry.contact_starts import save_contact_starts
from effector_geometry.paths import PathTaskCfg, point_at, sample_paths
from effector_geometry.pushing_task import pushing_cfg

EVALUATION_SEEDS = (1001, 2002)
HIGH_STEPS, APPROACH_STEPS, STEPS = 50, 100, 200


def unit(vector):
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--count", type=int, default=4096, help="Starts to try")
    parser.add_argument("--seed", type=int, default=3003, help="Path sampling seed")
    parser.add_argument("--gap", type=float, default=0.003, help="Tool-to-disk gap (m)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed in EVALUATION_SEEDS:
        parser.error(f"--seed {args.seed} is reserved for evaluation scenarios")
    if args.count <= 0 or not 0.0 <= args.gap < 0.02:
        parser.error("--count must be positive and --gap in [0, 0.02)")
    if args.out.exists():
        parser.error(f"Refusing to overwrite contact starts: {args.out}")

    tool = generate(args.tool_seed)
    task = PathTaskCfg()
    generator = torch.Generator().manual_seed(args.seed)
    params = sample_paths(args.count, task.ranges, task.curve_probability, generator=generator)
    cfg = pushing_cfg(
        args.panda_xml,
        args.tool_seed,
        args.count,
        tool=tool,
        task="path",
        scenarios=params.tolist(),
    )
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    robot, disk = env.scene["robot"], env.scene["disk"]
    command = env.command_manager.get_term("goal")
    device, n = args.device, env.num_envs

    # Same geometry as the scripted controller in check_path_push.py.
    head = next(part for part in tool.parts if part.role.startswith("head:"))
    head_id = robot.find_geoms(f"tool_{head.name}")[0][0]
    model = env.sim.mj_model
    head_radius = float(model.geom_size[int(robot.indexing.geom_ids[head_id]), 0])
    disk_radius = float(model.geom_size[int(disk.indexing.geom_ids[0]), 0])
    disk_height = 2.0 * float(model.geom_size[int(disk.indexing.geom_ids[0]), 1])
    clearance = env.action_manager.get_term("pose").cfg.floor_clearance
    height_difference = max(0.0, head_radius + clearance - disk_height)
    if height_difference >= head_radius:
        raise ValueError("The tool cannot reach the disk at the configured floor clearance")
    clear_offset = head_radius + disk_radius + 0.01
    # Planar centre distance at which the head touches the disk's rim, plus the gap.
    touch_offset = disk_radius + math.sqrt(head_radius**2 - height_difference**2) + args.gap

    origin_z = env.scene.env_origins[:, 2]
    start = command.points[:, 0]
    ahead = point_at(command.points, command.lengths, torch.full((n, 1), 0.02, device=device))
    direction = unit(ahead[:, 0] - start)
    # Each step commands "current pose + action * 1.5 cm", so the arm only moves while
    # that offset outweighs gravity: with actions capped at 0.15 it stalled 3.4 cm short
    # (job 15). Keep the scripted controller's cap and add an integral term in the plane
    # so the remaining offset is driven out during the close-in.
    integral = torch.zeros(n, 3, device=device)
    for step in range(STEPS):
        tool_position = robot.data.geom_pos_w[:, head_id]
        standoff = clear_offset if step < APPROACH_STEPS else touch_offset
        target = torch.zeros(n, 3, device=device)
        target[:, :2] = start - direction * standoff
        target[:, 2] = origin_z + (0.15 if step < HIGH_STEPS else 0.04)
        error = (target - tool_position) / 0.015
        if step >= APPROACH_STEPS:
            integral[:, :2] = (integral[:, :2] + 0.05 * error[:, :2]).clamp(-0.3, 0.3)
        action = torch.zeros(n, 6, device=device)
        action[:, :3] = (error + integral).clamp(-0.49, 0.49)
        env.step(action)

    tool_position = robot.data.geom_pos_w[:, head_id]
    planar = disk.data.root_link_pos_w[:, :2]
    moved = torch.linalg.vector_norm(planar - start, dim=-1)
    speed = torch.linalg.vector_norm(disk.data.root_link_lin_vel_w, dim=-1)
    head_height = tool_position[:, 2] - origin_z
    # Low enough that the head hits the disk's side when it moves forward.
    reaches = head_height < disk_height + head_radius - 0.002
    # Judge the pose reached, not the target (the arm need not settle exactly on it):
    # the gap between head and disk rim at the actual head height (the floor clearance
    # keeps the head above its 4 cm target), and how squarely it sits behind the disk.
    behind = start - tool_position[:, :2]
    centre_distance = torch.linalg.vector_norm(behind, dim=-1)
    above_disk = (head_height - disk_height).clamp(0.0, head_radius)
    touching = disk_radius + torch.sqrt(head_radius**2 - above_disk**2)
    rim_gap = centre_distance - touching
    alignment = (unit(behind) * direction).sum(dim=-1)
    checks = {
        "disk moved < 2 mm": moved < 0.002,
        "disk still": speed < 0.01,
        "tool 0-15 mm behind the disk rim": (rim_gap > 0.0) & (rim_gap < 0.015),
        "tool within 15 degrees of the path direction": alignment > math.cos(math.radians(15)),
        "tool low enough to push": reaches,
    }
    valid = torch.stack(list(checks.values())).all(dim=0)
    for name, passed in checks.items():
        print(f"{name}: {int(passed.sum())}/{n}")
    misplaced = torch.linalg.vector_norm(tool_position[:, :2] - target[:, :2], dim=-1)
    angle = torch.rad2deg(torch.acos(alignment.clamp(-1.0, 1.0)))
    for name, value, scale, unit_name in (
        ("rim gap", rim_gap, 100, "cm"),
        ("distance from commanded place", misplaced, 100, "cm"),
        ("angle off the path direction", angle, 1, "deg"),
        ("head height", head_height, 100, "cm"),
    ):
        q = torch.quantile(value.float() * scale, torch.tensor([0.0, 0.5, 1.0], device=device))
        print(f"{name}: min {q[0]:.2f}, median {q[1]:.2f}, max {q[2]:.2f} {unit_name}")
    print(
        f"valid: {int(valid.sum())}/{n}; disk height {disk_height * 100:.1f} cm, "
        f"disk radius {disk_radius * 100:.2f} cm, head radius {head_radius * 100:.2f} cm"
    )
    if valid.float().mean() < 0.5:
        raise RuntimeError("Fewer than half of the contact starts are valid; not saving them")
    info = {
        "seed": args.seed,
        "steps": STEPS,
        "gap": args.gap,
        "tried": n,
        "panda_xml": str(args.panda_xml),
    }
    save_contact_starts(
        args.out,
        params[valid.cpu()],
        robot.data.joint_pos[valid],
        robot.data.joint_vel[valid],
        tool.digest,
        info,
    )
    print(f"Wrote {int(valid.sum())} contact starts for tool {tool.digest[:12]} to {args.out}")
    env.close()


if __name__ == "__main__":
    main()
