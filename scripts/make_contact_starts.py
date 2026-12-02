"""Record contact starts: arm states with the tool just behind the disk.

Samples training paths (the base training ranges; never an evaluation seed) and
places the tool behind the disk, facing the start of the path, without touching
it. Any tool shape works: the controller uses the tool's sampled surface points,
not a particular part. It moves the tool's forward-most point over a spot 1 cm
behind the disk rim, lowers the tool to the floor margin (every other point is
further back, so nothing lands on the disk), then moves the forward-most point
below 5 mm above the disk's top to a small gap behind the rim, on the path line.

Starts where the disk stayed put and the tool ended close behind it are saved
with their path parameters and the tool digest; training with
``--contact-starts`` then begins a share of episodes from them. Existing files
are never overwritten.
"""

import argparse
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from effector_geometry import generate
from effector_geometry.contact_starts import front_point, rim_clearance, save_contact_starts
from effector_geometry.geometry import sample_surface
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.model import Tool
from effector_geometry.paths import PathTaskCfg, point_at, sample_paths
from effector_geometry.protocol import check_training_tools
from effector_geometry.pushing_task import pushing_cfg, tool_points_world

EVALUATION_SEEDS = (1001, 2002)
# The close-in gets 300 steps: long, bent tools (e.g. tool 1) saturate the wrist's
# 12 Nm limit and move at about 1 mm per step; compact tools settle in under 100.
# The first steps only lift: a tool hanging low at its start posture would otherwise
# sweep through the disk while rising (tool 100 moved the disk in every start).
LIFT_STEPS, HIGH_STEPS, APPROACH_STEPS, STEPS = 25, 50, 100, 400
SURFACE_POINTS = 2048


def unit(vector):
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--design", type=Path, help="Use a saved tool design")
    parser.add_argument(
        "--mesh-parts",
        action="store_true",
        help="Convert the tool's non-mesh parts to meshes, as multi-tool training does; "
        "required for starts used with --tool-seeds",
    )
    parser.add_argument("--count", type=int, default=4096, help="Starts to try")
    parser.add_argument("--seed", type=int, default=3003, help="Path sampling seed")
    parser.add_argument("--gap", type=float, default=0.003, help="Tool-to-disk gap (m)")
    parser.add_argument(
        "--min-valid",
        type=float,
        default=0.25,
        help="Refuse to save when fewer starts than this share are valid (a systematic "
        "failure); awkward tools keep 50-70 %%, which training can use",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.seed in EVALUATION_SEEDS:
        parser.error(f"--seed {args.seed} is reserved for evaluation scenarios")
    if args.count <= 0 or not 0.0 <= args.gap < 0.02:
        parser.error("--count must be positive and --gap in [0, 0.02)")
    if args.out.exists():
        parser.error(f"Refusing to overwrite contact starts: {args.out}")

    tool = Tool.load(args.design) if args.design else generate(args.tool_seed)
    try:
        check_training_tools([tool.seed])  # Starts are training data.
    except ValueError as error:
        parser.error(str(error))
    if args.mesh_parts:
        tool = mesh_parts(tool)
    task = PathTaskCfg()
    generator = torch.Generator().manual_seed(args.seed)
    params = sample_paths(args.count, task.ranges, task.curve_probability, generator=generator)
    cfg = pushing_cfg(
        args.panda_xml,
        tool.seed,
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

    local, _, _ = sample_surface(tool, count=SURFACE_POINTS, seed=tool.seed)
    model = env.sim.mj_model
    disk_radius = float(model.geom_size[int(disk.indexing.geom_ids[0]), 0])
    disk_height = 2.0 * float(model.geom_size[int(disk.indexing.geom_ids[0]), 1])
    # Points up to 5 mm above the disk's top count as able to touch it: a part just
    # above the top overhung the rim and caught its edge (tool 100).
    reach = disk_height + 0.005
    origin_z = env.scene.env_origins[:, 2]
    start = command.points[:, 0]
    ahead = point_at(command.points, command.lengths, torch.full((n, 1), 0.02, device=device))
    direction = unit(ahead[:, 0] - start)

    def surface():
        world = tool_points_world(env, local)
        return world[..., :2], world[..., 2] - origin_z[:, None]

    # Each step commands "current pose + action * 1.5 cm", so the arm only moves while
    # that offset outweighs gravity: with actions capped at 0.15 it stalled 3.4 cm short
    # (job 15). Keep the scripted controller's cap and add an integral term in the plane
    # so the remaining offset is driven out during the close-in. The orientation is
    # held, so moving the mount moves every tool point by the same amount.
    integral = torch.zeros(n, 3, device=device)
    for step in range(STEPS):
        planar, heights = surface()
        reference, _, _, _ = front_point(planar, heights, start, direction)
        standoff = torch.full((n,), disk_radius + 0.01, device=device)
        if step >= APPROACH_STEPS:
            low, _, _, any_low = front_point(planar, heights, start, direction, reach)
            reference = torch.where(any_low[:, None], low, reference)
            standoff = torch.where(any_low, disk_radius + args.gap, standoff)
        error = torch.zeros(n, 3, device=device)
        if step >= LIFT_STEPS:
            error[:, :2] = start - direction * standoff[:, None] - reference
        # Lift the lowest point to 15 cm, then ask for the floor: the action's floor
        # margin stops the tool there.
        error[:, 2] = (0.15 if step < HIGH_STEPS else 0.0) - heights.amin(dim=-1)
        error /= 0.015
        if step >= APPROACH_STEPS:
            integral[:, :2] = (integral[:, :2] + 0.05 * error[:, :2]).clamp(-0.3, 0.3)
        action = torch.zeros(n, 6, device=device)
        action[:, :3] = (error + integral).clamp(-0.49, 0.49)
        env.step(action)

    planar, heights = surface()
    centre = disk.data.root_link_pos_w[:, :2]
    moved = torch.linalg.vector_norm(centre - start, dim=-1)
    speed = torch.linalg.vector_norm(disk.data.root_link_lin_vel_w, dim=-1)
    lowest = heights.amin(dim=-1)
    clearance = rim_clearance(planar, heights, centre, reach, disk_radius)
    _, along, lateral, _ = front_point(planar, heights, centre, direction, reach)
    checks = {
        "disk moved < 2 mm": moved < 0.002,
        "disk still": speed < 0.01,
        # Some point at least 2 mm below the disk's top, so it hits the side.
        "tool low enough to push": lowest < disk_height - 0.002,
        "tool 0-15 mm behind the disk rim": (clearance > 0.0) & (clearance < 0.015),
        "front point within 1 cm of the path line": lateral.abs() < 0.01,
    }
    valid = torch.stack(list(checks.values())).all(dim=0)
    for name, passed in checks.items():
        print(f"{name}: {int(passed.sum())}/{n}")
    finite = torch.isfinite(clearance)
    for name, value in (
        ("rim clearance", clearance[finite]),
        ("front point behind the commanded spot", -(along + disk_radius + args.gap)),
        ("front point off the path line", lateral.abs()),
        ("lowest tool point above the floor", lowest),
    ):
        if value.numel() == 0:
            print(f"{name}: no values")
            continue
        q = torch.quantile(value.float() * 100, torch.tensor([0.0, 0.5, 1.0], device=device))
        print(f"{name}: min {q[0]:.2f}, median {q[1]:.2f}, max {q[2]:.2f} cm")
    print(
        f"valid: {int(valid.sum())}/{n}; disk height {disk_height * 100:.1f} cm, "
        f"disk radius {disk_radius * 100:.2f} cm, tool {tool.digest[:12]} ({tool.topology})"
    )
    if valid.float().mean() < args.min_valid:
        raise RuntimeError(
            f"Fewer than {args.min_valid:.0%} of the contact starts are valid; not saving them"
        )
    info = {
        "seed": args.seed,
        "steps": STEPS,
        "gap": args.gap,
        "tried": n,
        "surface_points": SURFACE_POINTS,
        "tool_seed": tool.seed,
        "mesh_parts": args.mesh_parts,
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
