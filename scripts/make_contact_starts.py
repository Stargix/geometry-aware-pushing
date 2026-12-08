"""Record contact starts: arm states with the tool just behind the disk.

Samples training paths (the base training ranges, or protocol v16's varied paths with
``--vary-paths``; never an evaluation seed) and places the tool behind the disk, facing the start of the path, without touching
it. Any tool shape works: the controller uses the tool's sampled surface points,
not a particular part. It moves the tool's forward-most point over a spot 1 cm
behind the disk rim, lowers the tool to the floor margin (every other point is
further back, so nothing lands on the disk), then moves the forward-most point
below 5 mm above the disk's top to a small gap behind the rim, on the path line.

Starts where the disk stayed put and the tool ended close behind it are saved
with their path parameters and the tool digest; training with
``--contact-starts`` then begins a share of episodes from them. Existing files
are never overwritten.

With ``--tool-seeds`` (multi-tool training banks) many tools are recorded at once:
up to ``--max-worlds`` worlds per simulation, ``--count`` tries per tool, one file
per tool in ``--out-dir`` (``tool<seed>_mesh_seed<seed>_n<count>.pt``, the name
``run.sh`` expects). Each tool's paths come from its own generator, seeded by
``--seed`` and the tool seed, so a tool's starts do not depend on its batch. Tools
whose file exists are skipped. Every simulation runs in its own process and is
retried if it crashes. A tool below ``--min-valid`` gets an empty file and trains
without contact starts, unless more than 20 % of the call's tools (at least one)
fall below it, which stops the call as a systematic failure.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from effector_geometry import generate
from effector_geometry.contact_starts import front_point, rim_clearance, save_contact_starts
from effector_geometry.geometry import sample_surface
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.model import Tool
from effector_geometry.paths import VARIED_PATHS, PathTaskCfg, point_at, sample_paths
from effector_geometry.protocol import check_training_tools
from effector_geometry.pushing_task import pushing_cfg, tool_index, tool_points_world

EVALUATION_SEEDS = (1001, 2002)
# The close-in gets 300 steps: long, bent tools (e.g. tool 1) saturate the wrist's
# 12 Nm limit and move at about 1 mm per step; compact tools settle in under 100.
# The first steps only lift: a tool hanging low at its start posture would otherwise
# sweep through the disk while rising (tool 100 moved the disk in every start).
LIFT_STEPS, HIGH_STEPS, APPROACH_STEPS, STEPS = 25, 50, 100, 400
SURFACE_POINTS = 2048


def unit(vector):
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-6)


def batches(seeds, per_tool, max_worlds):
    """Groups of tool seeds recorded in one simulation: at most ``max_worlds`` worlds."""
    size = max(1, max_worlds // per_tool)
    seeds = list(seeds)
    return [seeds[i : i + size] for i in range(0, len(seeds), size)]


def training_paths(args, seed):
    """One tool's path rows, from its own generator."""
    task = VARIED_PATHS if args.vary_paths else PathTaskCfg()
    return sample_paths(
        args.count,
        task.ranges,
        task.curve_probability,
        generator=torch.Generator().manual_seed(seed),
        curve_ranges=task.curve_ranges,
    )


def starts_file(out_dir, seed, path_seed, count):
    """The per-tool file name run.sh's tool_starts_file expects."""
    return Path(out_dir) / f"tool{seed}_mesh_seed{path_seed}_n{count}.pt"


def record(args, tools, params, per_tool, mesh):
    """Run the scripted close-in for ``per_tool`` worlds per tool.

    ``tools`` are the tools as simulated (mesh-converted when ``mesh``); ``params``
    holds the path rows, tool by tool. Returns the env (still open), its valid mask
    and each world's tool index.
    """
    multi = len(tools) > 1
    cfg = pushing_cfg(
        args.panda_xml,
        tools[0].seed,
        per_tool * len(tools),
        tool=None if multi else tools[0],
        tools=tools if multi else None,
        task="path",
        scenarios=params.tolist(),
    )
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    disk = env.scene["disk"]
    command = env.command_manager.get_term("goal")
    device, n = args.device, env.num_envs
    if multi:
        index = tool_index(env)
        expected = torch.arange(len(tools), device=index.device).repeat_interleave(per_tool)
        if not torch.equal(index, expected):
            raise RuntimeError("Worlds are not assigned to tools in equal consecutive blocks")
        table = torch.stack(
            [
                torch.as_tensor(sample_surface(t, count=SURFACE_POINTS, seed=t.seed)[0])
                for t in tools
            ]
        )
        local = table.float().tolist()
    else:
        index = torch.zeros(n, dtype=torch.long, device=device)
        local = sample_surface(tools[0], count=SURFACE_POINTS, seed=tools[0].seed)[0]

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
    print(f"disk height {disk_height * 100:.1f} cm, disk radius {disk_radius * 100:.2f} cm")
    return env, valid, index


def starts_info(args, tool, per_tool, mesh):
    return {
        "seed": args.seed,
        "steps": STEPS,
        "gap": args.gap,
        "tried": per_tool,
        "surface_points": SURFACE_POINTS,
        "tool_seed": tool.seed,
        "mesh_parts": mesh,
        "vary_paths": args.vary_paths,
        "panda_xml": str(args.panda_xml),
    }


def allowed_low(recorded):
    """Tools of one --tool-seeds call that may fall below --min-valid: 20 %, at least one.

    About 4 % of new generator tools fell below it (17 of the first 400 of the
    1,024-tool bank, pilot job 12489556). Far more means a systematic failure (a
    broken controller or scene), not awkward tools, and nothing is marked.
    """
    return max(1, recorded // 5)


def save(args, env, valid, index, tools, params, per_tool, out_for, mesh):
    """Save each tool's valid starts; return (tool, valid count, joints) below --min-valid."""
    robot = env.scene["robot"]
    low = []
    for k, tool in enumerate(tools):
        mask = valid & (index == k)
        share = float(mask.sum()) / per_tool
        print(
            f"tool {tool.seed} {tool.digest[:12]} ({tool.topology}): valid "
            f"{int(mask.sum())}/{per_tool}"
        )
        if share < args.min_valid:
            low.append((tool, int(mask.sum()), robot.data.joint_pos.shape[1]))
            continue
        info = starts_info(args, tool, per_tool, mesh)
        rows = mask[index == k].cpu()
        save_contact_starts(
            out_for(tool),
            params[k * per_tool : (k + 1) * per_tool][rows],
            robot.data.joint_pos[mask],
            robot.data.joint_vel[mask],
            tool.digest,
            info,
        )
        print(
            f"Wrote {int(mask.sum())} contact starts for tool {tool.digest[:12]} to {out_for(tool)}"
        )
    return low


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--design", type=Path, help="Use a saved tool design")
    parser.add_argument(
        "--tool-seeds",
        type=int,
        nargs="+",
        help="Record many generator tools at once (always with mesh parts, as multi-tool "
        "training simulates them); one file per tool in --out-dir",
    )
    parser.add_argument(
        "--mesh-parts",
        action="store_true",
        help="Convert the tool's non-mesh parts to meshes, as multi-tool training does; "
        "required for starts used with --tool-seeds",
    )
    parser.add_argument("--count", type=int, default=4096, help="Starts to try (per tool)")
    parser.add_argument("--seed", type=int, default=3003, help="Path sampling seed")
    parser.add_argument(
        "--vary-paths",
        action="store_true",
        help="Sample protocol v16's varied training paths; needed for training with "
        "--vary-paths. Use another --out-dir than for the protocol paths",
    )
    parser.add_argument("--gap", type=float, default=0.003, help="Tool-to-disk gap (m)")
    parser.add_argument(
        "--min-valid",
        type=float,
        default=0.25,
        help="Refuse to save when fewer starts than this share are valid (a systematic "
        "failure); awkward tools keep 50-70 %%, which training can use",
    )
    # 4,096 worlds per simulation crashed with CUDA error 700 in Warp unless
    # CUDA_LAUNCH_BLOCKING=1 was set; 1,024 worlds ran cleanly (v5 diagnostic job).
    parser.add_argument(
        "--max-worlds", type=int, default=1024, help="Worlds per simulation (--tool-seeds)"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, help="Output file (one tool)")
    parser.add_argument("--out-dir", type=Path, help="Output folder (--tool-seeds)")
    parser.add_argument(
        "--low-out",
        type=Path,
        help="Internal (--tool-seeds): record in this process and list the tools below "
        "--min-valid in this JSON file instead of marking them",
    )
    args = parser.parse_args()
    if args.seed in EVALUATION_SEEDS:
        parser.error(f"--seed {args.seed} is reserved for evaluation scenarios")
    if args.count <= 0 or not 0.0 <= args.gap < 0.02 or args.max_worlds <= 0:
        parser.error("--count and --max-worlds must be positive and --gap in [0, 0.02)")

    if args.tool_seeds is None:
        if args.out is None:
            parser.error("--out is required for one tool")
        if args.out.exists():
            parser.error(f"Refusing to overwrite contact starts: {args.out}")
        tool = Tool.load(args.design) if args.design else generate(args.tool_seed)
        try:
            check_training_tools([tool.seed])  # Starts are training data.
        except ValueError as error:
            parser.error(str(error))
        if args.mesh_parts:
            tool = mesh_parts(tool)
        params = training_paths(args, args.seed)
        env, valid, index = record(args, [tool], params, args.count, args.mesh_parts)
        low = save(
            args, env, valid, index, [tool], params, args.count, lambda t: args.out, args.mesh_parts
        )
        env.close()
        if low:
            raise RuntimeError(
                f"Fewer than {args.min_valid:.0%} of the contact starts are valid; not saving them"
            )
        return

    if args.out_dir is None or args.design or args.out:
        parser.error("--tool-seeds needs --out-dir and no --design or --out")
    if len(set(args.tool_seeds)) != len(args.tool_seeds):
        parser.error("--tool-seeds must not repeat a seed")
    try:
        check_training_tools(args.tool_seeds)
    except ValueError as error:
        parser.error(str(error))
    todo = [
        s
        for s in args.tool_seeds
        if not starts_file(args.out_dir, s, args.seed, args.count).exists()
    ]
    print(f"{len(args.tool_seeds) - len(todo)} of {len(args.tool_seeds)} tools already recorded")
    if args.low_out is None:
        record_in_children(args, todo)
        return
    low = []
    for group in batches(todo, args.count, args.max_worlds):
        tools = [mesh_parts(generate(s)) for s in group]
        params = torch.cat([training_paths(args, args.seed * 1_000_003 + t.seed) for t in tools])
        env, valid, index = record(args, tools, params, args.count, True)
        low += save(
            args,
            env,
            valid,
            index,
            tools,
            params,
            args.count,
            lambda t: starts_file(args.out_dir, t.seed, args.seed, args.count),
            True,
        )
        env.close()
    args.low_out.write_text(json.dumps([[t.seed, kept, joints] for t, kept, joints in low]))


def child_command(args, group, low_out):
    """The command that records ``group`` in a fresh process (see record_in_children)."""
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        "--panda-xml", str(args.panda_xml),
        "--tool-seeds", *(str(s) for s in group),
        "--count", str(args.count),
        "--seed", str(args.seed),
        "--gap", str(args.gap),
        "--min-valid", str(args.min_valid),
        "--max-worlds", str(args.max_worlds),
        "--device", args.device,
        "--out-dir", str(args.out_dir),
        "--low-out", str(low_out),
        *(["--vary-paths"] if args.vary_paths else []),
    ]  # fmt: skip


def record_in_children(args, todo, attempts=3):
    """Record each simulation's tools in its own process, then mark the low tools.

    One process building simulation after simulation hit CUDA error 700 while
    creating the 26th (pilot job 12489556), so every simulation gets a fresh
    process, and a crashed one is retried; its finished tools are kept.
    """
    low = []
    with tempfile.TemporaryDirectory() as scratch:
        for k, group in enumerate(batches(todo, args.count, args.max_worlds)):
            low_out = Path(scratch) / f"low{k}.json"
            for attempt in range(1, attempts + 1):
                code = subprocess.run(child_command(args, group, low_out)).returncode
                if code == 0:
                    break
                print(f"Simulation {k + 1} (tools {group[0]}-{group[-1]}) exited with {code}")
            else:
                raise RuntimeError(f"Simulation {k + 1} failed {attempts} times; tools {group}")
            low += json.loads(low_out.read_text())
    if len(low) > allowed_low(len(todo)):
        raise RuntimeError(
            f"Tools {[seed for seed, _, _ in low]} kept fewer than {args.min_valid:.0%} valid "
            f"contact starts, more than {allowed_low(len(todo))} of {len(todo)}: a systematic "
            "failure; their files were not written"
        )
    for seed, kept, joints in low:
        # An empty file: the tool stays in the bank and trains from the fixed arm
        # pose only, and later calls do not record it again.
        tool = mesh_parts(generate(seed))
        info = starts_info(args, tool, args.count, True) | {"valid": kept, "below_min_valid": True}
        path = starts_file(args.out_dir, seed, args.seed, args.count)
        empty = torch.zeros(0, joints)
        save_contact_starts(path, torch.zeros(0, 5), empty, empty, tool.digest, info)
        print(
            f"Tool {seed} kept {kept}/{args.count} valid starts (below "
            f"{args.min_valid:.0%}): wrote an empty file, it trains without contact starts"
        )
    print(f"{len(low)} of {len(todo)} tools train without contact starts")


if __name__ == "__main__":
    main()
