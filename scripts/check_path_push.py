"""Scripted path-following pushes with the default spherical tool (issue #10).

Runs the frozen straight and curve scenarios with a scripted controller that
pushes the disk toward a look-ahead point on its path, using the same success
rule as PPO evaluation. It then re-scores the recorded traces offline for two
negative controls, which must fail:

- stationary: the disk never leaves its start, marked stable throughout;
- chord: each straight-path trace scored against the curve with the same start
  and end. Paired paths share endpoints, so the chord finishes within tolerance
  and must fail on cross-track error instead.

Controller settings:

- lookahead: how far ahead along the path the disk is steered (m);
- gain: extra pull toward the closest path point, relative to the look-ahead;
- speed: scale on the tool speed limit;
- reposition: when the push direction and the tool-to-disk direction differ by
  more than this angle (degrees), the tool backs off to a clearance distance and
  moves around the disk instead of pushing it sideways (180 disables it).

Each setting accepts several values. With more than one combination, every
combination runs in the same simulation on separate environments and the script
prints a comparison table instead of applying the acceptance gate. Traces are
saved for inspection. Acceptance: at least 15/16 per family, controls failing.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv

from effector_geometry import generate
from effector_geometry.paths import (
    FAMILIES,
    PathTracker,
    arc_lengths,
    load_scenarios,
    path_points,
    point_at,
    project,
)
from effector_geometry.pushing_task import pushing_cfg, stable_at_goal

STEPS = 500
SETTINGS = ("lookahead", "gain", "speed", "reposition")


def unit(vector):
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-6)


def chord_distance(position, start, end):
    """Distance from the straight line through a path's start and end."""
    chord = unit(end - start)
    offset = position - start
    return (chord[:, 0] * offset[:, 1] - chord[:, 1] * offset[:, 0]).abs()


def run_family(args, params, settings):
    """Run one family; ``settings`` maps each controller setting to one value per env."""
    cfg = pushing_cfg(args.panda_xml, 15, len(params), task="path", scenarios=params)
    cfg.seed = args.seed
    # Same physical horizon as training, without an automatic reset on the last step.
    cfg.episode_length_s = 10.02
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    robot, disk = env.scene["robot"], env.scene["disk"]
    command = env.command_manager.get_term("goal")
    n = env.num_envs
    device = args.device
    lookahead, gain, speed = (settings[k].to(device) for k in ("lookahead", "gain", "speed"))
    reposition_cos = torch.cos(torch.deg2rad(settings["reposition"].to(device)))
    head = next(part for part in generate(15).parts if part.role.startswith("head:"))
    head_id = robot.find_geoms(f"tool_{head.name}")[0][0]
    head_radius = float(env.sim.mj_model.geom_size[int(robot.indexing.geom_ids[head_id]), 0])
    disk_radius = float(env.sim.mj_model.geom_size[int(disk.indexing.geom_ids[0]), 0])
    disk_height = 2.0 * float(env.sim.mj_model.geom_size[int(disk.indexing.geom_ids[0]), 1])
    clearance = env.action_manager.get_term("pose").cfg.floor_clearance
    height_difference = max(0.0, head_radius + clearance - disk_height)
    if height_difference >= head_radius:
        raise ValueError("The tool cannot reach the disk at the configured floor clearance")
    contact_offset = disk_radius + math.sqrt(head_radius**2 - height_difference**2) - 0.004
    clear_offset = head_radius + disk_radius + 0.01

    origin_z = env.scene.env_origins[:, 2]
    reached = torch.zeros(n, dtype=torch.bool, device=device)
    retreat_target = torch.zeros(n, 3, device=device)
    retreat_steps = torch.zeros(n, dtype=torch.long, device=device)
    worst = torch.zeros(n, device=device)
    worst_fraction = torch.zeros(n, device=device)
    worst_inside = torch.zeros(n, dtype=torch.bool, device=device)
    repositioning = torch.zeros(n, dtype=torch.long, device=device)
    trace, stable_trace = [], []
    start, end = command.points[:, 0], command.points[:, -1]
    for step in range(STEPS):
        planar = disk.data.root_link_pos_w[:, :2]
        tool = robot.data.geom_pos_w[:, head_id]
        progress, cross_track, _ = project(planar, command.points, command.lengths)
        nearest = point_at(command.points, command.lengths, progress[:, None])[:, 0]
        to_end = torch.linalg.vector_norm(end - planar, dim=-1)
        ahead = point_at(command.points, command.lengths, (progress + lookahead)[:, None])[:, 0]
        steer = (ahead - planar) + gain[:, None] * (nearest - planar)
        # Near the end, aim at the endpoint itself so the disk stops on it.
        direction = unit(torch.where((to_end < lookahead)[:, None], end - planar, steer))

        # Where the disk is worst off the path, and whether it cuts inside the bend.
        worse = cross_track > worst
        worst = torch.where(worse, cross_track, worst)
        worst_fraction = torch.where(worse, progress / command.lengths[:, -1], worst_fraction)
        inside = chord_distance(planar, start, end) < chord_distance(nearest, start, end)
        worst_inside = torch.where(worse, inside, worst_inside)

        newly_reached = ~reached & command.tracker.all_checkpoints() & (to_end < 0.015)
        newly_reached &= step >= 100
        reached |= newly_reached
        retreat_target[newly_reached] = tool[newly_reached]
        retreat_target[newly_reached, :2] -= 0.05 * direction[newly_reached]
        retreat_steps += reached

        standoff = torch.full((n,), clear_offset if step < 100 else contact_offset, device=device)
        if step >= 100:
            alignment = (unit(planar - tool[:, :2]) * direction).sum(dim=-1)
            misaligned = (alignment < reposition_cos) & ~reached
            standoff = torch.where(misaligned, clear_offset, standoff)
            repositioning += misaligned
        target = torch.zeros(n, 3, device=device)
        target[:, :2] = planar - direction * standoff[:, None]
        target[:, 2] = origin_z + (0.15 if step < 50 else 0.04)
        target[reached] = retreat_target[reached]
        lifted = reached & (retreat_steps > 75)
        target[lifted, 2] = origin_z[lifted] + 0.12

        action = torch.zeros(n, 6, device=device)
        limit = speed[:, None] * (0.3 + 0.4 * (to_end[:, None] / 0.08).clamp(max=1.0))
        limit = limit.expand(-1, 3)
        delta = (target - tool) / 0.015
        action[:, :3] = torch.maximum(torch.minimum(delta, limit), -limit)
        env.step(action)
        trace.append(disk.data.root_link_pos_w[:, :2].cpu().clone())
        stable_trace.append(stable_at_goal(env).cpu().clone())

    tracker = command.tracker
    result = {
        "success": tracker.succeeded.cpu(),
        "reasons": tracker.failure_reason(),
        "max_cross_track": tracker.max_cross_track.cpu(),
        "worst_fraction": worst_fraction.cpu(),
        "worst_inside_bend": worst_inside.cpu(),
        "repositioning_steps": repositioning.cpu(),
        "endpoint_error": torch.linalg.vector_norm(
            disk.data.root_link_pos_w[:, :2] - command.points[:, -1], dim=-1
        ).cpu(),
        "trace": torch.stack(trace) - env.scene.env_origins[None, :, :2].cpu(),
        "stable": torch.stack(stable_trace),
    }
    env.close()
    return result


def score(params, trace, stable, dt):
    """Score a recorded (T, B, 2) trace against the given paths offline."""
    points = path_points(params)
    lengths = arc_lengths(points)
    tracker = PathTracker(params.shape[0])
    for position, flag in zip(trace, stable):
        tracker.update(position, points, lengths, flag, dt)
    return tracker


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=16, help="Scenarios per family")
    parser.add_argument("--lookahead", type=float, nargs="+", default=[0.02])
    parser.add_argument("--gain", type=float, nargs="+", default=[1.0])
    # 1.0 passed the gate (16/16 each) on 17 November; at 0.7 the disk ends 3-4 cm
    # short of the endpoint within the 10 s horizon and both families fail.
    parser.add_argument("--speed", type=float, nargs="+", default=[1.0])
    parser.add_argument("--reposition", type=float, nargs="+", default=[35.0])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=Path("outputs/path_check"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite results: {args.out}")
    scenarios = load_scenarios(args.scenarios)
    combos = list(itertools.product(*(getattr(args, k) for k in SETTINGS)))
    args.out.mkdir(parents=True)

    results, summary = {}, {"settings": [dict(zip(SETTINGS, c)) for c in combos]}
    for family in FAMILIES:
        base = scenarios["families"][family][: args.cases]
        cases = len(base)
        # Environment i runs scenario i % cases with combination i // cases.
        settings = {
            k: torch.tensor([c[j] for c in combos for _ in range(cases)])
            for j, k in enumerate(SETTINGS)
        }
        result = run_family(args, base * len(combos), settings)
        results[family] = result
        rows = []
        for c, combo in enumerate(combos):
            part = slice(c * cases, (c + 1) * cases)
            rows.append(
                {
                    **dict(zip(SETTINGS, combo)),
                    "passed": int(result["success"][part].sum()),
                    "cases": cases,
                    "reasons": result["reasons"][part],
                    "max_cross_track_m": result["max_cross_track"][part].tolist(),
                    "worst_at_fraction": result["worst_fraction"][part].tolist(),
                    "worst_inside_bend": result["worst_inside_bend"][part].tolist(),
                    "repositioning_steps": result["repositioning_steps"][part].tolist(),
                    "endpoint_error_m": result["endpoint_error"][part].tolist(),
                }
            )
        summary[family] = rows
        np.savez(
            args.out / f"{family}_traces.npz",
            trace=result["trace"].numpy(),
            stable=result["stable"].numpy(),
            path=path_points(torch.tensor(base)).numpy(),
            settings=np.array(combos),
        )

    print("lookahead  gain  speed  reposition | straight | curve | curve max cross-track (cm)")
    for straight, curve in zip(summary["straight"], summary["curve"]):
        cross = np.array(curve["max_cross_track_m"]) * 100
        print(
            f"{curve['lookahead']:9.3f} {curve['gain']:5.2f} {curve['speed']:6.2f} "
            f"{curve['reposition']:11.0f} | {straight['passed']:3d}/{straight['cases']:<4d} "
            f"| {curve['passed']:2d}/{curve['cases']:<3d}| "
            f"mean {cross.mean():.2f}, max {cross.max():.2f}"
        )
    if len(combos) > 1:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Sweep written to {args.out}; rerun with one value per setting for the gate.")
        return

    for family in FAMILIES:
        row = summary[family][0]
        print(f"{family}: {row['passed']}/{row['cases']} succeeded")
        for i, reason in enumerate(row["reasons"]):
            where = f"worst at {row['worst_at_fraction'][i]:.0%} of the path"
            if family == "curve":
                where += ", inside the bend" if row["worst_inside_bend"][i] else ", outside"
            print(f"  case {i:2d}: {reason} ({where})")

    dt = 0.02  # Task step: timestep 0.005 s x decimation 4.
    curves = torch.tensor(scenarios["families"]["curve"][: args.cases])
    straight = results["straight"]
    chord = score(curves, straight["trace"], straight["stable"], dt)
    start = path_points(curves)[:, 0]
    stationary = score(
        curves, start.expand(STEPS, -1, -1), torch.ones(STEPS, len(curves), dtype=torch.bool), dt
    )
    controls = {"chord": chord.failure_reason(), "stationary": stationary.failure_reason()}
    summary["negative_controls"] = controls
    print("negative control, chord:", controls["chord"])
    print("negative control, stationary:", controls["stationary"])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Traces and summary written to {args.out}")

    if chord.succeeded.any() or stationary.succeeded.any():
        raise RuntimeError("A negative control passed the path success rule")
    for family in FAMILIES:
        if summary[family][0]["passed"] < summary[family][0]["cases"] - 1:
            raise RuntimeError(f"Scripted controller failed more than one {family} case")


if __name__ == "__main__":
    main()
