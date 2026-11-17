"""Scripted path-following pushes with the default spherical tool (issue #10).

Runs the frozen straight and curve scenarios with a scripted controller that
pushes the disk toward a look-ahead point on its path, using the same success
rule as PPO evaluation. It then re-scores the recorded traces offline for two
negative controls, which must fail:

- stationary: the disk never leaves its start, marked stable throughout;
- chord: each straight-path trace scored against the curve with the same start
  and end. Paired paths share endpoints, so the chord finishes within tolerance
  and must fail on cross-track error instead.

Traces are saved for inspection. Acceptance: at least 15/16 per family.
"""

import argparse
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


def run_family(args, params):
    cfg = pushing_cfg(args.panda_xml, 15, len(params), task="path", scenarios=params)
    cfg.seed = args.seed
    # Same physical horizon as training, without an automatic reset on the last step.
    cfg.episode_length_s = 10.02
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.reset()
    robot, disk = env.scene["robot"], env.scene["disk"]
    command = env.command_manager.get_term("goal")
    n = env.num_envs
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

    origin_z = env.scene.env_origins[:, 2]
    reached = torch.zeros(n, dtype=torch.bool, device=args.device)
    retreat_target = torch.zeros(n, 3, device=args.device)
    retreat_steps = torch.zeros(n, dtype=torch.long, device=args.device)
    trace, stable_trace = [], []
    for step in range(STEPS):
        planar = disk.data.root_link_pos_w[:, :2]
        progress, _, _ = project(planar, command.points, command.lengths)
        end = command.points[:, -1]
        to_end = torch.linalg.vector_norm(end - planar, dim=-1)
        ahead = point_at(command.points, command.lengths, (progress + args.lookahead)[:, None])
        # Near the end, aim at the endpoint itself so the disk stops on it.
        aim = torch.where((to_end < args.lookahead)[:, None], end, ahead[:, 0])
        direction = aim - planar
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(
            1e-6
        )
        newly_reached = ~reached & command.tracker.all_checkpoints() & (to_end < 0.015)
        newly_reached &= step >= 100
        reached |= newly_reached
        retreat_target[newly_reached] = robot.data.geom_pos_w[newly_reached, head_id]
        retreat_target[newly_reached, :2] -= 0.05 * direction[newly_reached]
        retreat_steps += reached

        target = torch.zeros(n, 3, device=args.device)
        standoff = head_radius + disk_radius + 0.01 if step < 100 else contact_offset
        target[:, :2] = planar - direction * standoff
        target[:, 2] = origin_z + (0.15 if step < 50 else 0.04)
        target[reached] = retreat_target[reached]
        lifted = reached & (retreat_steps > 75)
        target[lifted, 2] = origin_z[lifted] + 0.12

        action = torch.zeros(n, 6, device=args.device)
        limit = (0.3 + 0.4 * (to_end[:, None] / 0.08).clamp(max=1.0)).expand(-1, 3)
        delta = (target - robot.data.geom_pos_w[:, head_id]) / 0.015
        action[:, :3] = torch.maximum(torch.minimum(delta, limit), -limit)
        env.step(action)
        trace.append(disk.data.root_link_pos_w[:, :2].cpu().clone())
        stable_trace.append(stable_at_goal(env).cpu().clone())

    tracker = command.tracker
    result = {
        "success": tracker.succeeded.cpu(),
        "reasons": tracker.failure_reason(),
        "max_cross_track": tracker.max_cross_track.cpu(),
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=16, help="Scenarios per family")
    parser.add_argument("--lookahead", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=Path("outputs/path_check"))
    args = parser.parse_args()
    scenarios = load_scenarios(args.scenarios)
    args.out.mkdir(parents=True, exist_ok=True)

    results, summary = {}, {}
    for family in FAMILIES:
        params = torch.tensor(scenarios["families"][family][: args.cases])
        results[family] = run_family(args, params.tolist())
        result = results[family]
        passed = int(result["success"].sum())
        summary[family] = {
            "passed": passed,
            "cases": len(params),
            "reasons": result["reasons"],
            "max_cross_track_m": result["max_cross_track"].tolist(),
            "endpoint_error_m": result["endpoint_error"].tolist(),
        }
        print(f"{family}: {passed}/{len(params)} succeeded")
        for i, reason in enumerate(result["reasons"]):
            print(f"  case {i:2d}: {reason}")
        np.savez(
            args.out / f"{family}_traces.npz",
            trace=result["trace"].numpy(),
            stable=result["stable"].numpy(),
            path=path_points(params).numpy(),
        )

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
        if summary[family]["passed"] < summary[family]["cases"] - 1:
            raise RuntimeError(f"Scripted controller failed more than one {family} case")


if __name__ == "__main__":
    main()
