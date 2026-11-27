"""Evaluate a path-tracking checkpoint on frozen straight and curve scenarios.

Every scenario runs once per family, all failed episodes included. Run this
once per training seed with the same scenario file, then compare the JSON
results. Without --checkpoint, random actions are evaluated as a reference.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from effector_geometry.model import Tool
from effector_geometry.paths import FAMILIES, load_scenarios
from effector_geometry.policies import POLICIES, geometry_mode_for_policy, runner_cfg
from effector_geometry.pushing_task import pushing_cfg

STEPS = 500


def evaluate_family(args, tool, params):
    cfg = pushing_cfg(
        args.panda_xml,
        args.tool_seed,
        len(params),
        tool=tool,
        task="path",
        scenarios=params,
        geometry_obs=geometry_mode_for_policy(args.policy, args.geometry_obs),
        mesh_tools=args.mesh_parts,
    )
    cfg.seed = args.seed
    # Longer than STEPS so no environment resets during evaluation.
    cfg.episode_length_s = 11.0
    raw = ManagerBasedRlEnv(cfg, device=args.device)
    agent = runner_cfg(args.policy)
    agent.clip_actions = args.clip_actions
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    if args.checkpoint:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=args.device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
    else:

        def policy(obs):
            del obs
            return torch.rand(len(params), 6, device=args.device) * 2 - 1

    command = raw.command_manager.get_term("goal")
    disk = raw.scene["disk"].data
    origins = raw.scene.env_origins[:, :2]
    trace = []
    observations = env.get_observations()
    with torch.inference_mode():
        for _ in range(STEPS):
            observations, _, _, _ = env.step(policy(observations))
            trace.append((disk.root_link_pos_w[:, :2] - origins).cpu().clone())
    tracker = command.tracker
    endpoint_error = torch.linalg.vector_norm(
        disk.root_link_pos_w[:, :2] - command.points[:, -1], dim=-1
    )
    result = {
        "success": tracker.succeeded.cpu().tolist(),
        "reasons": tracker.failure_reason(),
        "max_cross_track_m": tracker.max_cross_track.cpu().tolist(),
        "completion": (tracker.next_checkpoint.float() / tracker.num_checkpoints).cpu().tolist(),
        "endpoint_error_m": endpoint_error.cpu().tolist(),
    }
    paths = (command.points - origins[:, None, :]).cpu().numpy()
    env.close()
    return result, torch.stack(trace).numpy(), paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--design", type=Path, help="Use the tool design from training")
    parser.add_argument(
        "--policy",
        choices=POLICIES,
        default="mlp",
        help="The checkpoint's policy network (trained with the same --policy)",
    )
    parser.add_argument(
        "--geometry-obs",
        action="store_true",
        help="The checkpoint observes tool geometry (trained with --geometry-obs)",
    )
    parser.add_argument(
        "--mesh-parts",
        action="store_true",
        help="Convert the tool's non-mesh parts to meshes, as multi-tool training does; use "
        "for every evaluation of a multi-tool checkpoint",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--clip-actions", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True, help="Results directory")
    args = parser.parse_args()
    if args.clip_actions <= 0:
        parser.error("--clip-actions must be positive")
    try:
        geometry_mode_for_policy(args.policy, args.geometry_obs)
    except ValueError as error:
        parser.error(str(error))
    if args.out.exists():
        parser.error(f"Refusing to overwrite results: {args.out}")

    tool = Tool.load(args.design) if args.design else None
    scenarios = load_scenarios(args.scenarios)
    args.out.mkdir(parents=True)
    report = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "scenarios": str(args.scenarios),
        "tool_seed": args.tool_seed,
        "design": str(args.design) if args.design else None,
        "geometry_obs": args.geometry_obs,
        "policy": args.policy,
        "mesh_parts": args.mesh_parts,
        "seed": args.seed,
        "clip_actions": args.clip_actions,
        "families": {},
    }
    for family in FAMILIES:
        result, trace, paths = evaluate_family(args, tool, scenarios["families"][family])
        report["families"][family] = result
        np.savez(args.out / f"{family}_traces.npz", trace=trace, path=paths)
        cross_track = np.array(result["max_cross_track_m"])
        print(
            f"{family}: success {np.mean(result['success']):.1%}, "
            f"median/mean/max cross-track {np.median(cross_track) * 100:.2f}/"
            f"{cross_track.mean() * 100:.2f}/{cross_track.max() * 100:.2f} cm, "
            f"completion {np.mean(result['completion']):.1%}, "
            f"mean endpoint error {np.mean(result['endpoint_error_m']) * 100:.2f} cm"
        )
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
