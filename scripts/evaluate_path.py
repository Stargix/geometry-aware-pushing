"""Evaluate a path-tracking checkpoint on frozen straight and curve scenarios, or on
protocol v14's new kinds of path (make_path_scenarios.py --new-paths).

Every scenario runs once per family, all failed episodes included. Run this
once per training seed with the same scenario file, then compare the JSON
results. Without --checkpoint, random actions are evaluated as a reference.
--probe evaluates under a diagnostic probe (effector_geometry/probes.py): the
observed point cloud is altered, or a recurrent policy's memory is cleared every
step (or every k steps), or the arm starts from another posture (a shared one, or
the tool's own moved by a start offset), or another object than the training disk
is pushed (protocol v11); compare with the same checkpoint's normal evaluation.
--save-hidden N also saves a recurrent policy's hidden state and observed state
for the first N episodes of each path type every HIDDEN_EVERY steps
(<family>_hidden.npz), for scripts/analyze_hidden_state.py.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from effector_geometry.geometry_encoder import (
    POINT_CLOUD_LAYOUTS,
    PointNetEncoder,
    tool_point_cloud_features,
)
from effector_geometry.mjlab_scene import mesh_parts, start_posture, validate_start
from effector_geometry.model import Tool
from effector_geometry.object_diagnostics import add_object_contact_sensor, contact_during_step
from effector_geometry.paths import load_scenarios
from effector_geometry.policies import (
    POLICIES,
    RECURRENT_POINTNET_POLICIES,
    RMA_POLICIES,
    geometry_mode_for_policy,
    runner_cfg,
)
from effector_geometry.probes import (
    CLOUD_PROBES,
    FIXED_CLOUD_TOOL,
    MEMORY_PROBES,
    POSTURE_PROBES,
    PROBES,
    memory_reset_interval,
    probe_clouds,
    probe_object,
    region_is_empty,
    start_offset,
)
from effector_geometry.protocol import protocol_tool
from effector_geometry.pushing_task import pushing_cfg, replace_tool_clouds

# Policies whose recurrent state memory_reset clears (the RMA students keep their own
# history buffers and are not probed).
MEMORY_POLICIES = ("lstm", *RECURRENT_POINTNET_POLICIES)

STEPS = 500
HIDDEN_EVERY = 10  # steps between saved hidden states (0.2 s)


def _raw_actor(runner):
    for attr in ("_raw_actor", "actor"):
        actor = getattr(runner.alg, attr, None)
        if actor is not None:
            return actor
    return None


def _target_latent_if_rma(args, tool_used):
    """Compute offline ground-truth z* solely for logging RMA latent error (never fed to actor)."""
    if not args.checkpoint or args.policy not in RMA_POLICIES:
        return None
    raw_ckpt = torch.load(str(args.checkpoint), map_location=args.device, weights_only=False)
    enc_state = raw_ckpt.get("teacher_encoder_state_dict") if isinstance(raw_ckpt, dict) else None
    if enc_state is None:
        return None
    # The teacher's cloud layout; protocol v3 students (no teacher_policy) had "pointnet".
    config = raw_ckpt.get("rma_config") or {}
    count, channels = POINT_CLOUD_LAYOUTS[config.get("teacher_policy", "pointnet")]
    encoder = PointNetEncoder(in_channels=channels).to(args.device).eval()
    encoder.load_state_dict(enc_state)
    cloud = tool_point_cloud_features(tool_used, count=count)[:, :channels]
    cloud = torch.from_numpy(cloud).unsqueeze(0).to(args.device)
    with torch.no_grad():
        return encoder(cloud)


def evaluate_family(args, tool, params):
    resolved_tool = tool if tool is not None else protocol_tool(args.tool_seed)
    sim_tool = mesh_parts(resolved_tool) if args.mesh_parts else resolved_tool
    cfg = pushing_cfg(
        args.panda_xml,
        args.tool_seed,
        len(params),
        tool=tool,
        task="path",
        scenarios=params,
        geometry_obs=geometry_mode_for_policy(args.policy, args.geometry_obs),
        mesh_tools=args.mesh_parts,
        shared_posture=args.shared_posture,
        pushed_object=probe_object(args.probe),
    )
    cfg.seed = args.seed
    if args.object_diagnostics:
        add_object_contact_sensor(cfg)
    if args.probe in CLOUD_PROBES:
        count, channels = POINT_CLOUD_LAYOUTS[geometry_mode_for_policy(args.policy, True)]
        fixed = None
        if args.probe == "cloud_fixed":
            fixed = protocol_tool(FIXED_CLOUD_TOOL)
            fixed = mesh_parts(fixed) if args.mesh_parts else fixed
        replace_tool_clouds(
            cfg, probe_clouds(args.probe, sim_tool, len(params), count, channels, fixed)
        )
    # Longer than STEPS so no environment resets during evaluation.
    cfg.episode_length_s = 11.0
    raw = ManagerBasedRlEnv(cfg, device=args.device)
    agent = runner_cfg(args.policy)
    agent.clip_actions = args.clip_actions
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    actor_mod = None
    z_target = None
    if args.checkpoint:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=args.device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
        actor_mod = _raw_actor(runner)
        if actor_mod is not None and hasattr(actor_mod, "reset"):
            actor_mod.reset()
        z_target = _target_latent_if_rma(args, sim_tool)
        policy = runner.get_inference_policy(device=args.device)
    else:

        def policy(obs):
            del obs
            return torch.rand(len(params), 6, device=args.device) * 2 - 1

    command = raw.command_manager.get_term("goal")
    disk = raw.scene["disk"].data
    origins = raw.scene.env_origins[:, :2]
    trace = []
    contact_trace, rotation_trace = [], []
    success_steps = torch.full((len(params),), -1, dtype=torch.long, device=args.device)
    latent_errors = []
    interval = memory_reset_interval(args.probe)
    if interval is not None and not hasattr(actor_mod, "reset"):
        raise ValueError(f"{args.probe} needs a recurrent policy with reset()")
    saved = min(args.save_hidden, len(params))
    if saved and not hasattr(actor_mod, "get_hidden_state"):
        raise ValueError("--save-hidden needs a recurrent policy")
    # The observed state without a PointNet policy's trailing cloud.
    state_dim = getattr(actor_mod, "state_dim", None)
    hidden_snaps, state_snaps = [], []
    observations = env.get_observations()
    with torch.inference_mode():
        for step in range(STEPS):
            if interval is not None and step % interval == 0:
                actor_mod.reset()  # The next step starts from a zero state.
            actions = policy(observations)
            if saved and step % HIDDEN_EVERY == 0:
                # The state after reading this step's observation (LSTM output h).
                hidden = actor_mod.get_hidden_state()
                hidden = hidden[0] if isinstance(hidden, tuple) else hidden
                state = observations["actor"][:saved]
                hidden_snaps.append(hidden[-1, :saved].half().cpu().clone())
                state_snaps.append(state[:, :state_dim].half().cpu().clone())
            observations, _, _, _ = env.step(actions)
            trace.append((disk.root_link_pos_w[:, :2] - origins).cpu().clone())
            if args.object_diagnostics:
                active = contact_during_step(raw.scene["tool_disk_contact"])
                contact_trace.append(active.cpu().clone())
                rotation_trace.append(disk.root_link_quat_w.cpu().clone())
                success_steps = torch.where(
                    (success_steps < 0) & command.tracker.succeeded, step, success_steps
                )
            if (
                z_target is not None
                and actor_mod is not None
                and getattr(actor_mod, "last_latent", None) is not None
            ):
                err = torch.linalg.vector_norm(actor_mod.last_latent - z_target, dim=-1)
                latent_errors.append(err.cpu().clone())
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
    if latent_errors:
        lat_arr = torch.stack(latent_errors).numpy()
        result["mean_initial_latent_error"] = float(lat_arr[0].mean())
        result["mean_final_latent_error"] = float(lat_arr[-1].mean())
    else:
        lat_arr = None
    paths = (command.points - origins[:, None, :]).cpu().numpy()
    if args.object_diagnostics:
        result["contact_trace"] = torch.stack(contact_trace).numpy()
        result["object_quat_w"] = torch.stack(rotation_trace).numpy()
        result["success_step"] = success_steps.cpu().numpy()
    env.close()
    hidden = None
    if hidden_snaps:
        hidden = {
            "hidden": torch.stack(hidden_snaps).numpy(),  # (snapshots, episodes, units)
            "state": torch.stack(state_snaps).numpy(),  # (snapshots, episodes, state)
            "steps": np.arange(0, STEPS, HIDDEN_EVERY),
            "success": np.asarray(result["success"][:saved]),
        }
    return result, torch.stack(trace).numpy(), paths, lat_arr, hidden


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
    parser.add_argument(
        "--object-diagnostics", action="store_true",
        help="Record tool-object contact and object orientation for each policy step",
    )
    parser.add_argument("--clip-actions", type=float, default=1.0)
    parser.add_argument(
        "--probe",
        choices=PROBES,
        help="Diagnostic probe: " + "; ".join(f"{name}: {text}" for name, text in PROBES.items()),
    )
    parser.add_argument(
        "--save-hidden",
        type=int,
        default=0,
        metavar="N",
        help=f"Save a recurrent policy's hidden state for the first N episodes of each path "
        f"type every {HIDDEN_EVERY} steps (<family>_hidden.npz)",
    )
    parser.add_argument(
        "--start-posture",
        type=Path,
        help="JSON from scripts/shared_start_posture.py: the shared start posture of the "
        "start_shared probes (required by them, refused without them; the JSON names its probe)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True, help="Results directory")
    args = parser.parse_args()
    if (args.probe in POSTURE_PROBES) != (args.start_posture is not None):
        parser.error(f"--probe {'/'.join(POSTURE_PROBES)} and --start-posture go together")
    args.shared_posture = None
    excluded = ()
    if args.start_posture is not None:
        shared = json.loads(args.start_posture.read_text())
        if shared.get("probe", "start_shared") != args.probe:  # v7 JSONs name no probe
            parser.error(f"{args.start_posture} is for --probe {shared.get('probe')}")
        args.shared_posture = shared["joints"]
        excluded = shared.get("excluded", ())
    if args.clip_actions <= 0:
        parser.error("--clip-actions must be positive")
    if args.save_hidden < 0:
        parser.error("--save-hidden must be non-negative")
    if args.save_hidden and (not args.checkpoint or args.policy not in MEMORY_POLICIES):
        parser.error(f"--save-hidden needs a checkpoint of a recurrent policy: {MEMORY_POLICIES}")
    try:
        mode = geometry_mode_for_policy(args.policy, args.geometry_obs)
    except ValueError as error:
        parser.error(str(error))
    if args.probe and not args.checkpoint:
        parser.error("--probe needs --checkpoint")
    if args.probe in CLOUD_PROBES and mode not in POINT_CLOUD_LAYOUTS:
        parser.error(f"--probe {args.probe} needs a PointNet policy with --geometry-obs")
    if args.probe in MEMORY_PROBES and args.policy not in MEMORY_POLICIES:
        parser.error(f"--probe {args.probe} needs a recurrent policy: {MEMORY_POLICIES}")
    if args.out.exists():
        parser.error(f"Refusing to overwrite results: {args.out}")

    tool = Tool.load(args.design) if args.design else None
    shown = tool if tool is not None else protocol_tool(args.tool_seed)
    if region_is_empty(args.probe, mesh_parts(shown) if args.mesh_parts else shown):
        # Nothing to show under this probe (e.g. cloud_support on a head mounted
        # directly on the flange): no evaluation, and the next tool goes on.
        print(f"Tool {shown.seed} has no surface for {args.probe}: not evaluated")
        return
    if shown.seed in excluded:
        # Needs a higher start than start_shared_in_range allows: no evaluation.
        print(f"Tool {shown.seed} cannot start from {args.start_posture}: not evaluated")
        return
    pushed = probe_object(args.probe)
    if pushed is not None:
        sim_tool = mesh_parts(shown) if args.mesh_parts else shown
        try:
            own = start_posture(args.panda_xml, sim_tool)
            validate_start(args.panda_xml, sim_tool, own, pushed)
        except ValueError:
            # The larger object's reset region reaches the tool at its start pose.
            print(f"Tool {shown.seed} would touch the object of {args.probe} at its start: "
                  "not evaluated")  # fmt: skip
            return
    offset = start_offset(args.probe)
    if offset is not None:
        from effector_geometry.mjlab_scene import offset_posture
        from effector_geometry.panda import PUSHING_START_JOINTS

        sim_tool = mesh_parts(shown) if args.mesh_parts else shown
        try:
            validate_start(args.panda_xml, sim_tool, PUSHING_START_JOINTS)
        except ValueError:
            # Its own start is raised: the offset probes start only from the standard one.
            print(f"Tool {shown.seed} does not start in the standard posture: not evaluated "
                  f"under {args.probe}")  # fmt: skip
            return
        args.shared_posture = offset_posture(args.panda_xml, sim_tool, offset)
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
        "probe": args.probe,
        "save_hidden": args.save_hidden,
        "object_diagnostics": args.object_diagnostics,
        "start_posture": str(args.start_posture) if args.start_posture else None,
        "start_offset_m": list(offset) if offset is not None else None,
        "pushed_object": asdict(pushed) if pushed is not None else None,
        "families": {},
    }
    for family, params in scenarios["families"].items():
        result, trace, paths, lat_arr, hidden = evaluate_family(args, tool, params)
        report["families"][family] = result
        npz_payload = {"trace": trace, "path": paths}
        if args.object_diagnostics:
            npz_payload["contact"] = result.pop("contact_trace")
            npz_payload["object_quat_w"] = result.pop("object_quat_w")
            npz_payload["success_step"] = result.pop("success_step")
        if lat_arr is not None:
            npz_payload["latent_error"] = lat_arr
        np.savez(args.out / f"{family}_traces.npz", **npz_payload)
        if hidden is not None:
            np.savez(args.out / f"{family}_hidden.npz", **hidden)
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
