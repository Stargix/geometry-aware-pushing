"""Train an RMA Phase-2 student policy by distilling a frozen PointNet teacher.

Phase 1 trains a privileged PointNet teacher (``train_pushing.py --policy
pointnet --geometry-obs``, or any of ``RMA_TEACHERS`` such as ``pointnet64_xyz``)
whose ``PointNetEncoder`` maps the tool's point cloud to a ``64``-D shape
embedding ``z*`` before the actor MLP. The teacher's policy is read from its run
name (``--teacher-policy`` overrides it); students of a teacher other than
``pointnet`` carry its name in their run name (``rma_pointnet64_xyz_``).

Phase 2 freezes the teacher's state normalizer and action MLP and trains only a
history adaptation module ``z_hat_t = phi(s_{<=t})`` (``--policy rma`` for a
256-unit LSTM matching ``memory``, or ``--policy rma_tcn`` for a 50-step 1D-TCN
as in Kumar et al., 2021) via supervised MSE ``||z_hat_t - z*||^2`` on student
rollouts. At test time the saved checkpoint runs in ``evaluate_path.py`` and
``render_rollouts.py`` with **no** geometry observation (``geometry_obs=False``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.model import Tool
from effector_geometry.policies import (
    RMA_POLICIES,
    RMA_TEACHERS,
    geometry_mode_for_policy,
    policy_from_run_name,
    runner_cfg,
)
from effector_geometry.protocol import check_training_tools, protocol_tool
from effector_geometry.pushing_task import PATH_REWARDS, TASKS, pushing_cfg
from effector_geometry.rma import RMALSTMModel, RMATCNModel, copy_and_freeze_teacher_base


def _extract_actor_tensor(obs) -> torch.Tensor:
    if isinstance(obs, torch.Tensor):
        return obs
    return obs["actor"]


def _raw_actor_from_runner(runner) -> torch.nn.Module:
    alg = runner.alg
    for attr in ("_raw_actor", "actor"):
        actor = getattr(alg, attr, None)
        if actor is not None:
            return actor
    raise RuntimeError("Could not locate actor model on MjlabOnPolicyRunner.alg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument(
        "--teacher",
        type=Path,
        required=True,
        help="Phase-1 PointNet teacher checkpoint (trained with --geometry-obs and a "
        "feed-forward PointNet --policy)",
    )
    parser.add_argument(
        "--teacher-policy",
        choices=RMA_TEACHERS,
        help="The teacher's --policy (default: read from its run name)",
    )
    parser.add_argument(
        "--policy",
        choices=RMA_POLICIES,
        default="rma",
        help="rma: 256-unit LSTM adapter (matches memory capacity); "
        "rma_tcn: 50-step (1.0 s) 1D-TCN adapter (Kumar et al., 2021)",
    )
    parser.add_argument("--task", choices=TASKS, default="path")
    parser.add_argument("--path-reward", choices=PATH_REWARDS, default="limit")
    parser.add_argument(
        "--contact-starts",
        type=Path,
        nargs="+",
        help="Contact starts from make_contact_starts.py; one file per tool with --tool-seeds",
    )
    parser.add_argument("--contact-start-probability", type=float, default=0.5)
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--design", type=Path, help="Use a saved single-tool design")
    parser.add_argument(
        "--tool-seeds",
        type=int,
        nargs="+",
        help="Training tools split evenly across environments (never held-out seeds)",
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--bptt-horizon", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--dagger-warmup",
        type=int,
        default=0,
        help="Optional iterations over which teacher action mixing decays linearly from 1 to 0",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--log-root", type=Path, default=Path("outputs/runs"))
    args = parser.parse_args()

    if not args.teacher.is_file():
        parser.error(f"Teacher checkpoint does not exist: {args.teacher}")
    teacher_policy = args.teacher_policy or policy_from_run_name(args.teacher.parent.name)
    if teacher_policy not in RMA_TEACHERS:
        parser.error(
            f"The teacher's run name gives --policy {teacher_policy}; an RMA teacher is one of "
            f"{', '.join(RMA_TEACHERS)} (set --teacher-policy if the run name is not standard)"
        )
    if args.iterations <= 0 or args.bptt_horizon <= 0 or args.lr <= 0:
        parser.error("--iterations, --bptt-horizon, and --lr must be positive")
    if args.path_reward != "base" and args.task != "path":
        parser.error("--path-reward applies to --task path only")
    if args.contact_starts and args.task != "path":
        parser.error("--contact-starts applies to --task path only")
    if args.tool_seeds is not None:
        if args.design or args.task != "path" or len(set(args.tool_seeds)) < 2:
            parser.error("--tool-seeds needs --task path, two or more tools, and no --design")
        if args.num_envs % len(args.tool_seeds):
            parser.error("--num-envs must be a multiple of the number of tools")

    if args.tool_seeds is not None:
        tools = [protocol_tool(s) for s in args.tool_seeds]
    else:
        tools = [Tool.load(args.design) if args.design else protocol_tool(args.tool_seed)]
    try:
        check_training_tools([t.seed for t in tools])
    except ValueError as error:
        parser.error(str(error))

    torch.manual_seed(args.seed)
    multi = len(tools) > 1
    if multi:
        digests = [mesh_parts(t).digest for t in tools]
        digest = hashlib.sha256(" ".join(digests).encode()).hexdigest()
        tool_label = f"tools{len(tools)}"
    else:
        tool_label, digest = f"tool{tools[0].seed}", tools[0].digest

    contact_starts = args.contact_starts
    if contact_starts is not None and not multi:
        if len(contact_starts) != 1:
            parser.error("Give one --contact-starts file for one tool")
        contact_starts = contact_starts[0]

    # Build the environment with the teacher's trailing point cloud so the frozen
    # teacher encoder can compute target z* while the student sees only state_obs.
    env_cfg = pushing_cfg(
        args.panda_xml,
        tools[0].seed,
        args.num_envs,
        tool=tools[0],
        task=args.task,
        path_reward=args.path_reward,
        contact_starts=contact_starts,
        contact_start_probability=args.contact_start_probability,
        tools=tools if multi else None,
        geometry_obs=geometry_mode_for_policy(teacher_policy, True),
        nan_reset=True,
    )
    env_cfg.seed = args.seed
    raw_env = ManagerBasedRlEnv(env_cfg, device=args.device)
    teacher_agent = runner_cfg(teacher_policy)
    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=teacher_agent.clip_actions)

    teacher_runner = MjlabOnPolicyRunner(vec_env, asdict(teacher_agent), device=args.device)
    teacher_runner.load(str(args.teacher), load_cfg={"actor": True}, map_location=args.device)
    teacher_actor = _raw_actor_from_runner(teacher_runner)
    teacher_actor.eval()
    teacher_actor.requires_grad_(False)

    state_dim = int(teacher_actor.state_dim)
    geom_flat_dim = int(teacher_actor.geom_flat_dim)
    num_actions = int(vec_env.num_actions)

    student_agent_dict = asdict(runner_cfg(args.policy))
    student_actor_cfg = dict(student_agent_dict["actor"])
    student_actor_cfg.pop("class_name", None)
    student_cls = RMALSTMModel if args.policy == "rma" else RMATCNModel
    dummy_obs = {"actor": torch.zeros(1, state_dim, device=args.device)}
    student_actor = student_cls(
        dummy_obs,
        {"actor": ["actor"]},
        "actor",
        num_actions,
        **student_actor_cfg,
    ).to(args.device)
    copy_and_freeze_teacher_base(student_actor, teacher_actor)

    optimizer = torch.optim.Adam(student_actor.adapter.parameters(), lr=args.lr)

    prefix = "" if args.task == "goal" else f"{args.task}_"
    if args.path_reward != "base":
        prefix += f"{args.path_reward}_"
    if args.contact_starts:
        prefix += f"cs{args.contact_start_probability:g}_"
    prefix += f"{args.policy}_"
    if teacher_policy != "pointnet":  # the protocol v3 students keep their names
        prefix += f"{teacher_policy}_"
    run_base = f"{prefix}{tool_label}_{digest[:12]}_seed{args.seed}"
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = args.log_root / "panda_pushing" / f"{stamp}_{run_base}"
    run_dir.mkdir(parents=True, exist_ok=True)

    observations = vec_env.get_observations()
    student_actor.reset()
    history_log = []

    for it in range(args.iterations):
        student_actor.detach_hidden()
        optimizer.zero_grad()
        beta = max(0.0, 1.0 - it / float(args.dagger_warmup)) if args.dagger_warmup > 0 else 0.0
        total_mse = torch.zeros((), device=args.device)
        total_cos = 0.0

        for _ in range(args.bptt_horizon):
            full = _extract_actor_tensor(observations)
            state_obs = full[:, :state_dim]
            cloud_obs = full[:, state_dim : state_dim + geom_flat_dim]

            with torch.no_grad():
                z_target = teacher_actor.encoder(cloud_obs)

            z_hat = student_actor.predict_extrinsics(state_obs)
            step_mse = F.mse_loss(z_hat, z_target)
            total_mse = total_mse + step_mse
            with torch.no_grad():
                cos = F.cosine_similarity(z_hat.detach(), z_target, dim=-1).mean().item()
                total_cos += cos
                norm_state = student_actor.obs_normalizer(state_obs)
                student_actions = student_actor.mlp(torch.cat((norm_state, z_hat.detach()), dim=-1))
                if beta > 0.0:
                    teacher_actions = teacher_actor.mlp(torch.cat((norm_state, z_target), dim=-1))
                    use_teacher = torch.rand(args.num_envs, 1, device=args.device) < beta
                    actions = torch.where(use_teacher, teacher_actions, student_actions)
                else:
                    actions = student_actions

            step_out = vec_env.step(actions)
            observations = step_out[0]
            dones = step_out[2]
            student_actor.reset(dones)

        loss = total_mse / float(args.bptt_horizon)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student_actor.adapter.parameters(), max_norm=1.0)
        optimizer.step()

        mean_mse = float(loss.item())
        mean_cos = total_cos / float(args.bptt_horizon)
        row = {"iteration": it, "mse": mean_mse, "cosine_sim": mean_cos, "teacher_beta": beta}
        history_log.append(row)
        if it % 20 == 0 or it == args.iterations - 1:
            print(
                f"iter {it:4d}/{args.iterations} | latent MSE {mean_mse:.5f} | "
                f"cosine {mean_cos:.4f} | beta {beta:.2f}",
                flush=True,
            )

    ckpt_path = run_dir / f"model_{args.iterations - 1}.pt"
    # Also save model_999.pt symlink/copy if iterations != 1000? Keep exact iteration
    # and write a standard model_999.pt alias when needed, or standard model_<N>.pt.
    payload = {
        "actor_state_dict": student_actor.state_dict(),
        "iter": args.iterations,
        # MjlabOnPolicyRunner.load (evaluate_path.py, render_rollouts.py) reads "infos".
        "infos": None,
        "teacher_checkpoint": str(args.teacher),
        "teacher_encoder_state_dict": teacher_actor.encoder.state_dict(),
        "rma_config": {
            "policy": args.policy,
            "teacher_policy": teacher_policy,
            "lr": args.lr,
            "bptt_horizon": args.bptt_horizon,
            "dagger_warmup": args.dagger_warmup,
            "iterations": args.iterations,
            "seed": args.seed,
            "tools": [t.seed for t in tools],
        },
    }
    torch.save(payload, ckpt_path)
    (run_dir / "rma_metrics.json").write_text(
        json.dumps({"config": payload["rma_config"], "history": history_log}, indent=2) + "\n"
    )
    print(f"Saved RMA student checkpoint to {ckpt_path}")
    vec_env.close()


if __name__ == "__main__":
    main()
