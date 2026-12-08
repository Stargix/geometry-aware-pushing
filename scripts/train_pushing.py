"""Train the single-tool Panda pushing baseline (point goal or reference path)."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.registry import register_mjlab_task

from effector_geometry.geometry_encoder import POINT_CLOUD_LAYOUTS
from effector_geometry.mjlab_scene import mesh_parts
from effector_geometry.model import Tool
from effector_geometry.object_variation import ObjectRanges
from effector_geometry.policies import POLICIES, geometry_mode_for_policy, runner_cfg
from effector_geometry.protocol import check_training_tools, protocol_tool
from effector_geometry.pushing_task import PATH_REWARDS, TASKS, pushing_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, default="goal")
    parser.add_argument(
        "--path-reward",
        choices=PATH_REWARDS,
        default="base",
        help="limit: add terms aimed at the 2.5 cm cross-track rule; limit3: the same with "
        "a 5 mm margin, plus end-point and pushing-pose shaping; limit4: limit plus the "
        "end-point reward, trained on bends of 0-4.5 cm (path task only)",
    )
    parser.add_argument(
        "--contact-starts",
        type=Path,
        nargs="+",
        help="Contact starts from make_contact_starts.py: begin a share of episodes with the "
        "tool just behind the disk (path task only); one file per tool with --tool-seeds",
    )
    parser.add_argument(
        "--contact-start-probability",
        type=float,
        default=0.5,
        help="Share of episodes that use a contact start (with --contact-starts)",
    )
    parser.add_argument("--tool-seed", type=int, default=15)
    parser.add_argument("--design", type=Path, help="Use a saved tool design")
    parser.add_argument(
        "--tool-seeds",
        type=int,
        nargs="+",
        help="Train on several generated tools at once, split evenly over the environments "
        "(path task only)",
    )
    parser.add_argument(
        "--policy",
        choices=POLICIES,
        default="mlp",
        help="mlp: feed-forward; lstm: recurrent (infers tool from interaction); "
        "pointnet: permutation-invariant PointNet encoder over 128 points + normals; "
        "pointnet64, pointnet64_xyz: the same on 64 points with and without normals; "
        "lstm_pointnet64_xyz: the lstm reading the state and the pointnet64_xyz shape embedding",
    )
    parser.add_argument(
        "--geometry-obs",
        action="store_true",
        help="Observe the tool's surface points (the geometry-aware policy)",
    )
    parser.add_argument(
        "--point-augmentation",
        action="store_true",
        help="Draw the observed points anew every episode (with --geometry-obs; the "
        "PointNet policies always do); run names get aug_",
    )
    parser.add_argument(
        "--privileged-critic",
        action="store_true",
        help="Give the critic the tracking state, time left, a longer path lookahead, tool "
        "descriptors and the tool-to-disk offset (path task; the actor is unchanged); run "
        "names get pc_",
    )
    parser.add_argument(
        "--tolerance-curriculum",
        action="store_true",
        help="End each world's episodes beyond its own cross-track limit, tightened from "
        "3.5 to 2.5 cm after successes and loosened after failures (limit or limit4 "
        "reward); run names get tc_",
    )
    parser.add_argument(
        "--vary-objects",
        action="store_true",
        help="Give each world its own disk for the run (radius, mass, friction with floor "
        "and tool; protocol v13), which only a privileged critic is told; run names get vo_",
    )
    parser.add_argument(
        "--vary-paths",
        action="store_true",
        help="Train on paths in other directions, up to 22 cm long and with sharper bends "
        "(protocol v16; contact starts need make_contact_starts.py --vary-paths); run names "
        "get vp_",
    )
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--entropy-coef",
        type=float,
        help="PPO entropy bonus (runner default 0.005); lower it if the action std keeps growing",
    )
    parser.add_argument("--resume", type=Path, help="Checkpoint under outputs/runs/panda_pushing")
    parser.add_argument(
        "--run-tag",
        help="Lowercase tag put first in the run name (e.g. stretch), to tell training "
        "banks of the same size apart",
    )
    args = parser.parse_args()
    if args.run_tag is not None and not re.fullmatch(r"[a-z][a-z0-9]{0,15}", args.run_tag):
        parser.error("--run-tag must be 1-16 lowercase letters or digits, starting with a letter")
    if args.path_reward != "base" and args.task != "path":
        parser.error("--path-reward applies to --task path only")
    if args.contact_starts and args.task != "path":
        parser.error("--contact-starts applies to --task path only")
    if args.privileged_critic and args.task != "path":
        parser.error("--privileged-critic applies to --task path only")
    if args.tolerance_curriculum and args.path_reward not in ("limit", "limit4"):
        parser.error("--tolerance-curriculum needs --path-reward limit or limit4")
    if args.vary_objects and args.task != "path":
        parser.error("--vary-objects applies to --task path only")
    if args.vary_paths and (args.task != "path" or args.path_reward == "limit4"):
        parser.error("--vary-paths applies to --task path only, and not with limit4")
    if args.contact_starts and not 0.0 < args.contact_start_probability <= 1.0:
        parser.error("--contact-start-probability must be in (0, 1]")
    if args.tool_seeds is not None:
        if args.design or args.task != "path" or len(set(args.tool_seeds)) < 2:
            parser.error("--tool-seeds needs the path task, two or more tools and no --design")
        if args.num_envs % len(args.tool_seeds):
            parser.error("--num-envs must be a multiple of the number of tools")

    try:
        geometry_obs = geometry_mode_for_policy(args.policy, args.geometry_obs)
    except ValueError as error:
        parser.error(str(error))
    if args.point_augmentation and not args.geometry_obs:
        parser.error("--point-augmentation needs --geometry-obs")

    if args.tool_seeds is not None:
        tools = [protocol_tool(seed) for seed in args.tool_seeds]
    else:
        tools = [Tool.load(args.design) if args.design else protocol_tool(args.tool_seed)]
    try:
        check_training_tools([tool.seed for tool in tools])
    except ValueError as error:
        parser.error(str(error))
    for tool in tools:
        design_path = Path("outputs/designs") / f"{tool.digest}.json"
        if design_path.exists() and Tool.load(design_path).digest != tool.digest:
            raise ValueError(f"Saved tool design does not match its digest: {design_path}")
        if not design_path.exists():
            tool.save(design_path)
        print(f"Tool design: {design_path}")
    multi = len(tools) > 1
    if multi:
        # The tool set is identified by the digests of its (mesh-converted) tools.
        digests = [mesh_parts(t).digest for t in tools]
        set_digest = hashlib.sha256(" ".join(digests).encode()).hexdigest()
        set_path = Path("outputs/tool_sets") / f"{set_digest}.json"
        set_path.parent.mkdir(parents=True, exist_ok=True)
        set_path.write_text(
            json.dumps({"seeds": [t.seed for t in tools], "mesh_digests": digests}, indent=2) + "\n"
        )
        print(f"Tool set: {set_path}")
        tool_label, digest = f"tools{len(tools)}", set_digest
    else:
        tool_label, digest = f"tool{tools[0].seed}", tools[0].digest
    contact_starts = args.contact_starts
    if contact_starts is not None and not multi:
        if len(contact_starts) != 1:
            parser.error("Give one --contact-starts file for one tool")
        contact_starts = contact_starts[0]
    env = pushing_cfg(
        args.panda_xml,
        tools[0].seed,
        args.num_envs,
        tool=tools[0],
        task=args.task,
        path_reward=args.path_reward,
        contact_starts=contact_starts,
        contact_start_probability=args.contact_start_probability,
        tools=tools if multi else None,
        geometry_obs=geometry_obs,
        # A world whose physics diverges is reset instead of stopping the run with
        # NaN observations (seen once in 16 x 1024 multi-tool worlds, job 19).
        nan_reset=True,
        # The PointNet policies train on a new random cloud of their tool every
        # episode, so they cannot use a fixed cloud as a tool label; evaluation uses
        # the canonical cloud (pushing_cfg's default). --point-augmentation does the
        # same for the geometry MLP.
        point_augmentation=geometry_obs in POINT_CLOUD_LAYOUTS or args.point_augmentation,
        privileged_critic=args.privileged_critic,
        tolerance_curriculum=args.tolerance_curriculum,
        object_ranges=ObjectRanges() if args.vary_objects else None,
        vary_paths=args.vary_paths,
    )
    agent = runner_cfg(args.policy)
    agent.experiment_name = "panda_pushing"
    agent.max_iterations = args.iterations
    agent.seed = args.seed
    if args.entropy_coef is not None:
        if args.entropy_coef < 0:
            parser.error("--entropy-coef must be non-negative")
        agent.algorithm.entropy_coef = args.entropy_coef
    prefix = "" if args.task == "goal" else f"{args.task}_"
    if args.run_tag:
        prefix = f"{args.run_tag}_{prefix}"
    if args.path_reward != "base":
        prefix += f"{args.path_reward}_"
    if args.contact_starts:
        prefix += f"cs{args.contact_start_probability:g}_"
    if args.privileged_critic:
        prefix += "pc_"
    if args.tolerance_curriculum:
        prefix += "tc_"
    if args.vary_objects:
        prefix += "vo_"
    if args.vary_paths:
        prefix += "vp_"
    if args.geometry_obs:
        prefix += "geo_"
    if args.point_augmentation:
        prefix += "aug_"
    if args.policy != "mlp":
        prefix += f"{args.policy}_"
    # A non-default entropy goes first; --resume expects "_<digest>_seed<N>" at the end.
    entropy = "" if args.entropy_coef is None else f"ent{args.entropy_coef:g}_"
    agent.run_name = f"{prefix}{entropy}{tool_label}_{digest[:12]}_seed{args.seed}"
    agent.clip_actions = 1.0
    agent.logger = "tensorboard"
    if args.resume:
        checkpoint = args.resume.resolve()
        root = Path("outputs/runs/panda_pushing").resolve()
        if checkpoint.parent.parent != root or not checkpoint.is_file():
            parser.error("--resume must point to a checkpoint under outputs/runs/panda_pushing")
        match = re.search(r"_([0-9a-f]{12})_seed\d+$", checkpoint.parent.name)
        if match and match.group(1) != digest[:12]:
            parser.error("--resume checkpoint was trained with a different tool design")
        agent.resume = True
        agent.load_run = re.escape(checkpoint.parent.name)
        agent.load_checkpoint = re.escape(checkpoint.name)
    task_id = "Geometry-Panda-Pushing" if args.task == "goal" else "Geometry-Panda-PathPushing"
    register_mjlab_task(task_id, env, env, agent)
    launch_training(task_id, TrainConfig(env=env, agent=agent, log_root="outputs/runs"))


if __name__ == "__main__":
    main()
