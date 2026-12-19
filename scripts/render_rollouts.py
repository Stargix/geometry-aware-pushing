"""Render one evaluation path for several policies side by side, as an MP4 (and GIF).

Each ``--run LABEL=CHECKPOINT`` drives the Panda along the same frozen path
(``--scenarios``, ``--family``, ``--case``) with the same tool, evaluated as
evaluate_path.py does (``--mesh-parts`` tool, the checkpoint's policy network and
geometry observation taken from its run name: ``policy_from_run_name``, ``_geo_``). Without a
checkpoint (``LABEL=random``) the run uses random actions, to test the rendering.

A panel can have its own tool and diagnostic probe, ``LABEL=CHECKPOINT@tool=7100@probe=
object_slippery`` (the object probes, ``cloud_fixed`` and the memory probes), to show one
policy with several tools, objects or disturbed inputs. ``--columns`` arranges many panels
as a grid. With ``--eval-root`` each panel also states the checkpoint's measured success
on that tool (and probe) from the saved evaluations on the same path set.

Every second step (25 frames per second, real time) world 0 is copied into a
native MuJoCo model and rendered from a fixed camera, with the reference path
(green), its four checkpoints (larger green dots) and the disk's trail (blue)
drawn into the scene. Panels are labelled with the policy and the episode's
outcome under the success rule. One episode per policy: a single rollout shows
behaviour, not success rates (the GPU's contact simulation is not repeatable
episode by episode, and the start pose has reset noise).
"""

import argparse
import contextlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

# Headless Linux (UCloud) has no display: render with EGL. Must precede any MuJoCo import.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from effector_geometry.geometry_encoder import POINT_CLOUD_LAYOUTS  # noqa: E402
from effector_geometry.mjlab_scene import mesh_parts  # noqa: E402
from effector_geometry.paths import load_scenarios  # noqa: E402
from effector_geometry.policies import (  # noqa: E402
    geometry_mode_for_policy,
    policy_from_run_name,
    runner_cfg,
)
from effector_geometry.probes import (  # noqa: E402
    FIXED_CLOUD_TOOL,
    OBJECT_PROBES,
    memory_reset_interval,
    probe_clouds,
    probe_object,
)
from effector_geometry.protocol import protocol_tool  # noqa: E402
from effector_geometry.pushing_task import pushing_cfg, replace_tool_clouds  # noqa: E402

STEPS = 500  # the evaluation horizon (10 s)
FRAME_EVERY = 2  # 50 Hz control, 25 frames per second
GREEN, BLUE = (0.1, 0.75, 0.25, 1.0), (0.15, 0.45, 0.95, 0.9)


def font(size):
    for name in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def add_sphere(scene, position, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0, 0]),
        np.asarray(position, dtype=float),
        np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def parse_panel(item, default_tool):
    """Label, checkpoint (None: random actions), tool and probe of one ``--run``."""
    label, _, target = item.partition("=")
    target, *options = target.split("@")
    tool, probe = default_tool, None
    for option in options:
        key, _, value = option.partition("=")
        if key == "tool":
            tool = int(value)
        elif key == "probe" and (
            value in (*OBJECT_PROBES, "cloud_fixed") or memory_reset_interval(value) is not None
        ):
            probe = value
        else:
            raise ValueError(f"Unknown panel option {option!r} in {item!r}")
    if tool is None:
        raise ValueError(f"{item!r} needs @tool=SEED or --tool-seed")
    return label, None if target in ("", "random") else Path(target), tool, probe


def measured_success(root, checkpoint, tool, probe, scenarios):
    """Success of the saved evaluation of this checkpoint, tool and probe, or None."""
    name = f"{checkpoint.parent.name}_{checkpoint.stem}_tool{tool}_{scenarios.stem}"
    name += f"_probe-{probe}" if probe else ""
    # A normal evaluation's folder goes on with its time stamp, a probe's with "_probe-".
    found = sorted(root.glob(f"{name}_2*/results.json"))
    if not found:
        return None
    families = json.loads(found[-1].read_text())["families"].values()
    success = [s for f in families for s in f["success"]]
    return sum(success) / len(success), len(success)


def rollout(args, checkpoint, params, tool, probe, states=None, render=True):
    """Run one episode and return its frames and outcome.

    ``states`` (a ``scene_export.SceneRecorder``) also receives the model and, at every video
    frame, the same state the frame is drawn from, for the demo's rotatable 3D view. With
    ``render=False`` no frame is drawn (the list is empty): frames are drawn from a copy of
    the simulation's state, so the episode is the same either way.
    """
    name = checkpoint.parent.name if checkpoint else ""
    geometry = "_geo_" in name
    policy_kind = policy_from_run_name(name)
    cfg = pushing_cfg(
        args.panda_xml,
        tool,
        1,
        task="path",
        scenarios=[params],
        geometry_obs=geometry_mode_for_policy(policy_kind, geometry),
        mesh_tools=True,
        pushed_object=probe_object(probe),
    )
    cfg.seed = args.seed
    if probe == "cloud_fixed":
        mode = geometry_mode_for_policy(policy_kind, geometry)
        count, channels = POINT_CLOUD_LAYOUTS[mode]
        shown, wrong = (mesh_parts(protocol_tool(t)) for t in (tool, FIXED_CLOUD_TOOL))
        replace_tool_clouds(cfg, probe_clouds(probe, shown, 1, count, channels, wrong))
    cfg.episode_length_s = 11.0  # longer than STEPS: no reset during the episode
    raw = ManagerBasedRlEnv(cfg, device=args.device)
    agent = runner_cfg(policy_kind)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    if checkpoint:
        runner = MjlabOnPolicyRunner(env, asdict(agent), device=args.device)
        runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        actor = getattr(runner.alg, "_raw_actor", None) or runner.alg.actor
    else:
        generator = torch.Generator(device="cpu").manual_seed(args.seed)

        def policy(obs):
            del obs
            return (torch.rand(1, 6, generator=generator) * 2 - 1).to(args.device)

    model = raw.sim.mj_model
    data = mujoco.MjData(model)
    command = raw.command_manager.get_term("goal")
    origin = raw.scene.env_origins[0].cpu().numpy()
    path = command.points[0].cpu().numpy()  # world frame, (N, 2)
    marks = [path[min(len(path) - 1, round(f * (len(path) - 1)))] for f in (0.25, 0.5, 0.75, 1.0)]
    disk = raw.scene["disk"].data
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    centre = path.mean(axis=0)
    # Between the path and the robot, a little above the table: arm, tool and path in view.
    toward_base = (origin[:2] - centre) / max(np.linalg.norm(origin[:2] - centre), 1e-6)
    camera.lookat[:] = [*(centre + 0.08 * toward_base), origin[2] + 0.12]
    camera.distance, camera.azimuth, camera.elevation = (
        args.distance,
        args.azimuth,
        args.elevation,
    )
    model.mat_reflectance[:] = 0.0  # no floor reflections: clearer images
    if states is not None:
        states.start(model)

    interval = memory_reset_interval(probe)
    if interval is not None and not checkpoint:
        raise ValueError(f"{probe} needs a checkpoint")
    frames, trail = [], []
    observations = env.get_observations()
    size = dict(width=args.width, height=args.height)
    drawing = mujoco.Renderer(model, **size) if render else contextlib.nullcontext()
    with drawing as renderer, torch.inference_mode():
        for step in range(args.steps):
            if interval is not None and step % interval == 0:
                actor.reset()
            observations, _, _, _ = env.step(policy(observations))
            if step % 10 == 0:
                trail.append(disk.root_link_pos_w[0, :2].cpu().numpy().copy())
            if step % FRAME_EVERY:
                continue
            data.qpos[:] = raw.sim.data.qpos[0].cpu().numpy()
            data.qvel[:] = 0.0
            if model.nmocap:
                data.mocap_pos[:] = raw.sim.data.mocap_pos[0].cpu().numpy()
                data.mocap_quat[:] = raw.sim.data.mocap_quat[0].cpu().numpy()
            mujoco.mj_forward(model, data)
            if states is not None:
                states.add(data, len(trail))
            if not render:
                continue
            renderer.update_scene(data, camera=camera)
            z = origin[2] + 0.002
            for point in path[::2]:
                add_sphere(renderer.scene, [*point, z], 0.003, GREEN)
            for point in marks:
                add_sphere(renderer.scene, [*point, z], 0.008, GREEN)
            for point in trail:
                add_sphere(renderer.scene, [*point, z + 0.001], 0.004, BLUE)
            frames.append(renderer.render().copy())
    if states is not None:
        states.finish(path, marks, trail, origin[2] + 0.002)
    reason = command.tracker.failure_reason()[0]
    outcome = "success" if reason == "success" else f"failure: {reason}"
    raw.close()
    return frames, outcome


def grid(panels, columns):
    """One frame of every panel, arranged in rows of ``columns`` (padded with white)."""
    rows = []
    for start in range(0, len(panels), columns):
        row = list(panels[start : start + columns])
        row += [np.full_like(panels[0], 255)] * (columns - len(row))
        rows.append(np.concatenate(row, axis=1))
    return np.concatenate(rows, axis=0)


def label_frames(frames, title, outcome, measured=None):
    big, small = font(20), font(15)
    out = []
    for frame in frames:
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, image.width, 74 if measured else 54], fill=(0, 0, 0))
        draw.text((10, 4), title, fill=(255, 255, 255), font=big)
        colour = (120, 230, 140) if outcome == "success" else (255, 150, 130)
        draw.text((10, 31), f"this episode: {outcome}", fill=colour, font=small)
        if measured:
            text = f"measured success: {100 * measured[0]:.0f} % of {measured[1]} episodes"
            draw.text((10, 51), text, fill=(210, 210, 210), font=small)
        out.append(np.asarray(image))
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--panda-xml", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--family", choices=("straight", "curve"), default="curve")
    parser.add_argument("--case", type=int, default=0, help="Path index within the family")
    parser.add_argument("--tool-seed", type=int, help="Tool of panels without @tool=SEED")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LABEL=CHECKPOINT[@tool=SEED][@probe=NAME]",
        help="A panel: label and checkpoint (or 'random'); repeat per panel",
    )
    parser.add_argument("--columns", type=int, help="Panels per row (default: all in one row)")
    parser.add_argument(
        "--eval-root", type=Path, help="Saved evaluations (outputs/eval), to state success rates"
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=400)
    parser.add_argument("--distance", type=float, default=0.9)
    parser.add_argument("--azimuth", type=float, default=230.0)
    parser.add_argument("--elevation", type=float, default=-28.0)
    parser.add_argument(
        "--steps", type=int, default=STEPS, help="Control steps (shorter only for testing the view)"
    )
    parser.add_argument("--gif", action="store_true", help="Also write a GIF (half size)")
    parser.add_argument("--out", type=Path, required=True, help="MP4 file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Refusing to overwrite: {args.out}")
    params = load_scenarios(args.scenarios)["families"][args.family][args.case]

    panels = []
    for item in args.run:
        try:
            label, checkpoint, tool, probe = parse_panel(item, args.tool_seed)
        except ValueError as error:
            parser.error(str(error))
        frames, outcome = rollout(args, checkpoint, params, tool, probe)
        measured = None
        if args.eval_root and checkpoint:
            measured = measured_success(args.eval_root, checkpoint, tool, probe, args.scenarios)
        title = f"{label} | tool {tool}"
        panels.append(label_frames(frames, title, outcome, measured))
        print(f"{title}{f' | {probe}' if probe else ''}: {outcome}, measured {measured}")
    video = [grid(frames, args.columns or len(panels)) for frames in zip(*panels)]

    import imageio.v2 as imageio

    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, video, fps=50 // FRAME_EVERY, quality=8, macro_block_size=1)
    print(f"Video written to {args.out} ({len(video)} frames)")
    if args.gif:
        gif = args.out.with_suffix(".gif")
        small = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for f in video[::2]]
        small[0].save(gif, save_all=True, append_images=small[1:], duration=80, loop=0)
        print(f"GIF written to {gif}")


if __name__ == "__main__":
    main()
