"""Check the multi-tool pieces: mesh conversion, start postures and the batched task.

The posture and task tests need MuJoCo Menagerie's ``panda_nohand.xml``; set
``PANDA_XML`` to its path (``run.sh`` does). The task test also needs mjlab.
"""

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

from effector_geometry import generate
from effector_geometry.mjlab_scene import mesh_parts, start_posture, validate_start
from effector_geometry.panda import PUSHING_START_JOINTS, panda_model


def panda_xml():
    path = os.environ.get("PANDA_XML")
    if not path or not Path(path).is_file():
        pytest.skip("Set PANDA_XML to MuJoCo Menagerie's panda_nohand.xml")
    return Path(path)


def tool_mass(panda, tool):
    model = panda_model(panda, tool)
    return model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tool")]


def test_mesh_parts_converts_all_parts_but_the_mount():
    tool = generate(15)  # cylinder mount, mesh support, sphere head
    converted = mesh_parts(tool)
    assert [p.kind for p in tool.parts] == ["cylinder", "mesh", "sphere"]
    assert [p.kind for p in converted.parts] == ["cylinder", "mesh", "mesh"]
    assert converted.parts[:2] == tool.parts[:2]
    head = converted.parts[2]
    assert head.pos == tool.parts[2].pos and len(head.vertices) == 642
    assert converted.digest != tool.digest
    assert mesh_parts(converted) == converted


def test_start_posture_keeps_fitting_tools_and_raises_the_others():
    panda = panda_xml()
    assert start_posture(panda, generate(15)) == PUSHING_START_JOINTS
    tool = generate(1)  # intersects the floor at the standard posture
    with pytest.raises(ValueError):
        validate_start(panda, tool, PUSHING_START_JOINTS)
    posture = start_posture(panda, tool)
    assert posture != PUSHING_START_JOINTS
    validate_start(panda, tool, posture)


def test_shared_start_posture_raises_every_tool_by_the_largest_lift():
    from effector_geometry.mjlab_scene import required_lift, shared_start_posture

    panda = panda_xml()
    tools = [mesh_parts(generate(s)) for s in (15, 1, 3)]
    lifts = [required_lift(panda, t) for t in tools]
    assert lifts[1] > 0  # tool 1 intersects the floor at the standard posture
    posture, lift = shared_start_posture(panda, tools)
    assert lift == pytest.approx(max(lifts))
    for t in tools:
        validate_start(panda, t, posture)  # every tool clears floor and disk
    # The posture with the largest lift is the tool's own raised posture.
    assert posture == pytest.approx(start_posture(panda, tools[int(np.argmax(lifts))]), abs=1e-3)
    # Tools that need no lift keep the standard posture.
    if lifts[0] == 0:
        assert shared_start_posture(panda, [tools[0]]) == (PUSHING_START_JOINTS, 0.0)


def test_offset_posture_moves_the_mount_and_keeps_its_orientation():
    from effector_geometry.mjlab_scene import _standard_mount, offset_posture, raised_posture

    panda = panda_xml()
    tool = mesh_parts(generate(15))
    model, data, addresses, site, position, orientation = _standard_mount(panda, tool)
    names = list(PUSHING_START_JOINTS)
    for offset in ((0.0, 0.0, 0.09), (-0.09, 0.0, 0.0)):
        posture = offset_posture(panda, tool, offset)
        data.qpos[addresses] = [posture[n] for n in names]
        mujoco.mj_kinematics(model, data)
        assert data.site_xpos[site] == pytest.approx(position + np.array(offset), abs=1e-3)
        assert data.site_xmat[site].reshape(3, 3) == pytest.approx(orientation, abs=1e-2)
    assert offset_posture(panda, tool, (0.0, 0.0, 0.0)) == PUSHING_START_JOINTS
    assert raised_posture(panda, tool, 0.05) == offset_posture(panda, tool, (0.0, 0.0, 0.05))


def test_offset_eval_tools_are_the_test_tools_that_start_in_the_standard_posture():
    from effector_geometry.mjlab_scene import offset_posture
    from effector_geometry.probes import OFFSET_PROBES, start_offset
    from effector_geometry.protocol import OFFSET_EVAL_TOOLS, POSTURE_EVAL_TOOLS, protocol_tool

    panda = panda_xml()
    standard = []
    for seed in POSTURE_EVAL_TOOLS:
        try:
            validate_start(panda, mesh_parts(protocol_tool(seed)), PUSHING_START_JOINTS)
            standard.append(seed)
        except ValueError:
            pass
    assert tuple(standard) == OFFSET_EVAL_TOOLS
    # The largest offsets reach a valid start (clear of floor and disk) for every one.
    largest = [p for p in OFFSET_PROBES if p.endswith("9")]
    for seed in OFFSET_EVAL_TOOLS:
        for probe in largest:
            offset_posture(panda, mesh_parts(protocol_tool(seed)), start_offset(probe))


def test_multi_tool_task_gives_each_world_its_own_tool():
    pytest.importorskip("mjlab")
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.pushing_task import pushing_cfg, tool_geometry, tool_index

    panda = panda_xml()
    tools = [generate(seed) for seed in (15, 3, 1)]
    cfg = pushing_cfg(panda, num_envs=6, task="path", tools=tools, geometry_obs=True)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    assert tool_index(env).tolist() == [0, 0, 1, 1, 2, 2]
    # Mass of the tool body in each world matches a native compile of that tool.
    body = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/tool")
    masses = env.sim.model.body_mass.numpy()[:, body]
    for world, tool in zip((0, 2, 4), tools):
        assert masses[world] == pytest.approx(tool_mass(panda, mesh_parts(tool)), rel=1e-4)
    # Each world starts from its tool's posture and observes its tool's shape.
    joints = env.scene["robot"].data.joint_pos
    expected = start_posture(panda, mesh_parts(tools[2]))
    assert joints[4, 1].item() == pytest.approx(expected["joint2"], abs=1e-4)
    terms = cfg.observations["actor"].terms
    geometry = tool_geometry(env, terms["tool_geometry"].params["points"])
    assert torch.equal(geometry[0], geometry[1]) and not torch.equal(geometry[0], geometry[2])
    env.step(torch.zeros(6, 6))
    env.close()


def test_pointnet_cloud_is_redrawn_per_episode_and_shared_by_actor_and_critic():
    pytest.importorskip("mjlab")
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.geometry_encoder import (
        AUGMENT_BANK_POINTS,
        AUGMENT_NOISE_STD,
        tool_point_cloud_features,
    )
    from effector_geometry.pushing_task import pushing_cfg

    tools = [generate(seed) for seed in (15, 3)]
    cfg = pushing_cfg(panda_xml(), num_envs=4, task="path", tools=tools,
                      geometry_obs="pointnet", point_augmentation=True)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    obs, _ = env.reset()
    size = 128 * 6
    assert torch.equal(obs["actor"][:, -size:], obs["critic"][:, -size:])
    cloud = obs["actor"][:, -size:].reshape(4, 128, 6)
    assert not torch.equal(cloud[0], cloud[1])  # same tool, different draws
    for world, tool in zip((0, 2), tools):
        # Multi-tool tasks sample the converted tools, as simulated (mesh_parts).
        bank = tool_point_cloud_features(mesh_parts(tool), count=AUGMENT_BANK_POINTS)
        bank = torch.as_tensor(bank)
        # Each point is one of the world's own tool's surface samples plus the noise;
        # its normal is that sample's normal, unchanged.
        exact = "donot_use_mm_for_euclid_dist"
        nearest = torch.cdist(cloud[world, :, 3:], bank[:, 3:], compute_mode=exact).amin(dim=1)
        assert nearest.max() < 1e-6
        offset = torch.cdist(cloud[world, :, :3], bank[:, :3], compute_mode=exact).amin(dim=1)
        assert offset.max() < 6 * AUGMENT_NOISE_STD and offset.mean() > 0
    # A reset of world 0 draws a new cloud for world 0 only.
    env.observation_manager.reset(torch.tensor([0]))
    after = env.observation_manager.compute()["actor"][:, -size:].reshape(4, 128, 6)
    assert not torch.equal(after[0], cloud[0]) and torch.equal(after[1:], cloud[1:])
    env.close()
    with pytest.raises(ValueError):  # nothing to resample without a geometry observation
        pushing_cfg(panda_xml(), num_envs=2, task="path", geometry_obs=False,
                    point_augmentation=True)


@pytest.mark.parametrize("mode", ["pointnet64", "pointnet64_xyz", True])
def test_ablation_clouds_have_their_layout_in_training_and_evaluation(mode):
    pytest.importorskip("mjlab")
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.geometry_encoder import POINT_CLOUD_LAYOUTS
    from effector_geometry.pushing_task import pushing_cfg

    points, channels = POINT_CLOUD_LAYOUTS.get(mode, (64, 3))
    size = points * channels
    # PointNet clouds are the trailing block; the geometry MLP's points come
    # before the 8 path-lookahead entries.
    end = None if mode in POINT_CLOUD_LAYOUTS else -8
    tools = [generate(seed) for seed in (15, 3)]
    clouds = {}
    for augment in (True, False):
        cfg = pushing_cfg(panda_xml(), num_envs=4, task="path", tools=tools,
                          geometry_obs=mode, point_augmentation=augment)
        env = ManagerBasedRlEnv(cfg, device="cpu")
        obs, _ = env.reset()
        assert obs["actor"].shape[1] == 44 + size  # blind path observation + cloud
        start = -size + (end or 0)
        clouds[augment] = obs["actor"][:, start:end].reshape(4, points, channels)
        env.close()
    trained, fixed = clouds[True], clouds[False]
    assert torch.equal(fixed[0], fixed[1])  # one canonical cloud per tool
    assert not torch.equal(fixed[0], fixed[2])
    assert not torch.equal(trained[0], trained[1])  # a new draw per episode
    if channels == 6:
        assert torch.allclose(trained[..., 3:].norm(dim=-1), torch.ones(4, points), atol=1e-5)
    if mode is True:
        # The geometry MLP sees its points sorted by height, resampled or not.
        for cloud in (trained, fixed):
            assert (cloud[..., 2].diff(dim=1) >= 0).all()


def test_probe_clouds_replace_the_observed_cloud_in_place():
    pytest.importorskip("mjlab")
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.probes import probe_clouds
    from effector_geometry.pushing_task import pushing_cfg, replace_tool_clouds

    # As evaluate_path.py does for a multi-tool checkpoint: one tool, mesh parts.
    cfg = pushing_cfg(panda_xml(), num_envs=4, task="path", tool=generate(15),
                      geometry_obs="pointnet64_xyz", mesh_tools=True)
    order = {name: list(group.terms) for name, group in cfg.observations.items()}
    clouds = probe_clouds("cloud_pose", mesh_parts(generate(15)), 4, 64, 3)
    replace_tool_clouds(cfg, clouds)
    assert {name: list(group.terms) for name, group in cfg.observations.items()} == order
    env = ManagerBasedRlEnv(cfg, device="cpu")
    obs, _ = env.reset()
    size = 64 * 3
    assert obs["actor"].shape[1] == 44 + size
    # The probe's clouds are the trailing block, world by world, for actor and critic.
    assert torch.allclose(obs["actor"][:, -size:], torch.as_tensor(clouds).reshape(4, -1))
    assert torch.equal(obs["actor"][:, -size:], obs["critic"][:, -size:])
    env.close()
    with pytest.raises(ValueError):
        replace_tool_clouds(cfg, clouds[:2])  # one cloud per world


def test_nan_reset_resets_a_diverged_world():
    pytest.importorskip("mjlab")
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.pushing_task import pushing_cfg

    cfg = pushing_cfg(panda_xml(), num_envs=3, task="path", nan_reset=True)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    env.step(torch.zeros(3, 6))
    env.sim.data.qvel[1] = float("nan")  # world 1 diverges
    obs, _, terminated, _, _ = env.step(torch.zeros(3, 6))
    assert terminated.tolist() == [False, True, False]
    assert all(torch.isfinite(group).all() for group in obs.values())
    assert torch.isfinite(env.sim.data.qvel).all()
    env.close()


def test_every_world_matches_its_tools_native_compile():
    """Mass, centre of mass, inertia and collision geoms per world (issue #4).

    Tool 104 (a scoop of 88 mirrored pieces) checks that mesh frames with
    differently signed principal axes still compare equal.
    """
    pytest.importorskip("mjlab")
    import importlib.util

    import torch  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.pushing_task import pushing_cfg, tool_index

    script = Path(__file__).resolve().parents[1] / "scripts" / "check_tool_variants.py"
    spec = importlib.util.spec_from_file_location("check_tool_variants", script)
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)

    panda = panda_xml()
    tools = [generate(seed) for seed in (15, 104)]
    env = ManagerBasedRlEnv(pushing_cfg(panda, num_envs=2, task="path", tools=tools), device="cpu")
    env.reset()
    mj = env.sim.mj_model
    body = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, "robot/tool")
    geoms = check.collision_geoms(mj, body)
    for world, k in enumerate(tool_index(env).tolist()):
        got = check.world_tool(env, world, body, geoms)
        expected = check.native_tool(panda, mesh_parts(tools[k]))
        other = check.native_tool(panda, mesh_parts(tools[1 - k]))
        assert check.close(got["mass"], expected["mass"])
        assert check.close(got["ipos"], expected["ipos"])
        assert check.close(np.sort(got["inertia"]), np.sort(expected["inertia"]))
        assert check.close(got["geoms"], expected["geoms"])
        assert not check.close(got["geoms"], other["geoms"])
    env.close()
