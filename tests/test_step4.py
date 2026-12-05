"""Check protocol step 4: the privileged critic and the tolerance curriculum.

The configuration tests need MuJoCo Menagerie's ``panda_nohand.xml`` (``PANDA_XML``);
the environment test also needs mjlab (both are there on UCloud).
"""

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from effector_geometry import generate

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def panda_xml():
    path = os.environ.get("PANDA_XML")
    if not path or not Path(path).is_file():
        pytest.skip("Set PANDA_XML to MuJoCo Menagerie's panda_nohand.xml")
    return Path(path)


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def step4_cfg(num_envs=4, **kwargs):
    from effector_geometry.pushing_task import pushing_cfg

    tools = [generate(seed) for seed in (15, 3)]
    args = dict(num_envs=num_envs, task="path", tools=tools, geometry_obs="pointnet64_xyz",
                point_augmentation=True, path_reward="limit")  # fmt: skip
    return pushing_cfg(panda_xml(), **(args | kwargs))


def test_privileged_critic_adds_terms_before_the_cloud_and_leaves_the_actor_alone():
    pytest.importorskip("mjlab")
    from effector_geometry.pushing_task import CRITIC_DESCRIPTORS

    plain, privileged = step4_cfg(), step4_cfg(privileged_critic=True)
    actor = list(plain.observations["actor"].terms)
    assert list(privileged.observations["actor"].terms) == actor
    assert list(plain.observations["critic"].terms) == actor
    critic = list(privileged.observations["critic"].terms)
    assert critic[: len(actor) - 1] == actor[:-1] and critic[-1] == "tool_geometry"
    assert set(critic) - set(actor) == {
        "path_tracking", "time_left", "path_ahead", "tool_descriptors", "tool_to_disk"}  # fmt: skip
    table = privileged.observations["critic"].terms["tool_descriptors"].params["table"]
    assert len(table) == 2 and all(len(row) == len(CRITIC_DESCRIPTORS) for row in table)
    assert table[0] != table[1]


def test_tolerance_curriculum_replaces_the_fixed_breach_and_needs_a_limit_reward():
    pytest.importorskip("mjlab")
    from effector_geometry.pushing_task import (
        TOLERANCE_LEVELS,
        cross_track_breach,
        cross_track_breach_curriculum,
        pushing_cfg,
    )

    assert TOLERANCE_LEVELS[0] == 0.035 and TOLERANCE_LEVELS[-1] == 0.025
    assert list(TOLERANCE_LEVELS) == sorted(TOLERANCE_LEVELS, reverse=True)
    fixed, curriculum = step4_cfg(), step4_cfg(tolerance_curriculum=True)
    assert fixed.terminations["cross_track_breach"].func is cross_track_breach
    assert fixed.commands["goal"].tolerance_levels is None
    assert curriculum.terminations["cross_track_breach"].func is cross_track_breach_curriculum
    assert curriculum.commands["goal"].tolerance_levels == TOLERANCE_LEVELS
    with pytest.raises(ValueError):
        step4_cfg(path_reward="base", tolerance_curriculum=True)
    with pytest.raises(ValueError):
        pushing_cfg(panda_xml(), num_envs=2, task="goal", privileged_critic=True)


def test_tolerance_levels_tighten_after_success_and_loosen_after_failure():
    pytest.importorskip("mjlab")
    from effector_geometry.pushing_task import TOLERANCE_LEVELS, PathCommand

    command = PathCommand.__new__(PathCommand)  # only the curriculum state
    command.curriculum = True
    command.tolerance_limits = torch.tensor(TOLERANCE_LEVELS)
    command.tolerance_level = torch.tensor([0, 2, 4, 0])
    command.tracker = SimpleNamespace(succeeded=torch.tensor([True, False, True, False]))
    command.update_tolerance_levels(torch.tensor([0, 1, 2, 3]))
    assert command.tolerance_level.tolist() == [1, 1, 4, 0]  # clamped at both ends
    assert command.breach_limit.tolist() == pytest.approx([0.0325, 0.0325, 0.025, 0.035])
    command.update_tolerance_levels(torch.tensor([1]))  # only the reset worlds move
    assert command.tolerance_level.tolist() == [1, 0, 4, 0]
    command.curriculum = False  # evaluation: fixed
    command.update_tolerance_levels(torch.tensor([0, 1, 2, 3]))
    assert command.tolerance_level.tolist() == [1, 0, 4, 0]


def test_privileged_critic_and_curriculum_run_in_the_environment():
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from effector_geometry.pushing_task import CRITIC_DESCRIPTORS, CRITIC_LOOKAHEAD

    plain = ManagerBasedRlEnv(step4_cfg(), device="cpu")
    actor_dim = plain.reset()[0]["actor"].shape[-1]
    plain.close()
    env = ManagerBasedRlEnv(
        step4_cfg(privileged_critic=True, tolerance_curriculum=True), device="cpu"
    )
    obs, _ = env.reset()
    extra = 8 + 1 + 2 * len(CRITIC_LOOKAHEAD) + len(CRITIC_DESCRIPTORS) + 4
    assert obs["actor"].shape[-1] == actor_dim
    assert obs["critic"].shape[-1] == actor_dim + extra
    cloud = 64 * 3
    assert torch.equal(obs["actor"][:, -cloud:], obs["critic"][:, -cloud:])
    for _ in range(3):
        obs, *_ = env.step(torch.zeros(4, 6))
    assert torch.isfinite(obs["critic"]).all()
    command = env.command_manager.get_term("goal")
    assert command.curriculum and command.tolerance_level.tolist() == [0, 0, 0, 0]
    # A success latched in world 1 moves it one level up when it resets.
    command.tracker.succeeded[1] = True
    env.reset(env_ids=torch.tensor([0, 1]))
    assert command.tolerance_level.tolist() == [0, 1, 0, 0]
    assert command.breach_limit[1].item() == pytest.approx(0.0325)
    env.close()


def test_analyses_keep_step4_runs_apart_from_the_baseline():
    curves = load("plot_training_curves")
    breakdown = load("failure_breakdown")
    run = "2026-12-06_stretch_path_limit_cs0.5_pc_tc_geo_lstm_pointnet64_xyz_ent0.002_tools256_a_seed1"
    assert curves.arm_of(run) == "memory_pointnet, stretched 256, critic+curriculum"
    assert curves.arm_of(run.replace("pc_tc_", "tc_")).endswith("stretched 256, curriculum")
    assert curves.arm_of(run.replace("pc_tc_", "")) == "memory_pointnet, stretched 256"
    assert breakdown.step4_variant(run.replace("pc_tc_", "pc_")) == ", critic"
    assert breakdown.step4_variant(run.replace("pc_tc_", "")) == ""
