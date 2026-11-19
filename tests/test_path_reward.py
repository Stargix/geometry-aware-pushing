"""Check path-task rewards and observations against hand-built states."""

from types import SimpleNamespace

import pytest


def make_env(positions, velocities, best_progress=0.0):
    import torch

    from effector_geometry.paths import PathTracker, arc_lengths, path_points

    n = len(positions)
    params = torch.tensor([[0.5, 0.0, 0.0, 0.14, 0.0]] * n)
    points = path_points(params)
    tracker = PathTracker(n)
    tracker.best_progress[:] = best_progress
    command = SimpleNamespace(
        points=points,
        lengths=arc_lengths(points),
        tracker=tracker,
        task=SimpleNamespace(lookahead=(0.02, 0.04)),
    )
    disk = SimpleNamespace(
        root_link_pos_w=torch.tensor([[x, y, 0.015] for x, y in positions]),
        root_link_lin_vel_w=torch.tensor([[vx, vy, 0.0] for vx, vy in velocities]),
    )
    return SimpleNamespace(
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        scene={"disk": SimpleNamespace(data=disk)},
        command_manager=SimpleNamespace(get_term=lambda name: command),
    )


def test_progress_rewards_only_new_progress_near_the_path():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import path_progress

    # On the path past the best progress, behind it, and ahead but 6 cm off the path.
    env = make_env([(0.552, 0.0), (0.53, 0.0), (0.552, 0.06)], [(0, 0)] * 3, best_progress=0.05)
    assert torch.allclose(path_progress(env), torch.tensor([1.0, 0.0, 0.0]))


def test_path_velocity_and_cross_track_penalty():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import cross_track_penalty, velocity_along_path

    positions = [(0.55, 0.0), (0.55, 0.0), (0.55, 0.04), (0.55, 0.06)]
    env = make_env(positions, [(0.05, 0), (-0.05, 0), (0.05, 0), (0.05, 0)])
    # Velocity is gated off beyond 5 cm; the penalty is capped at 4.
    assert torch.allclose(velocity_along_path(env), torch.tensor([0.5, -0.5, 0.5, 0.0]))
    assert torch.allclose(cross_track_penalty(env), torch.tensor([0.0, 0.0, 2.56, 4.0]))


def test_lookahead_observation_is_flattened_and_relative():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import path_lookahead

    env = make_env([(0.55, 0.01)], [(0, 0)])
    expected = torch.tensor([[0.02, -0.01, 0.04, -0.01]])
    assert torch.allclose(path_lookahead(env), expected, atol=1e-5)


def test_limit_penalty_is_zero_below_two_cm_and_steep_beyond_the_limit():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import cross_track_breach, cross_track_limit_penalty

    positions = [(0.55, 0.01), (0.55, 0.025), (0.55, 0.03), (0.55, 0.05)]
    env = make_env(positions, [(0, 0)] * 4)
    expected = torch.tensor([0.0, 1.0, 4.0, 4.0])
    assert torch.allclose(cross_track_limit_penalty(env), expected, atol=1e-4)
    assert cross_track_breach(env).tolist() == [False, False, False, True]


def test_worst_cross_track_increase_charges_only_new_maxima_above_the_floor():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import worst_cross_track_increase

    positions = [(0.55, 0.01), (0.55, 0.02), (0.55, 0.03), (0.55, 0.02)]
    env = make_env(positions, [(0, 0)] * 4)
    env.command_manager.get_term("goal").tracker.max_cross_track[:] = torch.tensor(
        [0.0, 0.0, 0.02, 0.03]
    )
    # Increase above max(previous, 1.5 cm), per 5 mm, divided by the 0.02 s step.
    expected = torch.tensor([0.0, 0.005, 0.01, 0.0]) / 0.005 / 0.02
    assert torch.allclose(worst_cross_track_increase(env), expected, atol=1e-3)


def test_success_bonus_is_paid_once_in_return_units():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import path_success_bonus

    env = make_env([(0.64, 0.0), (0.64, 0.0)], [(0, 0)] * 2)
    env.command_manager.get_term("goal").tracker.newly_succeeded[:] = torch.tensor([True, False])
    assert torch.allclose(path_success_bonus(env) * env.step_dt, torch.tensor([1.0, 0.0]))


def test_finish_distance_counts_only_after_the_last_checkpoint():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import path_finish_distance

    # The path ends at (0.64, 0): 0, 1.25 and 3 cm short of the end, and 0 cm without checkpoints.
    env = make_env([(0.64, 0.0), (0.6275, 0.0), (0.61, 0.0), (0.64, 0.0)], [(0, 0)] * 4)
    tracker = env.command_manager.get_term("goal").tracker
    tracker.next_checkpoint[:] = torch.tensor([4, 4, 4, 3])
    expected = torch.tensor([1.0, 0.5, 0.0, 0.0])
    assert torch.allclose(path_finish_distance(env), expected, atol=1e-3)


def test_push_pose_pays_only_for_pushing_the_disk_forward_from_behind():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import push_pose

    # The path runs along +x and the disk sits on it at (0.52, 0). The tool point
    # (at the mount) is 3 cm behind the disk while it moves forward at 5 cm/s, behind
    # it while it is still, in front of it while it moves forward, and behind it
    # while it moves backward. Only the first is a push from behind.
    env = make_env([(0.52, 0.0)] * 4, [(0.05, 0.0), (0.0, 0.0), (0.05, 0.0), (-0.05, 0.0)])
    mounts = torch.tensor(
        [[0.49, 0.0, 0.015], [0.49, 0.0, 0.015], [0.55, 0.0, 0.015], [0.49, 0.0, 0.015]]
    )
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4)
    env.scene["robot"] = SimpleNamespace(
        find_sites=lambda name: ([0], [name]),
        data=SimpleNamespace(site_pos_w=mounts[:, None], site_quat_w=quats[:, None]),
    )
    behind = 1.0 - torch.tanh(torch.tensor(0.03 / 0.2))
    expected = torch.stack([0.5 * behind, torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)])
    assert torch.allclose(push_pose(env, [[0.0, 0.0, 0.0]]), expected, atol=1e-4)


def test_limit4_trains_on_gentler_bends_and_more_curves():
    pytest.importorskip("mjlab")

    from effector_geometry.paths import PathRanges, PathTaskCfg
    from effector_geometry.pushing_task import training_path_cfg

    assert training_path_cfg("base") == PathTaskCfg()
    assert training_path_cfg("limit3") == PathTaskCfg()
    cfg = training_path_cfg("limit4")
    assert cfg.ranges.offset == (0.0, 0.045)
    assert cfg.curve_probability == 0.75
    # Only the bend size and curve share change; start, heading, span and the rule do not.
    assert cfg.ranges == PathRanges(offset=(0.0, 0.045))
    assert cfg.success == PathTaskCfg().success
