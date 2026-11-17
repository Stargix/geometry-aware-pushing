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
