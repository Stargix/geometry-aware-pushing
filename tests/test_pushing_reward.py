"""Check that pushing rewards favour a stationary disk at the goal."""

from types import SimpleNamespace

import pytest


def test_orientation_limit_handles_large_small_and_antipodal_rotations():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import limit_orientation

    reference = torch.tensor([[1.0, 0, 0, 0]]).expand(3, -1)
    desired = torch.tensor([[0.0, 1, 0, 0], [0.99500417, 0.09983342, 0, 0], [-1.0, 0, 0, 0]])
    result = limit_orientation(reference, desired, 0.35)
    assert torch.isfinite(result).all()
    assert torch.allclose(result.norm(dim=-1), torch.ones(3), atol=1e-6)
    angles = 2 * torch.acos((result * reference).sum(-1).abs().clamp(0, 1))
    assert torch.allclose(angles, torch.tensor([0.35, 0.2, 0.0]), atol=1e-5)


def test_goal_velocity_distinguishes_toward_and_away():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import velocity_toward_goal

    disk = SimpleNamespace(
        root_link_pos_w=torch.zeros(3, 3),
        root_link_lin_vel_w=torch.tensor([[0.05, 0, 0], [-0.05, 0, 0], [0, 0.05, 0]]),
    )
    goal = SimpleNamespace(target_pos=torch.tensor([[1.0, 0, 0]]).expand(3, -1))
    env = SimpleNamespace(
        scene={"disk": SimpleNamespace(data=disk)},
        command_manager=SimpleNamespace(get_term=lambda name: goal),
    )
    assert torch.allclose(velocity_toward_goal(env), torch.tensor([0.5, -0.5, 0.0]))


def test_success_requires_a_stationary_upright_disk():
    pytest.importorskip("mjlab")
    import torch

    from effector_geometry.pushing_task import goal_proximity, stable_at_goal

    disk = SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.015], [0.0, 0.0, 0.015]]),
        root_link_lin_vel_w=torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
    )
    scene = {"disk": SimpleNamespace(data=disk)}

    class Scene(dict):
        env_origins = torch.zeros(2, 3)

    command = SimpleNamespace(target_pos=disk.root_link_pos_w.clone())
    manager = SimpleNamespace(get_term=lambda name: command)
    env = SimpleNamespace(scene=Scene(scene), command_manager=manager)
    assert stable_at_goal(env).tolist() == [True, False]
    reward = goal_proximity(env)
    assert reward[0] > reward[1]
