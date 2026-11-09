"""Check that pushing rewards favour a stationary disk at the goal."""

from types import SimpleNamespace

import pytest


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
