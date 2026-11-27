"""Check the shared PPO runner settings and geometry observation modes."""

import pytest

from effector_geometry.policies import POINTNET_CLASS, geometry_mode_for_policy


def test_geometry_mode_for_policy_resolves_and_validates():
    assert geometry_mode_for_policy("mlp", False) is False
    assert geometry_mode_for_policy("lstm", False) is False
    assert geometry_mode_for_policy("mlp", True) is True
    assert geometry_mode_for_policy("pointnet", True) == "pointnet"
    with pytest.raises(ValueError, match="--geometry-obs"):
        geometry_mode_for_policy("pointnet", False)


@pytest.mark.parametrize("policy", ["mlp", "lstm", "pointnet"])
def test_runner_clips_actions_as_in_training(policy):
    pytest.importorskip("mjlab")
    from effector_geometry.policies import CLIP_ACTIONS, runner_cfg

    agent = runner_cfg(policy)
    # Scripts that only call runner_cfg (render_rollouts.py) must run the policy
    # with the same action limit it was trained with.
    assert agent.clip_actions == CLIP_ACTIONS == 1.0
    if policy == "pointnet":
        assert agent.actor.class_name == POINTNET_CLASS
        assert agent.critic.class_name == POINTNET_CLASS
