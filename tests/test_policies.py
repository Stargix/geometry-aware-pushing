"""Check the shared PPO/RMA runner settings and geometry observation modes."""

import pytest

from effector_geometry.policies import (
    POINTNET_CLASS,
    POINTNET_POLICIES,
    RMA_LSTM_CLASS,
    RMA_TCN_CLASS,
    geometry_mode_for_policy,
)


def test_geometry_mode_for_policy_resolves_and_prevents_rma_leakage():
    assert geometry_mode_for_policy("mlp", False) is False
    assert geometry_mode_for_policy("lstm", False) is False
    assert geometry_mode_for_policy("rma", False) is False
    assert geometry_mode_for_policy("rma_tcn", False) is False
    assert geometry_mode_for_policy("mlp", True) is True
    for policy in POINTNET_POLICIES:
        # Each PointNet policy observes its own cloud layout.
        assert geometry_mode_for_policy(policy, True) == policy
        with pytest.raises(ValueError, match="--geometry-obs"):
            geometry_mode_for_policy(policy, False)
    with pytest.raises(ValueError, match="must not receive --geometry-obs"):
        geometry_mode_for_policy("rma", True)
    with pytest.raises(ValueError, match="must not receive --geometry-obs"):
        geometry_mode_for_policy("rma_tcn", True)


@pytest.mark.parametrize(
    "policy", ["mlp", "lstm", "pointnet", "pointnet64", "pointnet64_xyz", "rma", "rma_tcn"]
)
def test_runner_clips_actions_as_in_training(policy):
    pytest.importorskip("mjlab")
    from effector_geometry.policies import CLIP_ACTIONS, runner_cfg

    agent = runner_cfg(policy)
    assert agent.clip_actions == CLIP_ACTIONS == 1.0
    expected = {
        **POINTNET_POLICIES,
        "pointnet": POINTNET_CLASS,
        "rma": RMA_LSTM_CLASS,
        "rma_tcn": RMA_TCN_CLASS,
    }
    if policy in expected:
        assert agent.actor.class_name == expected[policy]
        assert agent.critic.class_name == expected[policy]
