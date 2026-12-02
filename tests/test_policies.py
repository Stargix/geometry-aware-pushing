"""Check the shared PPO/RMA runner settings and geometry observation modes."""

import pytest

from effector_geometry.policies import (
    POINT_CLOUD_MODES,
    POINTNET_CLASS,
    POINTNET_POLICIES,
    RMA_LSTM_CLASS,
    RMA_TCN_CLASS,
    geometry_mode_for_policy,
    policy_from_run_name,
)


def test_geometry_mode_for_policy_resolves_and_prevents_rma_leakage():
    assert geometry_mode_for_policy("mlp", False) is False
    assert geometry_mode_for_policy("lstm", False) is False
    assert geometry_mode_for_policy("rma", False) is False
    assert geometry_mode_for_policy("rma_tcn", False) is False
    assert geometry_mode_for_policy("mlp", True) is True
    for policy in POINTNET_POLICIES:
        # Each PointNet policy observes its own cloud layout (the memory variant
        # observes pointnet64_xyz's).
        assert geometry_mode_for_policy(policy, True) == POINT_CLOUD_MODES.get(policy, policy)
        with pytest.raises(ValueError, match="--geometry-obs"):
            geometry_mode_for_policy(policy, False)
    with pytest.raises(ValueError, match="must not receive --geometry-obs"):
        geometry_mode_for_policy("rma", True)
    with pytest.raises(ValueError, match="must not receive --geometry-obs"):
        geometry_mode_for_policy("rma_tcn", True)


@pytest.mark.parametrize(
    "policy",
    [
        "mlp",
        "lstm",
        "pointnet",
        "pointnet64",
        "pointnet64_xyz",
        "lstm_pointnet64_xyz",
        "rma",
        "rma_tcn",
    ],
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

    if policy in ("lstm", "lstm_pointnet64_xyz"):
        # The memory variant keeps memory's LSTM exactly.
        assert (agent.actor.rnn_type, agent.actor.rnn_hidden_dim) == ("lstm", 256)
        assert agent.actor.rnn_num_layers == agent.critic.rnn_num_layers == 1


@pytest.mark.parametrize(
    ("run", "policy"),
    [
        ("2026_path_limit_cs0.5_ent0.002_tools16_abc_seed1", "mlp"),
        ("2026_path_limit_cs0.5_geo_aug_ent0.002_tools16_abc_seed1", "mlp"),
        ("2026_path_limit_cs0.5_lstm_ent0.002_tools16_abc_seed1", "lstm"),
        ("2026_path_limit_cs0.5_geo_pointnet_ent0.002_tools16_abc_seed1", "pointnet"),
        ("2026_path_limit_cs0.5_geo_pointnet64_ent0.002_tools16_abc_seed1", "pointnet64"),
        ("2026_path_limit_cs0.5_geo_pointnet64_xyz_ent0.002_tools16_abc_seed1", "pointnet64_xyz"),
        (
            "2026_path_limit_cs0.5_geo_lstm_pointnet64_xyz_ent0.002_tools16_abc_seed1",
            "lstm_pointnet64_xyz",
        ),
        ("2026_path_limit_cs0.5_rma_tools16_abc_seed1", "rma"),
        ("2026_path_limit_cs0.5_rma_tcn_tools16_abc_seed1", "rma_tcn"),
        ("2026_path_limit_cs0.5_rma_pointnet64_xyz_tools16_abc_seed1", "rma"),
        ("2026_path_limit_cs0.5_rma_tcn_pointnet64_xyz_tools16_abc_seed1", "rma_tcn"),
    ],
)
def test_policy_from_run_name(run, policy):
    assert policy_from_run_name(run) == policy
