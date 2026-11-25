"""Check the shared PPO runner settings."""

import pytest


@pytest.mark.parametrize("policy", ["mlp", "lstm"])
def test_runner_clips_actions_as_in_training(policy):
    pytest.importorskip("mjlab")
    from effector_geometry.policies import CLIP_ACTIONS, runner_cfg

    # Scripts that only call runner_cfg (render_rollouts.py) must run the policy
    # with the same action limit it was trained with.
    assert runner_cfg(policy).clip_actions == CLIP_ACTIONS == 1.0
