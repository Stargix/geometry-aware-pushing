"""PPO runner settings shared by training and evaluation.

``mlp`` is the baseline policy: a feed-forward network that sees only the current
observation. ``lstm`` puts a recurrent layer (one LSTM layer, 256 units) in front
of the same network, for actor and critic alike, so the policy can use the
history of its own motions and the disk's reactions: the "blind with memory"
policy of the evaluation protocol, which must infer the tool from interaction.
``pointnet`` uses ``PointNetModel`` (per-point MLP + symmetric max pooling over
the trailing ``128 x 6`` mount-frame surface points and unit normals) before the
actor and critic MLPs, so shape features are invariant to point ordering.
Evaluation rebuilds the network from the same setting, so a checkpoint is always
loaded into the architecture it was trained with.
"""

POLICIES = ("mlp", "lstm", "pointnet")
LSTM_HIDDEN = 256
POINTNET_CLASS = "effector_geometry.geometry_encoder:PointNetModel"
CLIP_ACTIONS = 1.0  # action limit in training and evaluation


def geometry_mode_for_policy(policy: str, geometry_obs: bool) -> bool | str:
    """Resolve the ``pushing_cfg`` geometry observation mode for ``policy``."""
    if policy == "pointnet" and not geometry_obs:
        raise ValueError("--policy pointnet requires --geometry-obs")
    if not geometry_obs:
        return False
    return "pointnet" if policy == "pointnet" else True


def runner_cfg(policy: str = "mlp"):
    """The PPO runner configuration for ``policy`` (mjlab 1.6 / RSL-RL 5 models)."""
    from mjlab.tasks.manipulation.config.yam.rl_cfg import yam_lift_cube_ppo_runner_cfg

    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {POLICIES}")
    agent = yam_lift_cube_ppo_runner_cfg()
    # Every policy is trained with actions clipped to [-1, 1]. Running one without
    # the clip (mjlab's default) passes its raw outputs to the arm, which then
    # moves far more than in training; rollouts would not match the evaluation.
    agent.clip_actions = CLIP_ACTIONS
    if policy == "lstm":
        for model in (agent.actor, agent.critic):
            model.class_name = "RNNModel"
            model.rnn_type = "lstm"
            model.rnn_hidden_dim = LSTM_HIDDEN
            model.rnn_num_layers = 1
    elif policy == "pointnet":
        for model in (agent.actor, agent.critic):
            model.class_name = POINTNET_CLASS
    return agent
