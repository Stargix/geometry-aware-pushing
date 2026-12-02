"""PPO and RMA runner settings shared by training and evaluation.

- ``mlp``: feed-forward network seeing only the current observation;
- ``lstm``: recurrent network (1-layer 256-unit LSTM) inferring the tool from
  interaction history via end-to-end RL (``memory``);
- ``pointnet``: ``PointNetModel`` encoding trailing ``128 x 6`` mount-frame
  surface points + normals into a ``64``-D shape embedding (Phase-1 teacher);
- ``rma``: ``RMALSTMModel`` Phase-2 student (1-layer 256-unit LSTM matching
  ``memory``) predicting the teacher's ``64``-D embedding from state history;
- ``rma_tcn``: ``RMATCNModel`` Phase-2 student using a 50-step (1.0 s) 1D-TCN
  history window as in Kumar et al. (RSS 2021).
"""

RMA_POLICIES = ("rma", "rma_tcn")
POLICIES = ("mlp", "lstm", "pointnet", *RMA_POLICIES)
LSTM_HIDDEN = 256
POINTNET_CLASS = "effector_geometry.geometry_encoder:PointNetModel"
RMA_LSTM_CLASS = "effector_geometry.rma:RMALSTMModel"
RMA_TCN_CLASS = "effector_geometry.rma:RMATCNModel"
CLIP_ACTIONS = 1.0  # action limit in training and evaluation


def geometry_mode_for_policy(policy: str, geometry_obs: bool) -> bool | str:
    """Resolve the ``pushing_cfg`` geometry observation mode for ``policy``."""
    if policy == "pointnet" and not geometry_obs:
        raise ValueError("--policy pointnet requires --geometry-obs")
    if policy in RMA_POLICIES and geometry_obs:
        raise ValueError(
            f"--policy {policy} adapts from state history and must not receive --geometry-obs"
        )
    if not geometry_obs:
        return False
    return "pointnet" if policy == "pointnet" else True


def runner_cfg(policy: str = "mlp"):
    """The PPO/evaluation runner configuration for ``policy`` (mjlab 1.6 / RSL-RL 5)."""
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
    elif policy == "rma":
        for model in (agent.actor, agent.critic):
            model.class_name = RMA_LSTM_CLASS
    elif policy == "rma_tcn":
        for model in (agent.actor, agent.critic):
            model.class_name = RMA_TCN_CLASS
    return agent
