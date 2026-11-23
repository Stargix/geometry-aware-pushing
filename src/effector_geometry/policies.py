"""PPO runner settings shared by training and evaluation.

``mlp`` is the baseline policy: a feed-forward network that sees only the current
observation. ``lstm`` puts a recurrent layer (one LSTM layer, 256 units) in front
of the same network, for actor and critic alike, so the policy can use the
history of its own motions and the disk's reactions: the "blind with memory"
policy of the evaluation protocol, which must infer the tool from interaction.
Evaluation rebuilds the network from the same setting, so a checkpoint is always
loaded into the architecture it was trained with.
"""

POLICIES = ("mlp", "lstm")
LSTM_HIDDEN = 256


def runner_cfg(policy: str = "mlp"):
    """The PPO runner configuration for ``policy`` (mjlab 1.6 / RSL-RL 5 models)."""
    from mjlab.tasks.manipulation.config.yam.rl_cfg import yam_lift_cube_ppo_runner_cfg

    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; expected one of {POLICIES}")
    agent = yam_lift_cube_ppo_runner_cfg()
    if policy == "lstm":
        for model in (agent.actor, agent.critic):
            model.class_name = "RNNModel"
            model.rnn_type = "lstm"
            model.rnn_hidden_dim = LSTM_HIDDEN
            model.rnn_num_layers = 1
    return agent
