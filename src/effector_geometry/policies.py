"""PPO and RMA runner settings shared by training and evaluation.

- ``mlp``: feed-forward network seeing only the current observation;
- ``lstm``: recurrent network (1-layer 256-unit LSTM) inferring the tool from
  interaction history via end-to-end RL (``memory``);
- ``pointnet``: ``PointNetModel`` encoding trailing ``128 x 6`` mount-frame
  surface points + normals into a ``64``-D shape embedding (Phase-1 teacher);
- ``pointnet64`` and ``pointnet64_xyz``: the same encoder on 64 points with and
  without normals, ablations that separate the encoder from the point count and
  the normals (``POINT_CLOUD_LAYOUTS``);
- ``lstm_pointnet64_xyz``: ``PointNetLSTMModel``, the ``memory`` LSTM reading the
  state and the ``pointnet64_xyz`` shape embedding (told the shape, and able to
  infer from the interaction what the shape does not reveal);
- ``rma``: ``RMALSTMModel`` Phase-2 student (1-layer 256-unit LSTM matching
  ``memory``) predicting the teacher's ``64``-D embedding from state history; the
  teacher is any feed-forward PointNet policy (``RMA_TEACHERS``);
- ``rma_tcn``: ``RMATCNModel`` Phase-2 student using a 50-step (1.0 s) 1D-TCN
  history window as in Kumar et al. (RSS 2021).
"""

RMA_POLICIES = ("rma", "rma_tcn")
# PointNet policies and their model classes; each policy name is also its
# pushing_cfg geometry_obs mode (POINT_CLOUD_LAYOUTS).
POINTNET_CLASS = "effector_geometry.geometry_encoder:PointNetModel"
POINTNET_POLICIES = {
    "pointnet": POINTNET_CLASS,
    "pointnet64": "effector_geometry.geometry_encoder:PointNet64Model",
    "pointnet64_xyz": "effector_geometry.geometry_encoder:PointNet64XYZModel",
    "lstm_pointnet64_xyz": "effector_geometry.geometry_encoder:PointNetLSTMModel",
}
# The pushing_cfg geometry_obs mode of PointNet policies whose name is not a mode.
POINT_CLOUD_MODES = {"lstm_pointnet64_xyz": "pointnet64_xyz"}
RECURRENT_POINTNET_POLICIES = ("lstm_pointnet64_xyz",)
# Teachers an RMA student can be distilled from: the feed-forward PointNet
# policies (the student reuses the teacher's action MLP).
RMA_TEACHERS = tuple(p for p in POINTNET_POLICIES if p not in RECURRENT_POINTNET_POLICIES)
POLICIES = ("mlp", "lstm", *POINTNET_POLICIES, *RMA_POLICIES)
LSTM_HIDDEN = 256
RMA_LSTM_CLASS = "effector_geometry.rma:RMALSTMModel"
RMA_TCN_CLASS = "effector_geometry.rma:RMATCNModel"
CLIP_ACTIONS = 1.0  # action limit in training and evaluation


def geometry_mode_for_policy(policy: str, geometry_obs: bool) -> bool | str:
    """Resolve the ``pushing_cfg`` geometry observation mode for ``policy``."""
    if policy in POINTNET_POLICIES and not geometry_obs:
        raise ValueError(f"--policy {policy} requires --geometry-obs")
    if policy in RMA_POLICIES and geometry_obs:
        raise ValueError(
            f"--policy {policy} adapts from state history and must not receive --geometry-obs"
        )
    if not geometry_obs:
        return False
    if policy in POINTNET_POLICIES:
        return POINT_CLOUD_MODES.get(policy, policy)
    return True


def policy_from_run_name(run: str) -> str:
    """The ``--policy`` a run was trained with, from its run name (as ``run.sh`` routes it).

    Order matters: ``_rma_pointnet64_xyz_`` (a student of a pointnet64_xyz teacher)
    is an RMA student, ``_lstm_pointnet64_xyz_`` is not ``pointnet64_xyz``.
    """
    for marker, policy in (
        ("_rma_tcn_", "rma_tcn"),
        ("_rma_", "rma"),
        ("_lstm_pointnet64_xyz_", "lstm_pointnet64_xyz"),
        ("_pointnet64_xyz_", "pointnet64_xyz"),
        ("_pointnet64_", "pointnet64"),
        ("_pointnet_", "pointnet"),
        ("_lstm_", "lstm"),
    ):
        if marker in run:
            return policy
    return "mlp"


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
    if policy in ("lstm", *RECURRENT_POINTNET_POLICIES):
        for model in (agent.actor, agent.critic):
            model.class_name = POINTNET_POLICIES.get(policy, "RNNModel")
            model.rnn_type = "lstm"
            model.rnn_hidden_dim = LSTM_HIDDEN
            model.rnn_num_layers = 1
    elif policy in POINTNET_POLICIES:
        for model in (agent.actor, agent.critic):
            model.class_name = POINTNET_POLICIES[policy]
    elif policy == "rma":
        for model in (agent.actor, agent.critic):
            model.class_name = RMA_LSTM_CLASS
    elif policy == "rma_tcn":
        for model in (agent.actor, agent.critic):
            model.class_name = RMA_TCN_CLASS
    return agent
