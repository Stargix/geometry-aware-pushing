"""Tests for RMA Phase-2 adaptation models and teacher-student weight distillation."""

import pytest

torch = pytest.importorskip("torch")

from effector_geometry import generate  # noqa: E402
from effector_geometry.geometry_encoder import (  # noqa: E402
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_POINTS,
    POINT_FEATURE_DIM,
    PointNetModel,
    tool_point_cloud_features,
)
from effector_geometry.protocol import protocol_tool  # noqa: E402
from effector_geometry.rma import (  # noqa: E402
    RMALSTMModel,
    RMATCNModel,
    copy_and_freeze_teacher_base,
)


@pytest.mark.parametrize("student_cls", [RMALSTMModel, RMATCNModel])
def test_rma_student_copies_teacher_base_and_distills_latent_from_history(student_cls):
    torch.manual_seed(7)
    batch_size = 4
    state_dim = 41
    num_actions = 6
    geom_flat_dim = DEFAULT_NUM_POINTS * POINT_FEATURE_DIM

    obs_groups = {"actor": ["actor"]}
    teacher = PointNetModel(
        {"actor": torch.zeros(batch_size, state_dim + geom_flat_dim)},
        obs_groups,
        "actor",
        num_actions,
        hidden_dims=(128, 64),
    )
    student = student_cls(
        {"actor": torch.zeros(batch_size, state_dim)},
        obs_groups,
        "actor",
        num_actions,
        hidden_dims=(128, 64),
    )
    copy_and_freeze_teacher_base(student, teacher)

    # Base MLP weights are identical and frozen; only student.adapter is trainable.
    for p_s, p_t in zip(student.mlp.parameters(), teacher.mlp.parameters(), strict=True):
        assert torch.equal(p_s, p_t)
        assert not p_s.requires_grad
    assert all(p.requires_grad for p in student.adapter.parameters())

    # Construct two synthetic dynamics signatures corresponding to two distinct tools:
    # Tool A (sphere 15) vs Tool B (unseen hammer/hook 300).
    cloud_a = torch.from_numpy(tool_point_cloud_features(generate(15))).unsqueeze(0)
    cloud_b = torch.from_numpy(tool_point_cloud_features(protocol_tool(300))).unsqueeze(0)
    clouds = torch.cat((cloud_a.expand(2, -1, -1), cloud_b.expand(2, -1, -1)), dim=0)
    with torch.no_grad():
        z_target = teacher.encoder(clouds)  # (4, 64)

    # Distinct state signatures per tool across steps allow the adapter to identify z*.
    sig_a = torch.ones(2, state_dim) * 0.5
    sig_b = torch.ones(2, state_dim) * -0.5
    base_state = torch.cat((sig_a, sig_b), dim=0)

    optimizer = torch.optim.Adam(student.adapter.parameters(), lr=5e-3)
    student.reset()
    initial_loss = None
    final_loss = None
    for step in range(40):
        student.detach_hidden()
        optimizer.zero_grad()
        z_hat = student.predict_extrinsics({"actor": base_state})
        loss = torch.nn.functional.mse_loss(z_hat, z_target)
        if step == 0:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())
        loss.backward()
        optimizer.step()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.15

    # When z_hat matches z_target, student actions match the privileged teacher's actions!
    student.eval()
    teacher.eval()
    with torch.no_grad():
        student_act = student({"actor": base_state})
        teacher_obs = {"actor": torch.cat((base_state, clouds.reshape(batch_size, -1)), dim=-1)}
        teacher_act = teacher(teacher_obs)
    assert torch.allclose(student_act, teacher_act, atol=0.15)
    assert student.last_latent is not None and student.last_latent.shape == (
        batch_size,
        DEFAULT_LATENT_DIM,
    )

    # Selective per-world reset clears only terminated environments.
    student.reset(torch.tensor([True, False, False, True]))
    out_after_reset = student({"actor": base_state})
    assert out_after_reset.shape == (batch_size, num_actions)
