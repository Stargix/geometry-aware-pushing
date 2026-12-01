"""Tests for tool-frame point-cloud features and RSL-RL 5 PointNetModel (Issue #5)."""

import numpy as np
import pytest

from effector_geometry import generate
from effector_geometry.geometry_encoder import (
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_POINTS,
    POINT_FEATURE_DIM,
    tool_point_cloud_features,
)
from effector_geometry.protocol import protocol_tool


def test_tool_point_cloud_features_are_deterministic_and_normalized():
    tool_a = generate(15)
    tool_b = protocol_tool(300)  # unseen-family tool (hammer/hook)
    feat_1 = tool_point_cloud_features(tool_a, count=128)
    feat_2 = tool_point_cloud_features(tool_a, count=128)
    feat_b = tool_point_cloud_features(tool_b, count=128)

    assert feat_1.shape == (128, 6)
    assert feat_1.dtype == np.float32
    assert np.array_equal(feat_1, feat_2)
    assert not np.allclose(feat_1, feat_b)

    normals = feat_1[:, 3:]
    lengths = np.linalg.norm(normals, axis=-1)
    assert np.allclose(lengths, 1.0, atol=1e-6)


def test_pointnet_encoder_is_permutation_invariant_and_shape_sensitive():
    torch = pytest.importorskip("torch")
    from effector_geometry.geometry_encoder import PointNetEncoder

    torch.manual_seed(0)
    encoder = PointNetEncoder(in_channels=POINT_FEATURE_DIM, latent_dim=DEFAULT_LATENT_DIM)
    encoder.eval()

    feat_a = torch.from_numpy(tool_point_cloud_features(generate(15), count=128)).unsqueeze(0)
    feat_b = torch.from_numpy(tool_point_cloud_features(protocol_tool(300), count=128)).unsqueeze(0)

    perm = torch.randperm(128)
    feat_a_shuffled = feat_a[:, perm, :]

    with torch.no_grad():
        lat_a = encoder(feat_a)
        lat_a_flat = encoder(feat_a.reshape(1, -1))
        lat_a_shuffled = encoder(feat_a_shuffled)
        lat_b = encoder(feat_b)

    assert lat_a.shape == (1, DEFAULT_LATENT_DIM)
    assert torch.allclose(lat_a, lat_a_flat, atol=1e-6)
    assert torch.allclose(lat_a, lat_a_shuffled, atol=1e-5)
    assert not torch.allclose(lat_a, lat_b, atol=1e-4)


def test_pointnet_model_slices_trailing_geometry_and_preserves_invariance():
    torch = pytest.importorskip("torch")
    from effector_geometry.geometry_encoder import PointNetModel

    torch.manual_seed(42)
    batch_size = 4
    state_dim = 41  # 33 base + 8 path_lookahead
    num_actions = 6
    geom_flat_dim = DEFAULT_NUM_POINTS * POINT_FEATURE_DIM
    total_obs_dim = state_dim + geom_flat_dim

    obs_groups = {"actor": ["actor"], "critic": ["critic"]}
    sample_obs = {
        "actor": torch.zeros(batch_size, total_obs_dim),
        "critic": torch.zeros(batch_size, total_obs_dim),
    }

    actor = PointNetModel(
        sample_obs,
        obs_groups,
        "actor",
        num_actions,
        hidden_dims=(128, 64),
    )
    critic = PointNetModel(
        sample_obs,
        obs_groups,
        "critic",
        1,
        hidden_dims=(128, 64),
    )
    actor.eval()
    critic.eval()

    state = torch.randn(batch_size, state_dim)
    cloud_1 = (
        torch.from_numpy(tool_point_cloud_features(generate(15)))
        .unsqueeze(0)
        .expand(batch_size, -1, -1)
    )
    cloud_2 = (
        torch.from_numpy(tool_point_cloud_features(protocol_tool(301)))
        .unsqueeze(0)
        .expand(batch_size, -1, -1)
    )

    obs_1 = {"actor": torch.cat((state, cloud_1.reshape(batch_size, -1)), dim=-1)}
    obs_1["critic"] = obs_1["actor"]
    obs_2 = {"actor": torch.cat((state, cloud_2.reshape(batch_size, -1)), dim=-1)}
    obs_2["critic"] = obs_2["actor"]

    perm = torch.randperm(DEFAULT_NUM_POINTS)
    obs_1_perm = {"actor": torch.cat((state, cloud_1[:, perm, :].reshape(batch_size, -1)), dim=-1)}
    obs_1_perm["critic"] = obs_1_perm["actor"]

    with torch.no_grad():
        lat_1 = actor.get_latent(obs_1)
        lat_1_perm = actor.get_latent(obs_1_perm)
        act_1 = actor(obs_1)
        act_1_perm = actor(obs_1_perm)
        act_2 = actor(obs_2)
        val_1 = critic(obs_1)
        val_1_perm = critic(obs_1_perm)

    assert lat_1.shape == (batch_size, state_dim + DEFAULT_LATENT_DIM)
    assert act_1.shape == (batch_size, num_actions)
    assert val_1.shape == (batch_size, 1)
    assert torch.allclose(lat_1, lat_1_perm, atol=1e-5)
    assert torch.allclose(act_1, act_1_perm, atol=1e-5)
    assert torch.allclose(val_1, val_1_perm, atol=1e-5)
    assert not torch.allclose(act_1, act_2, atol=1e-4)

    with pytest.raises(ValueError, match="PointNetModel"):
        PointNetModel(
            {"actor": torch.zeros(batch_size, state_dim)},
            obs_groups,
            "actor",
            num_actions,
        )


@pytest.mark.parametrize(
    ("name", "mode"), [("PointNet64Model", "pointnet64"), ("PointNet64XYZModel", "pointnet64_xyz")]
)
def test_fixed_layout_models_read_their_cloud_and_load_their_checkpoints(name, mode):
    torch = pytest.importorskip("torch")
    import importlib

    from effector_geometry import geometry_encoder
    from effector_geometry.geometry_encoder import POINT_CLOUD_LAYOUTS
    from effector_geometry.policies import POINTNET_POLICIES

    module, attr = POINTNET_POLICIES[mode].split(":")
    model_class = getattr(importlib.import_module(module), attr)
    assert model_class is getattr(geometry_encoder, name)
    points, channels = POINT_CLOUD_LAYOUTS[mode]
    state_dim = 41
    obs = {"actor": torch.zeros(2, state_dim + points * channels)}
    model = model_class(obs, {"actor": ["actor"]}, "actor", 6, hidden_dims=(32,))
    assert (model.num_points, model.point_dim, model.state_dim) == (points, channels, state_dim)
    assert model.encoder.in_channels == channels
    # A checkpoint of one layout loads into a new model of the same class.
    again = model_class(obs, {"actor": ["actor"]}, "actor", 6, hidden_dims=(32,))
    again.load_state_dict(model.state_dict())
    cloud = torch.from_numpy(tool_point_cloud_features(generate(15), count=points)[:, :channels])
    full = torch.cat((torch.randn(1, state_dim), cloud.reshape(1, -1)), dim=-1)
    shuffled = torch.cat(
        (full[:, :state_dim], cloud[torch.randperm(points)].reshape(1, -1)), dim=-1
    )
    with torch.no_grad():
        assert torch.allclose(model.get_latent(shuffled), model.get_latent(full), atol=1e-5)
