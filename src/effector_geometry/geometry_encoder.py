"""Tool-frame point-cloud features and RSL-RL 5 PointNet model (Issue #5).

``tool_point_cloud_features`` samples deterministic ``(N, 6)`` surface positions and
outward unit normals ``[x, y, z, nx, ny, nz]`` in the ``tool_mount`` frame.

``PointNetEncoder`` maps an unordered ``(..., N, 6)`` point cloud through a shared
per-point MLP with ``LayerNorm`` and symmetric max-pooling to a ``64``-D shape
embedding, making the representation strictly invariant to point ordering.

``PointNetModel`` subclasses RSL-RL 5's ``MLPModel`` (with a pure-PyTorch fallback
when ``rsl_rl`` is not installed) so ``runner_cfg("pointnet")`` plugs directly into
``MjlabOnPolicyRunner`` via ``class_name = "effector_geometry.geometry_encoder:PointNetModel"``.
"""

from __future__ import annotations

import numpy as np

from .geometry import sample_surface
from .model import Tool

SURFACE_SEED_OFFSET = 1_000_003
DEFAULT_NUM_POINTS = 128
POINT_FEATURE_DIM = 6  # (x, y, z, nx, ny, nz) in tool_mount frame
DEFAULT_LATENT_DIM = 64
# Point-cloud layout of each PointNet observation mode: (points, channels per point).
# "pointnet" is the protocol v3 policy (positions and normals). The 64-point modes
# are ablations: "pointnet64_xyz" sees as many points as the geometry MLP and no
# normals, so it differs from it only in the encoder; "pointnet64" adds the normals.
POINT_CLOUD_LAYOUTS = {
    "pointnet": (DEFAULT_NUM_POINTS, POINT_FEATURE_DIM),
    "pointnet64": (64, POINT_FEATURE_DIM),
    "pointnet64_xyz": (64, 3),
}
GEOMETRY_OBS_MODES = (False, True, "xyz", *POINT_CLOUD_LAYOUTS)
# Points of the geometry MLP's observation (geometry_obs=True): positions only,
# sorted by height so each input slot has a consistent meaning.
MLP_GEOMETRY_POINTS = 64
# Training augmentation of the PointNet input (``pushing_cfg(point_augmentation=True)``):
# each episode draws DEFAULT_NUM_POINTS of AUGMENT_BANK_POINTS surface samples of its
# tool and adds Gaussian noise of AUGMENT_NOISE_STD metres to the positions.
AUGMENT_BANK_POINTS = 1024
AUGMENT_NOISE_STD = 0.002


def tool_point_cloud_features(
    tool: Tool,
    count: int = DEFAULT_NUM_POINTS,
    seed: int | None = None,
) -> np.ndarray:
    """Sample deterministic ``(count, 6)`` ``[x, y, z, nx, ny, nz]`` in the mount frame."""
    if count <= 0:
        raise ValueError("count must be positive")
    sample_seed = (tool.seed + SURFACE_SEED_OFFSET) if seed is None else seed
    points, normals, _ = sample_surface(tool, count=count, seed=sample_seed)
    norms = np.linalg.norm(normals, axis=-1, keepdims=True).clip(min=1e-8)
    unit_normals = normals / norms
    features = np.concatenate((points, unit_normals), axis=-1).astype(np.float32)
    if features.shape != (count, POINT_FEATURE_DIM):
        raise AssertionError(f"Expected ({count}, {POINT_FEATURE_DIM}), got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError("Non-finite values in sampled tool point cloud")
    return features


try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - allows numpy-only geometry tooling without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if torch is not None:
    try:
        from rsl_rl.models import MLPModel as _RslMLPModel
    except ImportError:  # pragma: no cover
        try:
            from rsl_rl.models.mlp_model import MLPModel as _RslMLPModel
        except ImportError:
            _RslMLPModel = None

    def _resolve_activation(name: str) -> nn.Module:
        key = name.lower()
        if key == "elu":
            return nn.ELU()
        if key == "relu":
            return nn.ReLU()
        if key == "gelu":
            return nn.GELU()
        if key == "tanh":
            return nn.Tanh()
        if key in ("silu", "swish"):
            return nn.SiLU()
        raise ValueError(f"Unsupported activation: {name}")

    def _build_mlp(
        input_dim: int,
        hidden_dims: tuple[int, ...] | list[int],
        output_dim: int,
        activation: str = "elu",
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(_resolve_activation(activation))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim))
        return nn.Sequential(*layers)

    class PointNetEncoder(nn.Module):
        """Permutation-invariant PointNet encoder: per-point MLP + symmetric max pool."""

        def __init__(
            self,
            in_channels: int = POINT_FEATURE_DIM,
            point_mlp_dims: tuple[int, ...] = (64, 128),
            latent_dim: int = DEFAULT_LATENT_DIM,
            activation: str = "elu",
            use_layer_norm: bool = True,
        ):
            super().__init__()
            if in_channels <= 0 or latent_dim <= 0 or not point_mlp_dims:
                raise ValueError("PointNet dimensions must be positive")
            self.in_channels = in_channels
            self.latent_dim = latent_dim

            layers: list[nn.Module] = []
            prev = in_channels
            for dim in point_mlp_dims:
                layers.append(nn.Linear(prev, dim))
                if use_layer_norm:
                    layers.append(nn.LayerNorm(dim))
                layers.append(_resolve_activation(activation))
                prev = dim
            self.point_mlp = nn.Sequential(*layers)

            proj: list[nn.Module] = [nn.Linear(prev, latent_dim)]
            if use_layer_norm:
                proj.append(nn.LayerNorm(latent_dim))
            proj.append(_resolve_activation(activation))
            self.projection = nn.Sequential(*proj)

        def forward(self, points: torch.Tensor) -> torch.Tensor:
            """Encode ``(..., N, C)`` or flattened ``(..., N * C)`` into ``(..., latent_dim)``."""
            if points.dim() >= 2 and points.shape[-1] != self.in_channels:
                if points.shape[-1] % self.in_channels != 0:
                    raise ValueError(
                        f"Flattened point tensor last dim {points.shape[-1]} is not divisible "
                        f"by in_channels={self.in_channels}"
                    )
                num_points = points.shape[-1] // self.in_channels
                points = points.reshape(*points.shape[:-1], num_points, self.in_channels)
            elif points.dim() < 2 or points.shape[-1] != self.in_channels:
                raise ValueError(
                    f"Expected (..., N, {self.in_channels}) tensor, got {tuple(points.shape)}"
                )
            per_point = self.point_mlp(points)
            pooled = per_point.amax(dim=-2)
            return self.projection(pooled)

    if _RslMLPModel is not None:

        class PointNetModel(_RslMLPModel):  # type: ignore[misc]
            """RSL-RL 5 ``MLPModel`` subclass with a permutation-invariant PointNet encoder.

            Expects the trailing ``num_points * point_dim`` entries of the concatenated
            observation group(s) to hold the tool's point-cloud features, while the
            leading entries hold the robot, disk, and goal/path state. Running
            observation normalization (when enabled) applies strictly to the state
            slice so point-order invariance is preserved.
            """

            def __init__(
                self,
                obs,
                obs_groups: dict[str, list[str]],
                obs_set: str,
                output_dim: int,
                hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
                activation: str = "elu",
                obs_normalization: bool = False,
                distribution_cfg: dict | None = None,
                num_points: int = DEFAULT_NUM_POINTS,
                point_dim: int = POINT_FEATURE_DIM,
                point_mlp_dims: tuple[int, ...] = (64, 128),
                geom_latent_dim: int = DEFAULT_LATENT_DIM,
                encoder: PointNetEncoder | None = None,
                **kwargs,
            ):
                del kwargs
                self.num_points = int(num_points)
                self.point_dim = int(point_dim)
                self.geom_flat_dim = self.num_points * self.point_dim
                self.geom_latent_dim = int(geom_latent_dim)
                super().__init__(
                    obs,
                    obs_groups,
                    obs_set,
                    output_dim,
                    hidden_dims=list(hidden_dims),
                    activation=activation,
                    obs_normalization=obs_normalization,
                    distribution_cfg=distribution_cfg,
                )
                self.state_dim = self.obs_dim - self.geom_flat_dim
                if obs_normalization and not isinstance(self.obs_normalizer, nn.Identity):
                    self.obs_normalizer = type(self.obs_normalizer)(self.state_dim)
                self.encoder = encoder or PointNetEncoder(
                    in_channels=self.point_dim,
                    point_mlp_dims=tuple(point_mlp_dims),
                    latent_dim=self.geom_latent_dim,
                    activation=activation,
                )

            def _get_latent_dim(self) -> int:
                state_dim = self.obs_dim - self.geom_flat_dim
                if state_dim <= 0:
                    raise ValueError(
                        f"PointNetModel requires obs_dim > {self.geom_flat_dim} "
                        f"(enable --geometry-obs with --policy pointnet); got {self.obs_dim}"
                    )
                return state_dim + self.geom_latent_dim

            def _concat_raw_obs(self, obs) -> torch.Tensor:
                if isinstance(obs, torch.Tensor):
                    return obs
                return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

            def update_normalization(self, obs) -> None:
                if self.obs_normalization:
                    raw = self._concat_raw_obs(obs)
                    self.obs_normalizer.update(raw[..., : self.state_dim])

            def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
                del masks, hidden_state
                raw = self._concat_raw_obs(obs)
                state = self.obs_normalizer(raw[..., : self.state_dim])
                geom = raw[..., self.state_dim : self.state_dim + self.geom_flat_dim]
                geom_latent = self.encoder(geom)
                return torch.cat((state, geom_latent), dim=-1)

    else:

        class PointNetModel(nn.Module):
            """Pure-PyTorch fallback matching RSL-RL 5 ``PointNetModel`` when ``rsl_rl`` is absent."""

            is_recurrent = False

            def __init__(
                self,
                obs,
                obs_groups: dict[str, list[str]],
                obs_set: str,
                output_dim: int,
                hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
                activation: str = "elu",
                obs_normalization: bool = False,
                distribution_cfg: dict | None = None,
                num_points: int = DEFAULT_NUM_POINTS,
                point_dim: int = POINT_FEATURE_DIM,
                point_mlp_dims: tuple[int, ...] = (64, 128),
                geom_latent_dim: int = DEFAULT_LATENT_DIM,
                encoder: PointNetEncoder | None = None,
                **kwargs,
            ):
                super().__init__()
                del obs_normalization, distribution_cfg, kwargs
                self.obs_groups = list(obs_groups[obs_set])
                self.obs_dim = sum(int(obs[g].shape[-1]) for g in self.obs_groups)
                self.num_points = int(num_points)
                self.point_dim = int(point_dim)
                self.geom_flat_dim = self.num_points * self.point_dim
                self.geom_latent_dim = int(geom_latent_dim)
                self.state_dim = self.obs_dim - self.geom_flat_dim
                self.obs_normalizer = nn.Identity()
                self.latent_dim = self._get_latent_dim()
                self.encoder = encoder or PointNetEncoder(
                    in_channels=self.point_dim,
                    point_mlp_dims=tuple(point_mlp_dims),
                    latent_dim=self.geom_latent_dim,
                    activation=activation,
                )
                self.mlp = _build_mlp(self.latent_dim, hidden_dims, output_dim, activation)

            def _get_latent_dim(self) -> int:
                if self.state_dim <= 0:
                    raise ValueError(
                        f"PointNetModel requires obs_dim > {self.geom_flat_dim}; got {self.obs_dim}"
                    )
                return self.state_dim + self.geom_latent_dim

            def _concat_raw_obs(self, obs) -> torch.Tensor:
                if isinstance(obs, torch.Tensor):
                    return obs
                return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

            def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
                del masks, hidden_state
                raw = self._concat_raw_obs(obs)
                state = self.obs_normalizer(raw[..., : self.state_dim])
                geom = raw[..., self.state_dim : self.state_dim + self.geom_flat_dim]
                return torch.cat((state, self.encoder(geom)), dim=-1)

            def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
                del stochastic_output
                return self.mlp(self.get_latent(obs, masks=masks, hidden_state=hidden_state))

    def _fixed_layout_model(name: str, mode: str):
        """A PointNetModel whose cloud layout defaults to ``POINT_CLOUD_LAYOUTS[mode]``.

        The runner builds models from a class path alone, so each layout gets its own
        class; checkpoints then load into the layout they were trained with.
        """
        points, channels = POINT_CLOUD_LAYOUTS[mode]

        def __init__(self, *args, num_points=points, point_dim=channels, **kwargs):
            PointNetModel.__init__(
                self, *args, num_points=num_points, point_dim=point_dim, **kwargs
            )

        return type(name, (PointNetModel,), {"__init__": __init__, "__module__": __name__})

    PointNet64Model = _fixed_layout_model("PointNet64Model", "pointnet64")
    PointNet64XYZModel = _fixed_layout_model("PointNet64XYZModel", "pointnet64_xyz")

    try:
        from rsl_rl.models import RNNModel as _RslRNNModel
        from rsl_rl.modules import RNN as _RslRNN
    except ImportError:  # pragma: no cover
        _RslRNNModel = None

    if _RslRNNModel is not None:

        class PointNetLSTMModel(_RslRNNModel):  # type: ignore[misc]
            """The ``memory`` LSTM with the ``pointnet64_xyz`` cloud and encoder in front.

            Each step, the trailing ``64 x 3`` cloud is encoded by a ``PointNetEncoder``
            into a ``64``-D shape embedding and concatenated with the (normalized) state;
            the LSTM (256 units, one layer, as ``memory``) reads this and the MLP head
            reads the LSTM output. The policy is thus told the shape and can still
            infer from the interaction what the shape does not reveal. The encoder is
            trained end to end through the LSTM.
            """

            def __init__(
                self,
                obs,
                obs_groups: dict[str, list[str]],
                obs_set: str,
                output_dim: int,
                hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
                activation: str = "elu",
                obs_normalization: bool = False,
                distribution_cfg: dict | None = None,
                rnn_type: str = "lstm",
                rnn_hidden_dim: int = 256,
                rnn_num_layers: int = 1,
                num_points: int = POINT_CLOUD_LAYOUTS["pointnet64_xyz"][0],
                point_dim: int = POINT_CLOUD_LAYOUTS["pointnet64_xyz"][1],
                point_mlp_dims: tuple[int, ...] = (64, 128),
                geom_latent_dim: int = DEFAULT_LATENT_DIM,
                **kwargs,
            ):
                del kwargs
                self.num_points = int(num_points)
                self.point_dim = int(point_dim)
                self.geom_flat_dim = self.num_points * self.point_dim
                self.geom_latent_dim = int(geom_latent_dim)
                super().__init__(
                    obs,
                    obs_groups,
                    obs_set,
                    output_dim,
                    hidden_dims=list(hidden_dims),
                    activation=activation,
                    obs_normalization=obs_normalization,
                    distribution_cfg=distribution_cfg,
                    rnn_type=rnn_type,
                    rnn_hidden_dim=rnn_hidden_dim,
                    rnn_num_layers=rnn_num_layers,
                )
                self.state_dim = self.obs_dim - self.geom_flat_dim
                if self.state_dim <= 0:
                    raise ValueError(
                        f"PointNetLSTMModel requires obs_dim > {self.geom_flat_dim} "
                        f"(enable --geometry-obs); got {self.obs_dim}"
                    )
                if obs_normalization and not isinstance(self.obs_normalizer, nn.Identity):
                    self.obs_normalizer = type(self.obs_normalizer)(self.state_dim)
                self.encoder = PointNetEncoder(
                    in_channels=self.point_dim,
                    point_mlp_dims=tuple(point_mlp_dims),
                    latent_dim=self.geom_latent_dim,
                    activation=activation,
                )
                # RNNModel sized its LSTM for the raw observation; it reads the state
                # and the shape embedding instead.
                self.rnn = _RslRNN(
                    self.state_dim + self.geom_latent_dim, rnn_hidden_dim, rnn_num_layers, rnn_type
                )

            def _concat_raw_obs(self, obs) -> torch.Tensor:
                if isinstance(obs, torch.Tensor):
                    return obs
                return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

            def update_normalization(self, obs) -> None:
                if self.obs_normalization:
                    raw = self._concat_raw_obs(obs)
                    self.obs_normalizer.update(raw[..., : self.state_dim])

            def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
                raw = self._concat_raw_obs(obs)
                state = self.obs_normalizer(raw[..., : self.state_dim])
                geom = raw[..., self.state_dim : self.state_dim + self.geom_flat_dim]
                rnn_input = torch.cat((state, self.encoder(geom)), dim=-1)
                return self.rnn(rnn_input, masks, hidden_state).squeeze(0)

            def as_jit(self) -> nn.Module:
                raise NotImplementedError("PointNetLSTMModel has no JIT export")

            def as_onnx(self, verbose: bool = False) -> nn.Module:
                raise NotImplementedError("PointNetLSTMModel has no ONNX export")
