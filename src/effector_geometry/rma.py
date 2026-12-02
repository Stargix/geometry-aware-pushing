"""Rapid Motor Adaptation (RMA) Phase-2 student models (Kumar et al., 2021).

In Phase 1, a privileged ``PointNetModel`` teacher learns a pushing policy
``a_t = MLP([norm(s_t), z])`` conditioned on a ``64``-D tool shape embedding
``z = PointNetEncoder(cloud)``.

In Phase 2, the teacher's state normalizer and action MLP are frozen, and an
adaptation module ``z_hat_t = phi(s_{<=t})`` is trained via supervised MSE
regression ``||z_hat_t - z||^2`` on student rollouts using **only** the
proprioceptive, disk, and path state ``s_t`` (which already includes
``previous_action``) — with **zero** tool point-cloud input at deployment time.

Two adaptation backbones are provided for controlled architectural comparison:
- ``RMALSTMModel`` (``--policy rma``): 1-layer 256-unit LSTM matching the
  recurrent ``memory`` policy's exact recurrent capacity, isolating supervised
  latent distillation vs. end-to-end RL from reward;
- ``RMATCNModel`` (``--policy rma_tcn``): 50-step (1.0 s at 50 Hz) sliding-window
  1D Temporal Convolutional Network, matching Kumar et al. (RSS 2021) and testing
  a finite adaptation horizon against unbounded recurrent memory.
"""

from __future__ import annotations

from .geometry_encoder import DEFAULT_LATENT_DIM

RMA_LSTM_HIDDEN = 256
RMA_TCN_HISTORY = 50  # 50 control steps = 1.0 s at 50 Hz

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


if torch is not None:
    from .geometry_encoder import _build_mlp, _resolve_activation, _RslMLPModel

    class HistoryLSTMAdapter(nn.Module):
        """Stateful 1-layer LSTM adaptation module mapping state history to ``z_hat``."""

        def __init__(
            self,
            state_dim: int,
            latent_dim: int = DEFAULT_LATENT_DIM,
            hidden_dim: int = RMA_LSTM_HIDDEN,
            activation: str = "elu",
        ):
            super().__init__()
            if state_dim <= 0 or latent_dim <= 0 or hidden_dim <= 0:
                raise ValueError("Adapter dimensions must be positive")
            self.state_dim = int(state_dim)
            self.latent_dim = int(latent_dim)
            self.hidden_dim = int(hidden_dim)
            self.input_proj = nn.Sequential(
                nn.Linear(self.state_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                _resolve_activation(activation),
            )
            self.lstm = nn.LSTM(self.hidden_dim, self.hidden_dim, num_layers=1, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(self.hidden_dim, self.latent_dim),
                nn.LayerNorm(self.latent_dim),
                _resolve_activation(activation),
            )
            self._hidden: tuple[torch.Tensor, torch.Tensor] | None = None

        def reset_state(self, dones: torch.Tensor | None = None) -> None:
            if dones is None or self._hidden is None:
                self._hidden = None
                return
            mask = dones.bool().reshape(-1)
            if mask.any():
                h, c = self._hidden
                h = h.clone()
                c = c.clone()
                h[:, mask] = 0.0
                c[:, mask] = 0.0
                self._hidden = (h, c)

        def detach_state(self) -> None:
            """Detach recurrent state at truncated-BPTT boundaries during Phase-2 training."""
            if self._hidden is not None:
                self._hidden = (self._hidden[0].detach(), self._hidden[1].detach())

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            """Step ``(B, state_dim)`` state (or ``(B, T, state_dim)`` sequence) -> ``z_hat``."""
            single_step = state.dim() == 2
            seq = state.unsqueeze(1) if single_step else state
            batch_size = seq.shape[0]
            if (
                self._hidden is None
                or self._hidden[0].shape[1] != batch_size
                or self._hidden[0].device != seq.device
            ):
                zeros = torch.zeros(
                    1, batch_size, self.hidden_dim, device=seq.device, dtype=seq.dtype
                )
                self._hidden = (zeros, zeros.clone())
            x = self.input_proj(seq)
            out, self._hidden = self.lstm(x, self._hidden)
            z_hat = self.head(out)
            return z_hat.squeeze(1) if single_step else z_hat

    class HistoryTCNAdapter(nn.Module):
        """Sliding-window 1D Temporal Convolutional adaptation module (Kumar et al., 2021)."""

        def __init__(
            self,
            state_dim: int,
            latent_dim: int = DEFAULT_LATENT_DIM,
            history_len: int = RMA_TCN_HISTORY,
            channels: int = 64,
            activation: str = "elu",
        ):
            super().__init__()
            if state_dim <= 0 or latent_dim <= 0 or history_len < 10:
                raise ValueError("Invalid TCN adapter dimensions; history_len must be >= 10")
            self.state_dim = int(state_dim)
            self.latent_dim = int(latent_dim)
            self.history_len = int(history_len)
            self.channels = int(channels)

            self.step_encoder = nn.Sequential(
                nn.Linear(self.state_dim, self.channels),
                nn.LayerNorm(self.channels),
                _resolve_activation(activation),
            )
            self.conv_net = nn.Sequential(
                nn.Conv1d(self.channels, self.channels, kernel_size=5, stride=2, padding=2),
                _resolve_activation(activation),
                nn.Conv1d(self.channels, self.channels, kernel_size=3, stride=2, padding=1),
                _resolve_activation(activation),
                nn.Conv1d(self.channels, self.channels, kernel_size=3, stride=1, padding=1),
                _resolve_activation(activation),
                nn.AdaptiveAvgPool1d(1),
            )
            self.head = nn.Sequential(
                nn.Linear(self.channels, self.latent_dim),
                nn.LayerNorm(self.latent_dim),
                _resolve_activation(activation),
            )
            self._buffer: torch.Tensor | None = None
            self._uninitialized: torch.Tensor | None = None

        def reset_state(self, dones: torch.Tensor | None = None) -> None:
            if dones is None or self._buffer is None or self._uninitialized is None:
                self._buffer = None
                self._uninitialized = None
                return
            mask = dones.bool().reshape(-1)
            if mask.any():
                self._uninitialized = self._uninitialized.clone()
                self._uninitialized[mask] = True

        def detach_state(self) -> None:
            if self._buffer is not None:
                self._buffer = self._buffer.detach()

        def _push_step(self, step_state: torch.Tensor) -> torch.Tensor:
            batch_size = step_state.shape[0]
            if (
                self._buffer is None
                or self._uninitialized is None
                or self._buffer.shape[0] != batch_size
                or self._buffer.device != step_state.device
            ):
                self._buffer = step_state.unsqueeze(1).repeat(1, self.history_len, 1)
                self._uninitialized = torch.zeros(
                    batch_size, dtype=torch.bool, device=step_state.device
                )
                return self._buffer

            fresh = self._uninitialized
            shifted = torch.cat((self._buffer[:, 1:, :], step_state.unsqueeze(1)), dim=1)
            if fresh.any():
                repeated = step_state.unsqueeze(1).repeat(1, self.history_len, 1)
                shifted = torch.where(fresh[:, None, None], repeated, shifted)
                self._uninitialized = torch.zeros_like(fresh)
            self._buffer = shifted
            return self._buffer

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            """Encode ``(B, state_dim)`` step (updating sliding buffer) -> ``(B, latent_dim)``."""
            if state.dim() == 2:
                window = self._push_step(state)  # (B, H, state_dim)
                tokens = self.step_encoder(window).transpose(1, 2)  # (B, C, H)
                pooled = self.conv_net(tokens).squeeze(-1)
                return self.head(pooled)
            if state.dim() == 3:
                outputs = [self.forward(state[:, t, :]) for t in range(state.shape[1])]
                return torch.stack(outputs, dim=1)
            raise ValueError(f"Expected 2D or 3D state tensor, got {tuple(state.shape)}")

    def _make_adapter(
        arch: str,
        state_dim: int,
        latent_dim: int,
        activation: str,
        history_len: int = RMA_TCN_HISTORY,
        lstm_hidden: int = RMA_LSTM_HIDDEN,
    ) -> nn.Module:
        if arch == "lstm":
            return HistoryLSTMAdapter(
                state_dim=state_dim,
                latent_dim=latent_dim,
                hidden_dim=lstm_hidden,
                activation=activation,
            )
        if arch == "tcn":
            return HistoryTCNAdapter(
                state_dim=state_dim,
                latent_dim=latent_dim,
                history_len=history_len,
                activation=activation,
            )
        raise ValueError(f"Unsupported RMA adapter architecture: {arch!r}")

    if _RslMLPModel is not None:

        class _BaseRMAModel(_RslMLPModel):  # type: ignore[misc]
            """RSL-RL 5 ``MLPModel`` subclass combining an adaptation module + teacher MLP."""

            adapter_arch: str = "lstm"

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
                geom_latent_dim: int = DEFAULT_LATENT_DIM,
                history_len: int = RMA_TCN_HISTORY,
                lstm_hidden: int = RMA_LSTM_HIDDEN,
                **kwargs,
            ):
                del kwargs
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
                self.state_dim = self.obs_dim
                self.adapter = _make_adapter(
                    self.adapter_arch,
                    state_dim=self.state_dim,
                    latent_dim=self.geom_latent_dim,
                    activation=activation,
                    history_len=history_len,
                    lstm_hidden=lstm_hidden,
                )
                self.last_latent: torch.Tensor | None = None

            def _get_latent_dim(self) -> int:
                return self.obs_dim + self.geom_latent_dim

            def _concat_raw_obs(self, obs) -> torch.Tensor:
                if isinstance(obs, torch.Tensor):
                    return obs
                return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

            def reset(self, dones=None, hidden_state=None) -> None:
                # RSL-RL 5's MLPModel.reset takes ``hidden_state`` (singular).
                super().reset(dones=dones, hidden_state=hidden_state)
                self.adapter.reset_state(dones)

            def detach_hidden(self) -> None:
                self.adapter.detach_state()

            def predict_extrinsics(self, obs) -> torch.Tensor:
                raw = self._concat_raw_obs(obs)
                state = self.obs_normalizer(raw[..., : self.state_dim])
                z_hat = self.adapter(state)
                self.last_latent = z_hat.detach()
                return z_hat

            def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
                del masks, hidden_state
                raw = self._concat_raw_obs(obs)
                state = self.obs_normalizer(raw[..., : self.state_dim])
                z_hat = self.adapter(state)
                self.last_latent = z_hat.detach()
                return torch.cat((state, z_hat), dim=-1)

    else:

        class _BaseRMAModel(nn.Module):
            """Pure-PyTorch fallback matching RSL-RL 5 ``_BaseRMAModel`` when ``rsl_rl`` is absent."""

            is_recurrent = False
            adapter_arch: str = "lstm"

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
                geom_latent_dim: int = DEFAULT_LATENT_DIM,
                history_len: int = RMA_TCN_HISTORY,
                lstm_hidden: int = RMA_LSTM_HIDDEN,
                **kwargs,
            ):
                super().__init__()
                del obs_normalization, distribution_cfg, kwargs
                self.obs_groups = list(obs_groups[obs_set])
                self.obs_dim = sum(int(obs[g].shape[-1]) for g in self.obs_groups)
                self.state_dim = self.obs_dim
                self.geom_latent_dim = int(geom_latent_dim)
                self.obs_normalizer = nn.Identity()
                self.latent_dim = self._get_latent_dim()
                self.adapter = _make_adapter(
                    self.adapter_arch,
                    state_dim=self.state_dim,
                    latent_dim=self.geom_latent_dim,
                    activation=activation,
                    history_len=history_len,
                    lstm_hidden=lstm_hidden,
                )
                self.mlp = _build_mlp(self.latent_dim, hidden_dims, output_dim, activation)
                self.last_latent: torch.Tensor | None = None

            def _get_latent_dim(self) -> int:
                return self.obs_dim + self.geom_latent_dim

            def _concat_raw_obs(self, obs) -> torch.Tensor:
                if isinstance(obs, torch.Tensor):
                    return obs
                return torch.cat([obs[group] for group in self.obs_groups], dim=-1)

            def reset(self, dones=None, hidden_state=None) -> None:
                del hidden_state
                self.adapter.reset_state(dones)

            def detach_hidden(self) -> None:
                self.adapter.detach_state()

            def predict_extrinsics(self, obs) -> torch.Tensor:
                raw = self._concat_raw_obs(obs)
                state = self.obs_normalizer(raw[..., : self.state_dim])
                z_hat = self.adapter(state)
                self.last_latent = z_hat.detach()
                return z_hat

            def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
                del masks, hidden_state
                raw = self._concat_raw_obs(obs)
                state = self.obs_normalizer(raw[..., : self.state_dim])
                z_hat = self.adapter(state)
                self.last_latent = z_hat.detach()
                return torch.cat((state, z_hat), dim=-1)

            def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
                del stochastic_output
                return self.mlp(self.get_latent(obs, masks=masks, hidden_state=hidden_state))

    class RMALSTMModel(_BaseRMAModel):
        """RMA student with a 256-unit LSTM adaptation module (matches ``memory`` capacity)."""

        adapter_arch = "lstm"

    class RMATCNModel(_BaseRMAModel):
        """RMA student with a 50-step (1.0 s) 1D-TCN adaptation module (Kumar et al., 2021)."""

        adapter_arch = "tcn"

    def copy_and_freeze_teacher_base(student: _BaseRMAModel, teacher) -> None:
        """Copy state normalizer, MLP, and distribution weights from a ``PointNetModel`` teacher.

        Freezes all copied base-policy parameters so Phase-2 optimization updates
        strictly ``student.adapter``.
        """
        if student.state_dim != teacher.state_dim:
            raise ValueError(
                f"Student state_dim ({student.state_dim}) != teacher state_dim ({teacher.state_dim})"
            )
        if student.geom_latent_dim != teacher.geom_latent_dim:
            raise ValueError(
                f"Student latent_dim ({student.geom_latent_dim}) != "
                f"teacher latent_dim ({teacher.geom_latent_dim})"
            )
        student.obs_normalizer.load_state_dict(teacher.obs_normalizer.state_dict())
        student.mlp.load_state_dict(teacher.mlp.state_dict())
        if hasattr(student, "distribution") and hasattr(teacher, "distribution"):
            if student.distribution is not None and teacher.distribution is not None:
                student.distribution.load_state_dict(teacher.distribution.state_dict())

        for module_name in ("obs_normalizer", "mlp", "distribution"):
            module = getattr(student, module_name, None)
            if isinstance(module, nn.Module):
                module.eval()
                module.requires_grad_(False)
        student.adapter.train()
        student.adapter.requires_grad_(True)

