"""The spiking actor and the critic of ENMA."""
from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate

HIDDEN_SIZE = 256
SPIKE_TIMESTEPS = 16   # internal timesteps per action
MEMBRANE_DECAY = 0.9   # beta of the LIF neurons (learnable)
# Bounds of the six corrections: velocity x, y, z in m/s, then roll, pitch, yaw in rad
ACTION_BOUNDS = (0.3, 0.2, 0.1, 0.3, 0.3, 0.5)


class ENMASNN(nn.Module):
    """Spiking actor.

    obs (12) -> FC(256) -> LIF1 -> FC(256) -> LIF2 -> FC(256) -> LIF3 -> FC(256) -> LIF4
             -> mean firing rate over T = 16 timesteps -> FC(256 -> 6) -> tanh x bound

    LIF dynamics at timestep t (snntorch.Leaky, threshold 1.0, reset by subtraction):
        U_t = beta * U_{t-1} + I_t - S_{t-1} * threshold
        S_t = 1 if U_t >= threshold else 0
    The spike is not differentiable, so training uses the fast-sigmoid surrogate gradient.
    Membrane potentials persist between actions and are reset to zero at episode boundaries.
    """

    def __init__(self, obs_dim: int = 12, act_dim: int = 6, num_envs: int = 1) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_envs = num_envs
        self.spike_ts = SPIKE_TIMESTEPS
        self._hidden = HIDDEN_SIZE

        spike_grad = surrogate.fast_sigmoid()
        self.fc1 = nn.Linear(obs_dim, HIDDEN_SIZE)
        self.lif1 = snn.Leaky(beta=MEMBRANE_DECAY, learn_beta=True, spike_grad=spike_grad)
        self.fc2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.lif2 = snn.Leaky(beta=MEMBRANE_DECAY, learn_beta=True, spike_grad=spike_grad)
        self.fc3 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.lif3 = snn.Leaky(beta=MEMBRANE_DECAY, learn_beta=True, spike_grad=spike_grad)
        self.fc4 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)
        self.lif4 = snn.Leaky(beta=MEMBRANE_DECAY, learn_beta=True, spike_grad=spike_grad)
        self.fc_out = nn.Linear(HIDDEN_SIZE, act_dim)   # non-spiking readout of the firing rates
        # Not saved in the state_dict, so checkpoints keep the same keys
        self.register_buffer("action_bounds", torch.tensor(ACTION_BOUNDS[:act_dim]), persistent=False)

        self.mem1 = self.mem2 = self.mem3 = self.mem4 = None
        self.reset()

    def reset(self, env_ids=None) -> None:
        """Set the membrane potentials to zero, for all environments or for `env_ids` only."""
        if env_ids is None:
            device = self.fc1.weight.device
            self.mem1, self.mem2, self.mem3, self.mem4 = (
                torch.zeros(self.num_envs, HIDDEN_SIZE, device=device) for _ in range(4))
            return
        for membrane in (self.mem1, self.mem2, self.mem3, self.mem4):
            membrane[env_ids] = 0.0

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = torch.nan_to_num(obs)
        batch_size = obs.shape[0]

        # Start from zero potentials if the batch size or the device changed
        if self.mem1 is None or self.mem1.shape[0] != batch_size or self.mem1.device != obs.device:
            self.num_envs = batch_size
            if self.mem1 is not None and self.mem1.device != obs.device:
                self.to(obs.device)
            self.reset()

        spike_count = torch.zeros(batch_size, HIDDEN_SIZE, device=obs.device)
        for _ in range(self.spike_ts):
            spk1, self.mem1 = self.lif1(self.fc1(obs), self.mem1)
            spk2, self.mem2 = self.lif2(self.fc2(spk1), self.mem2)
            spk3, self.mem3 = self.lif3(self.fc3(spk2), self.mem3)
            spk4, self.mem4 = self.lif4(self.fc4(spk3), self.mem4)
            spike_count += spk4

        firing_rate = spike_count / self.spike_ts          # (batch, 256), each value in [0, 1]
        return torch.tanh(self.fc_out(firing_rate)) * self.action_bounds


class ENMACritic(nn.Module):
    """Value network: obs (12) -> 256 -> 256 -> 128 -> 1 with ReLU."""

    def __init__(self, obs_dim: int = 12, num_envs: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def reset(self, env_ids=None) -> None:
        """The critic has no state; present so actor and critic share an interface."""
