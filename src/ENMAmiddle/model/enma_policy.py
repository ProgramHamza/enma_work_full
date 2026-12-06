"""ENMA policy: the spiking actor and the critic wrapped as a Gaussian policy for PPO."""
from __future__ import annotations

import torch
import torch.nn as nn

from .enma_snn import ENMACritic, ENMASNN

OBS_DIM, ACT_DIM = 12, 6   # observation values and corrections
INITIAL_LOG_STD = -0.5
VALUE_LIMIT = 100.0   # observations and actions are clamped to +-100 before use


class ENMAPolicy(nn.Module):
    """The actor output is the mean of a Gaussian with a learned, state-independent standard deviation."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, num_envs: int = 1,
                 device: str = "cuda") -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_envs = num_envs
        self.device = device
        self.actor = ENMASNN(obs_dim, act_dim, num_envs).to(device)
        self.critic = ENMACritic(obs_dim).to(device)
        self.log_std = nn.Parameter(torch.full((act_dim,), INITIAL_LOG_STD, device=device))

    def _clean(self, values: torch.Tensor) -> torch.Tensor:
        values = values.to(self.device) if values.device != self.log_std.device else values
        return torch.clamp(torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), -VALUE_LIMIT, VALUE_LIMIT)

    def _move_obs(self, obs) -> torch.Tensor:
        return self._clean(obs["policy"] if isinstance(obs, dict) else obs)

    def _distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = torch.nan_to_num(self.actor(obs))
        std = torch.exp(torch.clamp(self.log_std, min=-20.0, max=2.0)).expand_as(mean)
        return torch.distributions.Normal(mean, std, validate_args=False)

    def act_and_evaluate(self, obs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample an action. Returns (action, log-probability, value)."""
        obs = self._move_obs(obs)
        dist = self._distribution(obs)
        value = torch.nan_to_num(self.critic(obs))
        action = dist.sample()
        return action, dist.log_prob(action).sum(dim=-1), value.squeeze(-1)

    def evaluate(self, obs, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score given actions. Returns (log-probability, value, entropy)."""
        obs = self._move_obs(obs)
        dist = self._distribution(obs)
        value = torch.nan_to_num(self.critic(obs))
        return dist.log_prob(self._clean(action)).sum(dim=-1), value.squeeze(-1), dist.entropy().sum(dim=-1)

    def act(self, obs, deterministic: bool = False) -> torch.Tensor:
        """Action without gradients: a sample from the Gaussian, or its mean if `deterministic`."""
        with torch.no_grad():
            dist = self._distribution(self._move_obs(obs))
            return dist.mean if deterministic else dist.sample()

    def reset(self, env_ids=None) -> None:
        self.actor.reset(env_ids)
        self.critic.reset(env_ids)
