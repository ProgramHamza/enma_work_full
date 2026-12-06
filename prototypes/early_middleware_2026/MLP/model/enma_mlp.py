import torch
import torch.nn as nn

class ENMAMLP(nn.Module):
    def __init__(self, obs_dim=12, act_dim=3):
        super(ENMAMLP, self).__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        
        self.model = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, act_dim)
        )

    def forward(self, obs):
        out = self.model(obs)
        
        # Output scaling via tanh
        delta_vx = torch.tanh(out[:, 0:1]) * 0.3
        delta_vy = torch.tanh(out[:, 1:2]) * 0.2
        delta_yaw = torch.tanh(out[:, 2:3]) * 0.5
        
        return torch.cat([delta_vx, delta_vy, delta_yaw], dim=1)

    def reset(self, env_ids=None):
        # MLP is stateless, no-op
        pass
