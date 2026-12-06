import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class ENMASNN(nn.Module):
    def __init__(self, obs_dim=12, act_dim=3, num_envs=1):
        super(ENMASNN, self).__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_envs = num_envs
        self.spike_ts = 5 # T=5 timesteps

        # Architecture
        self.fc1 = nn.Linear(obs_dim, 64)
        self.lif1 = snn.Leaky(beta=0.9, learn_beta=True, spike_grad=surrogate.fast_sigmoid())
        
        self.fc2 = nn.Linear(64, 32)
        self.lif2 = snn.Leaky(beta=0.9, learn_beta=True, spike_grad=surrogate.fast_sigmoid())
        
        self.fc3 = nn.Linear(32, act_dim)
        self.lif3 = snn.Leaky(beta=0.9, learn_beta=True, spike_grad=surrogate.fast_sigmoid())

        # Membrane states
        self.mem1 = None
        self.mem2 = None
        self.mem3 = None
        
        self.reset()

    def reset(self, env_ids=None):
        if env_ids is None:
            self.mem1 = self.lif1.init_leaky()
            self.mem2 = self.lif2.init_leaky()
            self.mem3 = self.lif3.init_leaky()
            
            # If num_envs > 1, we need to broadcast these to (num_envs, hidden_dim)
            if self.num_envs > 1:
                self.mem1 = torch.zeros(self.num_envs, 64, device=self.fc1.weight.device)
                self.mem2 = torch.zeros(self.num_envs, 32, device=self.fc2.weight.device)
                self.mem3 = torch.zeros(self.num_envs, self.act_dim, device=self.fc3.weight.device)
        else:
            # Reset only specific environments
            self.mem1[env_ids] = 0
            self.mem2[env_ids] = 0
            self.mem3[env_ids] = 0

    def forward(self, obs):
        # obs shape: (num_envs, 12)
        batch_size = obs.shape[0]
        
        # Ensure membrane states match batch size if it changed (e.g. during training)
        if self.mem1.shape[0] != batch_size:
             self.num_envs = batch_size
             self.reset()

        spk3_sum = torch.zeros(batch_size, self.act_dim, device=obs.device)

        for step in range(self.spike_ts):
            cur1 = self.fc1(obs)
            spk1, self.mem1 = self.lif1(cur1, self.mem1)
            
            cur2 = self.fc2(spk1)
            spk2, self.mem2 = self.lif2(cur2, self.mem2)
            
            cur3 = self.fc3(spk2)
            spk3, self.mem3 = self.lif3(cur3, self.mem3)
            
            spk3_sum += spk3

        # Rate coding: mean spikes over T=5
        rate = spk3_sum / self.spike_ts
        
        # Output scaling via tanh
        delta_vx = torch.tanh(rate[:, 0:1]) * 0.3
        delta_vy = torch.tanh(rate[:, 1:2]) * 0.2
        delta_yaw = torch.tanh(rate[:, 2:3]) * 0.5
        
        return torch.cat([delta_vx, delta_vy, delta_yaw], dim=1)
