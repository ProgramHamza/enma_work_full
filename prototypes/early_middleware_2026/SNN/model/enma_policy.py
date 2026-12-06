import torch
from .enma_snn import ENMASNN

class ENMAPolicy:
    def __init__(self, obs_dim=12, act_dim=3, num_envs=1, device='cuda'):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_envs = num_envs
        self.device = device
        
        self.model = ENMASNN(obs_dim, act_dim, num_envs).to(device)
        
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(obs)
            
    def reset(self, env_ids=None) -> None:
        self.model.reset(env_ids)
        
    def parameters(self):
        return self.model.parameters()
        
    def state_dict(self):
        return self.model.state_dict()
        
    def load_state_dict(self, sd):
        self.model.load_state_dict(sd)
