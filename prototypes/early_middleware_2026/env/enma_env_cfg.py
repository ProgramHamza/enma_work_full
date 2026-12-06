import math
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from unitree_rl_lab.tasks.locomotion.robots.go2.velocity_env_cfg import RobotEnvCfg

@configclass
class ENMAEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.human_usd_path = "/mnt/tribe-share/IsaacLab/assets/humans/male_adult_medical_01/male_adult_medical_01.usd"
        # Override scene, rewards, observations for ENMA
        # Add walls, human actor, etc.
        # Implementation details omitted for brevity, focusing on structure.
        pass
