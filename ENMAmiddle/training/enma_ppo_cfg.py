"""PPO settings read by `train_enma.py`. Every field here is used by the training loop."""
from isaaclab.utils import configclass


@configclass
class PPOAlgorithmCfg:
    value_loss_coef = 1.0
    clip_param = 0.2
    entropy_coef = 0.01
    num_learning_epochs = 5
    mini_batch_size = 256
    learning_rate = 3.0e-4   # constant: plain Adam without a scheduler
    gamma = 0.99
    lam = 0.95
    max_grad_norm = 0.5


@configclass
class ENMAPPORunnerCfg:
    num_steps_per_env = 200  # steps per rollout in every environment
    max_iterations = 10000
    save_interval = 50       # iterations between checkpoints
    algorithm = PPOAlgorithmCfg()
