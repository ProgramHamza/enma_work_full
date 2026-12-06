"""Train the ENMA policy with PPO in Isaac Lab.

Each iteration collects one rollout from all environments, adds the avoidance term and Caesar's affective bonus
to the locomotion reward, computes advantages with GAE and runs the PPO update.

  python src/ENMAmiddle/training/train_enma.py --headless --num_envs 64 --caesar_ckpt checkpoints/caesar/best_model.pth
  python src/ENMAmiddle/training/train_enma.py --headless --num_envs 64 --no_affect      # without the affective bonus
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train the ENMA spiking policy")
parser.add_argument("--num_envs", type=int, default=64, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=42, help="Seed for the environment and for PyTorch.")
parser.add_argument("--no-affect", "--no_affect", action="store_true", dest="no_affect",
                    help="Train without Caesar's affective bonus.")
parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint to resume from.")
parser.add_argument("--caesar_ckpt", type=str, default=None,
                    help="Caesar weights. Defaults to $ENMA_CAESAR_CKPT, then <repo>/checkpoints/caesar/best_model.pth.")
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()

# Cameras must be enabled before the app starts, also in headless mode: without this the RTX sensor pipeline is
# never initialised and the person's camera returns black frames.
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch                        # noqa: E402  (Isaac Lab modules can only be imported after the app starts)
import torch.nn.functional as F     # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg   # noqa: E402
from tqdm.auto import tqdm          # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
# Location of the unitree_rl_lab sources; override with $UNITREE_RL_LAB_SRC if it lives elsewhere.
UNITREE_SRC = Path(os.environ.get("UNITREE_RL_LAB_SRC", str(REPO_ROOT / "unitree_rl_lab" / "source")))
for path in (REPO_ROOT / "src", UNITREE_SRC):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from caesar.model import camera_to_frames, load_caesar                            # noqa: E402
from ENMAmiddle.model.enma_policy import ACT_DIM, OBS_DIM, ENMAPolicy              # noqa: E402
from ENMAmiddle.rewards.affect_bonus import CAPTURE_EVERY_STEPS, rollout_affect_bonus   # noqa: E402
from ENMAmiddle.rewards.avoidance import avoidance_reward                         # noqa: E402
from ENMAmiddle.training.enma_ppo_cfg import ENMAPPORunnerCfg                     # noqa: E402
from ENMAmiddle.training.gae import compute_gae                                   # noqa: E402
from ENMAmiddle.training.rollout_buffer import RolloutBuffer                      # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.go2.enma_env_cfg import ENMAEnv, ENMAInteractionSceneCfg   # noqa: E402

TASK_ID = "Isaac-ENMA-Go2-v0"
CAESAR_CKPT = Path(args.caesar_ckpt or os.environ.get("ENMA_CAESAR_CKPT")
                   or str(REPO_ROOT / "checkpoints" / "caesar" / "best_model.pth"))


def log(message: str) -> None:
    print(message, flush=True)


def policy_obs(obs):
    return obs["policy"] if isinstance(obs, dict) else obs


def make_env() -> ENMAEnv:
    env_cfg = parse_env_cfg(TASK_ID, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    env_cfg.use_human_pov_camera = not args.no_affect
    if not args.no_affect:
        env_cfg.scene = ENMAInteractionSceneCfg(num_envs=args.num_envs, env_spacing=15.0)
    # render_mode="rgb_array" is required for Isaac Lab to expose the camera tensors
    return ENMAEnv(cfg=env_cfg, render_mode=None if args.no_affect else "rgb_array")


def load_caesar_or_none(device) -> torch.nn.Module | None:
    """Caesar, or None when training without the affective bonus or when its weights are missing."""
    if args.no_affect:
        return None
    if not CAESAR_CKPT.exists():
        if args.caesar_ckpt:   # a path given on the command line must exist
            raise FileNotFoundError(f"Caesar weights not found: {CAESAR_CKPT}")
        log(f"[Caesar] WARNING: no weights at {CAESAR_CKPT}; training continues without the affective bonus.")
        return None
    log(f"[Caesar] loading {CAESAR_CKPT}")
    return load_caesar(CAESAR_CKPT, device)


def avoidance_term(env: ENMAEnv, actions: torch.Tensor) -> torch.Tensor:
    robot_pos = env.scene["robot"].data.root_pos_w[:, :2]
    distance = torch.norm(env.human_pos - robot_pos, dim=1)
    return avoidance_reward(actions, distance, env.env_scenarios)


def collect_rollout(env: ENMAEnv, policy: ENMAPolicy, buffer: RolloutBuffer, obs: torch.Tensor, num_steps: int,
                    caesar: torch.nn.Module | None) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run `num_steps` steps in every environment. Returns the last observation and the captured camera frames."""
    frames: list[torch.Tensor] = []
    for step in range(num_steps):
        with torch.no_grad():
            actions, log_probs, value = policy.act_and_evaluate(obs)
        next_obs, reward, terminated, truncated, _ = env.step(actions)
        with torch.no_grad():
            reward = reward + avoidance_term(env, actions)
        if caesar is not None and step % CAPTURE_EVERY_STEPS == 0:
            frames.append(camera_to_frames(env.scene["human_pov_camera"].data.output["rgb"]).cpu())
        done = terminated | truncated
        buffer.add(obs, actions, log_probs, value, reward, done)
        obs = policy_obs(next_obs)
        reset_ids = done.nonzero(as_tuple=False).flatten()
        if len(reset_ids) > 0:
            policy.reset(reset_ids)   # membrane potentials start from zero in a new episode
    return obs, frames


def log_minibatch(policy_loss: torch.Tensor, value_loss: torch.Tensor, entropy: torch.Tensor, ratio: torch.Tensor,
                  returns: torch.Tensor) -> None:
    """Two log lines per minibatch, in the format that `tests/evaluation/plot_metrics.py` reads."""
    log(f"policy_loss={policy_loss.item():.4f} value_loss={value_loss.item():.4f} "
        f"entropy={entropy.mean().item():.4f} ratio_max={ratio.max().item():.4f} ratio_min={ratio.min().item():.4f}")
    log(f"  return_:   min={returns.min().item():.3f} max={returns.max().item():.3f} mean={returns.mean().item():.3f}")


def ppo_update(policy: ENMAPolicy, optimizer: torch.optim.Optimizer, buffer: RolloutBuffer, returns: torch.Tensor,
               advantages: torch.Tensor, cfg, iteration: int) -> float:
    """PPO with the clipped surrogate objective. Returns the last minibatch loss."""
    loss = torch.zeros(())
    for _ in range(cfg.num_learning_epochs):
        for batch in buffer.minibatches(returns, advantages, batch_size=cfg.mini_batch_size, device=policy.device):
            policy.reset()
            new_log_prob, new_value, entropy = policy.evaluate(batch.obs, batch.action)
            ratio = torch.exp(new_log_prob - batch.log_prob)
            clipped_ratio = torch.clamp(ratio, 1 - cfg.clip_param, 1 + cfg.clip_param)
            policy_loss = -torch.min(ratio * batch.advantage, clipped_ratio * batch.advantage).mean()
            value_loss = F.mse_loss(new_value, batch.return_)
            loss = policy_loss + cfg.value_loss_coef * value_loss - cfg.entropy_coef * entropy.mean()
            log_minibatch(policy_loss, value_loss, entropy, ratio, batch.return_)

            optimizer.zero_grad()
            loss.backward()
            for name, param in policy.named_parameters():
                if param.grad is not None and torch.isnan(param.grad).any():
                    raise RuntimeError(f"NaN gradient in {name} at iteration {iteration}")
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=cfg.max_grad_norm)
            optimizer.step()
    return float(loss)


def train() -> None:
    torch.manual_seed(args.seed)
    env = make_env()
    device = env.device
    policy = ENMAPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, num_envs=args.num_envs, device=device)
    if args.resume:
        log(f"[Resume] loading {args.resume}")
        policy.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))
    caesar = load_caesar_or_none(device)

    runner_cfg = ENMAPPORunnerCfg()
    cfg = runner_cfg.algorithm
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)
    buffer = RolloutBuffer()
    checkpoint_dir = REPO_ROOT / "src" / "ENMAmiddle" / "checkpoints" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    obs = policy_obs(env.reset()[0])
    valence = torch.zeros(args.num_envs)   # Caesar's values in the last subwindow, carried across rollouts
    arousal = torch.zeros(args.num_envs)

    progress = tqdm(range(runner_cfg.max_iterations), desc="Training", unit="iter", dynamic_ncols=True)
    for it in progress:
        obs, frames = collect_rollout(env, policy, buffer, obs, runner_cfg.num_steps_per_env, caesar)

        mean_bonus = 0.0
        if frames:
            clips = torch.stack(frames, dim=0).permute(1, 0, 2, 3)   # (envs, frames, height, width)
            affect = rollout_affect_bonus(caesar, clips, runner_cfg.num_steps_per_env, valence, arousal, device)
            for t in range(runner_cfg.num_steps_per_env):
                buffer.rewards[t] = buffer.rewards[t] + affect.step_bonus[t].to(buffer.rewards[t].dtype)
            valence, arousal, mean_bonus = affect.valence, affect.arousal, affect.mean_bonus
        # This line is also parsed by tests/evaluation/plot_metrics.py
        log(f"\n[Iter {it:04d}/{runner_cfg.max_iterations:04d}] Valence: {valence.mean():+.4f} | "
            f"Arousal: {arousal.mean():+.4f} | Bonus: {mean_bonus:.4f}")

        with torch.no_grad():   # value of the state after the last step, for the GAE bootstrap
            last_value = policy.critic(policy._move_obs(obs)).squeeze(-1).cpu()
        returns, advantages = compute_gae(buffer, last_value, gamma=cfg.gamma, lam=cfg.lam)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        loss = ppo_update(policy, optimizer, buffer, returns, advantages, cfg, it)
        buffer.clear()

        if (it + 1) % runner_cfg.save_interval == 0 or (it + 1) == runner_cfg.max_iterations:
            checkpoint = checkpoint_dir / f"model_{it + 1}.pt"
            torch.save(policy.state_dict(), checkpoint)
            log(f"[Checkpoint] saved {checkpoint}")
        progress.set_postfix({"loss": f"{loss:.3f}", "affect": f"{mean_bonus:.3f}",
                              "V": f"{valence.mean():+.3f}", "A": f"{arousal.mean():+.3f}"})

    env.close()


if __name__ == "__main__":
    train()
    simulation_app.close()
