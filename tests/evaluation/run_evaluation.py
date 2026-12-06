"""Evaluate ENMA against its two baselines in Isaac Lab.

Six configurations are run in the same environment (`Isaac-ENMA-Go2-v0`) on the same seeded episodes:

  A* Baseline                          A* planner command, no correction
  Nominal Baseline                     the environment's nominal command, no correction
  ENMA (best total return) + A*        A* planner command + ENMA correction
  ENMA (best total return) + Nominal   nominal command + ENMA correction
  ENMA (best affective reward) + A*    as above, with the second checkpoint
  ENMA (best affective reward) + Nominal

Usage (from the repository root, inside an Isaac Lab Python environment):

  python tests/evaluation/run_evaluation.py --headless \
      --enma_return_ckpt checkpoints/enma/model_2671.pt \
      --enma_affect_ckpt checkpoints/enma/model_5550.pt \
      --caesar_ckpt checkpoints/caesar/best_model.pth
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Location of the unitree_rl_lab sources; override with $UNITREE_RL_LAB_SRC if it lives elsewhere.
UNITREE_SRC = Path(os.environ.get("UNITREE_RL_LAB_SRC", str(REPO_ROOT / "unitree_rl_lab" / "source")))
for path in (REPO_ROOT / "src", REPO_ROOT / "tests", UNITREE_SRC, UNITREE_SRC / "unitree_rl_lab"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher   # noqa: E402

CHECKPOINTS = REPO_ROOT / "checkpoints"
parser = argparse.ArgumentParser(description="Evaluate ENMA against the A* and Nominal baselines")
parser.add_argument("--ll_policy", default=str(CHECKPOINTS / "low_level_locomotion" / "policy.pt"),
                    help="Low-level walking policy (TorchScript).")
parser.add_argument("--enma_return_ckpt", default=str(CHECKPOINTS / "enma" / "model_2671.pt"),
                    help="ENMA checkpoint with the best total return.")
parser.add_argument("--enma_affect_ckpt", default=str(CHECKPOINTS / "enma" / "model_5550.pt"),
                    help="ENMA checkpoint with the best affective reward.")
parser.add_argument("--caesar_ckpt", default=os.environ.get("ENMA_CAESAR_CKPT", str(CHECKPOINTS / "caesar" / "best_model.pth")),
                    help="Caesar weights, used to score valence and arousal.")
parser.add_argument("--no_affect", action="store_true", help="Skip the camera and the valence / arousal scores.")
parser.add_argument("--episodes", type=int, default=15, help="Episodes per configuration.")
parser.add_argument("--idle_prob", type=float, default=0.3, help="Probability that the robot gets no navigation target.")
parser.add_argument("--human_ignore_prob", type=float, default=0.5,
                    help="Probability that the person ignores the robot instead of following the Social Force Model.")
parser.add_argument("--deterministic", action="store_true", help="Use the mean of the policy instead of a sample.")
parser.add_argument("--out_dir", default=str(REPO_ROOT / "tests" / "evaluation" / "results"), help="Directory for the outputs.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
# The scene always contains the person's camera, so cameras must be enabled before the app starts,
# also in headless mode and also with --no_affect (which only skips the scoring).
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym   # noqa: E402  (Isaac Lab modules can only be imported after the app starts)
import numpy as np        # noqa: E402
import torch              # noqa: E402
import unitree_rl_lab.tasks   # noqa: E402,F401  (registers Isaac-ENMA-Go2-v0)
from isaaclab.utils.math import euler_xyz_from_quat   # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg        # noqa: E402
from unitree_rl_lab.tasks.locomotion.robots.go2.enma_env_cfg import ENMAInteractionSceneCfg   # noqa: E402

from caesar.model import EpisodeAffectScorer, camera_to_frames, load_caesar   # noqa: E402
from ENMAmiddle.model.enma_policy import ACT_DIM, OBS_DIM, ENMAPolicy          # noqa: E402
from ENMAmiddle.rewards.affect_bonus import CAPTURE_EVERY_STEPS               # noqa: E402
from evaluation.astar import AStarPlanner, velocity_command                   # noqa: E402
from evaluation.metrics import COLLISION_DISTANCE_M, STEP_DT, aggregate       # noqa: E402
from evaluation.protocol import (                                             # noqa: E402
    BASE_SEED, FALL_HEIGHT_M, IDLE_EPISODE_STEPS, MAX_STEPS, episode_conditions)

TASK_ID = "Isaac-ENMA-Go2-v0"
PLANAR_CORRECTION_LIMIT = 1.0    # clamp on the sampled corrections of vx and vy
OTHER_CORRECTION_LIMIT = 0.6     # clamp on the other four corrections

CONFIGURATIONS = (   # (label, checkpoint key or None, use the A* planner)
    ("ENMA (best affective reward) + A*", "affect", True),
    ("ENMA (best affective reward) + Nominal", "affect", False),
    ("A* Baseline", None, True),
    ("ENMA (best total return) + A*", "return", True),
    ("ENMA (best total return) + Nominal", "return", False),
    ("Nominal Baseline", None, False),
)


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_env():
    env_cfg = parse_env_cfg(TASK_ID, num_envs=1)
    physx = env_cfg.sim.physx
    physx.gpu_max_rigid_contact_count = 2**18
    physx.gpu_max_rigid_patch_count = 2**13
    physx.gpu_found_lost_pairs_capacity = 2**13
    physx.gpu_found_lost_aggregate_pairs_capacity = 2**13
    physx.gpu_total_aggregate_pairs_capacity = 2**13
    physx.gpu_collision_stack_size = 2**20
    physx.gpu_heap_capacity = 2**20
    physx.gpu_temp_buffer_capacity = 2**20
    # Longer than MAX_STEPS, so the environment itself never ends an episode on time: the loop below does
    env_cfg.episode_length_s = 600.0
    env_cfg.use_human_pov_camera = not args.no_affect
    if not args.no_affect:
        env_cfg.scene = ENMAInteractionSceneCfg(num_envs=1, env_spacing=15.0)
    return gym.make(TASK_ID, cfg=env_cfg, render_mode=None if args.no_affect else "rgb_array")


def load_ll_policy(path: str, device):
    policy = torch.jit.load(path, map_location=device).eval()
    with torch.no_grad():
        out = policy(torch.zeros((1, 48), device=device))
    if out.shape[1] != 12:
        raise ValueError(f"walking policy must output 12 joint targets, got {tuple(out.shape)}")
    return policy


def load_enma(path: str, device) -> ENMAPolicy:
    """Load an ENMA checkpoint: a state_dict, optionally wrapped under `state_dict` or `model_state_dict`."""
    state = torch.load(path, map_location=device, weights_only=True)
    for key in ("state_dict", "model_state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    if state["log_std"].shape[0] != ACT_DIM:
        raise ValueError(f"{path}: expected {ACT_DIM} corrections, the checkpoint has {state['log_std'].shape[0]}")
    policy = ENMAPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, num_envs=1, device=device)
    policy.load_state_dict(state)
    return policy.eval()


def robot_xy(env) -> np.ndarray:
    return env.unwrapped.scene["robot"].data.root_pos_w[0, :2].detach().cpu().numpy()


def human_xy(env) -> np.ndarray:
    origin = env.unwrapped.scene.env_origins[0, :2].detach().cpu().numpy()
    return env.unwrapped.human_pos[0, :2].detach().cpu().numpy() + origin


def robot_roll_pitch_yaw(env) -> tuple[float, float, float]:
    roll, pitch, yaw = euler_xyz_from_quat(env.unwrapped.scene["robot"].data.root_quat_w)
    return roll[0].item(), pitch[0].item(), yaw[0].item()


def planner_command(env, planner: AStarPlanner) -> np.ndarray:
    """The A* command (vx, vy, yaw rate) towards the robot's current target, around the person."""
    base = env.unwrapped
    origin = base.scene.env_origins[0, :2].detach().cpu().numpy()
    goal = base.robot_endpoints[0, base.robot_target_idx[0].item()].detach().cpu().numpy() + origin
    position = robot_xy(env)
    person = human_xy(env)
    waypoint = planner.plan(position[0], position[1], goal[0], goal[1], person[0], person[1])
    w, x, y, z = base.scene["robot"].data.root_quat_w[0].detach().cpu().numpy()
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array(velocity_command(waypoint, (position[0], position[1]), yaw), dtype=np.float32)


def choose_action(env, policy: ENMAPolicy | None, planner: AStarPlanner | None, device) -> torch.Tensor:
    """The 6-D action for one step.

    The environment executes `nav_cmd + action[:3]`, where `nav_cmd` is its own nominal command. To run the A*
    command instead, the action first replaces `nav_cmd` by the planner's command. ENMA's correction is then
    added on top, and ENMA observes the command it corrects.
    """
    action = torch.zeros((1, ACT_DIM), device=device)
    obs = env.unwrapped.observation_manager.compute_group("policy")
    if planner is not None:
        command = torch.tensor(planner_command(env, planner), device=device)
        # `nav_cmd` is the value from the previous step; the environment updates it (smoothed) inside this step,
        # so the executed command differs from the planner's by that one-step change.
        action[0, :3] = command - env.unwrapped.nav_cmd[0, :3]
        obs = obs.clone()
        obs[0, :3] = command
    if policy is not None:
        correction = torch.nan_to_num(policy.act(obs, deterministic=args.deterministic))
        correction[:, :2] = correction[:, :2].clamp(-PLANAR_CORRECTION_LIMIT, PLANAR_CORRECTION_LIMIT)
        correction[:, 2:] = correction[:, 2:].clamp(-OTHER_CORRECTION_LIMIT, OTHER_CORRECTION_LIMIT)
        action = action + correction
    return action


def run_episode(env, policy: ENMAPolicy | None, use_astar: bool, caesar, device) -> dict:
    """One episode. Ends on a fall, when every waypoint is reached, or at the time limit."""
    base = env.unwrapped
    assigned = int(base.robot_trips[0].item())          # 0 when the robot has no navigation target
    remaining = assigned
    planner = AStarPlanner() if use_astar and assigned > 0 else None
    scorer = EpisodeAffectScorer(caesar, device) if caesar is not None else None
    previous_xy = robot_xy(env)
    state = {"path_m": 0.0, "max_roll": 0.0, "max_pitch": 0.0, "max_yaw": 0.0,
             "min_h_dist": float(np.linalg.norm(previous_xy - human_xy(env)))}

    def result(steps: int, success: bool = False, fell: bool = False, timed_out: bool = False) -> dict:
        valence, arousal = (scorer.result() if scorer is not None else None) or (None, None)
        return dict(success=success, fell=fell, timed_out=timed_out, idle=assigned == 0, steps=steps, **state,
                    valence=valence, arousal=arousal, waypoints_completed=assigned - remaining,
                    waypoints_attempted=assigned)

    max_steps = MAX_STEPS if assigned > 0 else IDLE_EPISODE_STEPS
    for step in range(max_steps):
        _, _, terminated, truncated, _ = env.step(choose_action(env, policy, planner, device))
        if bool(terminated) or bool(truncated):
            # The environment has already reset itself, so its state now belongs to the next episode. Its own time
            # limit is longer than this loop, so the termination can only be a fall or an orientation limit.
            return result(step + 1, fell=True)

        position = robot_xy(env)
        state["path_m"] += float(np.linalg.norm(position - previous_xy))
        previous_xy = position.copy()
        state["min_h_dist"] = min(state["min_h_dist"], float(np.linalg.norm(position - human_xy(env))))
        roll, pitch, yaw = robot_roll_pitch_yaw(env)
        state["max_roll"] = max(state["max_roll"], abs(roll))
        state["max_pitch"] = max(state["max_pitch"], abs(pitch))
        state["max_yaw"] = max(state["max_yaw"], abs(yaw))
        if scorer is not None and step % CAPTURE_EVERY_STEPS == 0:
            scorer.add_frame(camera_to_frames(base.scene["human_pov_camera"].data.output["rgb"])[0])

        if base.scene["robot"].data.root_pos_w[0, 2].item() < FALL_HEIGHT_M:
            return result(step + 1, fell=True)
        remaining = min(remaining, int(base.robot_trips[0].item()))
        if assigned > 0 and remaining <= 0:
            return result(step + 1, success=True)
    return result(max_steps, timed_out=assigned > 0)   # an episode without a target simply ends after 20 s


def reset_episode(env, seed: int, scenario: int, ignores_robot: bool) -> None:
    """Start a seeded episode and clear the state the environment carries over from the previous one."""
    base = env.unwrapped
    fix_seed(seed)
    base.forced_scenario = scenario
    env.reset()
    base.human_mode[:] = 1.0 if ignores_robot else 0.0
    base.pause_timer[:] = 0.0
    base.burst_timer[:] = 0.0
    if hasattr(base, "smoothed_nav_cmd"):
        base.smoothed_nav_cmd[:] = 0.0


def evaluate(env, label: str, policy: ENMAPolicy | None, use_astar: bool, caesar, device) -> list[dict]:
    print(f"\n=== {label} ===", flush=True)
    results = []
    for episode in range(args.episodes):
        seed = BASE_SEED + episode
        scenario, ignores_robot = episode_conditions(seed, args.idle_prob, args.human_ignore_prob)
        reset_episode(env, seed, scenario, ignores_robot)
        if policy is not None:
            policy.reset()
        outcome = run_episode(env, policy, use_astar, caesar, device)
        outcome.update(label=label, seed=seed, scenario=scenario, human_ignores_robot=ignores_robot)
        results.append(outcome)
        status = ("completed" if outcome["success"] else "fell" if outcome["fell"]
                  else "no target, 20 s" if outcome["idle"] else "time limit")
        collided = " (collision)" if outcome["min_h_dist"] < COLLISION_DISTANCE_M else ""
        print(f"  episode {episode + 1:02d}/{args.episodes} seed {seed}: {status}{collided}, "
              f"{outcome['waypoints_completed']}/{outcome['waypoints_attempted']} waypoints, "
              f"{outcome['steps'] * STEP_DT:.0f} s", flush=True)
    return results


def save(results: list[dict], tables: dict[str, dict[str, str]]) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    labels = list(tables)
    metrics = list(next(iter(tables.values())))
    settings = {"generated": stamp, "episodes": args.episodes, "base_seed": BASE_SEED, "ll_policy": args.ll_policy,
                "enma_return_ckpt": args.enma_return_ckpt, "enma_affect_ckpt": args.enma_affect_ckpt,
                "caesar_ckpt": None if args.no_affect else args.caesar_ckpt, "idle_prob": args.idle_prob,
                "human_ignore_prob": args.human_ignore_prob, "deterministic": args.deterministic}

    with open(out_dir / f"evaluation_raw_{stamp}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with open(out_dir / f"evaluation_comparison_{stamp}.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Metric", *labels])
        writer.writeheader()
        writer.writerows({"Metric": metric, **{label: tables[label][metric] for label in labels}} for metric in metrics)
    lines = ["# Evaluation results", "", *(f"- {key}: {value}" for key, value in settings.items()), "",
             "| Metric | " + " | ".join(labels) + " |", "| :--- | " + " | ".join([":---:"] * len(labels)) + " |",
             *("| " + metric + " | " + " | ".join(tables[label][metric] for label in labels) + " |" for metric in metrics)]
    (out_dir / f"evaluation_table_{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out_dir / f"evaluation_summary_{stamp}.json", "w", encoding="utf-8") as handle:
        json.dump({**settings, "tables": tables, "episodes_raw": results}, handle, indent=2)
    print("\n".join(lines), flush=True)
    print(f"\nOutputs written to {out_dir}", flush=True)


def main() -> None:
    required = [args.ll_policy, args.enma_return_ckpt, args.enma_affect_ckpt]
    required += [] if args.no_affect else [args.caesar_ckpt]
    missing = [path for path in required if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("missing model files: " + ", ".join(missing))

    # One environment is reused for every configuration: Isaac Sim cannot create a second one in the same process
    env = create_env()
    device = env.unwrapped.device
    try:
        env.unwrapped.ll_policy = load_ll_policy(args.ll_policy, device)
        policies = {"return": load_enma(args.enma_return_ckpt, device),
                    "affect": load_enma(args.enma_affect_ckpt, device)}
        caesar = None if args.no_affect else load_caesar(Path(args.caesar_ckpt), device)
        results = {label: evaluate(env, label, policies.get(key), use_astar, caesar, device)
                   for label, key, use_astar in CONFIGURATIONS}
    finally:
        env.close()
    save([row for rows in results.values() for row in rows], {label: aggregate(rows) for label, rows in results.items()})


if __name__ == "__main__":
    main()
    simulation_app.close()
