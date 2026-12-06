"""Run the ENMA policy on one observation and print its six corrections. Needs only PyTorch and snnTorch.

  python src/demo_policy.py                                  # untrained weights: shows the data flow, not the behaviour
  python src/demo_policy.py --checkpoint path/to/model.pt    # a trained ENMA checkpoint
  python src/demo_policy.py --human_x 0.8 --human_y 0.3      # change the situation
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ENMAmiddle.model.enma_policy import ACT_DIM, OBS_DIM, ENMAPolicy   # noqa: E402
from ENMAmiddle.model.enma_snn import ACTION_BOUNDS   # noqa: E402

NEAR_DISTANCE_M = 1.5   # the task state is 2.0 when the person is closer than this
OBSERVATION_NAMES = ("command vx", "command vy", "command yaw rate", "robot vx", "robot vy", "robot yaw rate",
                     "person x", "person y", "person vx", "person vy", "task state", "distance")
CORRECTION_NAMES = ("velocity x (m/s)", "velocity y (m/s)", "velocity z (m/s)", "roll (rad)", "pitch (rad)", "yaw (rad)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print ENMA's corrections for one situation")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Trained ENMA checkpoint (state_dict).")
    parser.add_argument("--command", type=float, nargs=3, default=(0.5, 0.0, 0.0), metavar=("VX", "VY", "YAW"))
    parser.add_argument("--robot_velocity", type=float, nargs=3, default=(0.5, 0.0, 0.0), metavar=("VX", "VY", "YAW"))
    parser.add_argument("--human_x", type=float, default=1.2, help="Person's position ahead of the robot (m).")
    parser.add_argument("--human_y", type=float, default=0.0, help="Person's position to the left of the robot (m).")
    parser.add_argument("--human_velocity", type=float, nargs=2, default=(-0.5, 0.0), metavar=("VX", "VY"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    distance = math.hypot(args.human_x, args.human_y)
    task_state = 2.0 if distance < NEAR_DISTANCE_M else 1.0
    observation = [*args.command, *args.robot_velocity, args.human_x, args.human_y, *args.human_velocity,
                   task_state, distance]

    torch.manual_seed(0)
    policy = ENMAPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, num_envs=1, device="cpu")
    if args.checkpoint is None:
        print("No checkpoint given: the weights are untrained, so the numbers only show the data flow.\n")
    else:
        policy.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        print(f"Loaded {args.checkpoint}\n")

    correction = policy.act(torch.tensor([observation]), deterministic=True)[0]
    print("Observation (12 values)")
    for name, value in zip(OBSERVATION_NAMES, observation):
        print(f"  {name:<18}{value:+.3f}")
    print("\nCorrection (6 values, each inside its bound)")
    for name, value, bound in zip(CORRECTION_NAMES, correction.tolist(), ACTION_BOUNDS):
        print(f"  {name:<18}{value:+.4f}   bound +-{bound}")
    command = [c + d for c, d in zip(args.command, correction[:3].tolist())]
    print(f"\nCommand sent to the walking controller: vx {command[0]:+.3f}, vy {command[1]:+.3f}, "
          f"third channel {command[2]:+.3f}")


if __name__ == "__main__":
    main()
