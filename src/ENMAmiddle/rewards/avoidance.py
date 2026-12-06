"""Hand-written avoidance term that the training loop adds to the reward.

It rewards sideways and forward correction when the person is close and the robot has no navigation target, adds
the same amount again in the crossing scenario, and penalises being within the danger radius.
"""
from __future__ import annotations

import torch

SCENARIO_CROSS = 3
SCENARIO_NAVIGATION = 4       # the only scenario in which the robot has a navigation target
CLOSE_DISTANCE_M = 1.8
DANGER_DISTANCE_M = 0.3
MOTION_GAIN = 5.0
DANGER_PENALTY = 8.0


def avoidance_reward(actions: torch.Tensor, distance: torch.Tensor, scenarios: torch.Tensor) -> torch.Tensor:
    """`actions`: (envs, 6) corrections; `distance`: (envs,) robot-person distance; `scenarios`: (envs,) ids.

    Returns the term for every environment, shape (envs,).
    """
    motion = torch.norm(actions[:, :2], dim=1)   # size of the planar correction
    close = distance < CLOSE_DISTANCE_M
    reward = torch.zeros_like(distance)
    idle_and_close = (scenarios != SCENARIO_NAVIGATION) & close
    reward[idle_and_close] = motion[idle_and_close] * MOTION_GAIN
    reward[distance < DANGER_DISTANCE_M] -= DANGER_PENALTY
    crossing_and_close = (scenarios == SCENARIO_CROSS) & close
    reward[crossing_and_close] += motion[crossing_and_close] * MOTION_GAIN
    return reward
