"""Evaluation protocol: constants and the conditions of each episode. No simulator needed."""
from __future__ import annotations

import random

from ENMAmiddle.rewards.avoidance import SCENARIO_NAVIGATION

BASE_SEED = 1234              # episode i of every configuration is seeded with BASE_SEED + i
MAX_STEPS = 15000             # 300 s at 50 Hz
IDLE_EPISODE_STEPS = 1000     # 20 s: length of an episode in which the robot has no navigation target
FALL_HEIGHT_M = 0.15
IDLE_SCENARIOS = (0, 1, 2, 3)   # approach, stand, orbit, cross: the robot has no navigation target


def episode_conditions(seed: int, idle_prob: float, human_ignore_prob: float) -> tuple[int, bool]:
    """Scenario id of the episode and whether the person ignores the robot.

    Both are drawn from the episode seed alone, so every configuration gets the same conditions for episode i.
    The second value only has an effect in the navigation scenario.
    """
    draw = random.Random(seed)
    idle = draw.random() < idle_prob
    ignores_robot = draw.random() < human_ignore_prob
    return (draw.choice(IDLE_SCENARIOS) if idle else SCENARIO_NAVIGATION), ignores_robot
