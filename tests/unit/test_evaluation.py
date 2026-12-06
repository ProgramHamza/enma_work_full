"""The A* baseline planner, its velocity command, the episode conditions and the summary statistics."""
import math

import pytest

from ENMAmiddle.rewards.avoidance import SCENARIO_NAVIGATION
from evaluation.astar import AStarPlanner, velocity_command
from evaluation.metrics import aggregate, mean_sd
from evaluation.protocol import BASE_SEED, IDLE_SCENARIOS, episode_conditions

FAR_AWAY = (9999.0, 9999.0)


def episode(**overrides) -> dict:
    base = dict(success=False, fell=True, timed_out=False, idle=False, steps=1000, path_m=10.0, max_roll=0.1,
                max_pitch=0.2, max_yaw=0.3, min_h_dist=1.0, valence=0.1, arousal=-0.1, waypoints_completed=2,
                waypoints_attempted=14)
    return {**base, **overrides}


def idle_episode(**overrides) -> dict:
    return episode(**{"idle": True, "fell": False, "steps": 1000, "path_m": 0.5, "waypoints_completed": 0,
                      "waypoints_attempted": 0, **overrides})


def test_planner_heads_straight_for_the_goal_when_nothing_is_in_the_way():
    waypoint = AStarPlanner().plan(0.0, 0.0, 5.0, 0.0, *FAR_AWAY)
    assert waypoint[0] > 0.0 and abs(waypoint[1]) < 1e-9


def test_planner_goes_around_the_person():
    planner = AStarPlanner()
    waypoint = planner.plan(0.0, 0.0, 2.0, 0.0, 0.6, 0.0)   # person on the straight line, 0.6 m ahead
    assert abs(waypoint[1]) > 0.1
    person_cell = planner.to_grid(0.6, 0.0)
    assert math.dist(planner.to_grid(*waypoint), person_cell) > planner.human_radius_cells


def test_planner_falls_back_to_the_goal_when_the_robot_is_outside_the_grid():
    assert AStarPlanner().plan(50.0, 0.0, 1.0, 2.0, *FAR_AWAY) == (1.0, 2.0)


def test_velocity_command_drives_forward_towards_a_waypoint_ahead():
    vx, vy, yaw_rate = velocity_command((0.5, 0.0), (0.0, 0.0), 0.0)
    assert (vx, vy, yaw_rate) == pytest.approx((0.5, 0.0, 0.0))


def test_velocity_command_is_capped_and_never_reverses():
    vx, vy, yaw_rate = velocity_command((-10.0, 0.0), (0.0, 0.0), 0.0)   # waypoint straight behind
    assert vx == 0.0 and abs(yaw_rate) == pytest.approx(2.0 * math.pi)
    vx, vy, _ = velocity_command((0.0, 10.0), (0.0, 0.0), 0.0)            # waypoint to the left
    assert vx == pytest.approx(0.0, abs=1e-9) and vy == pytest.approx(1.0)


def test_episode_conditions_depend_only_on_the_seed():
    first = [episode_conditions(BASE_SEED + i, 0.3, 0.5) for i in range(15)]
    second = [episode_conditions(BASE_SEED + i, 0.3, 0.5) for i in range(15)]
    assert first == second
    assert all(scenario == SCENARIO_NAVIGATION or scenario in IDLE_SCENARIOS for scenario, _ in first)


def test_episode_conditions_follow_the_probabilities():
    assert all(episode_conditions(seed, 0.0, 0.0) == (SCENARIO_NAVIGATION, False) for seed in range(50))
    always = [episode_conditions(seed, 1.0, 1.0) for seed in range(50)]
    assert all(scenario in IDLE_SCENARIOS and ignores for scenario, ignores in always)
    idle_share = sum(scenario != SCENARIO_NAVIGATION for scenario, _ in
                     (episode_conditions(seed, 0.3, 0.5) for seed in range(4000))) / 4000
    assert idle_share == pytest.approx(0.3, abs=0.03)


def test_mean_sd_uses_the_population_standard_deviation():
    assert mean_sd([1.0, 3.0]) == "2.00 ± 1.00"
    assert mean_sd([]) == "n/a"


def test_aggregate_counts_waypoints_falls_and_collisions():
    table = aggregate([episode(), episode(min_h_dist=0.1, fell=False, timed_out=True, waypoints_completed=1,
                                          waypoints_attempted=12)])
    assert table["Waypoint Completion Rate"] == "3/26 (11.5%)"
    assert table["Falls"] == "1" and table["Fall Rate"] == "50.0%"
    assert table["Collisions"] == "1" and table["Timeouts"] == "1"
    assert table["Total Steps"] == "2000"
    assert table["Average Velocity (m/s)"] == "0.50"          # 20 m in 40 s
    assert table["Valence"] == "0.1000 ± 0.0000"


def test_idle_episodes_do_not_count_towards_the_navigation_measures():
    table = aggregate([episode(success=True, fell=False, steps=500), idle_episode(), idle_episode(fell=True)])
    assert table["Episodes (without target)"] == "3 (2)"
    assert table["Goal Completion Rate"] == "100.0%"           # 1 of 1 navigation episode
    assert table["Timeouts"] == "0"
    assert table["Navigation Time (s)"] == "10.00 ± 0.00"
    assert table["Waypoint Completion Rate"] == "2/14 (14.3%)"
    assert table["Falls"] == "1" and table["Fall Rate"] == "33.3%"   # falls are counted in every episode


def test_aggregate_with_only_idle_episodes_and_no_affect_scores():
    table = aggregate([idle_episode(valence=None, arousal=None)])
    assert table["Waypoint Completion Rate"] == "n/a" and table["Goal Completion Rate"] == "n/a"
    assert table["Navigation Time (s)"] == "n/a" and table["Average Velocity (m/s)"] == "n/a"
    assert table["Valence"] == "n/a"


def test_navigation_time_uses_completed_episodes_when_there_are_any():
    table = aggregate([episode(success=True, fell=False, steps=500), episode(steps=5000)])
    assert table["Navigation Time (s)"] == "10.00 ± 0.00"
    assert table["Goal Completion Rate"] == "50.0%"
