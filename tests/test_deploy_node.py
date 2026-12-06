"""The parts of the robot node that do not need ROS: building the observation and limiting the command."""
import pytest

from enma_inference_node_perception import NEAR_DISTANCE_M, OBS_DIM, build_observation, clamp, command_from_action


def test_observation_has_the_layout_used_in_training():
    obs = build_observation((0.5, 0.0, 0.1), (0.4, 0.0, 0.05), (3.0, 4.0), (-0.2, 0.1))
    assert len(obs) == OBS_DIM
    assert obs[:3] == [0.5, 0.0, 0.1] and obs[3:6] == [0.4, 0.0, 0.05]
    assert obs[6:8] == [3.0, 4.0] and obs[8:10] == [-0.2, 0.1]
    assert obs[10] == 1.0 and obs[11] == pytest.approx(5.0)


def test_task_state_switches_when_the_person_is_near():
    near = build_observation((0, 0, 0), (0, 0, 0), (NEAR_DISTANCE_M - 0.1, 0.0), (0, 0))
    assert near[10] == 2.0


def test_without_a_person_the_nine_other_inputs_are_zero():
    obs = build_observation((0.5, 0.1, 0.2), (0.4, 0.0, 0.0), None, None)
    assert obs == [0.5, 0.1, 0.2] + [0.0] * 9


def test_commands_are_clamped_to_the_safety_limits():
    command = command_from_action([5.0, -5.0, 5.0, -5.0, 0.1, 0.2])
    assert command == {"linear_x": 1.0, "linear_y": -1.0, "linear_z": 0.6,
                       "angular_x": -0.6, "angular_y": 0.1, "angular_z": 0.2}
    assert clamp(0.3, 1.0) == 0.3
