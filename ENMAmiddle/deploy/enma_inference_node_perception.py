#!/usr/bin/env python3
# =====================================================================================================================
# NOTE: THIS IS NOT THE ORIGINAL NODE THAT RAN ON THE ROBOT.
#
# On the Unitree Go2, ENMA ran together with a separate perception node that published the position and velocity of
# the nearby person relative to the robot, and the inference node read that topic. That version of the inference node
# was left on the robot's computer and was not copied off it. The file that survived, `enma_inference_node.py` (kept
# unchanged next to this one), is an earlier working version that fills the nine non-command inputs with zeros.
#
# This file is a re-implementation written afterwards. It has not been run on a robot. It is based on:
#   - `enma_inference_node.py`: controller handling, model loading, use of the policy mean, output clamping and the
#     layout of the published Twist message, all copied from it
#   - `ENMAmiddle/isaaclab_env/enma_env_cfg.py`: the order and meaning of the 12 observation values
#   - the author's description of the robot setup: a perception node publishing the person's relative position and
#     velocity (in the paper: a 360-degree camera with a YOLO detector matched to 3D LiDAR points)
#
# Assumptions, because the original is not available:
#   - topic names and message types: the person as `nav_msgs/Odometry` on `/enma/human_state` (position and linear
#     velocity relative to the robot), the robot's own velocity from `/sportmodestate` (`unitree_go/SportModeState`)
#   - a person message older than 0.5 s counts as "no person", and the nine inputs then fall back to zeros, which is
#     what the surviving node always sends
#   - the values are used in the frame in which the perception node publishes them
# =====================================================================================================================
"""ENMA inference node with perception input (re-implementation).

Subscribes to the remote controller, the robot's velocity and the person's relative position and velocity, builds
the 12-value observation used in training, runs the policy mean and publishes the 6-D command as a Twist.

Observation layout (as in the training environment):
  [0:3]   navigation command   vx, vy, yaw rate        (from the remote controller)
  [3:6]   robot velocity       vx, vy, yaw rate        (base frame)
  [6:8]   person position      x, y  relative to the robot
  [8:10]  person velocity      vx, vy relative to the robot
  [10]    task state           1.0 normally, 2.0 when the person is closer than 1.5 m
  [11]    distance to the person
"""
from __future__ import annotations

import math
import time
from pathlib import Path

try:  # ROS 2 is only present on the robot; the pure functions below can be tested without it
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
except ImportError:
    rclpy, Twist, Odometry, Node = None, None, None, object

try:
    from unitree_go.msg import SportModeState, WirelessController
except ImportError:
    SportModeState, WirelessController = None, None

MODEL_PATH = Path.home() / "enma_deploy" / "model_4650.pt"
HUMAN_TOPIC = "/enma/human_state"
ROBOT_STATE_TOPIC = "/sportmodestate"
CONTROLLER_TOPIC = "/wirelesscontroller"
COMMAND_TOPIC = "/cmd_vel"

VX_SCALE, VY_SCALE, YAW_SCALE = 0.5, 0.3, 0.8     # stick range [-1, 1] -> m/s, m/s, rad/s
OUT_LIN_MAX, OUT_ANG_MAX = 1.0, 0.6               # output clamps (safety), as in the surviving node
PUBLISH_RATE = 20.0                               # Hz
HUMAN_TIMEOUT_S = 0.5                             # older person messages are ignored
NEAR_DISTANCE_M = 1.5                             # task state switches to 2.0 below this distance
OBS_DIM, ACT_DIM = 12, 6
R2_MASK, L2_MASK = 0x0020, 0x0002                 # emergency stop / hold-to-run buttons


def build_observation(nav_cmd: tuple[float, float, float], robot_vel: tuple[float, float, float],
                      human_pos: tuple[float, float] | None, human_vel: tuple[float, float] | None) -> list[float]:
    """The 12 values the policy was trained on. With no person, the nine non-command values are zero."""
    if human_pos is None or human_vel is None:
        return [*nav_cmd] + [0.0] * (OBS_DIM - 3)
    distance = math.hypot(human_pos[0], human_pos[1])
    task_state = 2.0 if distance < NEAR_DISTANCE_M else 1.0
    return [*nav_cmd, *robot_vel, *human_pos, *human_vel, task_state, distance]


def clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def command_from_action(action: list[float]) -> dict[str, float]:
    """Map the six policy outputs to the Twist fields, with the surviving node's clamps."""
    return {
        "linear_x": clamp(action[0], OUT_LIN_MAX),    # vx
        "linear_y": clamp(action[1], OUT_LIN_MAX),    # vy
        "linear_z": clamp(action[2], OUT_ANG_MAX),    # static body yaw
        "angular_x": clamp(action[3], OUT_ANG_MAX),   # roll
        "angular_y": clamp(action[4], OUT_ANG_MAX),   # pitch
        "angular_z": clamp(action[5], OUT_ANG_MAX),   # turning yaw
    }


class ENMAPerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("enma_inference_node")
        import sys

        import torch

        sys.path.insert(0, str(Path.home() / "enma_deploy"))
        from model.enma_policy import ENMAPolicy

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.policy = ENMAPolicy(obs_dim=OBS_DIM, act_dim=ACT_DIM, num_envs=1, device=self.device)
        self.policy.load_state_dict(torch.load(str(MODEL_PATH), map_location=self.device, weights_only=True))
        self.policy.eval()

        self.nav_cmd = (0.0, 0.0, 0.0)
        self.robot_vel = (0.0, 0.0, 0.0)
        self.human_pos: tuple[float, float] | None = None
        self.human_vel: tuple[float, float] | None = None
        self.human_stamp = 0.0
        self.active = False

        self.cmd_pub = self.create_publisher(Twist, COMMAND_TOPIC, 10)
        self.create_subscription(Odometry, HUMAN_TOPIC, self.human_callback, 10)
        if WirelessController is not None:
            self.create_subscription(WirelessController, CONTROLLER_TOPIC, self.controller_callback, 10)
            self.create_subscription(SportModeState, ROBOT_STATE_TOPIC, self.robot_state_callback, 10)
        else:
            self.get_logger().warn("unitree_go messages not found: controller and robot state are not read")
        self.create_timer(1.0 / PUBLISH_RATE, self.inference_step)
        self.get_logger().info(f"ENMA node running at {PUBLISH_RATE} Hz, person state from {HUMAN_TOPIC}")

    def controller_callback(self, msg) -> None:
        if msg.keys & R2_MASK:                       # emergency stop
            self.nav_cmd, self.active = (0.0, 0.0, 0.0), False
            return
        self.active = bool(msg.keys & L2_MASK)       # hold L2 to move
        self.nav_cmd = (msg.ly * VX_SCALE, -msg.lx * VY_SCALE, -msg.rx * YAW_SCALE) if self.active else (0.0, 0.0, 0.0)

    def robot_state_callback(self, msg) -> None:
        self.robot_vel = (float(msg.velocity[0]), float(msg.velocity[1]), float(msg.yaw_speed))

    def human_callback(self, msg) -> None:
        self.human_pos = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))
        self.human_vel = (float(msg.twist.twist.linear.x), float(msg.twist.twist.linear.y))
        self.human_stamp = time.monotonic()

    def inference_step(self) -> None:
        fresh = time.monotonic() - self.human_stamp < HUMAN_TIMEOUT_S
        observation = build_observation(self.nav_cmd, self.robot_vel, self.human_pos if fresh else None,
                                        self.human_vel if fresh else None)
        torch = self.torch
        with torch.no_grad():                        # policy mean, no sampling
            obs = torch.tensor([observation], dtype=torch.float32, device=self.device)
            action = torch.nan_to_num(self.policy.actor(torch.clamp(obs, -100.0, 100.0)))[0].cpu().tolist()
        msg = Twist()
        if self.active:
            command = command_from_action(action)
            msg.linear.x, msg.linear.y, msg.linear.z = command["linear_x"], command["linear_y"], command["linear_z"]
            msg.angular.x, msg.angular.y, msg.angular.z = command["angular_x"], command["angular_y"], command["angular_z"]
        self.cmd_pub.publish(msg)


def main(args: list[str] | None = None) -> None:
    if rclpy is None:
        raise SystemExit("ROS 2 (rclpy) is not installed: this node runs on the robot's computer")
    rclpy.init(args=args)
    node = ENMAPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.cmd_pub.publish(Twist())                # stop the robot
        time.sleep(0.3)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
