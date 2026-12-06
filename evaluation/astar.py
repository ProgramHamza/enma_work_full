"""A* planner used as the navigation baseline, and the conversion of its next waypoint into a velocity command."""
from __future__ import annotations

import heapq
import math

NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
GOAL_TOLERANCE_CELLS = 2.0   # the search stops this close to the goal cell
LOOKAHEAD_CELLS = 1.5        # the returned waypoint is the first path cell further than this from the robot
MAX_SPEED = 1.0              # m/s
YAW_GAIN = 2.0               # yaw rate per radian of heading error


class AStarPlanner:
    """8-connected A* on a square grid centred on the world origin, with the person as a circular obstacle."""

    def __init__(self, grid_size: float = 20.0, resolution: float = 0.2, human_radius: float = 0.6) -> None:
        self.resolution = resolution
        self.cells = int(grid_size / resolution)
        self.origin = -grid_size / 2.0
        # int() truncates: with the default values 0.6 / 0.2 is just below 3 in floating point, so this is 2 cells
        self.human_radius_cells = int(human_radius / resolution)

    def to_grid(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.origin) / self.resolution), int((y - self.origin) / self.resolution)

    def to_world(self, cell_x: int, cell_y: int) -> tuple[float, float]:
        return cell_x * self.resolution + self.origin, cell_y * self.resolution + self.origin

    def inside(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.cells and 0 <= cell[1] < self.cells

    def plan(self, start_x: float, start_y: float, goal_x: float, goal_y: float,
             human_x: float, human_y: float) -> tuple[float, float]:
        """Next waypoint (world coordinates) on the shortest path from the robot to the goal around the person.

        Falls back to the goal itself when the robot is outside the grid or no path exists.
        """
        start, goal, human = self.to_grid(start_x, start_y), self.to_grid(goal_x, goal_y), self.to_grid(human_x, human_y)
        if not self.inside(start):
            return goal_x, goal_y

        open_set = [(0.0, start)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        cost = {start: 0.0}
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal or math.dist(current, goal) < GOAL_TOLERANCE_CELLS:
                return self._first_waypoint(current, came_from, start, (goal_x, goal_y))
            for step_x, step_y in NEIGHBOURS:
                neighbour = (current[0] + step_x, current[1] + step_y)
                if not self.inside(neighbour) or math.dist(neighbour, human) <= self.human_radius_cells:
                    continue
                new_cost = cost[current] + math.hypot(step_x, step_y)
                if neighbour not in cost or new_cost < cost[neighbour]:
                    came_from[neighbour] = current
                    cost[neighbour] = new_cost
                    heapq.heappush(open_set, (new_cost + math.dist(neighbour, goal), neighbour))
        return goal_x, goal_y

    def _first_waypoint(self, end: tuple[int, int], came_from: dict, start: tuple[int, int],
                        goal_xy: tuple[float, float]) -> tuple[float, float]:
        path = []
        cell = end
        while cell in came_from:
            path.append(cell)
            cell = came_from[cell]
        path.reverse()
        for cell in path:
            if math.dist(cell, start) > LOOKAHEAD_CELLS:
                return self.to_world(*cell)
        return self.to_world(*path[-1]) if path else goal_xy


def velocity_command(waypoint_xy: tuple[float, float], robot_xy: tuple[float, float],
                     robot_yaw: float) -> tuple[float, float, float]:
    """(vx, vy, yaw rate) in the robot frame that moves the robot towards `waypoint_xy`.

    The speed is the distance to the waypoint, at most `MAX_SPEED`; the robot never drives backwards.
    """
    delta_x, delta_y = waypoint_xy[0] - robot_xy[0], waypoint_xy[1] - robot_xy[1]
    heading_error = (math.atan2(delta_y, delta_x) - robot_yaw + math.pi) % (2 * math.pi) - math.pi
    speed = min(MAX_SPEED, math.hypot(delta_x, delta_y))
    return max(0.0, speed * math.cos(heading_error)), speed * math.sin(heading_error), YAW_GAIN * heading_error
