"""Summary statistics of one evaluated configuration, computed from its per-episode results."""
from __future__ import annotations

import statistics

STEP_DT = 0.02              # seconds per environment step: decimation 4 x physics step 0.005 s (50 Hz)
COLLISION_DISTANCE_M = 0.2  # a collision is logged when the robot-person distance falls below this


def mean_sd(values: list[float], digits: int = 2) -> str:
    """`mean ± population SD`, or `n/a` for an empty list."""
    if not values:
        return "n/a"
    return f"{statistics.fmean(values):.{digits}f} ± {statistics.pstdev(values):.{digits}f}"


def aggregate(results: list[dict]) -> dict[str, str]:
    """Table column for one configuration. Each result is the dict returned by `run_episode`.

    Episodes in which the robot had no navigation target ("idle") count towards falls, collisions, distance,
    posture and affect, but not towards the navigation measures: waypoints, goal completion, timeouts, time,
    path length and velocity. Navigation time, path length and velocity are taken over the navigation episodes
    that completed every waypoint, or over all navigation episodes if none did.
    """
    count = len(results)
    navigation = [r for r in results if r["waypoints_attempted"] > 0]
    completed = [r for r in navigation if r["success"]] or navigation
    times = [r["steps"] * STEP_DT for r in completed]
    paths = [r["path_m"] for r in completed]
    falls = sum(1 for r in results if r["fell"])
    collisions = sum(1 for r in results if r["min_h_dist"] < COLLISION_DISTANCE_M)
    reached = sum(r["waypoints_completed"] for r in navigation)
    assigned = sum(r["waypoints_attempted"] for r in navigation)
    scored = [r for r in results if r.get("valence") is not None]

    def share(part: int, whole: int) -> str:
        return f"{part / whole * 100:.1f}%" if whole else "n/a"

    return {
        "Episodes (without target)": f"{count} ({count - len(navigation)})",
        "Waypoint Completion Rate": f"{reached}/{assigned} ({share(reached, assigned)})" if assigned else "n/a",
        "Goal Completion Rate": share(sum(1 for r in navigation if r["success"]), len(navigation)),
        "Navigation Time (s)": mean_sd(times),
        "Total Steps": str(sum(r["steps"] for r in results)),
        "Path Length (m)": mean_sd(paths),
        "Average Velocity (m/s)": f"{sum(paths) / sum(times):.2f}" if sum(times) > 0 else "n/a",
        "Min Human Distance (m)": mean_sd([r["min_h_dist"] for r in results]),
        "Falls": str(falls),
        "Fall Rate": share(falls, count),
        "Collisions": str(collisions),
        "Collision Rate": share(collisions, count),
        "Timeouts": str(sum(1 for r in navigation if r["timed_out"])),
        "Valence": mean_sd([r["valence"] for r in scored], 4),
        "Arousal": mean_sd([r["arousal"] for r in scored], 4),
        "Max Roll (rad)": mean_sd([r["max_roll"] for r in results], 4),
        "Max Pitch (rad)": mean_sd([r["max_pitch"] for r in results], 4),
        "Max Yaw (rad)": mean_sd([r["max_yaw"] for r in results], 4),
    }
