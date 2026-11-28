import math
from env.dynamics import ACTIONS


class RuleFSMAgent:
    """1. Rule-based state machine (baseline): follow, wait/hold band, or avoid obstacle."""

    def __init__(self, desired_band: tuple[float, float] = (2.0, 4.5), avoid_radius: float = 2.2):
        self.d_min, self.d_max = desired_band
        self.avoid_radius = avoid_radius
        self.state = "follow"

    def reset(self) -> None:
        self.state = "follow"

    def act(self, obs: dict[str, float]) -> int:
        obs_dist = obs["obs_dist"]
        dist = obs["player_dist"]

        if obs_dist < self.avoid_radius:
            self.state = "avoid"
        elif dist > self.d_max:
            self.state = "follow"
        else:
            self.state = "hold"

        if self.state == "avoid":
            # Move perpendicular/away from nearest obstacle direction
            away_angle = obs["obs_dy"] + math.pi
            if abs(math.sin(away_angle)) >= abs(math.cos(away_angle)):
                return ACTIONS.index("up" if math.sin(away_angle) > 0 else "down")
            return ACTIONS.index("right" if math.cos(away_angle) > 0 else "left")

        if self.state == "follow":
            rx, ry = obs["rel_x"], obs["rel_y"]
            if abs(rx) >= abs(ry):
                return ACTIONS.index("right" if rx >= 0 else "left")
            return ACTIONS.index("up" if ry >= 0 else "down")

        # hold / wait
        if dist < self.d_min:
            rx, ry = obs["rel_x"], obs["rel_y"]
            if abs(rx) >= abs(ry):
                return ACTIONS.index("left" if rx >= 0 else "right")
            return ACTIONS.index("down" if ry >= 0 else "up")
        return ACTIONS.index("stay")
