from itertools import product
import math
import numpy as np
from env.dynamics import ACTIONS, ACTION_DELTAS


class RolloutSearchAgent:
    """2. Model-based action-sequence search over a short lookahead horizon."""

    def __init__(
        self,
        horizon: int = 3,
        desired_band: tuple[float, float] = (2.0, 4.5),
        collision_radius: float = 1.0,
        dt: float = 0.1,
        move_speed: float = 4.5,
    ):
        self.horizon = horizon
        self.d_min, self.d_max = desired_band
        self.collision_radius = collision_radius
        self.dt = dt
        self.move_speed = move_speed

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, float]) -> int:
        # Lightweight local rollout approximation using relative player & nearest obstacle
        best_score = -float("inf")
        best_first_action = ACTIONS.index("stay")

        rel_x, rel_y = obs["rel_x"], obs["rel_y"]
        rel_vx, rel_vy = obs["rel_vx"], obs["rel_vy"]
        obs_dist = obs["obs_dist"]
        obs_angle = obs["obs_dy"]
        obs_x = math.cos(obs_angle) * obs_dist
        obs_y = math.sin(obs_angle) * obs_dist

        for seq in product(range(len(ACTIONS)), repeat=self.horizon):
            px, py = rel_x, rel_y
            ox, oy = obs_x, obs_y
            cx, cy = 0.0, 0.0
            vx, vy = 0.0, 0.0
            score = 0.0

            for step_idx, act_idx in enumerate(seq):
                dx_cmd, dy_cmd = ACTION_DELTAS[ACTIONS[act_idx]]
                norm = math.hypot(dx_cmd, dy_cmd)
                tx, ty = (dx_cmd / norm * self.move_speed, dy_cmd / norm * self.move_speed) if norm > 0 else (0.0, 0.0)
                alpha = min(1.0, self.dt * 6.0)
                vx = (1.0 - alpha) * vx + alpha * tx
                vy = (1.0 - alpha) * vy + alpha * ty
                cx += vx * self.dt
                cy += vy * self.dt

                # Relative motion update
                px += (rel_vx - vx) * self.dt
                py += (rel_vy - vy) * self.dt
                ox -= vx * self.dt
                oy -= vy * self.dt

                d_player = math.hypot(px - cx, py - cy)
                d_obs = math.hypot(ox - cx, oy - cy)
                discount = 0.9 ** step_idx

                if self.d_min <= d_player <= self.d_max:
                    score += discount * 2.0
                else:
                    target = (self.d_min + self.d_max) * 0.5
                    score -= discount * abs(d_player - target) * 0.8

                if d_obs < self.collision_radius + 0.6:
                    score -= discount * 10.0

            if score > best_score:
                best_score = score
                best_first_action = seq[0]

        return best_first_action
