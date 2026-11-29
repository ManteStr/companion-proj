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
        proximity_margin: float = 1.6,
        proximity_penalty: float = 3.0,
    ):
        self.horizon = horizon
        self.d_min, self.d_max = desired_band
        self.collision_radius = collision_radius
        self.dt = dt
        self.move_speed = move_speed
        self.proximity_margin = proximity_margin
        self.proximity_penalty = proximity_penalty

        # Precompute target velocities (tx, ty) for each action index
        vel_x = []
        vel_y = []
        for act in ACTIONS:
            dx_cmd, dy_cmd = ACTION_DELTAS[act]
            norm = math.hypot(dx_cmd, dy_cmd)
            if norm > 0:
                vel_x.append(dx_cmd / norm * self.move_speed)
                vel_y.append(dy_cmd / norm * self.move_speed)
            else:
                vel_x.append(0.0)
                vel_y.append(0.0)
        self._vel_x = np.array(vel_x, dtype=float)
        self._vel_y = np.array(vel_y, dtype=float)

        # Precompute all action sequences: shape (N_seqs, horizon)
        seqs = np.array(list(product(range(len(ACTIONS)), repeat=self.horizon)), dtype=int)
        self._seqs = seqs
        self._seq_tx = self._vel_x[seqs]  # (N_seqs, horizon)
        self._seq_ty = self._vel_y[seqs]  # (N_seqs, horizon)

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, float]) -> int:
        n_seqs = self._seqs.shape[0]
        px = np.full(n_seqs, float(obs["rel_x"]), dtype=float)
        py = np.full(n_seqs, float(obs["rel_y"]), dtype=float)
        rel_vx = float(obs["rel_vx"])
        rel_vy = float(obs["rel_vy"])

        obs_dist = float(obs["obs_dist"])
        obs_angle = float(obs["obs_dy"])
        ox = np.full(n_seqs, math.cos(obs_angle) * obs_dist, dtype=float)
        oy = np.full(n_seqs, math.sin(obs_angle) * obs_dist, dtype=float)

        cx = np.zeros(n_seqs, dtype=float)
        cy = np.zeros(n_seqs, dtype=float)
        vx = np.zeros(n_seqs, dtype=float)
        vy = np.zeros(n_seqs, dtype=float)
        scores = np.zeros(n_seqs, dtype=float)

        alpha = min(1.0, self.dt * 6.0)
        target_d = (self.d_min + self.d_max) * 0.5
        hard_limit = self.collision_radius + 0.6
        soft_limit = hard_limit + self.proximity_margin

        for step_idx in range(self.horizon):
            tx = self._seq_tx[:, step_idx]
            ty = self._seq_ty[:, step_idx]

            vx = (1.0 - alpha) * vx + alpha * tx
            vy = (1.0 - alpha) * vy + alpha * ty
            cx += vx * self.dt
            cy += vy * self.dt

            px += (rel_vx - vx) * self.dt
            py += (rel_vy - vy) * self.dt
            ox -= vx * self.dt
            oy -= vy * self.dt

            d_player = np.hypot(px - cx, py - cy)
            d_obs = np.hypot(ox - cx, oy - cy)
            discount = 0.9 ** step_idx

            in_band = (d_player >= self.d_min) & (d_player <= self.d_max)
            scores += discount * np.where(
                in_band,
                2.0,
                -np.abs(d_player - target_d) * 0.8,
            )

            hard_hit = d_obs < hard_limit
            soft_hit = (~hard_hit) & (d_obs < soft_limit)
            closeness = (soft_limit - d_obs) / max(self.proximity_margin, 1e-6)

            scores -= discount * np.where(
                hard_hit,
                10.0,
                np.where(soft_hit, self.proximity_penalty * closeness, 0.0),
            )

        best_idx = int(np.argmax(scores))
        return int(self._seqs[best_idx, 0])