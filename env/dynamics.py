from dataclasses import dataclass, field
import math
import numpy as np

ACTIONS: tuple[str, ...] = ("stay", "up", "down", "left", "right")

ACTION_DELTAS: dict[str, tuple[float, float]] = {
    "stay": (0.0, 0.0),
    "up": (0.0, 1.0),
    "down": (0.0, -1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
}


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float = 0.8


@dataclass
class CompanionEnv:
    dt: float = 0.1
    max_steps: int = 200
    move_speed: float = 4.5
    desired_band: tuple[float, float] = (2.0, 4.5)
    lost_distance: float = 12.0
    collision_radius: float = 1.0
    obstacles: list[Obstacle] = field(default_factory=list)
    player_mode: str = "slow"
    seed: int = 42

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self) -> dict[str, float]:
        self.step_count = 0
        if self.seed != 42:
            jx = float(self._rng.uniform(-0.8, 0.8))
            jy = float(self._rng.uniform(-0.8, 0.8))
            cjx = float(self._rng.uniform(-0.6, 0.6))
            cjy = float(self._rng.uniform(-0.6, 0.6))
        else:
            jx = jy = cjx = cjy = 0.0

        self.player_pos = np.array([jx, jy], dtype=float)
        self.player_vel = np.array([1.5, 0.0], dtype=float)
        self.companion_pos = np.array([-3.0 + cjx, -0.5 + cjy], dtype=float)
        self.companion_vel = np.array([0.0, 0.0], dtype=float)
        return self._get_obs()

    def _player_command_vel(self, t: float) -> np.ndarray:
        if self.player_mode == "slow":
            return np.array([1.2, 0.3 * math.sin(0.6 * t)], dtype=float)
        if self.player_mode == "sharp_turns":
            # Periodic direction shifts to test responsiveness
            phase = int(t // 2.5) % 4
            mapping = {
                0: np.array([2.2, 0.0]),
                1: np.array([0.5, 2.2]),
                2: np.array([-1.8, 0.8]),
                3: np.array([0.8, -2.0]),
            }
            return mapping[phase]
        # Default / obstacle layout run
        return np.array([1.8, 0.4 * math.cos(0.5 * t)], dtype=float)

    def _nearest_obstacle_info(self) -> tuple[float, float, float]:
        if not self.obstacles:
            return 999.0, 0.0, 0.0
        best_dist = float("inf")
        best_dx, best_dy = 0.0, 0.0
        for obs in self.obstacles:
            dx = obs.x - self.companion_pos[0]
            dy = obs.y - self.companion_pos[1]
            center_dist = math.hypot(dx, dy)
            surface_dist = max(0.0, center_dist - obs.radius)
            if surface_dist < best_dist:
                best_dist = surface_dist
                best_dx, best_dy = dx, dy
        angle = math.atan2(best_dy, best_dx)
        return best_dist, best_dx, best_dy if False else angle

    def _get_obs(self) -> dict[str, float]:
        rel_pos = self.player_pos - self.companion_pos
        rel_vel = self.player_vel - self.companion_vel
        dist = float(np.linalg.norm(rel_pos))
        obs_dist, obs_dx, obs_dy = self._nearest_obstacle_info()
        return {
            "rel_x": float(rel_pos[0]),
            "rel_y": float(rel_pos[1]),
            "rel_vx": float(rel_vel[0]),
            "rel_vy": float(rel_vel[1]),
            "player_dist": dist,
            "obs_dist": float(obs_dist),
            "obs_dx": float(obs_dx),
            "obs_dy": float(obs_dy),
        }

    def step(self, action: int | str) -> tuple[dict[str, float], float, bool, dict]:
        if isinstance(action, int):
            action_name = ACTIONS[action]
        else:
            action_name = action
        if action_name not in ACTION_DELTAS:
            raise ValueError(f"Unknown action: {action_name}")

        self.step_count += 1
        t = self.step_count * self.dt

        # Update player
        self.player_vel = self._player_command_vel(t)
        self.player_pos = self.player_pos + self.player_vel * self.dt

        # Update companion with shared 5-action dynamics
        dx_cmd, dy_cmd = ACTION_DELTAS[action_name]
        cmd_vec = np.array([dx_cmd, dy_cmd], dtype=float)
        if np.linalg.norm(cmd_vec) > 0:
            cmd_vec = cmd_vec / np.linalg.norm(cmd_vec)
        target_vel = cmd_vec * self.move_speed
        # Smooth first-order velocity response
        alpha = min(1.0, self.dt * 6.0)
        self.companion_vel = (1.0 - alpha) * self.companion_vel + alpha * target_vel
        prev_pos = self.companion_pos.copy()
        self.companion_pos = self.companion_pos + self.companion_vel * self.dt
        step_path = float(np.linalg.norm(self.companion_pos - prev_pos))

        # Check collisions
        collisions = 0
        for obs in self.obstacles:
            d_center = float(np.linalg.norm(self.companion_pos - np.array([obs.x, obs.y])))
            if d_center <= (obs.radius + self.collision_radius * 0.5):
                collisions += 1

        obs_info = self._get_obs()
        dist = obs_info["player_dist"]
        in_band = self.desired_band[0] <= dist <= self.desired_band[1]
        is_lost = dist > self.lost_distance

        # Shaped reward for learning agents
        reward = 1.0 if in_band else -0.25 * min(abs(dist - np.clip(dist, *self.desired_band)), 5.0)
        if is_lost:
            reward -= 2.0
        reward -= 5.0 * collisions

        done = self.step_count >= self.max_steps
        info = {
            "in_band": in_band,
            "is_lost": is_lost,
            "collisions": collisions,
            "step_path": step_path,
            "dt": self.dt,
        }
        return obs_info, float(reward), done, info
