import numpy as np
from env.dynamics import ACTIONS


class TabularQLearningAgent:
    """3. Tabular Q-learning on discretized relative state and obstacle proximity."""

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 0.8,
        epsilon_end: float = 0.02,
        collision_penalty: float = 10.0,
        near_obs_penalty: float = 1.5,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.collision_penalty = collision_penalty
        self.near_obs_penalty = near_obs_penalty
        self.rng = np.random.default_rng(seed)
        self.q_table: dict[tuple[int, ...], np.ndarray] = {}

    def _discretize(self, obs: dict[str, float]) -> tuple[int, ...]:
        # Finer player distance bins around the [2.0, 4.5] target band
        dist_bin = int(np.clip(np.digitize(obs["player_dist"], [1.5, 2.0, 3.25, 4.5, 7.5]), 0, 5))
        # Finer relative x/y bins for sharper turns
        dx_bin = int(np.clip(np.digitize(obs["rel_x"], [-3.0, -1.0, 1.0, 3.0]), 0, 4))
        dy_bin = int(np.clip(np.digitize(obs["rel_y"], [-3.0, -1.0, 1.0, 3.0]), 0, 4))
        # 3-tier obstacle distance: 0 = very close (<1.5), 1 = caution (1.5..3.0), 2 = clear (>3.0)
        obs_bin = int(np.clip(np.digitize(obs["obs_dist"], [1.5, 3.0]), 0, 2))
        return (dist_bin, dx_bin, dy_bin, obs_bin)

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, float], explore: bool = False) -> int:
        state = self._discretize(obs)
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(ACTIONS), dtype=float)
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, len(ACTIONS)))
        return int(np.argmax(self.q_table[state]))

    def update(
        self,
        obs: dict[str, float],
        action: int,
        reward: float,
        next_obs: dict[str, float],
        done: bool,
        collisions: int = 0,
    ) -> None:
        s = self._discretize(obs)
        ns = self._discretize(next_obs)
        if s not in self.q_table:
            self.q_table[s] = np.zeros(len(ACTIONS), dtype=float)
        if ns not in self.q_table:
            self.q_table[ns] = np.zeros(len(ACTIONS), dtype=float)

        adj_reward = float(reward)
        if collisions > 0:
            adj_reward -= self.collision_penalty * collisions
        elif next_obs["obs_dist"] < 2.0:
            # Extra penalty for lingering close to an obstacle
            closeness = (2.0 - next_obs["obs_dist"]) / 2.0
            adj_reward -= self.near_obs_penalty * closeness

        target = adj_reward if done else adj_reward + self.gamma * float(np.max(self.q_table[ns]))
        self.q_table[s][action] += self.alpha * (target - self.q_table[s][action])

    def decay_epsilon(self, factor: float = 0.99) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * factor)