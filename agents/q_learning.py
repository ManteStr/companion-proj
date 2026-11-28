import numpy as np
from env.dynamics import ACTIONS


class TabularQLearningAgent:
    """3. Tabular Q-learning on discretized relative state and obstacle proximity."""

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.92,
        epsilon_start: float = 0.6,
        epsilon_end: float = 0.05,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.rng = np.random.default_rng(seed)
        self.q_table: dict[tuple[int, ...], np.ndarray] = {}

    def _discretize(self, obs: dict[str, float]) -> tuple[int, ...]:
        dist_bin = int(np.clip(np.digitize(obs["player_dist"], [2.0, 4.5, 8.0]), 0, 3))
        dx_bin = int(np.clip(np.digitize(obs["rel_x"], [-2.0, 0.0, 2.0]), 0, 3))
        dy_bin = int(np.clip(np.digitize(obs["rel_y"], [-2.0, 0.0, 2.0]), 0, 3))
        obs_bin = 0 if obs["obs_dist"] < 2.0 else 1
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

    def update(self, obs: dict[str, float], action: int, reward: float, next_obs: dict[str, float], done: bool) -> None:
        s = self._discretize(obs)
        ns = self._discretize(next_obs)
        if s not in self.q_table:
            self.q_table[s] = np.zeros(len(ACTIONS), dtype=float)
        if ns not in self.q_table:
            self.q_table[ns] = np.zeros(len(ACTIONS), dtype=float)
        target = reward if done else reward + self.gamma * float(np.max(self.q_table[ns]))
        self.q_table[s][action] += self.alpha * (target - self.q_table[s][action])

    def decay_epsilon(self, factor: float = 0.985) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * factor)
