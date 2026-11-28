import numpy as np
from sklearn.tree import DecisionTreeClassifier
from env.dynamics import ACTIONS


class ImitationDecisionTreeAgent:
    """4. Imitation learning decision tree mapping state observations to one of 5 actions."""

    FEATURE_KEYS = ("rel_x", "rel_y", "rel_vx", "rel_vy", "player_dist", "obs_dist", "obs_dy")

    def __init__(self, max_depth: int = 6, min_samples_leaf: int = 10, seed: int = 42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.seed,
        )
        self._is_fitted = False

    def _to_features(self, obs: dict[str, float]) -> np.ndarray:
        return np.array([[obs[k] for k in self.FEATURE_KEYS]], dtype=float)

    def fit(self, observations: list[dict[str, float]], expert_actions: list[int]) -> None:
        X = np.vstack([self._to_features(o) for o in observations])
        y = np.array(expert_actions, dtype=int)
        self.model.fit(X, y)
        self._is_fitted = True

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, float]) -> int:
        if not self._is_fitted:
            return ACTIONS.index("stay")
        pred = self.model.predict(self._to_features(obs))[0]
        return int(pred)
