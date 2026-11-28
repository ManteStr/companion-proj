import numpy as np


def compute_episode_metrics(records: list[dict], dt: float = 0.1) -> dict[str, float]:
    """Compute mandatory metrics from step records.

    Required metrics:
    - desired_band_pct: time share (%) in target distance band
    - collisions_per_episode: total obstacle collisions in episode
    - lost_time_s: total duration (seconds) where companion lost target
    - path_length: total traveled distance by companion
    """
    if not records:
        return {
            "desired_band_pct": 0.0,
            "collisions_per_episode": 0.0,
            "lost_time_s": 0.0,
            "path_length": 0.0,
        }

    in_band_flags = np.array([1.0 if r.get("in_band", False) else 0.0 for r in records], dtype=float)
    lost_flags = np.array([1.0 if r.get("is_lost", False) else 0.0 for r in records], dtype=float)
    collisions = sum(int(r.get("collisions", 0)) for r in records)
    path_length = sum(float(r.get("step_path", 0.0)) for r in records)

    return {
        "desired_band_pct": float(100.0 * np.mean(in_band_flags)),
        "collisions_per_episode": float(collisions),
        "lost_time_s": float(np.sum(lost_flags) * dt),
        "path_length": float(path_length),
    }
