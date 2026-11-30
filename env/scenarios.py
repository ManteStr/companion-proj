from .dynamics import CompanionEnv, Obstacle

SCENARIO_NAMES = ("slow_player", "sharp_turns", "new_obstacles", "unseen_trap")


def list_scenarios() -> tuple[str, ...]:
    return SCENARIO_NAMES


def get_scenario(name: str, seed: int = 42) -> CompanionEnv:
    if name == "slow_player":
        return CompanionEnv(
            player_mode="slow",
            obstacles=[Obstacle(6.0, 1.0, 0.8), Obstacle(12.0, -1.2, 0.9)],
            seed=seed,
        )
    if name == "sharp_turns":
        return CompanionEnv(
            player_mode="sharp_turns",
            obstacles=[Obstacle(5.0, 2.0, 0.8), Obstacle(8.0, -1.5, 0.8)],
            seed=seed,
        )
    if name == "new_obstacles":
        return CompanionEnv(
            player_mode="default",
            obstacles=[
                Obstacle(4.5, 0.4, 0.9),
                Obstacle(9.5, 1.3, 0.9),
                Obstacle(14.0, -0.6, 1.0),
                Obstacle(19.0, 0.5, 0.8),
            ],
            seed=seed,
        )
    if name == "unseen_trap":
        # Narrow U-like pocket / cluster for analyzing companion getting stuck
        return CompanionEnv(
            player_mode="default",
            obstacles=[
                Obstacle(4.0, 0.0, 0.9),
                Obstacle(4.0, 1.8, 0.9),
                Obstacle(4.0, -1.8, 0.9),
                Obstacle(2.4, 1.5, 0.8),
                Obstacle(2.4, -1.5, 0.8),
            ],
            seed=seed,
        )
    raise ValueError(f"Unknown scenario: {name}")
