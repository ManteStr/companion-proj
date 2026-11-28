from pathlib import Path
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.imitation_dt import ImitationDecisionTreeAgent
from agents.q_learning import TabularQLearningAgent
from agents.rollout_search import RolloutSearchAgent
from agents.rule_fsm import RuleFSMAgent
from env.scenarios import get_scenario
from metrics.evaluator import compute_episode_metrics


def load_config(name: str, fallback: dict) -> dict:
    cfg_path = ROOT / "configs" / f"{name}.json"
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            return {**fallback, **json.load(f)}
    return fallback


def evaluate_agent(agent, scenario_name: str, seed: int = 42) -> dict:
    env = get_scenario(scenario_name, seed=seed)
    obs = env.reset()
    agent.reset()
    records = []
    done = False
    while not done:
        action = agent.act(obs)
        obs, _reward, done, info = env.step(action)
        records.append(info)
    out = compute_episode_metrics(records, dt=env.dt)
    out["scenario"] = scenario_name
    return out


def main() -> None:
    scenarios = ["slow_player", "sharp_turns", "new_obstacles"]
    rows = []

    fsm_cfg = load_config("rule_fsm", {"seed": 42, "desired_band": [2.0, 4.5], "avoid_radius": 2.2})
    rollout_cfg = load_config("rollout_search", {"seed": 42, "horizon": 3, "desired_band": [2.0, 4.5], "collision_radius": 1.0})
    q_cfg = load_config(
        "q_learning",
        {"seed": 42, "episodes": 250, "alpha": 0.15, "gamma": 0.92, "epsilon_start": 0.6, "epsilon_end": 0.05},
    )
    dt_cfg = load_config("imitation_dt", {"seed": 42, "max_depth": 6, "min_samples_leaf": 10, "demo_episodes": 20})

    # 1. Rule FSM
    for sc in scenarios:
        fsm_agent = RuleFSMAgent(
            desired_band=tuple(fsm_cfg["desired_band"]),
            avoid_radius=fsm_cfg["avoid_radius"],
        )
        res = evaluate_agent(fsm_agent, sc, seed=fsm_cfg["seed"])
        res["method"] = "rule_fsm"
        rows.append(res)

    # 2. Rollout Search
    for sc in scenarios:
        sample_env = get_scenario(sc, seed=rollout_cfg["seed"])
        rollout_agent = RolloutSearchAgent(
            horizon=rollout_cfg["horizon"],
            desired_band=tuple(rollout_cfg["desired_band"]),
            collision_radius=rollout_cfg["collision_radius"],
            dt=sample_env.dt,
            move_speed=sample_env.move_speed,
        )
        res = evaluate_agent(rollout_agent, sc, seed=rollout_cfg["seed"])
        res["method"] = "rollout_search"
        rows.append(res)

    # 3. Tabular Q-learning
    q_agent = TabularQLearningAgent(
        alpha=q_cfg["alpha"],
        gamma=q_cfg["gamma"],
        epsilon_start=q_cfg["epsilon_start"],
        epsilon_end=q_cfg["epsilon_end"],
        seed=q_cfg["seed"],
    )
    for ep in range(int(q_cfg["episodes"])):
        train_env = get_scenario("slow_player" if ep % 2 == 0 else "sharp_turns", seed=int(q_cfg["seed"]) + ep)
        obs = train_env.reset()
        done = False
        while not done:
            act = q_agent.act(obs, explore=True)
            next_obs, rew, done, _ = train_env.step(act)
            q_agent.update(obs, act, rew, next_obs, done)
            obs = next_obs
        q_agent.decay_epsilon()

    for sc in scenarios:
        env = get_scenario(sc, seed=int(q_cfg["seed"]))
        obs = env.reset()
        q_agent.reset()
        records = []
        done = False
        while not done:
            action = q_agent.act(obs, explore=False)
            obs, _reward, done, info = env.step(action)
            records.append(info)
        res = compute_episode_metrics(records, dt=env.dt)
        res["scenario"] = sc
        res["method"] = "q_learning"
        rows.append(res)

    # 4. Imitation Decision Tree (demos from rollout search)
    demo_obs, demo_acts = [], []
    teacher = RolloutSearchAgent(horizon=rollout_cfg["horizon"])
    for ep in range(int(dt_cfg["demo_episodes"])):
        demo_env = get_scenario("slow_player" if ep % 2 == 0 else "new_obstacles", seed=100 + ep)
        obs = demo_env.reset()
        done = False
        while not done:
            act = teacher.act(obs)
            demo_obs.append(obs)
            demo_acts.append(act)
            obs, _, done, _ = demo_env.step(act)

    dt_agent = ImitationDecisionTreeAgent(
        max_depth=dt_cfg["max_depth"],
        min_samples_leaf=dt_cfg["min_samples_leaf"],
        seed=dt_cfg["seed"],
    )
    dt_agent.fit(demo_obs, demo_acts)
    for sc in scenarios:
        res = evaluate_agent(dt_agent, sc, seed=int(dt_cfg["seed"]))
        res["method"] = "imitation_dt"
        rows.append(res)

    df = pd.DataFrame(rows)[
        ["method", "scenario", "desired_band_pct", "collisions_per_episode", "lost_time_s", "path_length"]
    ]
    out_dir = ROOT / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "compare_v1.csv"
    df.to_csv(csv_path, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()