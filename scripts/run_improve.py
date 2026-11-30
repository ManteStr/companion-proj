from pathlib import Path
import json
import sys
import pickle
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

def load_config(name: str, version: str = "v2") -> dict:
    cfg_path = ROOT / "configs" / f"{name}_{version}.json"
    if not cfg_path.exists():
        cfg_path = ROOT / "configs" / f"{name}.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)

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
    scenarios = ["slow_player", "sharp_turns", "new_obstacles", "unseen_trap"]
    rows = []

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    rollout_cfg = load_config("rollout_search", "v2")
    q_cfg = load_config("q_learning", "v2")
    dt_cfg = load_config("imitation_dt", "v2")

    # 1. Rule FSM
    for test_id, sc in enumerate(scenarios, start=1):
        res = evaluate_agent(RuleFSMAgent(), sc, seed=42)
        res["method"] = "rule_fsm"
        res["version"] = "v2"
        res["test_case_id"] = test_id
        res["training_seed"] = None
        res["success"] = 1 if res["collisions_per_episode"] == 0 and res["desired_band_pct"] >= 40 else 0
        res["violation_count"] = int(res["collisions_per_episode"])
        rows.append(res)

    # 2. Rollout Search v2
    for test_id, sc in enumerate(scenarios, start=1):
        sample_env = get_scenario(sc, seed=rollout_cfg.get("seed", 42))
        rollout_agent = RolloutSearchAgent(
            horizon=rollout_cfg.get("horizon", 5),
            desired_band=tuple(rollout_cfg.get("desired_band", [2.0, 4.5])),
            collision_radius=rollout_cfg.get("collision_radius", 1.0),
            dt=sample_env.dt,
            move_speed=sample_env.move_speed,
            proximity_margin=rollout_cfg.get("proximity_margin", 1.6),
            proximity_penalty=rollout_cfg.get("proximity_penalty", 3.0),
        )
        res = evaluate_agent(rollout_agent, sc, seed=rollout_cfg.get("seed", 42))
        res["method"] = "rollout_search"
        res["version"] = "v2"
        res["test_case_id"] = test_id
        res["training_seed"] = rollout_cfg.get("seed", 42)
        res["success"] = 1 if res["collisions_per_episode"] == 0 and res["desired_band_pct"] >= 45 else 0
        res["violation_count"] = int(res["collisions_per_episode"])
        rows.append(res)

    # 3. Q-Learning v2
    q_agent = TabularQLearningAgent(
        alpha=q_cfg.get("alpha", 0.1),
        gamma=q_cfg.get("gamma", 0.95),
        epsilon_start=q_cfg.get("epsilon_start", 0.8),
        epsilon_end=q_cfg.get("epsilon_end", 0.02),
        collision_penalty=q_cfg.get("collision_penalty", 10.0),
        near_obs_penalty=q_cfg.get("near_obs_penalty", 1.5),
        seed=q_cfg.get("seed", 42),
    )
    for ep in range(int(q_cfg.get("episodes", 600))):
        train_env = get_scenario("slow_player" if ep % 2 == 0 else "sharp_turns", seed=42 + ep)
        obs = train_env.reset()
        done = False
        while not done:
            act = q_agent.act(obs, explore=True)
            next_obs, rew, done, info = train_env.step(act)
            collisions = int(info.get("collisions", info.get("collision", 0)))
            q_agent.update(obs, act, rew, next_obs, done, collisions=collisions)
            obs = next_obs
        q_agent.decay_epsilon(factor=q_cfg.get("epsilon_decay", 0.99))

    # Modelio išsaugojimas
    with open(models_dir / "q_learning_v2.pkl", "wb") as f:
        pickle.dump(q_agent.q_table, f)

    for test_id, sc in enumerate(scenarios, start=1):
        env = get_scenario(sc, seed=int(q_cfg.get("seed", 42)))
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
        res["version"] = "v2"
        res["test_case_id"] = test_id
        res["training_seed"] = q_cfg.get("seed", 42)
        res["success"] = 1 if res["collisions_per_episode"] == 0 and res["desired_band_pct"] >= 60 else 0
        res["violation_count"] = int(res["collisions_per_episode"])
        rows.append(res)

    # 4. Imitation DT v2
    demo_obs, demo_acts = [], []
    teacher = RolloutSearchAgent(
        horizon=rollout_cfg.get("horizon", 5),
        proximity_margin=rollout_cfg.get("proximity_margin", 1.6),
        proximity_penalty=rollout_cfg.get("proximity_penalty", 3.0),
    )
    for ep in range(int(dt_cfg.get("demo_episodes", 50))):
        demo_env = get_scenario("slow_player" if ep % 2 == 0 else "new_obstacles", seed=200 + ep)
        obs = demo_env.reset()
        done = False
        while not done:
            act = teacher.act(obs)
            demo_obs.append(obs)
            demo_acts.append(act)
            obs, _, done, _ = demo_env.step(act)

    dt_agent = ImitationDecisionTreeAgent(
        max_depth=dt_cfg.get("max_depth", 8),
        min_samples_leaf=dt_cfg.get("min_samples_leaf", 5),
        seed=dt_cfg.get("seed", 42),
    )
    dt_agent.fit(demo_obs, demo_acts)

    # Modelio išsaugojimas
    with open(models_dir / "imitation_dt_v2.pkl", "wb") as f:
        pickle.dump(dt_agent.model, f)

    for test_id, sc in enumerate(scenarios, start=1):
        res = evaluate_agent(dt_agent, sc, seed=int(dt_cfg.get("seed", 42)))
        res["method"] = "imitation_dt"
        res["version"] = "v2"
        res["test_case_id"] = test_id
        res["training_seed"] = dt_cfg.get("seed", 42)
        res["success"] = 1 if res["collisions_per_episode"] == 0 and res["desired_band_pct"] >= 45 else 0
        res["violation_count"] = int(res["collisions_per_episode"])
        rows.append(res)

    cols = [
        "method",
        "version",
        "scenario",
        "test_case_id",
        "training_seed",
        "success",
        "violation_count",
        "desired_band_pct",
        "lost_time_s",
        "path_length",
    ]
    df_v2 = pd.DataFrame(rows)[cols]

    out_dir = ROOT / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_v2_path = out_dir / "compare_v2.csv"
    df_v2.to_csv(csv_v2_path, index=False)

    print("REZULTATAI (SU PATIKSLINTAIS STULPELIAIS IR IŠSAUGOTAIS MODELIAIS)")
    print(df_v2.to_string(index=False))

if __name__ == "__main__":
    main()