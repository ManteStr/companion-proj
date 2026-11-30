from pathlib import Path
import json
import pickle
import sys
import time
import numpy as np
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

TRAIN_SEEDS = [42, 123]
TEST_CASES_PER_SCENARIO = 10


def build_test_suite() -> list[tuple[str, int, int]]:
    """3 scenarijai x 10 testinių sąlygų = 30 bendrų vertinimo atvejų."""
    scenarios = ["slow_player", "sharp_turns", "new_obstacles"]
    suite = []
    for s_idx, sc in enumerate(scenarios):
        for case_idx in range(TEST_CASES_PER_SCENARIO):
            case_seed = 1000 + s_idx * 100 + case_idx
            suite.append((sc, case_idx + 1, case_seed))
    return suite


def eval_single_episode(agent, scenario_name: str, seed: int) -> dict:
    env = get_scenario(scenario_name, seed=seed)
    obs = env.reset()
    agent.reset()
    records = []
    done = False
    while not done:
        action = agent.act(obs)
        obs, _reward, done, info = env.step(action)
        records.append(info)
    m = compute_episode_metrics(records, dt=env.dt)
    violations = int(m["collisions_per_episode"])
    success = 1 if (violations == 0 and m["desired_band_pct"] >= 60.0 and m["lost_time_s"] == 0.0) else 0
    return {
        "scenario": scenario_name,
        "seed": seed,
        "success": success,
        "violation_count": violations,
        "desired_band_pct": float(m["desired_band_pct"]),
        "lost_time_s": float(m["lost_time_s"]),
        "path_length": float(m["path_length"]),
    }


def main() -> None:
    models_dir = ROOT / "models"
    runs_dir = ROOT / "runs"
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    suite = build_test_suite()
    rows = []
    costs = {}

    # 1. Rule FSM (fiksuotas bazinis metodas - 30 bandymų)
    t0 = time.perf_counter()
    for sc, case_id, case_seed in suite:
        agent = RuleFSMAgent(desired_band=(2.0, 4.5), avoid_radius=2.2)
        res = eval_single_episode(agent, sc, case_seed)
        rows.append({
            "method": "rule_fsm",
            "version": "v2",
            "scenario": sc,
            "test_case_id": case_id,
            "training_seed": None,
            "success": res["success"],
            "violation_count": res["violation_count"],
            "desired_band_pct": res["desired_band_pct"],
            "lost_time_s": res["lost_time_s"],
            "path_length": res["path_length"],
        })
    costs["rule_fsm"] = {
        "train_time_s": 0.0,
        "eval_time_s": round(time.perf_counter() - t0, 4),
        "episodes_evaluated": len(suite),
    }

    # 2. Rollout Search (modeliu grįsta paieška - 30 bandymų)
    t0 = time.perf_counter()
    for sc, case_id, case_seed in suite:
        sample_env = get_scenario(sc, seed=case_seed)
        agent = RolloutSearchAgent(
            horizon=5,
            desired_band=(2.0, 4.5),
            collision_radius=1.0,
            dt=sample_env.dt,
            move_speed=sample_env.move_speed,
            proximity_margin=1.6,
            proximity_penalty=3.0,
        )
        res = eval_single_episode(agent, sc, case_seed)
        rows.append({
            "method": "rollout_search",
            "version": "v2",
            "scenario": sc,
            "test_case_id": case_id,
            "training_seed": None,
            "success": res["success"],
            "violation_count": res["violation_count"],
            "desired_band_pct": res["desired_band_pct"],
            "lost_time_s": res["lost_time_s"],
            "path_length": res["path_length"],
        })
    costs["rollout_search"] = {
        "train_time_s": 0.0,
        "eval_time_s": round(time.perf_counter() - t0, 4),
        "episodes_evaluated": len(suite),
    }

    # 3. Tabular Q-learning (2 sėklos x 30 bandymų = 60 bandymų)
    q_train_time = 0.0
    q_eval_time = 0.0
    for t_seed in TRAIN_SEEDS:
        t_start = time.perf_counter()
        q_agent = TabularQLearningAgent(
            alpha=0.1,
            gamma=0.95,
            epsilon_start=0.8,
            epsilon_end=0.02,
            collision_penalty=10.0,
            near_obs_penalty=1.5,
            seed=t_seed,
        )
        for ep in range(300):
            train_sc = "slow_player" if ep % 2 == 0 else "sharp_turns"
            train_env = get_scenario(train_sc, seed=100 + t_seed * 1000 + ep)
            obs = train_env.reset()
            done = False
            while not done:
                act = q_agent.act(obs, explore=True)
                next_obs, rew, done, info = train_env.step(act)
                q_agent.update(obs, act, rew, next_obs, done, collisions=int(info.get("collisions", 0)))
                obs = next_obs
            q_agent.decay_epsilon(factor=0.99)
        q_train_time += time.perf_counter() - t_start

        with open(models_dir / f"q_learning_v2_seed{t_seed}.pkl", "wb") as f:
            pickle.dump(q_agent.q_table, f)

        e_start = time.perf_counter()
        for sc, case_id, case_seed in suite:
            res = eval_single_episode(q_agent, sc, case_seed)
            rows.append({
                "method": "q_learning",
                "version": "v2",
                "scenario": sc,
                "test_case_id": case_id,
                "training_seed": t_seed,
                "success": res["success"],
                "violation_count": res["violation_count"],
                "desired_band_pct": res["desired_band_pct"],
                "lost_time_s": res["lost_time_s"],
                "path_length": res["path_length"],
            })
        q_eval_time += time.perf_counter() - e_start

    costs["q_learning"] = {
        "train_time_s": round(q_train_time, 4),
        "eval_time_s": round(q_eval_time, 4),
        "seeds": TRAIN_SEEDS,
        "episodes_evaluated": len(suite) * len(TRAIN_SEEDS),
    }

    # 4. Imitation DT (2 sėklos x 30 bandymų = 60 bandymų)
    dt_train_time = 0.0
    dt_eval_time = 0.0
    teacher = RolloutSearchAgent(horizon=5, proximity_margin=1.6, proximity_penalty=3.0)
    for t_seed in TRAIN_SEEDS:
        t_start = time.perf_counter()
        demo_obs, demo_acts = [], []
        for ep in range(40):
            demo_sc = "slow_player" if ep % 2 == 0 else "new_obstacles"
            demo_env = get_scenario(demo_sc, seed=200 + t_seed * 1000 + ep)
            obs = demo_env.reset()
            done = False
            while not done:
                act = teacher.act(obs)
                demo_obs.append(obs)
                demo_acts.append(act)
                obs, _, done, _ = demo_env.step(act)

        dt_agent = ImitationDecisionTreeAgent(max_depth=8, min_samples_leaf=5, seed=t_seed)
        dt_agent.fit(demo_obs, demo_acts)
        dt_train_time += time.perf_counter() - t_start

        with open(models_dir / f"imitation_dt_v2_seed{t_seed}.pkl", "wb") as f:
            pickle.dump(dt_agent.model, f)

        e_start = time.perf_counter()
        for sc, case_id, case_seed in suite:
            res = eval_single_episode(dt_agent, sc, case_seed)
            rows.append({
                "method": "imitation_dt",
                "version": "v2",
                "scenario": sc,
                "test_case_id": case_id,
                "training_seed": t_seed,
                "success": res["success"],
                "violation_count": res["violation_count"],
                "desired_band_pct": res["desired_band_pct"],
                "lost_time_s": res["lost_time_s"],
                "path_length": res["path_length"],
            })
        dt_eval_time += time.perf_counter() - e_start

    costs["imitation_dt"] = {
        "train_time_s": round(dt_train_time, 4),
        "eval_time_s": round(dt_eval_time, 4),
        "seeds": TRAIN_SEEDS,
        "episodes_evaluated": len(suite) * len(TRAIN_SEEDS),
    }

    df = pd.DataFrame(rows)
    out_csv = runs_dir / "fair_eval_v2.csv"
    df.to_csv(out_csv, index=False)

    split_meta = {
        "train_seeds_range": "100..499 (per training seed offset)",
        "tuning_seeds_range": "500..999",
        "test_seeds_range": "1000..1299 (3 scenarios x 10 cases = 30 conditions)",
        "total_main_episodes": int(len(df)),
        "device": "CPU (Python / NumPy / scikit-learn)",
    }
    with open(runs_dir / "fair_eval_meta.json", "w", encoding="utf-8") as f:
        json.dump({"split_and_protocol": split_meta, "costs": costs}, f, indent=2)

    print(f"Išsaugota {len(df)} eilučių į {out_csv}")
    summary = (
        df.groupby(["method", "scenario"])
        .agg(
            n=("desired_band_pct", "count"),
            band_mean=("desired_band_pct", "mean"),
            band_std=("desired_band_pct", "std"),
            band_min=("desired_band_pct", "min"),
            collisions_sum=("violation_count", "sum"),
            success_sum=("success", "sum"),
        )
        .reset_index()
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()