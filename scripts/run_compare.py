from pathlib import Path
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

    # 1. Rule FSM
    for sc in scenarios:
        res = evaluate_agent(RuleFSMAgent(), sc, seed=42)
        res["method"] = "rule_fsm"
        rows.append(res)

    # 2. Rollout Search
    for sc in scenarios:
        res = evaluate_agent(RolloutSearchAgent(horizon=3), sc, seed=42)
        res["method"] = "rollout_search"
        rows.append(res)

    # 3. Tabular Q-learning (quick training on default/slow)
    q_agent = TabularQLearningAgent(seed=42)
    for ep in range(250):
        train_env = get_scenario("slow_player" if ep % 2 == 0 else "sharp_turns", seed=42 + ep)
        obs = train_env.reset()
        done = False
        while not done:
            act = q_agent.act(obs, explore=True)
            next_obs, rew, done, _ = train_env.step(act)
            q_agent.update(obs, act, rew, next_obs, done)
            obs = next_obs
        q_agent.decay_epsilon()
    for sc in scenarios:
        res = evaluate_agent(q_agent, sc, seed=42)
        res["method"] = "q_learning"
        rows.append(res)

    # 4. Imitation Decision Tree (demos from rollout search)
    demo_obs, demo_acts = [], []
    teacher = RolloutSearchAgent(horizon=3)
    for ep in range(20):
        demo_env = get_scenario("slow_player" if ep % 2 == 0 else "new_obstacles", seed=100 + ep)
        obs = demo_env.reset()
        done = False
        while not done:
            act = teacher.act(obs)
            demo_obs.append(obs)
            demo_acts.append(act)
            obs, _, done, _ = demo_env.step(act)
    dt_agent = ImitationDecisionTreeAgent(max_depth=6, seed=42)
    dt_agent.fit(demo_obs, demo_acts)
    for sc in scenarios:
        res = evaluate_agent(dt_agent, sc, seed=42)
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
    print(f"
Saved: {csv_path}")


if __name__ == "__main__":
    main()
