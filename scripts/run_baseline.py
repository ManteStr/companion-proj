from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.rule_fsm import RuleFSMAgent
from env.scenarios import get_scenario
from metrics.evaluator import compute_episode_metrics


def main() -> None:
    env = get_scenario("slow_player", seed=42)
    agent = RuleFSMAgent(desired_band=env.desired_band)
    obs = env.reset()
    agent.reset()

    records = []
    done = False
    while not done:
        action = agent.act(obs)
        obs, _reward, done, info = env.step(action)
        records.append(info)

    metrics = compute_episode_metrics(records, dt=env.dt)
    print("Baseline (Rule FSM) — slow_player:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.2f}")


if __name__ == "__main__":
    main()
