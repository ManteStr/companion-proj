from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.rule_fsm import RuleFSMAgent
from env.scenarios import get_scenario
from metrics.evaluator import compute_episode_metrics


def main() -> None:
    # Part 4 template: compare v1 vs v2 on a chosen method & scenario/trap
    scenario = "unseen_trap"
    env_v1 = get_scenario(scenario, seed=42)
    agent_v1 = RuleFSMAgent(avoid_radius=2.2)
    obs = env_v1.reset()
    records_v1 = []
    done = False
    while not done:
        obs, _, done, info = env_v1.step(agent_v1.act(obs))
        records_v1.append(info)

    env_v2 = get_scenario(scenario, seed=42)
    agent_v2 = RuleFSMAgent(avoid_radius=1.6)
    obs = env_v2.reset()
    records_v2 = []
    done = False
    while not done:
        obs, _, done, info = env_v2.step(agent_v2.act(obs))
        records_v2.append(info)

    print("v1:", compute_episode_metrics(records_v1, dt=env_v1.dt))
    print("v2:", compute_episode_metrics(records_v2, dt=env_v2.dt))


if __name__ == "__main__":
    main()
