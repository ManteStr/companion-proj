from pathlib import Path
import json
import pickle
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

def main() -> None:
    models_dir = ROOT / "models"
    runs_dir = ROOT / "runs"
    
    print("=== TIKRINAMI IŠSAUGOTI MODELIAI IŠ models/ APLANKO ===")
    
    # 1. Užkrauname Q-learning modelį (seed 42)
    q_path = models_dir / "q_learning_v2_seed42.pkl"
    if not q_path.exists():
        q_path = models_dir / "q_learning_v2.pkl"
    
    with open(q_path, "rb") as f:
        q_table = pickle.load(f)
    
    q_agent = TabularQLearningAgent()
    q_agent.q_table = q_table
    
    # Vertiname slow_player scenarijuje
    env = get_scenario("slow_player", seed=1000)
    obs = env.reset()
    records = []
    done = False
    while not done:
        action = q_agent.act(obs, explore=False)
        obs, _, done, info = env.step(action)
        records.append(info)
    
    m_q = compute_episode_metrics(records, dt=env.dt)
    print(f"Užkrautas Q-Learning (seed 42) | slow_player: Juosta={m_q['desired_band_pct']:.1f}%, Susidūrimai={m_q['collisions_per_episode']}")

    # 2. Užkrauname Imitation DT modelį (seed 42)
    dt_path = models_dir / "imitation_dt_v2_seed42.pkl"
    if not dt_path.exists():
        dt_path = models_dir / "imitation_dt_v2.pkl"
        
    with open(dt_path, "rb") as f:
        dt_model = pickle.load(f)
        
    dt_agent = ImitationDecisionTreeAgent()
    dt_agent.model = dt_model
    dt_agent._is_fitted = True
    
    env_dt = get_scenario("slow_player", seed=1000)
    obs_dt = env_dt.reset()
    records_dt = []
    done_dt = False
    while not done_dt:
        action = dt_agent.act(obs_dt)
        obs_dt, _, done_dt, info_dt = env_dt.step(action)
        records_dt.append(info_dt)
        
    m_dt = compute_episode_metrics(records_dt, dt=env_dt.dt)
    print(f"Užkrautas Imitation DT (seed 42) | slow_player: Juosta={m_dt['desired_band_pct']:.1f}%, Susidūrimai={m_dt['collisions_per_episode']}")
    print("\nModeliai sėkmingai patikrinti be pakartotinio mokymo!")

if __name__ == "__main__":
    main()