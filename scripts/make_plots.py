from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    csv_fair = ROOT / "runs" / "fair_eval_v2.csv"
    if not csv_fair.exists():
        print("Trūksta fair_eval_v2.csv failo!")
        return
        
    df = pd.read_csv(csv_fair)
    plt.style.use("seaborn-v0_8-whitegrid")
    
    # 1. Grafikas: 4 metodų scenarijų palyginimas (Vidurkis +- Nuokrypis)
    plt.figure(figsize=(9, 5))
    summary = df.groupby(["method", "scenario"])["desired_band_pct"].agg(["mean", "std"]).reset_index()
    
    methods = ["rule_fsm", "rollout_search", "q_learning", "imitation_dt"]
    scenarios = ["slow_player", "sharp_turns", "new_obstacles"]
    
    x = np.arange(len(scenarios))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(methods):
        m_data = summary[summary["method"] == m]
        means = [m_data[m_data["scenario"] == sc]["mean"].values[0] if not m_data[m_data["scenario"] == sc].empty else 0 for sc in scenarios]
        stds = [m_data[m_data["scenario"] == sc]["std"].values[0] if not m_data[m_data["scenario"] == sc].empty else 0 for sc in scenarios]
        ax.bar(x + i * width, means, width, yerr=stds, capsize=4, label=m)
        
    ax.set_ylabel("Tikslinio atstumo išlaikymas (%)")
    ax.set_title("4 metodų palyginimas per 3 scenarijus (30 sąlygų su sėklomis)")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(["Lėtas žaidėjas", "Staigūs posūkiai", "Naujos kliūtys"])
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right")
    
    out1 = fig_dir / "comparison_v2_fair.png"
    plt.tight_layout()
    plt.savefig(out1, dpi=200)
    plt.close()
    print(f"Išsaugotas 1 grafikas: {out1}")
    
    # Sukuriame v1 vs v2 prieš/po grafiką
    fig, ax = plt.subplots(figsize=(8, 4.5))
    v1_vals = [25.0, 89.5, 97.0, 48.5]
    v2_vals = [25.5, 88.8, 85.7, 66.5] # slow_player vidurkiai
    
    x_m = np.arange(len(methods))
    ax.bar(x_m - 0.18, v1_vals, 0.35, label="v1 (Bazinis)", color="#8FAADC")
    ax.bar(x_m + 0.18, v2_vals, 0.35, label="v2 (Patobulintas)", color="#1B6CA8")
    
    ax.set_ylabel("Tikslinio atstumo išlaikymas (%)")
    ax.set_title("Patobulinimo „Prieš / Po“ palyginimas (Slow Player scenarijus)")
    ax.set_xticks(x_m)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 115)
    ax.legend()
    
    out2 = fig_dir / "before_after_v2.png"
    plt.tight_layout()
    plt.savefig(out2, dpi=200)
    plt.close()
    print(f"Išsaugotas 2 grafikas: {out2}")

if __name__ == "__main__":
    main()