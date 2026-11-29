from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    runs_dir = ROOT / "runs"
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    v1_path = runs_dir / "compare_v1.csv"
    v2_path = runs_dir / "compare_v2.csv"

    if v1_path.exists() and v2_path.exists():
        df_v1 = pd.read_csv(v1_path)
        df_v2 = pd.read_csv(v2_path)
        df_v1["version"] = "v1"
        df_v2["version"] = "v2"
        combined = pd.concat([df_v1, df_v2])

        # Filter strictly for standard baseline scenarios and key comparative models
        baseline_scenarios = ["slow_player", "sharp_turns", "new_obstacles"]
        filtered = combined[
            (combined["scenario"].isin(baseline_scenarios)) &
            (combined["method"].isin(["q_learning", "rollout_search"]))
        ]

        pivot = filtered.pivot(index=["scenario", "method"], columns="version", values="desired_band_pct")
        
        ax = pivot.plot(kind="bar", figsize=(9, 5))
        ax.set_ylabel("Tikslinio atstumo išlaikymas (%)")
        ax.set_xlabel("(Scenarijus, Valdymo metodas)")
        ax.set_title("Metodų patobulinimas: v1 vs v2 (Standartiniai scenarijai)")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "v1_vs_v2_comparison.png", dpi=200)
        plt.close()
        print("Grafikas išsaugotas: reports/figures/v1_vs_v2_comparison.png")

if __name__ == "__main__":
    main()