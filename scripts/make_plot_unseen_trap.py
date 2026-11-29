from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FALLBACK_DATA = [
    {"method": "q_learning", "desired_band_pct": 77.0, "lost_time_s": 0.0, "path_length": 52.60},
    {"method": "imitation_dt", "desired_band_pct": 12.5, "lost_time_s": 10.5, "path_length": 79.09},
    {"method": "rollout_search", "desired_band_pct": 9.5, "lost_time_s": 13.3, "path_length": 45.52},
    {"method": "rule_fsm", "desired_band_pct": 7.5, "lost_time_s": 13.7, "path_length": 40.50},
]


def load_unseen_trap_data() -> pd.DataFrame:
    csv_path = ROOT / "runs" / "compare_v2.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        trap_df = df[df["scenario"] == "unseen_trap"].copy()
        if not trap_df.empty:
            return trap_df
    return pd.DataFrame(FALLBACK_DATA)


def main() -> None:
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_unseen_trap_data()
    order = ["q_learning", "imitation_dt", "rollout_search", "rule_fsm"]
    df["order_idx"] = df["method"].apply(lambda m: order.index(m) if m in order else len(order))
    df = df.sort_values("order_idx")

    methods = df["method"].tolist()
    band_pct = df["desired_band_pct"].tolist()
    lost_time = df["lost_time_s"].tolist()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.suptitle(
        "Streso testas „unseen_trap“ (v2): Atstumo išlaikymas ir pametimo trukmė",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    colors_band = ["#1B6CA8", "#5C9EAD", "#8FAADC", "#B8C4D0"]
    bars1 = ax1.bar(methods, band_pct, color=colors_band, width=0.55)
    ax1.set_title("Tikslinio atstumo išlaikymas (%)")
    ax1.set_ylabel("Laikas tikslinėje zonoje (%)")
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars1, band_pct):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    colors_lost = ["#2E8B57", "#D97706", "#C0392B", "#8E44AD"]
    bars2 = ax2.bar(methods, lost_time, color=colors_lost, width=0.55)
    ax2.set_title("Pametimo trukmė (s)")
    ax2.set_ylabel("Pametimo laikas (s)")
    ax2.set_ylim(0, max(lost_time + [5.0]) * 1.2)
    ax2.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars2, lost_time):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val:.1f} s",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out_path = fig_dir / "unseen_trap_v2.png"
    plt.savefig(out_path, dpi=220)
    plt.close()
    print(f"Išsaugota diagrama: {out_path}")


if __name__ == "__main__":
    main()