from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    csv_path = ROOT / "runs" / "compare_v1.csv"
    if not csv_path.exists():
        print("Run scripts/run_compare.py first to generate runs/compare_v1.csv")
        return

    df = pd.read_csv(csv_path)
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pivot = df.pivot(index="scenario", columns="method", values="desired_band_pct")
    ax = pivot.plot(kind="bar", figsize=(8, 4.5))
    ax.set_ylabel("Laiko dalis, kai išlaikomas tinkamas atstumas iki žaidėjo (%)")
    ax.set_title("Metodų palyginimas pagal scenarijus (v1)")
    plt.xticks(rotation=0)
    plt.tight_layout()

    out_file = fig_dir / "desired_band_pct_v1.png"
    plt.savefig(out_file, dpi=200)
    print(f"Saved chart: {out_file}")


if __name__ == "__main__":
    main()
