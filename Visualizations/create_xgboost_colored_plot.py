from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "xgboost_outputs" / "xgboost_future_predictions.csv"
OUTPUT_PNG = ROOT / "Visualizations" / "xgboost_future_predictions_colored.png"


def main():
    df = pd.read_csv(DATASET)
    # try common datetime formats
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["PredictedTemp"] = pd.to_numeric(df["PredictedTemp"], errors="coerce")
    df = df.dropna(subset=["Date", "PredictedTemp"]).sort_values("Date").reset_index(drop=True)

    # Rolling average for smoother trend (window minutes)
    roll_win = 9
    df["Rolling"] = df["PredictedTemp"].rolling(window=roll_win, min_periods=1, center=True).mean()

    # Colors for phases
    phase_colors = {
        "HOT": "#d9480f",        # orange-red
        "TRANSITION": "#f59e0b", # amber
        "COOL": "#0ea5a4",       # teal
    }

    # Prepare plot
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)

    # Background thin line for context
    ax.plot(df["Date"], df["PredictedTemp"], color="#94a3b8", linewidth=1, alpha=0.6, label="Predicted (raw)")

    # Plot contiguous segments colored by Phase for better visibility
    df["phase_change"] = (df["Phase"] != df["Phase"].shift(1)).cumsum()
    for _, seg in df.groupby("phase_change"):
        phase = seg["Phase"].iloc[0]
        color = phase_colors.get(phase, "#374151")
        ax.plot(seg["Date"], seg["PredictedTemp"], color=color, linewidth=2.6, alpha=0.95)

    # Rolling average overlay (clear contrasting color)
    ax.plot(df["Date"], df["Rolling"], color="#111827", linewidth=2.4, linestyle="-", label=f"Rolling avg ({roll_win})")

    # Mark phase change vertical lines (optional)
    change_idx = df.index[df["phase_change"].diff().fillna(0) != 0].tolist()
    for idx in change_idx:
        ax.axvline(df.at[idx, "Date"], color="#1f2937", alpha=0.12, linewidth=1)

    # Formatting
    ax.set_title("XGBoost Predicted Temperature — Colored by Phase", fontsize=16, weight="bold")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="upper right")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m %H:%M'))
    fig.autofmt_xdate(rotation=30)

    # KPIs on the plot
    pts = len(df)
    avg = df["PredictedTemp"].mean()
    rng = (df["PredictedTemp"].min(), df["PredictedTemp"].max())
    text = f"Points: {pts}  •  Avg: {avg:.2f} °C  •  Range: {rng[0]:.1f}–{rng[1]:.1f} °C"
    ax.text(0.01, -0.15, text, transform=ax.transAxes, fontsize=10, color="#374151")

    plt.tight_layout()

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
