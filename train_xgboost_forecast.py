from pathlib import Path
import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


ROOT       = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "Csv" / "merged_all_cleaned.csv"
OUTPUT_DIR = ROOT / "xgboost_outputs"

COOL_FLOOR  = 38.46   # mean pre-burst baseline from EDA (°C)
PEAK_TEMP   = 89.63   # mean burst peak from EDA (°C)
THRESHOLD   = 81.44   # best threshold from EDA (°C)


# ── 1. LOAD ────────────────────────────────────────────────────────────────────
def load_minute_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Date", "Temp", "Pressure"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["Date"]     = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["Temp"]     = pd.to_numeric(df["Temp"],     errors="coerce")
    df["Pressure"] = pd.to_numeric(df["Pressure"], errors="coerce")
    df = df.dropna(subset=["Date", "Temp", "Pressure"]).sort_values("Date")

    return (
        df.groupby("Date", as_index=False)
        .agg(Temp=("Temp", "mean"), Pressure=("Pressure", "mean"), Readings=("Temp", "size"))
        .sort_values("Date")
        .reset_index(drop=True)
    )


# ── 2. FEATURES (day-aware, fixed) ─────────────────────────────────────────────
def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    FIX 1: All lags/rolling windows are computed WITHIN each recording day.
            Cross-day contamination is removed by resetting at every day boundary.
    FIX 2: elapsed_minutes is per-day (minutes since that day's first recording),
            not global. This makes it meaningful for any new day.
    FIX 3: Added physics-based relative features that generalise to new days:
            - temp_relative_to_floor  : how far above the resting baseline
            - temp_relative_to_peak   : how far below the burst peak
            - temp_change_1min        : rate of change (generalises across start temps)
            - temp_change_5min        : 5-minute rate of change
            - above_threshold         : binary flag — are we in the hot-burst zone?
    """
    data = df.copy()
    data["date"] = data["Date"].dt.date

    all_days = []

    for day, group in data.groupby("date"):
        g = group.copy().reset_index(drop=True)

        # --- Time features ---
        g["hour"]            = g["Date"].dt.hour
        g["minute"]          = g["Date"].dt.minute
        g["day_of_week"]     = g["Date"].dt.dayofweek

        # FIX 2: per-day elapsed minutes (resets to 0 every day)
        g["elapsed_minutes"] = (g["Date"] - g["Date"].iloc[0]).dt.total_seconds() / 60

        # --- Lag features (within-day only) ---
        for lag in [1, 2, 3, 5, 10, 15, 30]:
            g[f"temp_lag_{lag}"] = g["Temp"].shift(lag)

        # --- Rolling features (within-day only) ---
        shifted = g["Temp"].shift(1)
        g["temp_roll_mean_5"]  = shifted.rolling(5,  min_periods=1).mean()
        g["temp_roll_mean_15"] = shifted.rolling(15, min_periods=1).mean()
        g["temp_roll_std_15"]  = shifted.rolling(15, min_periods=1).std().fillna(0)

        # FIX 3: rate-of-change features (relative, not absolute)
        g["temp_change_1min"]  = g["Temp"].shift(1) - g["Temp"].shift(2)
        g["temp_change_5min"]  = g["Temp"].shift(1) - g["Temp"].shift(6)

        # FIX 3: physics-based relative features
        g["temp_relative_to_floor"] = g["Temp"].shift(1) - COOL_FLOOR
        g["temp_relative_to_peak"]  = PEAK_TEMP - g["Temp"].shift(1)
        g["above_threshold"]        = (g["Temp"].shift(1) >= THRESHOLD).astype(int)

        # Target
        g["target_next_temp"] = g["Temp"].shift(-1)

        all_days.append(g)

    data = pd.concat(all_days, ignore_index=True)
    data = data.dropna().reset_index(drop=True)

    feature_columns = [
        # Time
        "hour", "minute", "day_of_week", "elapsed_minutes",
        # Lag (within-day)
        "temp_lag_1", "temp_lag_2", "temp_lag_3", "temp_lag_5",
        "temp_lag_10", "temp_lag_15", "temp_lag_30",
        # Rolling (within-day)
        "temp_roll_mean_5", "temp_roll_mean_15", "temp_roll_std_15",
        # Rate of change (generalises to new days)
        "temp_change_1min", "temp_change_5min",
        # Physics-based relative (generalises to any starting temp)
        "temp_relative_to_floor", "temp_relative_to_peak", "above_threshold",
        # Sensor metadata
        "Readings",
        # NOTE: Pressure dropped — constant value, zero importance
    ]

    return data, feature_columns


# ── 3. CROSS-VALIDATION (leave-one-day-out) ────────────────────────────────────
def leave_one_day_out_cv(model_df: pd.DataFrame, feature_columns: list[str],
                          args: argparse.Namespace) -> dict:
    """
    FIX 4: Instead of a single 80/20 split (which inflated accuracy),
    train on N-1 days, test on the held-out day. Rotate through all days.
    This gives a honest accuracy score for truly unseen new days.
    """
    days = sorted(model_df["date"].unique())
    day_results = []

    for held_out_day in days:
        train = model_df[model_df["date"] != held_out_day].copy()
        test  = model_df[model_df["date"] == held_out_day].copy()

        if len(test) < 10:
            continue

        model = build_model(args)
        model.fit(train[feature_columns], train["target_next_temp"], verbose=False)

        predicted = model.predict(test[feature_columns])
        mae  = float(mean_absolute_error(test["target_next_temp"], predicted))
        rmse = float(np.sqrt(mean_squared_error(test["target_next_temp"], predicted)))
        r2   = float(r2_score(test["target_next_temp"], predicted))

        day_results.append({"day": str(held_out_day), "mae": mae, "rmse": rmse, "r2": r2, "rows": len(test)})
        print(f"  Held-out {held_out_day}: MAE={mae:.3f}°C  RMSE={rmse:.3f}°C  R²={r2:.4f}  ({len(test)} rows)")

    results_df = pd.DataFrame(day_results)
    return {
        "mean_mae":  float(results_df["mae"].mean()),
        "mean_rmse": float(results_df["rmse"].mean()),
        "mean_r2":   float(results_df["r2"].mean()),
        "per_day":   day_results,
    }


# ── 4. MODEL ───────────────────────────────────────────────────────────────────
def build_model(args: argparse.Namespace) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        min_child_weight=args.min_child_weight,
        reg_lambda=args.reg_lambda,
        random_state=args.seed,
        n_jobs=-1,
    )


# ── 5. FORECAST NEW DAY ────────────────────────────────────────────────────────
def forecast_new_day(model: XGBRegressor, start_datetime: pd.Timestamp,
                     start_temp: float, feature_columns: list[str],
                     steps: int, readings_median: float) -> pd.DataFrame:
    """
    FIX 5: Forecast for a genuinely new day with a known starting temperature.
    elapsed_minutes resets to 0 at the start of each new day (per-day feature).
    The model no longer needs to know the absolute date — only elapsed time
    and the relative temperature features.
    """
    # Seed with enough history for the longest lag (30 min)
    seed_rows = 35
    seed_temps = [start_temp] * seed_rows
    seed_dates = [start_datetime - pd.Timedelta(minutes=seed_rows - i) for i in range(seed_rows)]

    working = pd.DataFrame({
        "Date": seed_dates + [start_datetime],
        "Temp": seed_temps + [start_temp],
        "Pressure": [-54.613335] * (seed_rows + 1),
        "Readings": [readings_median] * (seed_rows + 1),
    })

    predictions = []
    for step in range(steps):
        features_df, _ = make_features(working)
        if len(features_df) == 0:
            break
        latest = features_df.iloc[[-1]]

        # Ensure all feature columns exist
        missing_cols = set(feature_columns) - set(latest.columns)
        for col in missing_cols:
            latest[col] = 0

        predicted = float(model.predict(latest[feature_columns])[0])
        # Clip to physical bounds from EDA
        predicted = float(np.clip(predicted, 36.0, 92.0))

        next_date = working["Date"].iloc[-1] + pd.Timedelta(minutes=1)
        next_row  = pd.DataFrame({
            "Date": [next_date], "Temp": [predicted],
            "Pressure": [-54.613335], "Readings": [readings_median],
        })
        working = pd.concat([working, next_row], ignore_index=True)
        predictions.append({
            "Date": next_date.strftime("%d/%m/%Y %H:%M"),
            "PredictedTemp": round(predicted, 4),
            "ElapsedMin": step + 1,
            "Phase": "HOT" if predicted >= THRESHOLD else ("COOL" if predicted < 45 else "TRANSITION"),
        })

    return pd.DataFrame(predictions)


# ── 6. PLOTS ───────────────────────────────────────────────────────────────────
def save_prediction_plot(test_dates, actual, predicted, output_path: Path) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(test_dates, actual,    label="Actual temperature",    linewidth=1.8)
    plt.plot(test_dates, predicted, label="Predicted temperature", linewidth=1.8, linestyle="--")
    plt.axhline(THRESHOLD, color="red", linewidth=1.2, linestyle=":", label=f"Threshold {THRESHOLD}°C")
    plt.xlabel("Date"); plt.ylabel("Temperature (°C)")
    plt.title("XGBoost Temperature Forecast: Test Data")
    plt.legend(); plt.grid(True, alpha=0.35); plt.tight_layout()
    plt.savefig(output_path, dpi=160); plt.close()


def save_importance_plot(importance: pd.DataFrame, output_path: Path) -> None:
    top = importance.head(15).iloc[::-1]
    plt.figure(figsize=(10, 7))
    plt.barh(top["Feature"], top["Importance"], color="#2563eb")
    plt.xlabel("Feature importance"); plt.title("XGBoost Feature Importance (fixed model)")
    plt.grid(axis="x", alpha=0.3); plt.tight_layout()
    plt.savefig(output_path, dpi=160); plt.close()


# ── 7. MAIN ────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="XGBoost temperature forecaster (day-aware, fixed).")
    parser.add_argument("--data",         type=Path,  default=DEFAULT_DATASET)
    parser.add_argument("--future-steps", type=int,   default=480, help="Minutes to forecast for new day (default 480 = 8hrs)")
    parser.add_argument("--start-temp",   type=float, default=89.0, help="Starting temp for new day forecast (°C)")
    parser.add_argument("--start-time",   type=str,   default="09:00", help="Start time for new day forecast (HH:MM)")
    parser.add_argument("--run-cv",       action="store_true", help="Run leave-one-day-out cross-validation")
    parser.add_argument("--n-estimators",    type=int,   default=500)
    parser.add_argument("--max-depth",       type=int,   default=4)
    parser.add_argument("--learning-rate",   type=float, default=0.03)
    parser.add_argument("--subsample",       type=float, default=0.9)
    parser.add_argument("--colsample-bytree",type=float, default=0.9)
    parser.add_argument("--min-child-weight",type=float, default=2.0)
    parser.add_argument("--reg-lambda",      type=float, default=1.0)
    parser.add_argument("--seed",            type=int,   default=42)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load and feature-engineer
    minute   = load_minute_dataset(args.data)
    model_df, feature_columns = make_features(minute)
    model_df["date"] = pd.to_datetime(model_df["Date"]).dt.date

    print(f"Rows after feature engineering: {len(model_df)}")
    print(f"Features used: {len(feature_columns)}")
    print(f"Recording days: {model_df['date'].nunique()}")
    print()

    # Leave-one-day-out CV (honest accuracy)
    cv_results = {}
    if args.run_cv:
        print("=== Leave-one-day-out cross-validation ===")
        cv_results = leave_one_day_out_cv(model_df, feature_columns, args)
        print(f"\nCV Summary → Mean MAE: {cv_results['mean_mae']:.3f}°C  "
              f"Mean RMSE: {cv_results['mean_rmse']:.3f}°C  "
              f"Mean R²: {cv_results['mean_r2']:.4f}")
        print()

    # Final model: train on ALL data
    final_model = build_model(args)
    final_model.fit(model_df[feature_columns], model_df["target_next_temp"], verbose=False)

    # Test set evaluation (last 3 days held out properly)
    last_days = sorted(model_df["date"].unique())[-3:]
    train_final = model_df[~model_df["date"].isin(last_days)]
    test_final  = model_df[ model_df["date"].isin(last_days)]

    eval_model = build_model(args)
    eval_model.fit(train_final[feature_columns], train_final["target_next_temp"], verbose=False)
    predicted_test = eval_model.predict(test_final[feature_columns])

    mae  = float(mean_absolute_error(test_final["target_next_temp"], predicted_test))
    rmse = float(np.sqrt(mean_squared_error(test_final["target_next_temp"], predicted_test)))
    r2   = float(r2_score(test_final["target_next_temp"], predicted_test))
    print(f"Test (last 3 days unseen): MAE={mae:.3f}°C  RMSE={rmse:.3f}°C  R²={r2:.4f}")

    # Save test predictions
    test_predictions = pd.DataFrame({
        "Date":         test_final["Date"].dt.strftime("%d/%m/%Y %H:%M"),
        "ActualTemp":   test_final["target_next_temp"].to_numpy(),
        "PredictedTemp": predicted_test,
        "Error":        test_final["target_next_temp"].to_numpy() - predicted_test,
    })
    test_predictions.to_csv(OUTPUT_DIR / "xgboost_test_predictions.csv", index=False)

    # Forecast new day
    start_dt = pd.Timestamp(f"2026-04-09 {args.start_time}:00")
    future_df = forecast_new_day(
        final_model, start_dt, args.start_temp,
        feature_columns, args.future_steps, float(minute["Readings"].median())
    )
    future_df.to_csv(OUTPUT_DIR / "xgboost_future_predictions.csv", index=False)
    print(f"\nForecast for new day ({start_dt.date()}):")
    print(f"  Start temp: {args.start_temp}°C")
    print(f"  Steps: {args.future_steps} minutes")
    print(f"  HOT phase rows: {(future_df['Phase']=='HOT').sum()}")
    print(f"  TRANSITION rows: {(future_df['Phase']=='TRANSITION').sum()}")
    print(f"  COOL floor rows: {(future_df['Phase']=='COOL').sum()}")

    # Feature importance
    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": final_model.feature_importances_
    }).sort_values("Importance", ascending=False)
    importance.to_csv(OUTPUT_DIR / "xgboost_feature_importance.csv", index=False)

    # Save model
    joblib.dump({"model": final_model, "feature_columns": feature_columns,
                 "cool_floor": COOL_FLOOR, "peak_temp": PEAK_TEMP, "threshold": THRESHOLD},
                OUTPUT_DIR / "xgboost_temperature_model.pkl")
    final_model.save_model(OUTPUT_DIR / "xgboost_temperature_model.json")

    # Plots
    save_prediction_plot(test_final["Date"], test_final["target_next_temp"].to_numpy(),
                         predicted_test, OUTPUT_DIR / "xgboost_test_plot.png")
    save_importance_plot(importance, OUTPUT_DIR / "xgboost_feature_importance.png")

    metrics = {
        "fixes_applied": [
            "FIX1: lag features now computed within-day only (no cross-day contamination)",
            "FIX2: elapsed_minutes is per-day (resets to 0 each day)",
            "FIX3: added relative physics features: temp_relative_to_floor, temp_relative_to_peak, temp_change_1min, temp_change_5min, above_threshold",
            "FIX4: leave-one-day-out CV for honest accuracy (run with --run-cv)",
            "FIX5: new day forecast uses per-day elapsed_minutes (works on any new day)",
            "Pressure dropped (constant value, 0 importance)",
            "temp_lag_60 dropped (pointed to wrong day across gaps)",
        ],
        "rows_after_feature_engineering": int(len(model_df)),
        "recording_days": int(model_df["date"].nunique()),
        "features": feature_columns,
        "test_mae_celsius": mae,
        "test_rmse_celsius": rmse,
        "test_r2": r2,
        "cv_results": cv_results,
        "threshold_celsius": THRESHOLD,
        "cool_floor_celsius": COOL_FLOOR,
        "peak_temp_celsius": PEAK_TEMP,
    }

    with (OUTPUT_DIR / "xgboost_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nAll outputs saved to:", OUTPUT_DIR)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("cv_results", "fixes_applied", "features")}, indent=2))


if __name__ == "__main__":
    main()