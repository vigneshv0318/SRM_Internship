from pathlib import Path
import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "Csv" / "merged_all_cleaned.csv"
OUTPUT_DIR = ROOT / "linear_regression_outputs"


def load_minute_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Date", "Temp", "Pressure"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
    df["Pressure"] = pd.to_numeric(df["Pressure"], errors="coerce")
    df = df.dropna(subset=["Date", "Temp", "Pressure"]).sort_values("Date")

    minute = (
        df.groupby("Date", as_index=False)
        .agg(Temp=("Temp", "mean"), Pressure=("Pressure", "mean"), Readings=("Temp", "size"))
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return minute


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    data = df.copy()
    data["hour"] = data["Date"].dt.hour
    data["minute"] = data["Date"].dt.minute
    data["day_of_week"] = data["Date"].dt.dayofweek
    data["elapsed_minutes"] = (data["Date"] - data["Date"].min()).dt.total_seconds() / 60

    for lag in [1, 2, 3, 5, 10, 15, 30, 60]:
        data[f"temp_lag_{lag}"] = data["Temp"].shift(lag)

    data["temp_roll_mean_5"] = data["Temp"].shift(1).rolling(5).mean()
    data["temp_roll_mean_15"] = data["Temp"].shift(1).rolling(15).mean()
    data["temp_roll_mean_60"] = data["Temp"].shift(1).rolling(60).mean()
    data["temp_roll_std_15"] = data["Temp"].shift(1).rolling(15).std()

    data["target_next_temp"] = data["Temp"].shift(-1)
    data = data.dropna().reset_index(drop=True)

    feature_columns = [
        "Pressure",
        "Readings",
        "hour",
        "minute",
        "day_of_week",
        "elapsed_minutes",
        "temp_lag_1",
        "temp_lag_2",
        "temp_lag_3",
        "temp_lag_5",
        "temp_lag_10",
        "temp_lag_15",
        "temp_lag_30",
        "temp_lag_60",
        "temp_roll_mean_5",
        "temp_roll_mean_15",
        "temp_roll_mean_60",
        "temp_roll_std_15",
    ]
    return data, feature_columns


def forecast_future(model: Pipeline, history: pd.DataFrame, feature_columns: list[str], steps: int) -> pd.DataFrame:
    working = history.copy().reset_index(drop=True)
    predictions = []

    for _ in range(steps):
        features_df, _ = make_features(working)
        latest = features_df.iloc[[-1]]
        predicted = float(model.predict(latest[feature_columns])[0])
        next_date = working["Date"].iloc[-1] + pd.Timedelta(minutes=1)
        next_row = pd.DataFrame(
            {
                "Date": [next_date],
                "Temp": [predicted],
                "Pressure": [working["Pressure"].iloc[-1]],
                "Readings": [working["Readings"].median()],
            }
        )
        working = pd.concat([working, next_row], ignore_index=True)
        predictions.append({"Date": next_date.strftime("%d/%m/%Y %H:%M"), "PredictedTemp": predicted})

    return pd.DataFrame(predictions)


def save_plot(test_dates, actual, predicted, output_path: Path) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(test_dates, actual, label="Actual temperature", linewidth=1.8)
    plt.plot(test_dates, predicted, label="Predicted temperature", linewidth=1.8)
    plt.xlabel("Date")
    plt.ylabel("Temperature")
    plt.title("Linear Regression Temperature Forecast: Test Data")
    plt.legend()
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Linear Regression model for temperature forecasting.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to merged_all_cleaned.csv")
    parser.add_argument("--future-steps", type=int, default=60, help="Number of future minutes to forecast.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)
    minute = load_minute_dataset(args.data)
    model_df, feature_columns = make_features(minute)

    split_index = int(len(model_df) * 0.8)
    train = model_df.iloc[:split_index].copy()
    test = model_df.iloc[split_index:].copy()

    x_train = train[feature_columns]
    y_train = train["target_next_temp"]
    x_test = test[feature_columns]
    y_test = test["target_next_temp"]

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("linear_regression", LinearRegression()),
        ]
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)

    mae = float(mean_absolute_error(y_test, predicted))
    rmse = float(np.sqrt(mean_squared_error(y_test, predicted)))
    r2 = float(r2_score(y_test, predicted))

    test_predictions = pd.DataFrame(
        {
            "Date": test["Date"].dt.strftime("%d/%m/%Y %H:%M"),
            "ActualTemp": y_test.to_numpy(),
            "PredictedTemp": predicted,
            "Error": y_test.to_numpy() - predicted,
        }
    )
    test_predictions.to_csv(OUTPUT_DIR / "linear_regression_test_predictions.csv", index=False)

    future_predictions = forecast_future(model, minute, feature_columns, args.future_steps)
    future_predictions.to_csv(OUTPUT_DIR / "linear_regression_future_predictions.csv", index=False)

    joblib.dump({"model": model, "feature_columns": feature_columns}, OUTPUT_DIR / "linear_regression_temperature_model.pkl")
    save_plot(test["Date"], y_test.to_numpy(), predicted, OUTPUT_DIR / "linear_regression_test_plot.png")

    coefficients = model.named_steps["linear_regression"].coef_
    coefficient_table = pd.DataFrame({"Feature": feature_columns, "Coefficient": coefficients})
    coefficient_table["AbsCoefficient"] = coefficient_table["Coefficient"].abs()
    coefficient_table = coefficient_table.sort_values("AbsCoefficient", ascending=False).drop(columns=["AbsCoefficient"])
    coefficient_table.to_csv(OUTPUT_DIR / "linear_regression_coefficients.csv", index=False)

    metrics = {
        "source_file": str(args.data),
        "raw_rows_after_cleaning": int(pd.read_csv(args.data).shape[0]),
        "minute_level_rows": int(len(minute)),
        "model_rows_after_lag_features": int(len(model_df)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "split": "80% train / 20% test, chronological",
        "target": "next minute temperature",
        "features": feature_columns,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "future_steps_minutes": int(args.future_steps),
        "outputs": {
            "model": str(OUTPUT_DIR / "linear_regression_temperature_model.pkl"),
            "test_predictions": str(OUTPUT_DIR / "linear_regression_test_predictions.csv"),
            "future_predictions": str(OUTPUT_DIR / "linear_regression_future_predictions.csv"),
            "coefficients": str(OUTPUT_DIR / "linear_regression_coefficients.csv"),
            "test_plot": str(OUTPUT_DIR / "linear_regression_test_plot.png"),
        },
    }

    with (OUTPUT_DIR / "linear_regression_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
