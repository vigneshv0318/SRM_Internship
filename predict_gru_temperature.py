from pathlib import Path
import argparse
import pickle

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "gru_forecast_outputs" / "gru_temperature_model.keras"
DEFAULT_SCALER = ROOT / "gru_forecast_outputs" / "temperature_scaler.pkl"
DEFAULT_OUTPUT = ROOT / "gru_forecast_outputs" / "custom_future_predictions.csv"


def load_input_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Temp", "Pressure"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
    df["Pressure"] = pd.to_numeric(df["Pressure"], errors="coerce")

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.dropna(subset=["Date", "Temp", "Pressure"]).sort_values("Date")
        df = (
            df.groupby("Date", as_index=False)
            .agg({"Temp": "mean", "Pressure": "mean"})
            .sort_values("Date")
            .reset_index(drop=True)
        )
    else:
        df = df.dropna(subset=["Temp", "Pressure"]).reset_index(drop=True)

    return df


def inverse_temperature(values: np.ndarray, scaler, feature_count: int = 2) -> np.ndarray:
    padded = np.zeros((len(values), feature_count))
    padded[:, 0] = values.reshape(-1)
    return scaler.inverse_transform(padded)[:, 0]


def predict_future(model, scaler, recent_values: np.ndarray, lookback: int, future_steps: int) -> np.ndarray:
    scaled = scaler.transform(recent_values)
    window = scaled[-lookback:].copy()
    latest_pressure = float(window[-1, 1])
    predictions = []

    for _ in range(future_steps):
        predicted_temp = float(model.predict(window.reshape(1, lookback, 2), verbose=0)[0, 0])
        predictions.append(predicted_temp)
        next_row = np.array([[predicted_temp, latest_pressure]])
        window = np.vstack([window[1:], next_row])

    return inverse_temperature(np.array(predictions), scaler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Use the trained GRU model with your own recent readings.")
    parser.add_argument("--input-csv", type=Path, required=True, help="CSV with Temp and Pressure columns; Date is optional.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Trained .keras GRU model path.")
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER, help="Saved scaler .pkl path.")
    parser.add_argument("--lookback", type=int, default=60, help="Number of recent rows/minutes required by the model.")
    parser.add_argument("--future-steps", type=int, default=60, help="Number of future minutes to predict.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to save predictions.")
    args = parser.parse_args()

    df = load_input_csv(args.input_csv)
    if len(df) < args.lookback:
        raise ValueError(
            f"Need at least {args.lookback} valid rows after cleaning/aggregation, but found {len(df)}."
        )

    model = load_model(args.model)
    with args.scaler.open("rb") as file:
        scaler = pickle.load(file)

    recent_values = df[["Temp", "Pressure"]].to_numpy(dtype=float)
    future_temp = predict_future(model, scaler, recent_values, args.lookback, args.future_steps)

    if "Date" in df.columns and df["Date"].notna().any():
        start = df["Date"].iloc[-1] + pd.Timedelta(minutes=1)
        dates = pd.date_range(start=start, periods=args.future_steps, freq="min").strftime("%d/%m/%Y %H:%M")
    else:
        dates = [f"step_{index + 1}" for index in range(args.future_steps)]

    output = pd.DataFrame({"Date": dates, "PredictedTemp": future_temp})
    args.output.parent.mkdir(exist_ok=True)
    output.to_csv(args.output, index=False)

    print(f"Saved predictions to: {args.output}")
    print(output.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
