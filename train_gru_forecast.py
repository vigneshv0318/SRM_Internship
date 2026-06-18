from pathlib import Path
import argparse
import json
import pickle
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import GRU, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "merged_all_cleaned.csv"
OUTPUT_DIR = ROOT / "gru_forecast_outputs"


def set_reproducible(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected_columns = {"Date", "Temp", "Pressure"}
    missing = expected_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M", errors="coerce")
    df["Temp"] = pd.to_numeric(df["Temp"], errors="coerce")
    df["Pressure"] = pd.to_numeric(df["Pressure"], errors="coerce")
    df = df.dropna(subset=["Date", "Temp", "Pressure"]).sort_values("Date")

    # Multiple sensor readings exist for each minute. The GRU needs one value per
    # time step, so keep the minute-level signal by averaging readings per minute.
    df = (
        df.groupby("Date", as_index=False)
        .agg({"Temp": "mean", "Pressure": "mean"})
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return df


def make_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for index in range(lookback, len(values)):
        x.append(values[index - lookback : index])
        y.append(values[index, 0])
    return np.array(x), np.array(y)


def build_model(lookback: int, feature_count: int, learning_rate: float) -> Sequential:
    model = Sequential(
        [
            Input(shape=(lookback, feature_count)),
            GRU(64, return_sequences=True),
            Dropout(0.2),
            GRU(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss="mse", metrics=["mae"])
    return model


def inverse_temperature(values: np.ndarray, scaler: MinMaxScaler, feature_count: int) -> np.ndarray:
    padded = np.zeros((len(values), feature_count))
    padded[:, 0] = values.reshape(-1)
    return scaler.inverse_transform(padded)[:, 0]


def forecast_future(
    model: Sequential,
    scaled_values: np.ndarray,
    scaler: MinMaxScaler,
    lookback: int,
    steps: int,
) -> np.ndarray:
    window = scaled_values[-lookback:].copy()
    predictions = []

    # Pressure is filled with the most recent scaled pressure because future
    # pressure is not being predicted by this temperature model.
    latest_pressure = float(scaled_values[-1, 1])
    for _ in range(steps):
        predicted_temp = float(model.predict(window.reshape(1, lookback, 2), verbose=0)[0, 0])
        predictions.append(predicted_temp)
        next_row = np.array([[predicted_temp, latest_pressure]])
        window = np.vstack([window[1:], next_row])

    return inverse_temperature(np.array(predictions), scaler, 2)


def save_training_plot(history, output_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.title("GRU Temperature Forecast Training")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_prediction_plot(actual: np.ndarray, predicted: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(actual, label="Actual temperature", linewidth=1.5)
    plt.plot(predicted, label="Predicted temperature", linewidth=1.5)
    plt.xlabel("Test time step")
    plt.ylabel("Temperature")
    plt.title("GRU Test Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GRU model for future temperature forecasting.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to cleaned CSV dataset.")
    parser.add_argument("--lookback", type=int, default=60, help="Number of previous minutes used for prediction.")
    parser.add_argument("--future-steps", type=int, default=60, help="Number of future minutes to forecast.")
    parser.add_argument("--epochs", type=int, default=40, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    set_reproducible(args.seed)
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_dataset(args.data)
    if len(df) <= args.lookback + 10:
        raise ValueError("Not enough rows for the selected lookback window.")

    feature_columns = ["Temp", "Pressure"]
    values = df[feature_columns].to_numpy(dtype=float)

    train_size = int(len(values) * 0.8)
    train_values = values[:train_size]
    test_values = values[train_size - args.lookback :]

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_values)
    test_scaled = scaler.transform(test_values)
    all_scaled = scaler.transform(values)

    x_train, y_train = make_sequences(train_scaled, args.lookback)
    x_test, y_test = make_sequences(test_scaled, args.lookback)

    model = build_model(args.lookback, x_train.shape[2], args.learning_rate)
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5, min_lr=1e-5),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    predicted_scaled = model.predict(x_test, verbose=0).reshape(-1)
    actual_temp = inverse_temperature(y_test, scaler, len(feature_columns))
    predicted_temp = inverse_temperature(predicted_scaled, scaler, len(feature_columns))

    rmse = float(np.sqrt(mean_squared_error(actual_temp, predicted_temp)))
    mae = float(mean_absolute_error(actual_temp, predicted_temp))
    r2 = float(r2_score(actual_temp, predicted_temp))

    test_dates = df["Date"].iloc[train_size:].reset_index(drop=True)
    test_predictions = pd.DataFrame(
        {
            "Date": test_dates.dt.strftime("%d/%m/%Y %H:%M"),
            "ActualTemp": actual_temp,
            "PredictedTemp": predicted_temp,
            "Error": actual_temp - predicted_temp,
        }
    )
    test_predictions.to_csv(OUTPUT_DIR / "gru_test_predictions.csv", index=False)

    future_temp = forecast_future(model, all_scaled, scaler, args.lookback, args.future_steps)
    future_dates = pd.date_range(
        start=df["Date"].iloc[-1] + pd.Timedelta(minutes=1),
        periods=args.future_steps,
        freq="min",
    )
    future_predictions = pd.DataFrame(
        {
            "Date": future_dates.strftime("%d/%m/%Y %H:%M"),
            "PredictedTemp": future_temp,
        }
    )
    future_predictions.to_csv(OUTPUT_DIR / "gru_future_predictions.csv", index=False)

    model.save(OUTPUT_DIR / "gru_temperature_model.keras")
    with (OUTPUT_DIR / "temperature_scaler.pkl").open("wb") as file:
        pickle.dump(scaler, file)

    save_training_plot(history, OUTPUT_DIR / "training_loss.png")
    save_prediction_plot(actual_temp, predicted_temp, OUTPUT_DIR / "test_prediction_plot.png")

    metrics = {
        "source_file": str(args.data),
        "rows_in_cleaned_file": int(pd.read_csv(args.data).shape[0]),
        "rows_after_minute_aggregation": int(len(df)),
        "date_min": df["Date"].min().strftime("%d/%m/%Y %H:%M"),
        "date_max": df["Date"].max().strftime("%d/%m/%Y %H:%M"),
        "lookback_minutes": int(args.lookback),
        "future_steps_minutes": int(args.future_steps),
        "train_sequences": int(len(x_train)),
        "test_sequences": int(len(x_test)),
        "epochs_completed": int(len(history.history["loss"])),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "outputs": {
            "model": str(OUTPUT_DIR / "gru_temperature_model.keras"),
            "scaler": str(OUTPUT_DIR / "temperature_scaler.pkl"),
            "test_predictions": str(OUTPUT_DIR / "gru_test_predictions.csv"),
            "future_predictions": str(OUTPUT_DIR / "gru_future_predictions.csv"),
            "training_loss_plot": str(OUTPUT_DIR / "training_loss.png"),
            "test_prediction_plot": str(OUTPUT_DIR / "test_prediction_plot.png"),
        },
    }
    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
