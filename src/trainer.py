from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.models import LSTMRegressor, TransformerRegressor


class SequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray, targets: np.ndarray) -> None:
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[index], self.targets[index]


@dataclass
class DatasetBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    test_dates: pd.Series
    test_dataset_names: pd.Series
    current_close_test: np.ndarray
    feature_scaler: StandardScaler
    target_scaler: StandardScaler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ensure_frame_list(frames: pd.DataFrame | list[pd.DataFrame]) -> list[pd.DataFrame]:
    if isinstance(frames, pd.DataFrame):
        return [frames]
    return [frame for frame in frames if frame is not None and not frame.empty]


def _prepare_model_frame(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    unique_feature_columns = list(dict.fromkeys(feature_columns))
    extra_columns = [column for column in unique_feature_columns if column != "close"]
    model_frame = frame[["date", "close", "target_next_close", *extra_columns]].copy()
    if "dataset_name" in frame.columns:
        model_frame["dataset_name"] = frame["dataset_name"].astype(str).values
    else:
        model_frame["dataset_name"] = "default"
    return model_frame


def _build_scaled_sequences(
    model_frame: pd.DataFrame,
    unique_feature_columns: list[str],
    lookback: int,
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, np.ndarray]:
    scaled_features = feature_scaler.transform(model_frame[unique_feature_columns])
    scaled_targets = target_scaler.transform(model_frame[["target_next_close"]]).reshape(-1)

    sequences: list[np.ndarray] = []
    targets: list[float] = []
    dates: list[pd.Timestamp] = []
    dataset_names: list[str] = []
    current_close_values: list[float] = []

    total_rows = len(model_frame)
    for end_index in range(lookback, total_rows):
        start_index = end_index - lookback
        sequences.append(scaled_features[start_index:end_index])
        targets.append(float(scaled_targets[end_index]))
        dates.append(model_frame.iloc[end_index]["date"])
        dataset_names.append(str(model_frame.iloc[end_index]["dataset_name"]))
        current_close_values.append(float(model_frame.iloc[end_index]["close"]))

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        pd.Series(dates),
        pd.Series(dataset_names),
        np.asarray(current_close_values, dtype=np.float32),
    )


def _concat_arrays(chunks: list[np.ndarray], fallback_shape: tuple[int, ...]) -> np.ndarray:
    if not chunks:
        return np.empty(fallback_shape, dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def build_sequences(
    train_frames: pd.DataFrame | list[pd.DataFrame],
    feature_columns: list[str],
    lookback: int,
    train_ratio: float,
    val_ratio: float,
    test_frame: pd.DataFrame | None = None,
) -> DatasetBundle:
    train_frame_list = _ensure_frame_list(train_frames)
    if not train_frame_list:
        raise ValueError("At least one training feature frame is required.")

    unique_feature_columns = list(dict.fromkeys(feature_columns))
    train_model_frames = [_prepare_model_frame(frame, unique_feature_columns) for frame in train_frame_list]
    test_model_frame = _prepare_model_frame(test_frame, unique_feature_columns) if test_frame is not None else None

    fit_feature_parts: list[pd.DataFrame] = []
    fit_target_parts: list[pd.DataFrame] = []
    for model_frame in train_model_frames:
        total_rows = len(model_frame)
        train_end = int(total_rows * train_ratio)
        val_end = int(total_rows * (train_ratio + val_ratio))
        if train_end <= lookback:
            raise ValueError("Dataset is too small for the requested lookback/train split.")
        if test_model_frame is None and val_end <= train_end:
            raise ValueError("Dataset is too small for the requested validation split.")
        fit_feature_parts.append(model_frame.loc[: train_end - 1, unique_feature_columns])
        fit_target_parts.append(model_frame.loc[: train_end - 1, ["target_next_close"]])

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    feature_scaler.fit(pd.concat(fit_feature_parts, ignore_index=True))
    target_scaler.fit(pd.concat(fit_target_parts, ignore_index=True))

    X_train_parts: list[np.ndarray] = []
    y_train_parts: list[np.ndarray] = []
    X_val_parts: list[np.ndarray] = []
    y_val_parts: list[np.ndarray] = []
    X_test_parts: list[np.ndarray] = []
    y_test_parts: list[np.ndarray] = []
    test_dates_parts: list[pd.Series] = []
    test_dataset_parts: list[pd.Series] = []
    current_close_parts: list[np.ndarray] = []

    for model_frame in train_model_frames:
        total_rows = len(model_frame)
        train_end = int(total_rows * train_ratio)
        val_end = int(total_rows * (train_ratio + val_ratio))
        X, y, dates, dataset_names, current_close = _build_scaled_sequences(
            model_frame=model_frame,
            unique_feature_columns=unique_feature_columns,
            lookback=lookback,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
        )
        sample_train_end = min(max(train_end - lookback, 1), len(X))
        if test_model_frame is None:
            sample_val_end = min(max(val_end - lookback, sample_train_end + 1), len(X))
            X_train_parts.append(X[:sample_train_end])
            y_train_parts.append(y[:sample_train_end])
            X_val_parts.append(X[sample_train_end:sample_val_end])
            y_val_parts.append(y[sample_train_end:sample_val_end])
            X_test_parts.append(X[sample_val_end:])
            y_test_parts.append(y[sample_val_end:])
            test_dates_parts.append(dates[sample_val_end:].reset_index(drop=True))
            test_dataset_parts.append(dataset_names[sample_val_end:].reset_index(drop=True))
            current_close_parts.append(current_close[sample_val_end:])
        else:
            X_train_parts.append(X[:sample_train_end])
            y_train_parts.append(y[:sample_train_end])
            X_val_parts.append(X[sample_train_end:])
            y_val_parts.append(y[sample_train_end:])

    if test_model_frame is not None:
        X_test, y_test, test_dates, test_dataset_names, current_close_test = _build_scaled_sequences(
            model_frame=test_model_frame,
            unique_feature_columns=unique_feature_columns,
            lookback=lookback,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
        )
        X_test_parts.append(X_test)
        y_test_parts.append(y_test)
        test_dates_parts.append(test_dates.reset_index(drop=True))
        test_dataset_parts.append(test_dataset_names.reset_index(drop=True))
        current_close_parts.append(current_close_test)

    X_train = _concat_arrays(X_train_parts, (0, lookback, len(unique_feature_columns)))
    y_train = _concat_arrays(y_train_parts, (0,))
    X_val = _concat_arrays(X_val_parts, (0, lookback, len(unique_feature_columns)))
    y_val = _concat_arrays(y_val_parts, (0,))
    X_test = _concat_arrays(X_test_parts, (0, lookback, len(unique_feature_columns)))
    y_test = _concat_arrays(y_test_parts, (0,))
    test_dates = pd.concat(test_dates_parts, ignore_index=True) if test_dates_parts else pd.Series(dtype="datetime64[ns]")
    test_dataset_names = pd.concat(test_dataset_parts, ignore_index=True) if test_dataset_parts else pd.Series(dtype="object")
    current_close_test = _concat_arrays(current_close_parts, (0,))

    if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
        raise ValueError("Unable to construct train/validation/test sequences from the selected datasets.")

    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        test_dates=test_dates,
        test_dataset_names=test_dataset_names,
        current_close_test=current_close_test,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
    )


def create_model(
    model_name: str,
    input_size: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    num_heads: int,
) -> nn.Module:
    model_name = model_name.lower()
    if model_name == "lstm":
        return LSTMRegressor(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
    if model_name == "transformer":
        if hidden_size % num_heads != 0:
            raise ValueError("For Transformer, hidden_size must be divisible by num_heads.")
        return TransformerRegressor(
            input_size=input_size,
            d_model=hidden_size,
            nhead=num_heads,
            num_layers=num_layers,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
        )
    raise ValueError("model_name must be either 'lstm' or 'transformer'.")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    device: torch.device,
) -> tuple[nn.Module, dict[str, list[float]]]:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_state = None
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            predictions = model(features)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for features, targets in val_loader:
                features = features.to(device)
                targets = targets.to(device)
                predictions = model(features)
                loss = criterion(predictions, targets)
                val_losses.append(loss.item())

        mean_val_loss = float(np.mean(val_losses))
        mean_train_loss = float(np.mean(train_losses))
        history["train_loss"].append(mean_train_loss)
        history["val_loss"].append(mean_val_loss)
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={mean_train_loss:.6f} | val_loss={mean_val_loss:.6f}"
        )

        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")

    model.load_state_dict(best_state)
    return model, history


def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for features, _ in loader:
            features = features.to(device)
            batch_predictions = model(features).cpu().numpy()
            outputs.append(batch_predictions)
    return np.concatenate(outputs, axis=0)


def inverse_transform_targets(values: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.inverse_transform(values.reshape(-1, 1)).reshape(-1)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def generate_signals(
    actual_next_close: np.ndarray,
    predicted_next_close: np.ndarray,
    current_close: np.ndarray,
    threshold: float = 0.005,
) -> dict[str, np.ndarray]:
    predicted_return = (predicted_next_close - current_close) / current_close
    actual_return = (actual_next_close - current_close) / current_close
    position = (predicted_return > threshold).astype(float)
    strategy_return = position * actual_return
    benchmark_return = actual_return

    return {
        "predicted_return": predicted_return,
        "actual_return": actual_return,
        "position": position,
        "strategy_return": strategy_return,
        "benchmark_return": benchmark_return,
    }


def summarize_backtest(signal_dict: dict[str, np.ndarray]) -> dict[str, float]:
    strategy_curve = np.cumprod(1 + signal_dict["strategy_return"])
    benchmark_curve = np.cumprod(1 + signal_dict["benchmark_return"])
    return {
        "strategy_total_return": float(strategy_curve[-1] - 1),
        "benchmark_total_return": float(benchmark_curve[-1] - 1),
        "trading_days": int(len(signal_dict["strategy_return"])),
        "buy_days": int(signal_dict["position"].sum()),
        "win_rate_when_buy": float(
            (
                signal_dict["strategy_return"][signal_dict["position"] > 0] > 0
            ).mean()
            if signal_dict["position"].sum() > 0
            else 0.0
        ),
    }


def run_experiment(
    train_frames: pd.DataFrame | list[pd.DataFrame],
    feature_columns: list[str],
    model_name: str,
    lookback: int,
    train_ratio: float,
    val_ratio: float,
    hidden_size: int,
    num_layers: int,
    num_heads: int,
    dropout: float,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    seed: int,
    output_dir: str | Path,
    test_frame: pd.DataFrame | None = None,
) -> dict[str, object]:
    set_seed(seed)
    bundle = build_sequences(
        train_frames=train_frames,
        feature_columns=feature_columns,
        lookback=lookback,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_frame=test_frame,
    )

    train_loader = DataLoader(
        SequenceDataset(bundle.X_train, bundle.y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        SequenceDataset(bundle.X_val, bundle.y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        SequenceDataset(bundle.X_test, bundle.y_test),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(
        model_name=model_name,
        input_size=len(feature_columns),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_heads=num_heads,
    ).to(device)

    model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
    )

    scaled_predictions = predict(model, test_loader, device)
    y_test = inverse_transform_targets(bundle.y_test, bundle.target_scaler)
    y_pred = inverse_transform_targets(scaled_predictions, bundle.target_scaler)

    metrics = evaluate_predictions(y_test, y_pred)
    signals = generate_signals(
        actual_next_close=y_test,
        predicted_next_close=y_pred,
        current_close=bundle.current_close_test,
    )
    backtest = summarize_backtest(signals)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    history_frame = pd.DataFrame(
        {
            "epoch": list(range(1, len(history["train_loss"]) + 1)),
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
        }
    )
    history_frame.to_csv(output_path / f"{model_name}_history.csv", index=False)

    results_frame = pd.DataFrame(
        {
            "dataset_name": bundle.test_dataset_names,
            "date": bundle.test_dates,
            "current_close": bundle.current_close_test,
            "actual_next_close": y_test,
            "predicted_next_close": y_pred,
            "predicted_return": signals["predicted_return"],
            "actual_return": signals["actual_return"],
            "position": signals["position"],
            "strategy_return": signals["strategy_return"],
            "benchmark_return": signals["benchmark_return"],
        }
    )
    results_frame.to_csv(output_path / f"{model_name}_predictions.csv", index=False)

    metrics_payload = {
        "model": model_name,
        "lookback": lookback,
        "features": feature_columns,
        "metrics": metrics,
        "backtest": backtest,
    }
    with open(output_path / f"{model_name}_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)

    torch.save(model.state_dict(), output_path / f"{model_name}_model.pt")

    return {
        "model": model_name,
        "metrics": metrics,
        "backtest": backtest,
        "history": history,
        "predictions": results_frame,
        "output_dir": str(output_path),
    }
