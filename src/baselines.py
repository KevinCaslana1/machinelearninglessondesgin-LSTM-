from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.trainer import (
    build_sequences,
    evaluate_predictions,
    generate_signals,
    summarize_backtest,
    inverse_transform_targets,
)


def _flatten_sequences(sequences: np.ndarray) -> np.ndarray:
    return sequences.reshape(sequences.shape[0], -1)


def _save_baseline_outputs(
    model_name: str,
    dataset_names: pd.Series,
    dates: pd.Series,
    current_close: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_dir: Path,
) -> dict[str, object]:
    metrics = evaluate_predictions(y_true, y_pred)
    signals = generate_signals(
        actual_next_close=y_true,
        predicted_next_close=y_pred,
        current_close=current_close,
    )
    backtest = summarize_backtest(signals)

    prediction_frame = pd.DataFrame(
        {
            "dataset_name": dataset_names,
            "date": dates,
            "current_close": current_close,
            "actual_next_close": y_true,
            "predicted_next_close": y_pred,
            "predicted_return": signals["predicted_return"],
            "actual_return": signals["actual_return"],
            "position": signals["position"],
            "strategy_return": signals["strategy_return"],
            "benchmark_return": signals["benchmark_return"],
        }
    )
    prediction_frame.to_csv(output_dir / f"{model_name}_predictions.csv", index=False)

    payload = {
        "model": model_name,
        "metrics": metrics,
        "backtest": backtest,
    }
    with open(output_dir / f"{model_name}_metrics.json", "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return {
        "model": model_name,
        "metrics": metrics,
        "backtest": backtest,
        "predictions": prediction_frame,
    }


def run_baseline_models(
    train_frames: pd.DataFrame | list[pd.DataFrame],
    feature_columns: list[str],
    lookback: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    output_dir: str | Path,
    test_frame: pd.DataFrame | None = None,
) -> list[dict[str, object]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    bundle = build_sequences(
        train_frames=train_frames,
        feature_columns=feature_columns,
        lookback=lookback,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_frame=test_frame,
    )

    X_train = _flatten_sequences(bundle.X_train)
    X_val = _flatten_sequences(bundle.X_val)
    X_test = _flatten_sequences(bundle.X_test)
    X_train_all = np.concatenate([X_train, X_val], axis=0)
    y_train_all = np.concatenate([bundle.y_train, bundle.y_val], axis=0)

    y_test = inverse_transform_targets(bundle.y_test, bundle.target_scaler)

    results: list[dict[str, object]] = []

    persistence_pred = bundle.current_close_test.copy()
    results.append(
        _save_baseline_outputs(
            model_name="persistence",
            dataset_names=bundle.test_dataset_names,
            dates=bundle.test_dates,
            current_close=bundle.current_close_test,
            y_true=y_test,
            y_pred=persistence_pred,
            output_dir=output_path,
        )
    )

    linear_model = LinearRegression()
    linear_model.fit(X_train_all, y_train_all)
    linear_pred = inverse_transform_targets(linear_model.predict(X_test), bundle.target_scaler)
    results.append(
        _save_baseline_outputs(
            model_name="linear_regression",
            dataset_names=bundle.test_dataset_names,
            dates=bundle.test_dates,
            current_close=bundle.current_close_test,
            y_true=y_test,
            y_pred=linear_pred,
            output_dir=output_path,
        )
    )

    random_forest = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )
    random_forest.fit(X_train_all, y_train_all)
    random_forest_pred = inverse_transform_targets(random_forest.predict(X_test), bundle.target_scaler)
    results.append(
        _save_baseline_outputs(
            model_name="random_forest",
            dataset_names=bundle.test_dataset_names,
            dates=bundle.test_dates,
            current_close=bundle.current_close_test,
            y_true=y_test,
            y_pred=random_forest_pred,
            output_dir=output_path,
        )
    )

    comparison_frame = pd.DataFrame(
        [
            {
                "model": item["model"],
                **item["metrics"],
                **item["backtest"],
            }
            for item in results
        ]
    )
    comparison_frame.to_csv(output_path / "baseline_comparison.csv", index=False)
    return results
