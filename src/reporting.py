from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


def save_data_profile(
    stock_df: pd.DataFrame,
    feature_frame: pd.DataFrame,
    news_df: pd.DataFrame | None,
    output_dir: str | Path,
) -> dict[str, object]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    profile = {
        "stock_rows": int(len(stock_df)),
        "feature_rows": int(len(feature_frame)),
        "stock_date_range": [
            stock_df["date"].min().strftime("%Y-%m-%d"),
            stock_df["date"].max().strftime("%Y-%m-%d"),
        ],
        "close_summary": stock_df["close"].describe().round(6).to_dict(),
        "missing_values": stock_df.isna().sum().to_dict(),
        "feature_missing_values": feature_frame.isna().sum().to_dict(),
        "news_rows": int(len(news_df)) if news_df is not None else 0,
    }

    with open(output_path / "data_profile.json", "w", encoding="utf-8") as file:
        json.dump(profile, file, ensure_ascii=False, indent=2)
    return profile


def plot_data_overview(stock_df: pd.DataFrame, feature_frame: pd.DataFrame, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(stock_df["date"], stock_df["close"], linewidth=1.2)
    plt.title("Stock Close Price Trend")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.tight_layout()
    plt.savefig(output_path / "close_trend.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(feature_frame["close"], bins=40)
    plt.title("Close Price Distribution")
    plt.xlabel("Close Price")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_path / "close_histogram.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.boxplot(feature_frame["return_1"].dropna(), vert=True)
    plt.title("Daily Return Boxplot")
    plt.ylabel("Return")
    plt.tight_layout()
    plt.savefig(output_path / "return_boxplot.png", dpi=200)
    plt.close()

    corr_columns = [
        "close",
        "volume",
        "return_1",
        "ma_5",
        "ma_20",
        "rsi_14",
        "macd",
        "sentiment_score",
    ]
    corr = feature_frame[corr_columns].corr()

    plt.figure(figsize=(8, 6))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr_columns)), corr_columns, rotation=45, ha="right")
    plt.yticks(range(len(corr_columns)), corr_columns)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path / "feature_correlation_heatmap.png", dpi=200)
    plt.close()


def plot_learning_curve(history: dict[str, list[float]], output_path: str | Path) -> None:
    if not history["train_loss"] or not history["val_loss"]:
        return

    epochs = list(range(1, len(history["train_loss"]) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_prediction_results(prediction_frame: pd.DataFrame, model_name: str, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(prediction_frame["date"], prediction_frame["actual_next_close"], label="Actual")
    plt.plot(prediction_frame["date"], prediction_frame["predicted_next_close"], label="Predicted")
    plt.xlabel("Date")
    plt.ylabel("Next Close")
    plt.title(f"{model_name.upper()} Prediction vs Actual")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_prediction_curve.png", dpi=200)
    plt.close()

    strategy_curve = (1 + prediction_frame["strategy_return"]).cumprod()
    benchmark_curve = (1 + prediction_frame["benchmark_return"]).cumprod()

    plt.figure(figsize=(12, 5))
    plt.plot(prediction_frame["date"], strategy_curve, label="Strategy Curve")
    plt.plot(prediction_frame["date"], benchmark_curve, label="Benchmark Curve")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return")
    plt.title(f"{model_name.upper()} Backtest Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path / f"{model_name}_backtest_curve.png", dpi=200)
    plt.close()


def save_model_comparison(results: Iterable[dict[str, object]], output_dir: str | Path) -> pd.DataFrame:
    comparison = pd.DataFrame(
        [
            {
                "model": item["model"],
                **item["metrics"],
                **item["backtest"],
            }
            for item in results
        ]
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path / "model_comparison.csv", index=False)
    return comparison


def plot_model_comparison(comparison: pd.DataFrame, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    sorted_comparison = comparison.sort_values("rmse")
    plt.figure(figsize=(8, 5))
    plt.bar(sorted_comparison["model"], sorted_comparison["rmse"])
    plt.title("Model RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(output_path / "model_rmse_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(sorted_comparison["model"], sorted_comparison["strategy_total_return"])
    plt.title("Strategy Return Comparison")
    plt.xlabel("Model")
    plt.ylabel("Strategy Total Return")
    plt.tight_layout()
    plt.savefig(output_path / "model_strategy_return_comparison.png", dpi=200)
    plt.close()
