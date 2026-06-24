from __future__ import annotations

import argparse
from pathlib import Path

from src.baselines import run_baseline_models
from src.data_utils import load_news_csv, load_stock_csv, load_stock_csvs
from src.features import build_feature_frame, default_feature_columns
from src.reporting import (
    plot_data_overview,
    plot_learning_curve,
    plot_model_comparison,
    plot_prediction_results,
    save_data_profile,
    save_model_comparison,
)
from src.trainer import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stock price forecasting and investment decision system."
    )
    parser.add_argument("--stock-csv", nargs="+", required=True, help="Path(s) to stock OHLCV CSV file(s) used for training.")
    parser.add_argument("--test-stock-csv", default=None, help="Optional path to stock OHLCV CSV file used for testing.")
    parser.add_argument("--news-csv", default=None, help="Optional path to news CSV file.")
    parser.add_argument(
        "--model",
        choices=["lstm", "transformer", "all"],
        default="lstm",
        help="Forecasting model.",
    )
    parser.add_argument("--lookback", type=int, default=20, help="Sequence length.")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--hidden-size", type=int, default=64, help="Hidden size / d_model.")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of model layers.")
    parser.add_argument("--num-heads", type=int, default=4, help="Transformer attention heads.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", default="outputs", help="Directory to save results.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    train_stock_datasets = load_stock_csvs(args.stock_csv)
    stock_df = load_stock_csv(args.test_stock_csv) if args.test_stock_csv else train_stock_datasets[0][1]
    news_df = load_news_csv(args.news_csv)

    train_feature_frames = []
    for dataset_name, dataset_frame in train_stock_datasets:
        feature_frame = build_feature_frame(dataset_frame, news_df)
        feature_frame["dataset_name"] = dataset_name
        train_feature_frames.append(feature_frame)

    test_feature_frame = None
    if args.test_stock_csv:
        test_feature_frame = build_feature_frame(stock_df, news_df)
        test_feature_frame["dataset_name"] = Path(args.test_stock_csv).stem

    feature_frame = test_feature_frame if test_feature_frame is not None else train_feature_frames[0]
    feature_columns = default_feature_columns()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training datasets: {[name for name, _ in train_stock_datasets]}")
    if args.test_stock_csv:
        print(f"Testing dataset: {Path(args.test_stock_csv).stem}")
    print(f"Samples after feature engineering: {sum(len(frame) for frame in train_feature_frames)}")
    print(f"Feature columns: {feature_columns}")

    save_data_profile(stock_df, feature_frame, news_df, output_dir)
    plot_data_overview(stock_df, feature_frame, output_dir)

    baseline_results = run_baseline_models(
        train_frames=train_feature_frames,
        feature_columns=feature_columns,
        lookback=args.lookback,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        output_dir=output_dir,
        test_frame=test_feature_frame,
    )

    model_names = ["lstm", "transformer"] if args.model == "all" else [args.model]
    experiment_results = []
    for model_name in model_names:
        print(f"\nRunning model: {model_name}")
        result = run_experiment(
            train_frames=train_feature_frames,
            feature_columns=feature_columns,
            model_name=model_name,
            lookback=args.lookback,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            dropout=args.dropout,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            seed=args.seed,
            output_dir=output_dir,
            test_frame=test_feature_frame,
        )
        experiment_results.append(result)
        plot_learning_curve(result["history"], output_dir / f"{model_name}_learning_curve.png")
        plot_prediction_results(result["predictions"], model_name, output_dir)

        metrics = result["metrics"]
        backtest = result["backtest"]

        print("\nEvaluation metrics")
        for key, value in metrics.items():
            print(f"{key}: {value:.6f}")

        print("\nBacktest summary")
        for key, value in backtest.items():
            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

    comparison = save_model_comparison([*baseline_results, *experiment_results], output_dir)
    plot_model_comparison(comparison, output_dir)
    print(f"\nArtifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
