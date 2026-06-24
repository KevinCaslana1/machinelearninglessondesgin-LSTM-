# Stock Price Forecasting Course Project

This project implements a course-design baseline for stock close-price forecasting
and investment decision support with two deep learning models:

- LSTM
- Transformer Encoder

The pipeline fuses:

- price and volume history
- technical indicators: MACD, RSI, moving averages
- optional daily news sentiment features

## 1. Project Structure

```text
main.py
requirements.txt
src/
  __init__.py
  data_utils.py
  features.py
  models.py
  trainer.py
```

## 2. Input Data Format

### Stock CSV

Required columns:

```text
date,open,high,low,close,volume
```

Accepted aliases include `datetime`, `trade_date`, `Open`, `High`, `Low`,
`Close`, and `Volume`.

### News CSV

Optional file. It should contain:

- a date column: `date`, `datetime`, `publish_time`, `pub_time`, or `time`
- either a numeric `sentiment_score` column
- or text columns such as `title` and/or `content`

If `sentiment_score` is not provided, the system estimates a simple sentiment
score from text. For a better paper/report result, you can replace this with a
stronger sentiment model such as FinBERT or a Chinese sentiment classifier.

## 3. Install

```bash
pip install -r requirements.txt
```

## 4. Run

### Train LSTM

```bash
python main.py --stock-csv data/stock.csv --news-csv data/news.csv --model lstm --epochs 80 --lookback 20
```

### Train Transformer

```bash
python main.py --stock-csv data/stock.csv --news-csv data/news.csv --model transformer --epochs 80 --lookback 20 --hidden-size 64 --num-heads 4
```

## 5. Outputs

The script saves the following files to `outputs/` by default:

- `{model}_model.pt`: trained model weights
- `{model}_predictions.csv`: actual values, predicted values, returns, positions
- `{model}_metrics.json`: RMSE, MAE, MAPE, R2, and backtest summary

## 6. How To Reach RMSE <= 2.5

This threshold depends on the stock, date range, and prediction horizon. It
cannot be guaranteed for every dataset, but these steps usually help:

1. choose one relatively stable stock with enough history
2. predict only the next trading day's close
3. keep train/validation/test split chronological
4. use at least 2-3 years of daily data
5. tune `lookback`, `hidden-size`, `epochs`, and learning rate
6. compare LSTM and Transformer on the same split
7. use cleaned, same-day aligned news sentiment data

Recommended baseline:

```bash
python main.py --stock-csv data/stock.csv --news-csv data/news.csv --model lstm --lookback 20 --epochs 80 --hidden-size 64 --num-layers 2 --learning-rate 0.001
```

If RMSE is still above 2.5, try:

- shorter forecast horizon
- lower-volatility stock
- removing noisy news samples
- increasing epochs to 100-150
- testing `lookback` in `[10, 20, 30, 40]`

## 7. Suggested Report Outline

You can write your course report with the following sections:

1. problem definition and objective
2. dataset description
3. feature engineering with MACD, RSI, MA, and news sentiment
4. model design for LSTM and Transformer
5. training setup and hyperparameters
6. evaluation metrics: RMSE, MAE, MAPE, R2
7. investment decision rule and backtest result
8. comparison, limitations, and future improvements

## 8. Suggested Next Improvements

- replace the simple sentiment estimator with FinBERT or Chinese-RoBERTa
- add early stopping and learning-rate scheduling
- add candlestick pattern or macroeconomic features
- support multiple stocks and rolling-window backtesting
