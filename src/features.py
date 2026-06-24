from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


POSITIVE_WORDS = {
    "beat",
    "bullish",
    "growth",
    "gain",
    "upgrade",
    "record",
    "strong",
    "surge",
    "profit",
    "optimistic",
}

NEGATIVE_WORDS = {
    "bearish",
    "cut",
    "decline",
    "downgrade",
    "fall",
    "loss",
    "risk",
    "weak",
    "warning",
    "drop",
}


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series]:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def estimate_sentiment(text: str) -> float:
    text = (text or "").lower()
    if not text:
        return 0.0

    positive = sum(word in text for word in POSITIVE_WORDS)
    negative = sum(word in text for word in NEGATIVE_WORDS)
    if positive == 0 and negative == 0:
        return 0.0
    return float(positive - negative) / float(positive + negative)


def build_news_features(news_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if news_df is None or news_df.empty:
        return None

    frame = news_df.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()

    if "sentiment_score" not in frame.columns:
        frame["sentiment_score"] = frame["text"].astype(str).apply(estimate_sentiment)

    daily = (
        frame.groupby("date")
        .agg(
            sentiment_score=("sentiment_score", "mean"),
            news_count=("sentiment_score", "size"),
        )
        .reset_index()
    )
    daily["sentiment_3d_mean"] = daily["sentiment_score"].rolling(3, min_periods=1).mean()
    return daily


def build_feature_frame(stock_df: pd.DataFrame, news_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    frame = stock_df.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()

    frame["return_1"] = frame["close"].pct_change()
    frame["return_5"] = frame["close"].pct_change(5)
    frame["volatility_5"] = frame["return_1"].rolling(5).std()
    frame["ma_5"] = frame["close"].rolling(5).mean()
    frame["ma_10"] = frame["close"].rolling(10).mean()
    frame["ma_20"] = frame["close"].rolling(20).mean()
    frame["volume_change"] = frame["volume"].pct_change()
    frame["rsi_14"] = compute_rsi(frame["close"], period=14)

    macd_line, signal_line = compute_macd(frame["close"])
    frame["macd"] = macd_line
    frame["macd_signal"] = signal_line
    frame["macd_hist"] = macd_line - signal_line

    news_features = build_news_features(news_df)
    if news_features is not None:
        frame = frame.merge(news_features, on="date", how="left")
    else:
        frame["sentiment_score"] = 0.0
        frame["news_count"] = 0.0
        frame["sentiment_3d_mean"] = 0.0

    frame["news_count"] = frame["news_count"].fillna(0.0)
    frame["sentiment_score"] = frame["sentiment_score"].fillna(0.0)
    frame["sentiment_3d_mean"] = frame["sentiment_3d_mean"].fillna(0.0)

    frame["target_next_close"] = frame["close"].shift(-1)
    frame = frame.dropna().reset_index(drop=True)
    return frame


def default_feature_columns() -> list[str]:
    return [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "return_1",
        "return_5",
        "volatility_5",
        "ma_5",
        "ma_10",
        "ma_20",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_hist",
        "volume_change",
        "sentiment_score",
        "sentiment_3d_mean",
        "news_count",
    ]
