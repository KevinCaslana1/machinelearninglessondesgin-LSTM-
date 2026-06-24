from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


STOCK_ALIASES = {
    "date": ["date", "datetime", "trade_date", "ds"],
    "open": ["open"],
    "high": ["high"],
    "low": ["low"],
    "close": ["close", "adj_close"],
    "volume": ["volume", "vol"],
}

NEWS_DATE_ALIASES = ["date", "datetime", "publish_time", "pub_time", "time"]


def _normalize_columns(frame: pd.DataFrame, aliases: dict[str, list[str]]) -> pd.DataFrame:
    normalized_columns = {
        str(column).strip().lower().replace(" ", "_"): column for column in frame.columns
    }
    rename_map: dict[str, str] = {}
    for target, names in aliases.items():
        for name in names:
            normalized_name = name.strip().lower().replace(" ", "_")
            if normalized_name in normalized_columns:
                rename_map[normalized_columns[normalized_name]] = target
                break
    return frame.rename(columns=rename_map)


def load_stock_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = _normalize_columns(frame, STOCK_ALIASES)

    required_columns = ["date", "open", "high", "low", "close", "volume"]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Stock CSV is missing required columns: {missing}. "
            f"Available columns: {list(frame.columns)}"
        )

    frame = frame[required_columns].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    return frame


def load_stock_csvs(paths: Sequence[str | Path]) -> list[tuple[str, pd.DataFrame]]:
    datasets: list[tuple[str, pd.DataFrame]] = []
    for raw_path in paths:
        csv_path = Path(raw_path)
        frame = load_stock_csv(csv_path)
        datasets.append((csv_path.stem, frame))
    if not datasets:
        raise ValueError("At least one stock CSV is required.")
    return datasets


def load_news_csv(path: Optional[str | Path]) -> Optional[pd.DataFrame]:
    if not path:
        return None

    news_path = Path(path)
    if not news_path.exists():
        print(f"Warning: news file not found: {news_path}. Continue without news features.")
        return None

    frame = pd.read_csv(news_path)
    normalized_columns = {
        str(column).strip().lower().replace(" ", "_"): column for column in frame.columns
    }
    date_column = None
    for candidate in NEWS_DATE_ALIASES:
        normalized_candidate = candidate.strip().lower().replace(" ", "_")
        if normalized_candidate in normalized_columns:
            date_column = normalized_columns[normalized_candidate]
            break

    if date_column is None:
        raise ValueError(
            "News CSV must contain one of these date columns: "
            f"{NEWS_DATE_ALIASES}. Available columns: {list(frame.columns)}"
        )

    frame = frame.rename(columns={date_column: "date"}).copy()
    frame["date"] = pd.to_datetime(frame["date"])

    if "sentiment_score" not in frame.columns:
        title = frame["title"] if "title" in frame.columns else ""
        content = frame["content"] if "content" in frame.columns else ""
        frame["text"] = (title.fillna("") + " " + content.fillna("")).str.strip()

    return frame.sort_values("date").reset_index(drop=True)
