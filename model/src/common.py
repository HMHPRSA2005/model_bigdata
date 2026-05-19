from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_DIR / "data" / "raw" / "Data-Model-Pizza-Sales.xlsx"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

CLEAN_DATA_PATH = PROCESSED_DIR / "pizza_sales_clean.csv"
FEATURE_DATA_PATH = PROCESSED_DIR / "pizza_features_15m.csv"
MODEL_COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

TARGET_COLUMN = "target_quantity_next_1h"
TIME_COLUMN = "feature_time"
CATEGORICAL_COLUMNS = ["pizza_name", "pizza_size", "pizza_type"]

FEATURE_COLUMNS = [
    "pizza_name",
    "pizza_size",
    "pizza_type",
    "unit_price",
    "ingredient_count",
    "hour_of_day",
    "day_of_week",
    "month",
    "is_weekend",
    "is_lunch_time",
    "is_dinner_time",
    "qty_last_15m",
    "qty_last_30m",
    "qty_last_1h",
    "revenue_last_1h",
    "order_count_last_1h",
    "qty_prev_15m",
    "qty_prev_1h",
    "growth_15m_vs_prev_15m",
    "growth_1h_vs_prev_1h",
    "qty_lag_1h",
    "qty_lag_24h",
    "avg_qty_same_hour_last_7d",
    "store_total_qty_last_15m",
    "store_total_qty_last_1h",
    "store_order_count_last_1h",
]


def ensure_dirs() -> None:
    for path in [PROCESSED_DIR, MODELS_DIR, ARTIFACTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_features(path: Path = FEATURE_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[TIME_COLUMN])
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("Unknown")
    return df


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df[df[TIME_COLUMN].dt.month <= 9].copy()
    valid = df[df[TIME_COLUMN].dt.month == 10].copy()
    test = df[df[TIME_COLUMN].dt.month == 11].copy()
    demo = df[df[TIME_COLUMN].dt.month == 12].copy()
    return train, valid, test, demo


def sanitize_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=[TARGET_COLUMN]).copy()
    numeric_cols = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS]
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], 0).fillna(0)
    df[CATEGORICAL_COLUMNS] = df[CATEGORICAL_COLUMNS].fillna("Unknown").astype(str)
    return df


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    y_true_array = np.asarray(list(y_true), dtype=float)
    y_pred_array = np.asarray(list(y_pred), dtype=float)
    non_zero = y_true_array != 0
    mape = (
        float(np.mean(np.abs((y_true_array[non_zero] - y_pred_array[non_zero]) / y_true_array[non_zero])) * 100)
        if non_zero.any()
        else math.nan
    )
    return {
        "MAE": float(mean_absolute_error(y_true_array, y_pred_array)),
        "RMSE": float(mean_squared_error(y_true_array, y_pred_array) ** 0.5),
        "R2": float(r2_score(y_true_array, y_pred_array)),
        "MAPE": mape,
    }


def save_schema() -> None:
    ensure_dirs()
    write_json(ARTIFACTS_DIR / "feature_columns.json", FEATURE_COLUMNS)
    write_json(ARTIFACTS_DIR / "categorical_columns.json", CATEGORICAL_COLUMNS)
