from __future__ import annotations

import numpy as np
import pandas as pd

from common import CLEAN_DATA_PATH, FEATURE_DATA_PATH, save_schema


GROUP_COLUMNS = ["pizza_name", "pizza_size"]


def _safe_growth(current: pd.Series, previous: pd.Series) -> pd.Series:
    return np.where(previous > 0, (current - previous) / previous, current)


def build_features(input_path=CLEAN_DATA_PATH, output_path=FEATURE_DATA_PATH) -> pd.DataFrame:
    orders = pd.read_csv(input_path, parse_dates=["event_time"])
    orders["pizza_type"] = orders["pizza_type"].fillna("Unknown")
    orders["pizza_ingredients"] = orders["pizza_ingredients"].fillna("")

    static = (
        orders.sort_values("event_time")
        .groupby(GROUP_COLUMNS, as_index=False)
        .agg(
            pizza_type=("pizza_type", "last"),
            unit_price=("unit_price", "median"),
            ingredient_count=("pizza_ingredients", lambda values: len(str(values.iloc[-1]).split(","))),
        )
    )

    start_time = orders["event_time"].min().floor("15min")
    end_time = orders["event_time"].max().ceil("15min")
    all_times = pd.date_range(start_time, end_time, freq="15min")

    pieces: list[pd.DataFrame] = []
    for keys, group in orders.groupby(GROUP_COLUMNS):
        group = group.sort_values("event_time").set_index("event_time")
        qty_15m = group["quantity"].resample("15min", label="right", closed="right").sum()
        revenue_15m = group["total_price"].resample("15min", label="right", closed="right").sum()
        order_count_15m = group["order_id"].resample("15min", label="right", closed="right").nunique()

        part = pd.DataFrame(index=all_times)
        part.index.name = "feature_time"
        part["qty_last_15m"] = qty_15m.reindex(all_times, fill_value=0)
        part["revenue_15m"] = revenue_15m.reindex(all_times, fill_value=0)
        part["order_count_15m"] = order_count_15m.reindex(all_times, fill_value=0)
        part["pizza_name"], part["pizza_size"] = keys

        part["qty_last_30m"] = part["qty_last_15m"].rolling(2, min_periods=1).sum()
        part["qty_last_1h"] = part["qty_last_15m"].rolling(4, min_periods=1).sum()
        part["revenue_last_1h"] = part["revenue_15m"].rolling(4, min_periods=1).sum()
        part["order_count_last_1h"] = part["order_count_15m"].rolling(4, min_periods=1).sum()
        part["qty_prev_15m"] = part["qty_last_15m"].shift(1).fillna(0)
        part["qty_prev_1h"] = part["qty_last_1h"].shift(4).fillna(0)
        part["growth_15m_vs_prev_15m"] = _safe_growth(part["qty_last_15m"], part["qty_prev_15m"])
        part["growth_1h_vs_prev_1h"] = _safe_growth(part["qty_last_1h"], part["qty_prev_1h"])
        part["qty_lag_1h"] = part["qty_last_15m"].shift(4).fillna(0)
        part["qty_lag_24h"] = part["qty_last_15m"].shift(96).fillna(0)
        part["avg_qty_same_hour_last_7d"] = part["qty_last_1h"].shift(96).rolling(7, min_periods=1).mean().fillna(0)
        part["target_quantity_next_1h"] = (
            part["qty_last_15m"].shift(-1)
            + part["qty_last_15m"].shift(-2)
            + part["qty_last_15m"].shift(-3)
            + part["qty_last_15m"].shift(-4)
        )
        pieces.append(part.reset_index())

    features = pd.concat(pieces, ignore_index=True)
    features = features.merge(static, on=GROUP_COLUMNS, how="left")

    store = orders.sort_values("event_time").set_index("event_time")
    store_qty_15m = store["quantity"].resample("15min", label="right", closed="right").sum().reindex(all_times, fill_value=0)
    store_order_count_15m = (
        store["order_id"].resample("15min", label="right", closed="right").nunique().reindex(all_times, fill_value=0)
    )
    store_features = pd.DataFrame(
        {
            "feature_time": all_times,
            "store_total_qty_last_15m": store_qty_15m.to_numpy(),
            "store_total_qty_last_1h": store_qty_15m.rolling(4, min_periods=1).sum().to_numpy(),
            "store_order_count_last_1h": store_order_count_15m.rolling(4, min_periods=1).sum().to_numpy(),
        }
    )
    features = features.merge(store_features, on="feature_time", how="left")

    features["hour_of_day"] = features["feature_time"].dt.hour
    features["day_of_week"] = features["feature_time"].dt.dayofweek
    features["month"] = features["feature_time"].dt.month
    features["is_weekend"] = features["day_of_week"].isin([5, 6]).astype(int)
    features["is_lunch_time"] = features["hour_of_day"].between(11, 13).astype(int)
    features["is_dinner_time"] = features["hour_of_day"].between(18, 21).astype(int)

    drop_columns = ["revenue_15m", "order_count_15m"]
    features = features.drop(columns=drop_columns)
    features = features.replace([np.inf, -np.inf], 0).fillna({"target_quantity_next_1h": 0})
    features = features.sort_values(["feature_time", "pizza_name", "pizza_size"]).reset_index(drop=True)
    features.to_csv(output_path, index=False, encoding="utf-8")
    save_schema()
    return features


if __name__ == "__main__":
    result = build_features()
    print(f"Saved {len(result):,} feature rows to {FEATURE_DATA_PATH}")
