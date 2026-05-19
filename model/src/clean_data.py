from __future__ import annotations

import pandas as pd

from common import CLEAN_DATA_PATH, RAW_DATA_PATH, ensure_dirs


EXPECTED_COLUMNS = [
    "order_id",
    "order_details_id",
    "pizza_id",
    "quantity",
    "event_time",
    "unit_price",
    "total_price",
    "pizza_size",
    "pizza_type",
    "pizza_ingredients",
    "pizza_name",
]


def clean_data(input_path=RAW_DATA_PATH, output_path=CLEAN_DATA_PATH) -> pd.DataFrame:
    ensure_dirs()
    df = pd.read_excel(input_path)
    df = df.rename(columns={"pizza_category": "pizza_type"})

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce").dt.date.astype("string")
    df["order_time"] = df["order_time"].astype("string")
    df["event_time"] = pd.to_datetime(df["order_date"] + " " + df["order_time"], errors="coerce")

    numeric_columns = ["order_id", "order_details_id", "quantity", "unit_price", "total_price"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["event_time", "order_id", "quantity", "pizza_name", "pizza_size"])
    df["quantity"] = df["quantity"].astype(int)
    df["order_id"] = df["order_id"].astype(int)
    df["order_details_id"] = df["order_details_id"].astype(int)

    text_columns = ["pizza_id", "pizza_size", "pizza_type", "pizza_ingredients", "pizza_name"]
    for col in text_columns:
        df[col] = df[col].astype("string").fillna("Unknown").str.strip()

    df = df.sort_values("event_time").reset_index(drop=True)
    df = df[EXPECTED_COLUMNS]
    df.to_csv(output_path, index=False, encoding="utf-8")
    return df


if __name__ == "__main__":
    result = clean_data()
    print(f"Saved {len(result):,} rows to {CLEAN_DATA_PATH}")
