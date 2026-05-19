from __future__ import annotations

import joblib

from common import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, FEATURE_DATA_PATH, MODELS_DIR, read_features


def predict_sample(row_number: int = -1) -> float:
    model_path = MODELS_DIR / "champion_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError("Run evaluate.py first to create model/champion_model.pkl")

    df = read_features(FEATURE_DATA_PATH)
    sample = df[df["feature_time"].dt.month == 12].tail(1) if row_number == -1 else df.iloc[[row_number]]
    for col in CATEGORICAL_COLUMNS:
        sample[col] = sample[col].astype("category")
    model = joblib.load(model_path)
    prediction = float(model.predict(sample[FEATURE_COLUMNS])[0])
    prediction = max(prediction, 0.0)

    print("Sample input:")
    print(sample[["feature_time", "pizza_name", "pizza_size", "qty_last_1h", "target_quantity_next_1h"]].to_string(index=False))
    print(f"predicted_quantity_next_1h = {prediction:.2f}")
    return prediction


if __name__ == "__main__":
    predict_sample()
