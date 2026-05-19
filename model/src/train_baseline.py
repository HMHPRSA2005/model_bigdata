from __future__ import annotations

import joblib

from common import (
    ARTIFACTS_DIR,
    FEATURE_DATA_PATH,
    METRICS_PATH,
    MODELS_DIR,
    TARGET_COLUMN,
    ensure_dirs,
    read_features,
    regression_metrics,
    sanitize_training_frame,
    split_by_time,
    write_json,
)


def train_baseline() -> dict[str, float]:
    ensure_dirs()
    df = sanitize_training_frame(read_features(FEATURE_DATA_PATH))
    _, _, test, _ = split_by_time(df)
    
    import mlflow
    mlflow.set_experiment("pizza_demand_forecasting")
    
    with mlflow.start_run(run_name="Baseline"):
        predictions = test["avg_qty_same_hour_last_7d"].fillna(test["qty_last_1h"]).clip(lower=0)
        metrics = regression_metrics(test[TARGET_COLUMN], predictions)
        mlflow.log_params({"strategy": "avg_qty_same_hour_last_7d"})
        mlflow.log_metrics(metrics)
        
        joblib.dump({"strategy": "avg_qty_same_hour_last_7d"}, MODELS_DIR / "baseline_model.pkl")
        write_json(ARTIFACTS_DIR / "baseline_metrics.json", metrics)
        write_json(METRICS_PATH, {"Baseline": metrics})
        return metrics


if __name__ == "__main__":
    print(train_baseline())
