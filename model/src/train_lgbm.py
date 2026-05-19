from __future__ import annotations

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from common import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_DATA_PATH,
    MODELS_DIR,
    TARGET_COLUMN,
    ensure_dirs,
    read_features,
    regression_metrics,
    sanitize_training_frame,
    split_by_time,
    write_json,
)


def train_lgbm() -> dict[str, float]:
    ensure_dirs()
    df = sanitize_training_frame(read_features(FEATURE_DATA_PATH))
    train, valid, test, _ = split_by_time(df)
    train_valid = pd.concat([train, valid], ignore_index=True)

    import mlflow
    mlflow.set_experiment("pizza_demand_forecasting")
    
    with mlflow.start_run(run_name="LightGBM"):
        try:
            from lightgbm import LGBMRegressor

            for col in CATEGORICAL_COLUMNS:
                train_valid[col] = train_valid[col].astype("category")
                test[col] = test[col].astype("category")
            
            params = {
                "objective": "regression",
                "n_estimators": 500,
                "learning_rate": 0.04,
                "num_leaves": 31,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "random_state": 42,
            }
            mlflow.log_params(params)
            
            model = LGBMRegressor(**params)
            model.fit(train_valid[FEATURE_COLUMNS], train_valid[TARGET_COLUMN], categorical_feature=CATEGORICAL_COLUMNS)
            predictions = model.predict(test[FEATURE_COLUMNS])
            model_path = MODELS_DIR / "lightgbm_model.pkl"
            mlflow.sklearn.log_model(model, "model")
        except ModuleNotFoundError:
            # ... (rest of the fallback remains similar but with mlflow logging)
            numeric_columns = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS]
            preprocessor = ColumnTransformer(
                transformers=[
                    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_COLUMNS),
                    ("num", "passthrough", numeric_columns),
                ]
            )
            model = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("regressor", HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, random_state=42)),
                ]
            )
            mlflow.log_param("engine", "sklearn_fallback")
            model.fit(train_valid[FEATURE_COLUMNS], train_valid[TARGET_COLUMN])
            predictions = model.predict(test[FEATURE_COLUMNS])
            model_path = MODELS_DIR / "lightgbm_fallback_sklearn_hgb.pkl"
            mlflow.sklearn.log_model(model, "fallback_model")

        metrics = regression_metrics(test[TARGET_COLUMN], predictions.clip(min=0))
        mlflow.log_metrics(metrics)
        
        joblib.dump(model, model_path)
        write_json(ARTIFACTS_DIR / "lightgbm_metrics.json", metrics)
        return metrics


if __name__ == "__main__":
    print(train_lgbm())
