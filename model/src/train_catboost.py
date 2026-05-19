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


MAX_CATBOOST_TRAIN_ROWS = 700_000
NEGATIVE_TO_POSITIVE_RATIO = 3


def train_catboost() -> dict[str, float]:
    ensure_dirs()
    df = sanitize_training_frame(read_features(FEATURE_DATA_PATH))
    train, valid, test, _ = split_by_time(df)

    import mlflow
    mlflow.set_experiment("pizza_demand_forecasting")

    with mlflow.start_run(run_name="CatBoost"):
        try:
            from catboost import CatBoostRegressor, Pool

            positive_train = train[train[TARGET_COLUMN] > 0]
            negative_train = train[train[TARGET_COLUMN] == 0]
            negative_rows = min(
                len(negative_train),
                max(0, MAX_CATBOOST_TRAIN_ROWS - len(positive_train)),
                len(positive_train) * NEGATIVE_TO_POSITIVE_RATIO,
            )
            negative_sample = negative_train.sample(n=negative_rows, random_state=42)
            train_sample = (
                pd.concat([positive_train, negative_sample], ignore_index=True)
                .sample(frac=1, random_state=42)
                .reset_index(drop=True)
            )
            cat_feature_indices = [FEATURE_COLUMNS.index(col) for col in CATEGORICAL_COLUMNS]
            train_pool = Pool(
                train_sample[FEATURE_COLUMNS],
                train_sample[TARGET_COLUMN],
                cat_features=cat_feature_indices,
            )
            valid_pool = Pool(valid[FEATURE_COLUMNS], valid[TARGET_COLUMN], cat_features=cat_feature_indices)
            test_pool = Pool(test[FEATURE_COLUMNS], cat_features=cat_feature_indices)

            params = {
                "loss_function": "RMSE",
                "eval_metric": "MAE",
                "iterations": 300,
                "depth": 6,
                "learning_rate": 0.08,
                "od_type": "Iter",
                "od_wait": 30,
                "random_seed": 42,
            }
            mlflow.log_params(params)

            model = CatBoostRegressor(
                **params,
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
            predictions = model.predict(test_pool)
            model.save_model(MODELS_DIR / "catboost_model.cbm")
            joblib.dump(model, MODELS_DIR / "catboost_model.pkl")
            mlflow.catboost.log_model(model, "model")
        except ModuleNotFoundError:
            train_valid = pd.concat([train, valid], ignore_index=True)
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
                    ("regressor", HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, random_state=7)),
                ]
            )
            mlflow.log_param("engine", "sklearn_fallback")
            model.fit(train_valid[FEATURE_COLUMNS], train_valid[TARGET_COLUMN])
            predictions = model.predict(test[FEATURE_COLUMNS])
            joblib.dump(model, MODELS_DIR / "catboost_fallback_sklearn_hgb.pkl")
            mlflow.sklearn.log_model(model, "fallback_model")

        metrics = regression_metrics(test[TARGET_COLUMN], predictions.clip(min=0))
        mlflow.log_metrics(metrics)
        write_json(ARTIFACTS_DIR / "catboost_metrics.json", metrics)
        return metrics


if __name__ == "__main__":
    print(train_catboost())
