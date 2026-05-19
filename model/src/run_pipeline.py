from __future__ import annotations

from build_features import build_features
from clean_data import clean_data
from evaluate import evaluate_models
from train_baseline import train_baseline
from train_catboost import train_catboost
from train_lgbm import train_lgbm


if __name__ == "__main__":
    clean_data()
    build_features()
    print("Baseline:", train_baseline())
    print("LightGBM:", train_lgbm())
    print("CatBoost:", train_catboost())
    print(evaluate_models().to_string(index=False))
