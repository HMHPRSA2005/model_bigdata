from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from common import (
    ARTIFACTS_DIR,
    METRICS_PATH,
    MODEL_COMPARISON_PATH,
    MODELS_DIR,
    ensure_dirs,
    write_json,
)


METRIC_FILES = {
    "Baseline": ARTIFACTS_DIR / "baseline_metrics.json",
    "LightGBM": ARTIFACTS_DIR / "lightgbm_metrics.json",
    "CatBoost": ARTIFACTS_DIR / "catboost_metrics.json",
}


MODEL_FILES = {
    "LightGBM": [MODELS_DIR / "lightgbm_model.pkl", MODELS_DIR / "lightgbm_fallback_sklearn_hgb.pkl"],
    "CatBoost": [MODELS_DIR / "catboost_model.pkl", MODELS_DIR / "catboost_fallback_sklearn_hgb.pkl"],
}


def _read_metric(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_models() -> pd.DataFrame:
    ensure_dirs()
    rows = []
    for model_name, path in METRIC_FILES.items():
        metrics = _read_metric(path)
        if metrics is not None:
            rows.append({"Model": model_name, **metrics})

    if not rows:
        raise RuntimeError("No metric files found. Run train_baseline.py and at least one train script first.")

    comparison = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False, encoding="utf-8")
    write_json(METRICS_PATH, comparison.to_dict(orient="records"))

    champion = comparison.iloc[0]["Model"]
    if champion in MODEL_FILES:
        for candidate in MODEL_FILES[champion]:
            if candidate.exists():
                shutil.copyfile(candidate, MODELS_DIR / "champion_model.pkl")
                break
    write_json(ARTIFACTS_DIR / "champion.json", {"champion_model": champion})
    return comparison


if __name__ == "__main__":
    print(evaluate_models().to_string(index=False))
