from __future__ import annotations

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from common import CATEGORICAL_COLUMNS, FEATURE_COLUMNS, MODELS_DIR


app = FastAPI(title="Pizza Demand Forecasting API")

# Load champion model
MODEL_PATH = MODELS_DIR / "champion_model.pkl"
if not MODEL_PATH.exists():
    # Attempt to load LightGBM if champion doesn't exist
    MODEL_PATH = MODELS_DIR / "lightgbm_model.pkl"

if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
else:
    model = None


class ForecastRequest(BaseModel):
    pizza_name: str
    pizza_size: str
    pizza_type: str
    unit_price: float
    ingredient_count: int
    hour_of_day: int
    day_of_week: int
    month: int
    is_weekend: int
    is_lunch_time: int
    is_dinner_time: int
    qty_last_15m: float
    qty_last_30m: float
    qty_last_1h: float
    revenue_last_1h: float
    order_count_last_1h: float
    qty_prev_15m: float
    qty_prev_1h: float
    growth_15m_vs_prev_15m: float
    growth_1h_vs_prev_1h: float
    qty_lag_1h: float
    qty_lag_24h: float
    avg_qty_same_hour_last_7d: float
    store_total_qty_last_15m: float
    store_total_qty_last_1h: float
    store_order_count_last_1h: float


@app.get("/")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(request: ForecastRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    data = pd.DataFrame([request.model_dump()])
    for col in CATEGORICAL_COLUMNS:
        data[col] = data[col].astype("category")

    prediction = float(model.predict(data[FEATURE_COLUMNS])[0])
    return {
        "predicted_quantity_next_1h": max(prediction, 0.0),
        "pizza_name": request.pizza_name,
        "pizza_size": request.pizza_size,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
