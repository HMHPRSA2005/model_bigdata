import pytest
from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_predict_endpoint():
    # Sample data based on FEATURE_COLUMNS
    payload = {
        "pizza_name": "The Classic Deluxe Pizza",
        "pizza_size": "M",
        "pizza_type": "classic",
        "unit_price": 16.0,
        "ingredient_count": 5,
        "hour_of_day": 12,
        "day_of_week": 1,
        "month": 12,
        "is_weekend": 0,
        "is_lunch_time": 1,
        "is_dinner_time": 0,
        "qty_last_15m": 2.0,
        "qty_last_30m": 5.0,
        "qty_last_1h": 10.0,
        "revenue_last_1h": 160.0,
        "order_count_last_1h": 8.0,
        "qty_prev_15m": 1.0,
        "qty_prev_1h": 4.0,
        "growth_15m_vs_prev_15m": 1.0,
        "growth_1h_vs_prev_1h": 1.5,
        "qty_lag_1h": 3.0,
        "qty_lag_24h": 2.0,
        "avg_qty_same_hour_last_7d": 5.0,
        "store_total_qty_last_15m": 50.0,
        "store_total_qty_last_1h": 200.0,
        "store_order_count_last_1h": 150.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "predicted_quantity_next_1h" in response.json()
    assert isinstance(response.json()["predicted_quantity_next_1h"], float)
