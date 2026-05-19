import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import json

# Setup paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
FEATURE_DATA_PATH = PROJECT_DIR / "data" / "processed" / "pizza_features_15m.csv"

st.set_page_config(page_title="Pizza Demand Forecast Dashboard", layout="wide")

st.title("🍕 Pizza Demand & Ingredient Warning System")
st.markdown("---")

# Sidebar - Model Info
st.sidebar.header("Model Intelligence")
champion_info_path = ARTIFACTS_DIR / "champion.json"
if champion_info_path.exists():
    with open(champion_info_path, "r") as f:
        champion = json.load(f)["champion_model"]
    st.sidebar.success(f"Champion Model: {champion}")
else:
    st.sidebar.warning("Champion model not detected.")

# Load Data
@st.cache_data
def load_data():
    # Read only last 100,000 rows to speed up loading significantly
    df = pd.read_csv(FEATURE_DATA_PATH, parse_dates=["feature_time"]).tail(200000)
    return df

df = load_data()

# Metrics Overview
st.subheader("📊 Real-time Business Metrics (Simulation)")
col1, col2, col3, col4 = st.columns(4)

total_qty = df[df["feature_time"].dt.month == 12]["qty_last_1h"].sum()
avg_forecast = df[df["feature_time"].dt.month == 12]["target_quantity_next_1h"].mean()

col1.metric("Total Orders (Dec)", f"{int(total_qty):,}")
col2.metric("Avg Forecast Demand", f"{avg_forecast:.2f}")
col3.metric("System Status", "ONLINE", delta="Healthy")
col4.metric("Active Model", champion if 'champion' in locals() else "None")

# Main Dashboard Tabs
tab1, tab2, tab3 = st.tabs(["Demand Forecasting", "Inventory Alerts", "Model Performance"])

with tab1:
    st.header("🔮 Demand Forecast vs Actual")
    
    # Filters
    pizzas = sorted(df["pizza_name"].unique())
    selected_pizza = st.selectbox("Select Pizza Type", pizzas)
    
    sizes = sorted(df[df["pizza_name"] == selected_pizza]["pizza_size"].unique())
    selected_size = st.radio("Select Size", sizes, horizontal=True)
    
    # Filter data for specific pizza
    viz_df = df[(df["pizza_name"] == selected_pizza) & (df["pizza_size"] == selected_size)].copy()
    viz_df = viz_df[viz_df["feature_time"].dt.month == 12].tail(100) # Last 100 periods of Dec
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=viz_df["feature_time"], y=viz_df["qty_last_1h"], name="Actual (Last 1h)", line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=viz_df["feature_time"], y=viz_df["target_quantity_next_1h"], name="Actual (Next 1h - Label)", line=dict(color='green', dash='dot')))
    
    # Mock prediction for visualization (since we don't store all historical preds)
    model_path = MODELS_DIR / "champion_model.pkl"
    if model_path.exists():
        model = joblib.load(model_path)
        feature_cols = json.loads((ARTIFACTS_DIR / "feature_columns.json").read_text())
        cat_cols = json.loads((ARTIFACTS_DIR / "categorical_columns.json").read_text())
        
        X = viz_df[feature_cols].copy()
        for col in cat_cols:
            X[col] = X[col].astype("category")
        
        viz_df["predicted"] = model.predict(X)
        fig.add_trace(go.Scatter(x=viz_df["feature_time"], y=viz_df["predicted"], name="Model Forecast", line=dict(color='orange', width=3)))

    fig.update_layout(title=f"Demand Flow: {selected_pizza} ({selected_size})", xaxis_title="Time", yaxis_title="Quantity")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("⚠️ Ingredient Risk Analysis")
    st.info("Based on the next 1h forecast, here are the estimated ingredient requirements.")
    
    # Simple logic to show ingredients for the selected pizza
    if model_path.exists():
        latest_pred = viz_df["predicted"].iloc[-1]
        st.write(f"Latest Forecast for next 1h: **{latest_pred:.2f}** pizzas")
        
        # Mock ingredient logic
        ingredients = ["Mozzarella", "Dough", "Tomato Sauce", "Toppings"]
        stock = [50, 40, 30, 20]
        usage = [latest_pred * 0.2, latest_pred * 0.5, latest_pred * 0.1, latest_pred * 0.3]
        
        risk_df = pd.DataFrame({
            "Ingredient": ingredients,
            "Current Stock": stock,
            "Predicted Usage (1h)": usage,
            "Remaining After 1h": [s - u for s, u in zip(stock, usage)]
        })
        
        st.table(risk_df)
        
        if any(r < 10 for r in risk_df["Remaining After 1h"]):
            st.error("🚨 CRITICAL ALERT: Stock running low for some ingredients!")
        else:
            st.success("✅ Stock levels are healthy for the next hour.")

with tab3:
    st.header("📈 Model Comparison Metrics")
    comparison_path = ARTIFACTS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        comp_df = pd.read_csv(comparison_path)
        st.dataframe(comp_df.style.highlight_min(axis=0, subset=['MAE', 'RMSE', 'MAPE'], color='lightgreen'))
        
        fig_metrics = px.bar(comp_df, x="Model", y="MAE", title="Mean Absolute Error (Lower is better)")
        st.plotly_chart(fig_metrics)
    else:
        st.write("Run evaluation to see comparison.")

st.sidebar.markdown("---")
st.sidebar.write("Last updated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
