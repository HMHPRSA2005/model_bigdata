# Pizza Demand Forecasting Model

Pipeline nay lam phan "code model" cho de tai Big Data Pizza F&B:

1. Clean du lieu Excel va tao `event_time`.
2. Build feature table 15 phut theo `pizza_name + pizza_size + feature_time`.
3. Tao label `target_quantity_next_1h` bang tong quantity trong 1 gio sau `feature_time`.
4. Chia train/validation/test/demo theo thang, khong chia random.
5. Train baseline, LightGBM va CatBoost.
6. Luu metric, schema, model va champion model.

## Chay nhanh

```powershell
cd D:\PROJECT\Bigdata\model
python src\run_pipeline.py
python src\predict_sample.py
```

## Chay tung buoc

```powershell
python src\clean_data.py
python src\build_features.py
python src\train_baseline.py
python src\train_lgbm.py
python src\train_catboost.py
python src\evaluate.py
python src\predict_sample.py
```

## Output chinh

- `data/processed/pizza_sales_clean.csv`
- `data/processed/pizza_features_15m.csv`
- `artifacts/feature_columns.json`
- `artifacts/categorical_columns.json`
- `artifacts/baseline_metrics.json`
- `artifacts/lightgbm_metrics.json`
- `artifacts/catboost_metrics.json`
- `artifacts/model_comparison.csv`
- `artifacts/champion.json`
- `models/lightgbm_model.pkl`
- `models/catboost_model.cbm`
- `models/catboost_model.pkl`
- `models/champion_model.pkl`

## Ket qua hien tai

Sau khi cai `lightgbm` va `catboost`, pipeline da train bang model that. Champion hien tai la LightGBM theo MAE tren test thang 11.

CatBoost dang train bang balanced sample tu train set vi feature table co hon 3 trieu dong va target kha thua. Cach nay giup chay nhanh trong moi truong demo, nhung LightGBM van la model manh hon theo MAE/RMSE/R2 hien tai.

Khi ben realtime load `champion_model.pkl`, nho ep cac cot `pizza_name`, `pizza_size`, `pizza_type` sang pandas `category` truoc khi predict neu champion la LightGBM.

## Chong data leakage

Tai moi `feature_time = T`, cac feature nhu `qty_last_15m`, `qty_last_1h`, `qty_lag_24h` chi lay tu cac bin ket thuc tai hoac truoc `T`. Label `target_quantity_next_1h` lay tu 4 bin tiep theo: `T+15m`, `T+30m`, `T+45m`, `T+60m`.
