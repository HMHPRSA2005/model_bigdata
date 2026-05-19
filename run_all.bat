@echo off
echo ====================================================
echo   PIZZA DEMAND FORECASTING SYSTEM - QUICK START
echo ====================================================

set VENV_PATH=.\model\.venv\Scripts\python.exe

echo [1/3] Running Full Training Pipeline...
%VENV_PATH% model\src\run_pipeline.py

echo [2/3] Starting MLflow UI in background...
start /B %VENV_PATH% -m mlflow ui --port 5000
echo MLflow UI available at http://localhost:5000

echo [3/3] Starting Prediction API...
echo API Documentation available at http://localhost:8000/docs
%VENV_PATH% model\src\api.py

pause
