# HarvestIQ – Intelligent AI-Powered Agriculture Decision Support System

HarvestIQ is a full-stack machine learning, deep learning, and explainable AI web application built with **Python**, **Flask**, **XGBoost**, **Scikit-learn**, **SHAP**, **TensorFlow/Keras (MobileNetV2)**, and **Chart.js**.

---

## Features

1. **Main Dashboard & Agricultural Insights**
   - Live dataset KPIs: total records (`345,374`), crop categories (`56`), states (`36`) and districts (`728`), cumulative production, and average yield across `1997–2020`.
   - Data-driven agricultural highlights computed directly from the cleaned dataset.
2. **Crop Yield & Production Prediction**
   - Dependent State → District selection, Crop, Season, Agricultural Year, and Cultivated Area (hectares).
   - Predicts yield (`tonnes/hectare`, `bales/hectare`, or `nuts/hectare`) using the trained **XGBoost Regressor** (`models/crop_yield_model_kaggle.pkl`) plus estimated total production and comparison against historical crop/state averages.
3. **Explainable AI (SHAP)**
   - Global feature importance chart and per-prediction **SHAP TreeExplainer** breakdown showing positive and negative drivers.
4. **Agricultural Data Analytics & Model Evaluation**
   - Interactive Chart.js visualizations for Crop Comparison, State Comparison, Historical Production Trends (`1997–2020`), Seasonal Analysis, Multi-Model Benchmark (`Random Forest`, `XGBoost`, `Decision Tree`, `Gradient Boosting`, `Linear Regression`), Per-Crop Benchmark lookup, and Actual vs Predicted Explorer (`/actual-vs-predicted`).
5. **Plant Leaf Disease Detection**
   - Upload or drag-and-drop JPG/JPEG/PNG leaf images (`/disease-detection`).
   - Uses the trained **MobileNetV2** classifier (`models/disease_weighted/plantdoc_mobilenetv2.keras`, 27 PlantDoc categories) to return top-3 predictions, confidence scores, symptoms, possible causes, prevention, treatment recommendations, and an agricultural expert warning.

---

## Project Structure

```text
HarvestIQ/
├── app.py
├── requirements.txt
├── Procfile
├── render.yaml
├── .python-version
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── predict.py
│   ├── explainability.py
│   ├── disease_predict.py
│   ├── disease_guide.py
│   ├── clean_kaggle_data.py
│   ├── train_kaggle_model.py
│   ├── model_comparison.py
│   └── train_disease_model_weighted.py
├── models/
│   ├── crop_yield_model_kaggle.pkl
│   ├── kaggle_feature_importance.csv
│   ├── model_comparison.csv
│   ├── crop_model_comparison.csv
│   ├── actual_vs_predicted.csv
│   └── disease_weighted/
│       ├── plantdoc_mobilenetv2.keras
│       └── class_names.json
├── data/
│   ├── raw/
│   └── processed/
│       └── cleaned_kaggle_crop_data.csv
├── templates/
│   ├── index.html
│   ├── disease_detection.html
│   └── actual_vs_predicted.html
├── static/
│   ├── css/
│   └── js/
└── tests/
    ├── __init__.py
    ├── test_routes.py
    └── test_predictions.py
```

---

## Running Locally on Windows (VS Code & PowerShell)

### Step 1:
Open the `HarvestIQ` folder (`C:\HarvestIQ`) in Visual Studio Code, then open a new **PowerShell** terminal (`Ctrl + ~`).

### Step 2:
Create a virtual environment (skip this step if `.venv` already exists in your folder):

```powershell
python -m venv .venv
```

> **Note for fresh setups:** Python `3.11` or `3.12` is recommended when creating a brand-new virtual environment so `pip` can install stable TensorFlow wheels cleanly. If your existing `C:\HarvestIQ\.venv` is already set up, you can activate it directly in Step 3.

### Step 3:
Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once and retry.)*

### Step 4:
Install requirements (skip if already installed in your existing `.venv`):

```powershell
python -m pip install -r requirements.txt
```

### Step 5:
Run the Flask application:

```powershell
python app.py
```

### Step 6:
Open your browser and view the dashboard:

- Main Dashboard: `http://127.0.0.1:5000/`
- Plant Disease Detection: `http://127.0.0.1:5000/disease-detection`
- Actual vs Predicted Analysis: `http://127.0.0.1:5000/actual-vs-predicted`

---

## Running Automated Tests

With the virtual environment activated:

```powershell
python -m unittest discover -s tests -v
```

---

## Deploying to Render

HarvestIQ includes `Procfile`, `.python-version`, `render.yaml`, and `requirements.txt` preconfigured for CPU-only inference on Render:

1. Push the `HarvestIQ` repository to GitHub.
   - Make sure the trained models (`models/crop_yield_model_kaggle.pkl`, `models/disease_weighted/plantdoc_mobilenetv2.keras`, `models/disease_weighted/class_names.json`) and processed dataset (`data/processed/cleaned_kaggle_crop_data.csv`) are included (or stored via Git LFS if needed).
2. In Render, click **New + → Web Service** (or **Blueprint** using `render.yaml`) and connect your repository.
3. Verify the service settings:
   - **Runtime**: Python (`3.12.8` via `.python-version`)
   - **Build Command**: `pip install --upgrade pip && pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 120`
4. Set environment variables (already defined in `render.yaml`):
   - `TF_CPP_MIN_LOG_LEVEL=2`
   - `CUDA_VISIBLE_DEVICES=-1`
   - `TF_NUM_INTEROP_THREADS=1`
   - `TF_NUM_INTRAOP_THREADS=2`
5. Deploy! Using `--workers 1 --threads 2` ensures the TensorFlow MobileNetV2 model, XGBoost model, and dataset load once in memory on CPU without exceeding single-worker RAM limits.

---

## Important Model Disclaimers

- **Crop Yield Model**: Trained on `1997–2015` data and evaluated on `2016–2019` records (`MAE: 23.69`, `RMSE: 397.32`, `R²: 0.8284` pooled across crops; see crop-wise metrics in `models/kaggle_crop_performance.csv`). Predictions for `2020–2026` are experimental extrapolations.
- **Plant Disease Model**: MobileNetV2 trained on 27 PlantDoc categories (`~50.81%` test accuracy across 246 test images). Results are experimental decision-support aids and must be verified with an agricultural specialist before applying treatments.
