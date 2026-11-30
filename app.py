import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from src.disease_predict import predict_disease
from src.explainability import explain_prediction
from src.predict import load_model, predict_yield
from src.preprocessing import (
    ALLOWED_IMAGE_EXTENSIONS,
    load_and_validate_crop_dataset,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("harvestiq")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_kaggle_crop_data.csv"
IMPORTANCE_FILE = BASE_DIR / "models" / "kaggle_feature_importance.csv"
MODEL_COMPARISON_FILE = BASE_DIR / "models" / "model_comparison.csv"
CROP_COMPARISON_FILE = BASE_DIR / "models" / "crop_model_comparison.csv"
ACTUAL_PREDICTED_FILE = BASE_DIR / "models" / "actual_vs_predicted.csv"

FEATURES = ["State", "District", "Year", "Crop", "Season", "Area"]

# Load and validate the agricultural dataset once at startup
df = load_and_validate_crop_dataset(DATA_FILE)
VALID_STATES = set(df["State"].dropna().unique())
VALID_CROPS = set(df["Crop"].dropna().unique())
VALID_SEASONS = set(df["Season"].dropna().unique())
DISTRICTS_BY_STATE = {
    state: sorted(group["District"].dropna().unique().tolist())
    for state, group in df.groupby("State")
}


@lru_cache(maxsize=1)
def _compute_statistics_summary() -> dict:
    """Compute real dataset summary statistics and data-driven insights."""
    tonnes_df = df[df["Production Units"] == "Tonnes"] if "Production Units" in df.columns else df

    total_area_ha = float(df["Area"].sum())
    avg_yield_tonnes = float(tonnes_df["Yield"].mean()) if not tonnes_df.empty else 0.0
    total_production_tonnes = (
        float(tonnes_df["Production"].dropna().sum())
        if "Production" in tonnes_df.columns and not tonnes_df.empty
        else 0.0
    )

    top_state = "N/A"
    if not tonnes_df.empty and "Production" in tonnes_df.columns:
        state_prod = tonnes_df.groupby("State")["Production"].sum()
        if not state_prod.empty:
            top_state = str(state_prod.idxmax())

    top_crop = "N/A"
    crop_counts = df["Crop"].value_counts()
    if not crop_counts.empty:
        top_crop = str(crop_counts.index[0])

    top_season = "N/A"
    top_season_pct = 0.0
    season_counts = df["Season"].value_counts()
    if not season_counts.empty:
        top_season = str(season_counts.index[0])
        top_season_pct = round(float(season_counts.iloc[0]) / len(df) * 100.0, 1)

    insights = [
        (
            f"{top_season} is the largest recorded cropping season, accounting for "
            f"{top_season_pct}% of all {len(df):,} agricultural observations."
        ),
        (
            f"For weight-based crops (Tonnes), {top_state} leads cumulative recorded production, "
            f"with an overall dataset average yield of {avg_yield_tonnes:.2f} tonnes/hectare."
        ),
        (
            f"Coverage spans {df['State'].nunique()} states/UTs, {df['District'].nunique()} districts, "
            f"and {df['Crop'].nunique()} crop categories from {int(df['Year'].min())} to {int(df['Year'].max())}."
        ),
    ]

    return {
        "records": int(len(df)),
        "states": int(df["State"].nunique()),
        "districts": int(df["District"].nunique()),
        "crops": int(df["Crop"].nunique()),
        "first_year": int(df["Year"].min()),
        "last_year": int(df["Year"].max()),
        "total_area_ha": round(total_area_ha, 2),
        "total_production_tonnes": round(total_production_tonnes, 2),
        "avg_yield_tonnes_per_ha": round(avg_yield_tonnes, 4),
        "top_crop": top_crop,
        "top_state": top_state,
        "insights": insights,
    }


@lru_cache(maxsize=1)
def _compute_analytics_overview() -> dict:
    """Precompute real analytics breakdowns for charts without fabricating figures."""
    has_units = "Production Units" in df.columns
    has_prod = "Production" in df.columns
    tonnes_df = df[df["Production Units"] == "Tonnes"] if has_units else df

    # 1. Crop comparison (top 12 Tonnes crops by record volume for apples-to-apples yield comparison)
    crop_agg = (
        tonnes_df.groupby("Crop", as_index=False)
        .agg(
            records=("Yield", "count"),
            avg_yield=("Yield", "mean"),
            total_area=("Area", "sum"),
            total_production=("Production", "sum") if has_prod else ("Yield", "sum"),
        )
        .sort_values("records", ascending=False)
        .head(12)
    )
    crop_comparison = [
        {
            "crop": row["Crop"],
            "records": int(row["records"]),
            "avg_yield": round(float(row["avg_yield"]), 3),
            "total_production": round(float(row["total_production"]), 2),
            "unit": "tonnes/hectare",
        }
        for _, row in crop_agg.iterrows()
    ]

    # 2. State comparison (top 12 states by total production in Tonnes)
    state_agg = (
        tonnes_df.groupby("State", as_index=False)
        .agg(
            records=("Yield", "count"),
            avg_yield=("Yield", "mean"),
            total_area=("Area", "sum"),
            total_production=("Production", "sum") if has_prod else ("Yield", "sum"),
        )
        .sort_values("total_production", ascending=False)
        .head(12)
    )
    state_comparison = [
        {
            "state": row["State"],
            "records": int(row["records"]),
            "avg_yield": round(float(row["avg_yield"]), 3),
            "total_production": round(float(row["total_production"]), 2),
        }
        for _, row in state_agg.iterrows()
    ]

    # 3. Yearly production trends (1997-2020)
    trend_agg = (
        tonnes_df.groupby("Year", as_index=False)
        .agg(
            records=("Yield", "count"),
            avg_yield=("Yield", "mean"),
            total_area=("Area", "sum"),
            total_production=("Production", "sum") if has_prod else ("Yield", "sum"),
        )
        .sort_values("Year")
    )
    production_trends = [
        {
            "year": int(row["Year"]),
            "records": int(row["records"]),
            "avg_yield": round(float(row["avg_yield"]), 3),
            "total_area": round(float(row["total_area"]), 2),
            "total_production": round(float(row["total_production"]), 2),
        }
        for _, row in trend_agg.iterrows()
    ]

    # 4. Seasonal analysis
    season_agg = (
        tonnes_df.groupby("Season", as_index=False)
        .agg(
            records=("Yield", "count"),
            avg_yield=("Yield", "mean"),
            total_area=("Area", "sum"),
            total_production=("Production", "sum") if has_prod else ("Yield", "sum"),
        )
        .sort_values("records", ascending=False)
    )
    seasonal_analysis = [
        {
            "season": row["Season"],
            "records": int(row["records"]),
            "avg_yield": round(float(row["avg_yield"]), 3),
            "total_area": round(float(row["total_area"]), 2),
            "total_production": round(float(row["total_production"]), 2),
        }
        for _, row in season_agg.iterrows()
    ]

    return {
        "crop_comparison": crop_comparison,
        "state_comparison": state_comparison,
        "production_trends": production_trends,
        "seasonal_analysis": seasonal_analysis,
        "note": "Aggregated from cleaned Kaggle crop production records (Tonnes-measured crops for yield/production comparisons).",
    }


# ==========================================
# JSON ERROR HANDLERS (NEVER HTML ON /api/*)
# ==========================================


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": "Uploaded file exceeds the 10 MB maximum size limit.",
        }), 413
    return "Uploaded file is too large (max 10 MB).", 413


@app.errorhandler(HTTPException)
def handle_http_exception(error):
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": error.description or error.name,
        }), error.code
    return error


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    logger.exception("Unhandled server exception on %s", request.path)
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": "An internal server error occurred.",
        }), 500
    return "Internal Server Error", 500


# ==========================================
# PAGE ROUTES
# ==========================================


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/disease-detection")
def disease_detection_page():
    return render_template("disease_detection.html")


@app.route("/actual-vs-predicted")
def actual_vs_predicted_page():
    return render_template("actual_vs_predicted.html")


# ==========================================
# API ROUTES
# ==========================================


@app.route("/api/health")
def health():
    return jsonify({
        "status": "success",
        "message": "HarvestIQ XGBoost & MobileNetV2 backend is running",
        "model": "XGBoost Regressor",
        "records": int(len(df)),
    })


@app.route("/api/options")
def get_options():
    years_df = (
        df[["Year", "Year_Label"]]
        .drop_duplicates()
        .sort_values("Year")
    )

    years = [
        {"value": int(row["Year"]), "label": str(row["Year_Label"])}
        for _, row in years_df.iterrows()
    ]

    return jsonify({
        "states": sorted(VALID_STATES),
        "crops": sorted(VALID_CROPS),
        "seasons": sorted(VALID_SEASONS),
        "years": years,
    })


@app.route("/api/districts")
def get_districts():
    state = request.args.get("state", "").strip()
    if not state:
        return jsonify({"districts": []})

    return jsonify({"districts": DISTRICTS_BY_STATE.get(state, [])})


@app.route("/api/statistics")
def get_statistics():
    return jsonify(_compute_statistics_summary())


@app.route("/api/analytics")
def get_analytics():
    return jsonify(_compute_analytics_overview())


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        values = request.get_json(silent=True)

        if not isinstance(values, dict):
            return jsonify({"error": "Invalid JSON request data."}), 400

        state = str(values.get("State", "")).strip()
        district = str(values.get("District", "")).strip()
        crop = str(values.get("Crop", "")).strip()
        season = str(values.get("Season", "")).strip()

        if not all([state, district, crop, season]):
            return jsonify({
                "error": "Please select State, District, Crop and Season."
            }), 400

        year = int(values.get("Year"))
        area = float(values.get("Area"))

        if year < 1997 or year > 2026:
            return jsonify({
                "error": "Year must be between 1997 and 2026."
            }), 400

        if not np.isfinite(area) or area <= 0:
            return jsonify({
                "error": "Area must be a positive number."
            }), 400

        if state not in VALID_STATES:
            return jsonify({"error": "Invalid state selected."}), 400

        if crop not in VALID_CROPS:
            return jsonify({"error": "Invalid crop selected."}), 400

        if season not in VALID_SEASONS:
            return jsonify({"error": "Invalid season selected."}), 400

        valid_districts = set(DISTRICTS_BY_STATE.get(state, []))
        if district not in valid_districts:
            return jsonify({
                "error": "Selected district does not belong to this state."
            }), 400

        result = predict_yield(
            state=state,
            district=district,
            year=year,
            crop=crop,
            season=season,
            area=area,
        )

        input_data = pd.DataFrame(
            [
                {
                    "State": state,
                    "District": district,
                    "Year": year,
                    "Crop": crop,
                    "Season": season,
                    "Area": area,
                }
            ],
            columns=FEATURES,
        )

        explanation = explain_prediction(
            model=load_model(),
            input_data=input_data,
        )

        # Historical comparison metrics for this crop & state from the dataset
        crop_slice = df[df["Crop"] == crop]
        state_crop_slice = crop_slice[crop_slice["State"] == state]
        crop_avg_yield = round(float(crop_slice["Yield"].mean()), 4) if not crop_slice.empty else None
        state_crop_avg_yield = (
            round(float(state_crop_slice["Yield"].mean()), 4)
            if not state_crop_slice.empty
            else None
        )

        return jsonify({
            "prediction": result["prediction"],
            "estimated_production": result["estimated_production"],
            "unit": result["unit"],
            "production_unit": result["production_unit"],
            "algorithm": result["algorithm"],
            "warning": result["warning"],
            "baseline": explanation["baseline"],
            "explanations": explanation["explanations"],
            "explanation_summary": explanation["summary"],
            "comparison": {
                "predicted_yield": result["prediction"],
                "crop_avg_yield": crop_avg_yield,
                "state_crop_avg_yield": state_crop_avg_yield,
            },
            "recommendation": (
                "This is a model-based estimate. "
                "Consider local soil, weather and farming conditions "
                "before making agricultural decisions."
            ),
        })

    except (ValueError, TypeError):
        return jsonify({
            "error": "Please enter valid year and area values."
        }), 400

    except FileNotFoundError:
        logger.exception("Crop yield model file missing")
        return jsonify({
            "error": "Trained crop yield model file was not found on the server."
        }), 503

    except Exception:
        logger.exception("Prediction error")
        return jsonify({
            "error": "Prediction could not be generated. Please try again."
        }), 500


@app.route("/api/importance")
def get_importance():
    if not IMPORTANCE_FILE.exists():
        return jsonify({"error": "Feature importance file not found."}), 404

    importance = pd.read_csv(IMPORTANCE_FILE)

    result = [
        {
            "feature": row["Feature"],
            "importance": round(float(row["Importance"]), 6),
        }
        for _, row in importance.iterrows()
    ]

    return jsonify(result)


@app.route("/api/model-comparison")
def get_model_comparison():
    if not MODEL_COMPARISON_FILE.exists():
        return jsonify({"error": "Model comparison file not found."}), 404

    comparison = pd.read_csv(MODEL_COMPARISON_FILE)
    comparison = comparison.replace([np.inf, -np.inf], np.nan).fillna(0)
    return jsonify(comparison.to_dict(orient="records"))


@app.route("/api/crop-comparison")
def get_crop_comparison():
    if not CROP_COMPARISON_FILE.exists():
        return jsonify({"error": "Crop comparison file not found."}), 404

    comparison = pd.read_csv(CROP_COMPARISON_FILE)
    crop = request.args.get("crop", "").strip()

    if crop:
        comparison = comparison[
            comparison["Crop"].str.lower() == crop.lower()
        ]

    comparison = comparison.replace([np.inf, -np.inf], np.nan).fillna(0)
    return jsonify(comparison.to_dict(orient="records"))


@app.route("/api/actual-vs-predicted")
def get_actual_vs_predicted():
    if not ACTUAL_PREDICTED_FILE.exists():
        return jsonify({"error": "Actual vs Predicted data file not found."}), 404

    data = pd.read_csv(ACTUAL_PREDICTED_FILE)

    all_crops = sorted(data["Crop"].dropna().unique().tolist())
    all_years = sorted(data["Year"].dropna().astype(int).unique().tolist())
    all_states = sorted(data["State"].dropna().unique().tolist())

    crop = request.args.get("crop", "").strip()
    year = request.args.get("year", "").strip()
    state = request.args.get("state", "").strip()

    if crop:
        data = data[data["Crop"].str.lower() == crop.lower()]

    if year:
        try:
            data = data[data["Year"] == int(year)]
        except ValueError:
            return jsonify({"error": "Invalid year parameter."}), 400

    if state:
        data = data[data["State"].str.lower() == state.lower()]

    if data.empty:
        return jsonify({
            "records": 0,
            "message": "No matching records found.",
            "filters": {
                "crops": all_crops,
                "years": all_years,
                "states": all_states,
            },
            "data": [],
        })

    actual = data["Actual_Yield"]
    predicted = data["Predicted_Yield"]
    errors = actual - predicted

    mae = float(errors.abs().mean())
    mse = float((errors ** 2).mean())
    rmse = float(np.sqrt(mse))
    denominator = float(((actual - actual.mean()) ** 2).sum())
    r2 = float(1 - (errors ** 2).sum() / denominator) if denominator > 0 else None

    return jsonify({
        "records": int(len(data)),
        "metrics": {
            "mae": round(mae, 4),
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4) if r2 is not None else None,
        },
        "filters": {
            "crops": all_crops,
            "years": all_years,
            "states": all_states,
        },
        "data": (
            data.head(500)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .to_dict(orient="records")
        ),
    })


@app.route("/api/disease-predict", methods=["POST"])
def disease_predict_api():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded."}), 400

    uploaded = request.files["image"]

    if not uploaded or not uploaded.filename:
        return jsonify({"success": False, "error": "No image selected."}), 400

    if Path(uploaded.filename).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        return jsonify({
            "success": False,
            "error": "Unsupported file format. Please upload a JPG, JPEG, or PNG image.",
        }), 400

    # Check empty payload before decoding
    uploaded.stream.seek(0, os.SEEK_END)
    file_size = uploaded.stream.tell()
    uploaded.stream.seek(0)
    if file_size == 0:
        return jsonify({
            "success": False,
            "error": "Uploaded image file is empty.",
        }), 400

    result = predict_disease(uploaded.stream)

    if not result["success"]:
        error_type = result.get("error_type", "prediction_error")
        status_code = 400 if error_type == "validation_error" else 503 if error_type in {"model_error", "memory_error"} else 500
        return jsonify(result), status_code

    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
