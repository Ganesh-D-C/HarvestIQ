from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np

from pathlib import Path
from src.predict import predict_yield
from src.explainability import explain_prediction
from src.disease_predict import predict_disease


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data" / "processed" /
    "cleaned_kaggle_crop_data.csv"
)

IMPORTANCE_FILE = (
    BASE_DIR / "models" / "kaggle_feature_importance.csv"
)
MODEL_COMPARISON_FILE = (
    BASE_DIR / "models" / "model_comparison.csv"
)

CROP_COMPARISON_FILE = (
    BASE_DIR / "models" / "crop_model_comparison.csv"
)

# Load the cleaned agricultural dataset
df = pd.read_csv(DATA_FILE)

df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

FEATURES = [
    "State", "District", "Year",
    "Crop", "Season", "Area"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "success",
        "message": "HarvestIQ XGBoost backend is running",
        "model": "XGBoost Regressor",
        "records": len(df)
    })


@app.route("/api/options")
def get_options():

    years_df = (
        df[["Year", "Year_Label"]]
        .drop_duplicates()
        .sort_values("Year")
    )

    years = [
        {
            "value": int(row["Year"]),
            "label": str(row["Year_Label"])
        }
        for _, row in years_df.iterrows()
    ]

    return jsonify({
        "states": sorted(df["State"].dropna().unique().tolist()),
        "crops": sorted(df["Crop"].dropna().unique().tolist()),
        "seasons": sorted(df["Season"].dropna().unique().tolist()),
        "years": years
    })


@app.route("/api/districts")
def get_districts():

    state = request.args.get("state", "").strip()

    if not state:
        return jsonify({"districts": []})

    districts = (
        df.loc[df["State"] == state, "District"]
        .dropna()
        .unique()
        .tolist()
    )

    return jsonify({
        "districts": sorted(districts)
    })


@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        values = request.get_json(silent=True)

        if not isinstance(values, dict):
            return jsonify({"error": "Invalid request data."}), 400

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

        if state not in set(df["State"].dropna()):
            return jsonify({"error": "Invalid state selected."}), 400

        if crop not in set(df["Crop"].dropna()):
            return jsonify({"error": "Invalid crop selected."}), 400

        if season not in set(df["Season"].dropna()):
            return jsonify({"error": "Invalid season selected."}), 400

        valid_districts = set(
            df.loc[df["State"] == state, "District"].dropna()
        )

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
            area=area
        )

        input_data = pd.DataFrame([{
            "State": state,
            "District": district,
            "Year": year,
            "Crop": crop,
            "Season": season,
            "Area": area
        }], columns=FEATURES)

        explanation = explain_prediction(
            model=__import__(
                "src.predict",
                fromlist=["load_model"]
            ).load_model(),
            input_data=input_data
        )

        return jsonify({
            "prediction": result["prediction"],
            "unit": result["unit"],
            "algorithm": result["algorithm"],
            "warning": result["warning"],
            "baseline": explanation["baseline"],
            "explanations": explanation["explanations"],
            "recommendation": (
                "This is a model-based estimate. "
                "Consider local soil, weather and farming conditions "
                "before making agricultural decisions."
            )
        })

    except (ValueError, TypeError):
        return jsonify({
            "error": "Please enter valid year and area values."
        }), 400

    except Exception as error:
        app.logger.exception("Prediction error")
        return jsonify({
            "error": "Prediction could not be generated. Please try again."
        }), 500


@app.route("/api/importance")
def get_importance():

    if not IMPORTANCE_FILE.exists():
        return jsonify({
            "error": "Feature importance file not found."
        }), 404

    importance = pd.read_csv(IMPORTANCE_FILE)

    result = [
        {
            "feature": row["Feature"],
            "importance": round(float(row["Importance"]), 6)
        }
        for _, row in importance.iterrows()
    ]

    return jsonify(result)


@app.route("/api/statistics")
def get_statistics():

    return jsonify({
        "records": int(len(df)),
        "states": int(df["State"].nunique()),
        "districts": int(df["District"].nunique()),
        "crops": int(df["Crop"].nunique()),
        "first_year": int(df["Year"].min()),
        "last_year": int(df["Year"].max())
    })
@app.route("/api/model-comparison")
def get_model_comparison():

    if not MODEL_COMPARISON_FILE.exists():
        return jsonify({
            "error": "Model comparison file not found."
        }), 404

    comparison = pd.read_csv(MODEL_COMPARISON_FILE)

    comparison = comparison.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    return jsonify(
        comparison.to_dict(orient="records")
    )


@app.route("/api/crop-comparison")
def get_crop_comparison():

    if not CROP_COMPARISON_FILE.exists():
        return jsonify({
            "error": "Crop comparison file not found."
        }), 404

    comparison = pd.read_csv(CROP_COMPARISON_FILE)

    crop = request.args.get("crop", "").strip()

    if crop:
        comparison = comparison[
            comparison["Crop"].str.lower() == crop.lower()
        ]

    comparison = comparison.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    return jsonify(
        comparison.to_dict(orient="records")
    )


# ==========================================
# ACTUAL VS PREDICTED ANALYSIS
# ==========================================

ACTUAL_PREDICTED_FILE = (
    BASE_DIR / "models" / "actual_vs_predicted.csv"
)


@app.route("/actual-vs-predicted")
def actual_vs_predicted_page():
    return render_template("actual_vs_predicted.html")


@app.route("/api/actual-vs-predicted")
def get_actual_vs_predicted():

    if not ACTUAL_PREDICTED_FILE.exists():
        return jsonify({
            "error": "Actual vs Predicted data file not found."
        }), 404

    data = pd.read_csv(ACTUAL_PREDICTED_FILE)

    crop = request.args.get("crop", "").strip()
    year = request.args.get("year", "").strip()
    state = request.args.get("state", "").strip()

    if crop:
        data = data[data["Crop"].str.lower() == crop.lower()]

    if year:
        try:
            data = data[data["Year"] == int(year)]
        except ValueError:
            return jsonify({"error": "Invalid year."}), 400

    if state:
        data = data[data["State"].str.lower() == state.lower()]

    if data.empty:
        return jsonify({
            "records": 0,
            "message": "No matching records found.",
            "data": []
        })

    actual = data["Actual_Yield"]
    predicted = data["Predicted_Yield"]
    errors = actual - predicted

    mae = float(errors.abs().mean())
    rmse = float(np.sqrt((errors ** 2).mean()))

    denominator = float(((actual - actual.mean()) ** 2).sum())

    r2 = (
        float(1 - (errors ** 2).sum() / denominator)
        if denominator > 0 else None
    )

    return jsonify({
        "records": int(len(data)),
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        },
        "filters": {
            "crops": sorted(data["Crop"].dropna().unique().tolist()),
            "years": sorted(data["Year"].dropna().astype(int).unique().tolist()),
            "states": sorted(data["State"].dropna().unique().tolist())
        },
        "data": data.head(5000).replace(
            [np.inf, -np.inf], np.nan
        ).to_dict(orient="records")
    })


@app.route("/api/disease-predict", methods=["POST"])
def disease_predict_api():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded"}), 400

    uploaded = request.files["image"]

    if not uploaded.filename:
        return jsonify({"success": False, "error": "No image selected"}), 400

    if Path(uploaded.filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        return jsonify({"success": False, "error": "Upload JPG or PNG"}), 400

    result = predict_disease(uploaded.stream)

    if not result["success"]:
        return jsonify(result), 400

    return jsonify(result)



@app.route("/disease-detection")
def disease_detection_page():
    return render_template("disease_detection.html")


if __name__ == "__main__":
    app.run(debug=True)
