
from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Agricultural input features
FEATURES = [
    "rainfall",
    "temperature",
    "soil_ph",
    "nitrogen",
    "phosphorus",
    "potassium",
    "soil_moisture"
]

# Generate demo training data
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    "rainfall": np.random.uniform(300, 1200, n),
    "temperature": np.random.uniform(15, 40, n),
    "soil_ph": np.random.uniform(4.5, 8.5, n),
    "nitrogen": np.random.uniform(10, 140, n),
    "phosphorus": np.random.uniform(5, 100, n),
    "potassium": np.random.uniform(5, 100, n),
    "soil_moisture": np.random.uniform(10, 80, n)
})

# Synthetic yield formula for demonstration
data["yield"] = (
    1.5
    + data["rainfall"] * 0.003
    - abs(data["temperature"] - 27) * 0.08
    - abs(data["soil_ph"] - 6.5) * 0.7
    + data["nitrogen"] * 0.012
    + data["phosphorus"] * 0.008
    + data["potassium"] * 0.006
    + data["soil_moisture"] * 0.015
    + np.random.normal(0, 0.5, n)
)

# Train AI model
X = data[FEATURES]
y = data["yield"]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

# Global feature importance
importance = dict(zip(
    FEATURES,
    model.feature_importances_
))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        values = request.get_json()

        input_data = {}

        for feature in FEATURES:
            value = float(values[feature])

            if not np.isfinite(value):
                return jsonify({"error": "Invalid input value"}), 400

            input_data[feature] = value

        # Basic input validation
        limits = {
            "rainfall": (0, 3000),
            "temperature": (-10, 60),
            "soil_ph": (0, 14),
            "nitrogen": (0, 300),
            "phosphorus": (0, 300),
            "potassium": (0, 300),
            "soil_moisture": (0, 100)
        }

        for feature, (low, high) in limits.items():
            if not low <= input_data[feature] <= high:
                return jsonify({
                    "error": f"{feature} must be between {low} and {high}"
                }), 400

        input_df = pd.DataFrame([input_data])

        # Predict yield
        prediction = float(model.predict(input_df)[0])
        prediction = max(0, prediction)

        # Local explanation:
        # Compare prediction with each feature replaced
        # by its training median.
        base_prediction = float(
            model.predict(
                pd.DataFrame([X.median()])
            )[0]
        )

        explanations = []

        for feature in FEATURES:
            modified = input_df.copy()
            modified[feature] = X[feature].median()

            changed_prediction = float(
                model.predict(modified)[0]
            )

            impact = prediction - changed_prediction

            explanations.append({
                "feature": feature,
                "impact": round(impact, 3),
                "importance": round(
                    float(importance[feature]), 4
                )
            })

        explanations.sort(
            key=lambda item: abs(item["impact"]),
            reverse=True
        )

        if prediction >= 5:
            recommendation = "Good predicted yield. Maintain balanced soil and water management."
        elif prediction >= 3:
            recommendation = "Moderate predicted yield. Review nutrient and irrigation management."
        else:
            recommendation = "Low predicted yield. Check soil health, water availability and crop suitability."

        return jsonify({
            "prediction": round(prediction, 2),
            "unit": "tonnes/hectare",
            "recommendation": recommendation,
            "explanations": explanations,
            "baseline": round(base_prediction, 2)
        })

    except (ValueError, TypeError, KeyError):
        return jsonify({
            "error": "Please provide valid numerical inputs."
        }), 400


@app.route("/api/importance")
def get_importance():

    result = [
        {
            "feature": feature,
            "importance": round(float(value), 4)
        }
        for feature, value in importance.items()
    ]

    result.sort(
        key=lambda item: item["importance"],
        reverse=True
    )

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)
