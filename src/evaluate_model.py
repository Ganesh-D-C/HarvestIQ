
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error

BASE_DIR = Path(__file__).resolve().parent.parent

# Load data and trained model
df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "cleaned_crop_data.csv"
)

model = joblib.load(
    BASE_DIR / "models" / "crop_yield_model.pkl"
)

# Separate training and testing records
train = df[df["Year"] <= 2008]
test = df[df["Year"] >= 2009].copy()

features = [
    "State",
    "District",
    "Year",
    "Crop",
    "Season",
    "Area"
]

# Generate predictions
X_test = test[features]

actual = test["Yield"].to_numpy()
predicted = np.maximum(
    0,
    np.expm1(model.predict(X_test))
)

test["Actual"] = actual
test["Predicted"] = predicted

# Baseline: training median yield for each crop
baselines = train.groupby("Crop")["Yield"].median()

print("\n========== CROP-WISE EVALUATION ==========")

results = []

for crop, group in test.groupby("Crop"):

    y_actual = group["Actual"].to_numpy()
    y_predicted = group["Predicted"].to_numpy()

    baseline = np.full(
        len(group),
        baselines.get(crop, 0)
    )

    results.append({
        "Crop": crop,
        "Records": len(group),
        "R2": (
            r2_score(y_actual, y_predicted)
            if len(group) > 1 else np.nan
        ),
        "Model_MAE": mean_absolute_error(
            y_actual, y_predicted
        ),
        "Baseline_MAE": mean_absolute_error(
            y_actual, baseline
        ),
        "Actual_Max": y_actual.max()
    })

report = pd.DataFrame(results)

report = report.sort_values(
    "Model_MAE",
    ascending=False
)

print(report.round(3).to_string(index=False))

print("\n========== OVERALL PREDICTION RANGE ==========")
print("Actual minimum:", actual.min())
print("Actual maximum:", actual.max())
print("Predicted minimum:", predicted.min())
print("Predicted maximum:", predicted.max())

# Save evaluation report
output_file = BASE_DIR / "models" / "crop_evaluation.csv"

report.to_csv(output_file, index=False)

print("\nEvaluation report saved:", output_file)
