
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_model():

    BASE_DIR = Path(__file__).resolve().parent.parent

    DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_crop_data.csv"
    MODEL_DIR = BASE_DIR / "models"

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== HARVESTIQ MODEL TRAINING ==========")

    # Load cleaned data
    df = pd.read_csv(DATA_FILE)

    # Features and target
    features = [
        "State",
        "District",
        "Year",
        "Crop",
        "Season",
        "Area"
    ]

    target = "Yield"

    X = df[features].copy()
    y = df[target].copy()

    # Log transformation helps handle different crop yield scales
    y_log = np.log1p(y)

    # Chronological train-test split
    train_mask = df["Year"] <= 2008
    test_mask = df["Year"] >= 2009

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y_log.loc[train_mask]
    y_test = y.loc[test_mask]

    print("Total records:", len(df))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training years: 1998-2008")
    print("Testing years: 2009-2011")
    print("Available crops:", df["Crop"].nunique())

    # Categorical and numerical features
    categorical_features = [
        "State",
        "District",
        "Crop",
        "Season"
    ]

    numerical_features = [
        "Year",
        "Area"
    ]

    # Encode categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numbers",
                "passthrough",
                numerical_features
            )
        ]
    )

    # XGBoost model
    xgb_model = XGBRegressor(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=-1
    )

    # Complete ML pipeline
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", xgb_model)
    ])

    # Train
    print("\nTraining XGBoost model...")
    model.fit(X_train, y_train)

    # Predict on unseen years
    predictions_log = model.predict(X_test)

    predictions = np.maximum(
        0,
        np.expm1(predictions_log)
    )

    actual = y_test.to_numpy()

    # Evaluation
    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    r2 = r2_score(actual, predictions)

    print("\n========== MODEL PERFORMANCE ==========")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    # Crop-wise evaluation
    results = pd.DataFrame({
        "Crop": X_test["Crop"].values,
        "Actual": actual,
        "Predicted": predictions
    })

    crop_metrics = []

    for crop, group in results.groupby("Crop"):

        crop_metrics.append({
            "Crop": crop,
            "Records": len(group),
            "MAE": mean_absolute_error(
                group["Actual"],
                group["Predicted"]
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    group["Actual"],
                    group["Predicted"]
                )
            )
        })

    crop_metrics = pd.DataFrame(crop_metrics)
    crop_metrics = crop_metrics.sort_values("MAE")

    print("\n========== CROP-WISE PERFORMANCE ==========")
    print(crop_metrics.to_string(index=False))

    # Save model
    model_path = MODEL_DIR / "crop_yield_model.pkl"
    joblib.dump(model, model_path)

    # Save crop metrics
    crop_metrics.to_csv(
        MODEL_DIR / "crop_performance.csv",
        index=False
    )

    # Save overall metrics
    metrics = {
        "algorithm": "XGBoost Regressor",
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "number_of_crops": int(df["Crop"].nunique()),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2)
    }

    with open(MODEL_DIR / "model_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== SAVED FILES ==========")
    print("Model:", model_path)
    print("Metrics:", MODEL_DIR / "model_metrics.json")
    print("Crop report:", MODEL_DIR / "crop_performance.csv")

    print("\nMODEL TRAINING COMPLETED!")


if __name__ == "__main__":
    train_model()
