import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_kaggle_crop_data.csv"
MODEL_DIR = BASE_DIR / "models"

FEATURES = ["State", "District", "Year", "Crop", "Season", "Area"]
CATEGORICAL = ["State", "District", "Crop", "Season"]
NUMERICAL = ["Year", "Area"]


def train_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== HARVESTIQ KAGGLE MODEL TRAINING ==========")

    df = pd.read_csv(DATA_FILE)

    df = df.dropna(subset=FEATURES + ["Yield"]).copy()
    df = df[(df["Area"] > 0) & (df["Yield"] >= 0)].copy()

    train_mask = df["Year"] <= 2015
    test_mask = df["Year"].between(2016, 2019)

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    X_train = train_df[FEATURES]
    X_test = test_df[FEATURES]

    y_train = np.log1p(train_df["Yield"])
    y_test = test_df["Yield"].to_numpy()

    print("Total usable records:", len(df))
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Training years: 1997-2015")
    print("Testing years: 2016-2019")
    print("Reserved 2020 records:", (df["Year"] == 2020).sum())
    print("States:", df["State"].nunique())
    print("Districts:", df["District"].nunique())
    print("Crops:", df["Crop"].nunique())

    preprocessor = ColumnTransformer([
        (
            "categories",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL
        ),
        (
            "numbers",
            "passthrough",
            NUMERICAL
        )
    ])

    xgb = XGBRegressor(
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

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", xgb)
    ])

    print("\nTraining XGBoost model...")
    model.fit(X_train, y_train)

    predictions = np.maximum(
        0,
        np.expm1(model.predict(X_test))
    )

    print("\n========== OVERALL TEST METRICS ==========")
    print("MAE:", round(mean_absolute_error(y_test, predictions), 4))
    print("RMSE:", round(np.sqrt(mean_squared_error(y_test, predictions)), 4))
    print("R2:", round(r2_score(y_test, predictions), 4))

    results = test_df[
        ["Crop", "Production Units", "Year"]
    ].copy()

    results["Actual"] = y_test
    results["Predicted"] = predictions

    train_medians = train_df.groupby("Crop")["Yield"].median()

    crop_metrics = []

    for crop, group in results.groupby("Crop"):
        actual = group["Actual"].to_numpy()
        predicted = group["Predicted"].to_numpy()
        baseline = train_medians.get(crop, np.nan)

        crop_metrics.append({
            "Crop": crop,
            "Production_Unit": group["Production Units"].iloc[0],
            "Records": len(group),
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
            "R2": (
                r2_score(actual, predicted)
                if len(group) >= 2 and np.unique(actual).size > 1
                else np.nan
            ),
            "Baseline_MAE": (
                mean_absolute_error(actual, np.full(len(actual), baseline))
                if pd.notna(baseline) else np.nan
            )
        })

    crop_metrics = pd.DataFrame(crop_metrics)
    crop_metrics = crop_metrics.sort_values("MAE")

    print("\n========== CROP-WISE PERFORMANCE ==========")
    print(crop_metrics.to_string(index=False))

    # Aggregate encoded feature importance back to original columns
    encoded_names = model.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    raw_importances = model.named_steps[
        "regressor"
    ].feature_importances_

    importance_summary = {feature: 0.0 for feature in FEATURES}

    for name, value in zip(encoded_names, raw_importances):
        for feature in CATEGORICAL:
            if name.startswith(f"categories__{feature}_"):
                importance_summary[feature] += float(value)
                break

        for feature in NUMERICAL:
            if name == f"numbers__{feature}":
                importance_summary[feature] += float(value)

    importance_df = pd.DataFrame([
        {"Feature": key, "Importance": value}
        for key, value in importance_summary.items()
    ]).sort_values("Importance", ascending=False)

    # Save new model separately; old model remains untouched
    model_path = MODEL_DIR / "crop_yield_model_kaggle.pkl"
    joblib.dump(model, model_path)

    crop_metrics.to_csv(
        MODEL_DIR / "kaggle_crop_performance.csv",
        index=False
    )

    importance_df.to_csv(
        MODEL_DIR / "kaggle_feature_importance.csv",
        index=False
    )

    metrics = {
        "algorithm": "XGBoost Regressor",
        "dataset": "India Agriculture Crop Production Kaggle",
        "training_years": "1997-2015",
        "testing_years": "2016-2019",
        "training_records": int(len(train_df)),
        "testing_records": int(len(test_df)),
        "number_of_crops": int(df["Crop"].nunique()),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "warning": "Pooled metrics combine different crop production units. Review crop-wise metrics."
    }

    with open(MODEL_DIR / "kaggle_model_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== SAVED FILES ==========")
    print("Model:", model_path)
    print("Crop metrics:", MODEL_DIR / "kaggle_crop_performance.csv")
    print("Feature importance:", MODEL_DIR / "kaggle_feature_importance.csv")
    print("Metrics:", MODEL_DIR / "kaggle_model_metrics.json")
    print("\nKAGGLE MODEL TRAINING COMPLETED!")


if __name__ == "__main__":
    train_model()
