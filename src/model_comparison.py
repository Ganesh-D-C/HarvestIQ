
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR / "data" / "processed" /
    "cleaned_kaggle_crop_data.csv"
)

MODEL_DIR = BASE_DIR / "models"

FEATURES = [
    "State", "District", "Year",
    "Crop", "Season", "Area"
]

CATEGORICAL = [
    "State", "District", "Crop", "Season"
]

NUMERICAL = ["Year", "Area"]

TRAIN_SAMPLE_SIZE = 20000
TEST_SAMPLE_SIZE = 10000

RANDOM_STATE = 42


def calculate_metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(
            mean_squared_error(actual, predicted)
        )),
        "R2": float(r2_score(actual, predicted))
    }


def main():

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\n========== HARVESTIQ MODEL COMPARISON ==========")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    df = df.dropna(
        subset=FEATURES + ["Yield"]
    ).copy()

    df = df[
        (df["Area"] > 0) &
        (df["Yield"] >= 0)
    ].copy()

    df["Year"] = pd.to_numeric(
        df["Year"], errors="coerce"
    )

    df = df.dropna(subset=["Year"])

    # Same time-based split as the existing XGBoost project
    train_df = df[df["Year"] <= 2015].copy()
    test_df = df[
        df["Year"].between(2016, 2019)
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Training or testing dataset is empty."
        )

    # Reproducible samples for manageable training
    train_df = train_df.sample(
        n=min(TRAIN_SAMPLE_SIZE, len(train_df)),
        random_state=RANDOM_STATE
    )

    test_df = test_df.sample(
        n=min(TEST_SAMPLE_SIZE, len(test_df)),
        random_state=RANDOM_STATE
    )

    X_train = train_df[FEATURES]
    X_test = test_df[FEATURES]

    y_train = np.log1p(
        train_df["Yield"].to_numpy()
    )

    y_test = test_df["Yield"].to_numpy()

    print("Training records used:", len(train_df))
    print("Testing records used:", len(test_df))
    print("Training period: 1997-2015")
    print("Testing period: 2016-2019")

    # Shared preprocessing for all five algorithms
    preprocessor = ColumnTransformer(
        transformers=[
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
        ]
    )

    print("\nPreparing features...")

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)

    print("Encoded training shape:", X_train_encoded.shape)

    # GradientBoostingRegressor requires dense input
    print("\nPreparing dense data for Gradient Boosting...")

    X_train_dense = (
        X_train_encoded.toarray()
        if hasattr(X_train_encoded, "toarray")
        else X_train_encoded
    )

    X_test_dense = (
        X_test_encoded.toarray()
        if hasattr(X_test_encoded, "toarray")
        else X_test_encoded
    )

    models = {
        "XGBoost": XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=20,
            min_samples_leaf=3,
            random_state=RANDOM_STATE
        ),

        "Linear Regression": LinearRegression(
            n_jobs=-1
        )
    }

    comparison_results = []
    crop_results = []
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        if name == "Gradient Boosting":
            model.fit(X_train_dense, y_train)
            raw_predictions = model.predict(X_test_dense)
        else:
            model.fit(X_train_encoded, y_train)
            raw_predictions = model.predict(X_test_encoded)

        predictions = np.maximum(
            0,
            np.expm1(raw_predictions)
        )

        metrics = calculate_metrics(
            y_test,
            predictions
        )

        comparison_results.append({
            "Model": name,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
            "Training_Records": len(train_df),
            "Testing_Records": len(test_df),
            "Evaluation": "Sample-based"
        })

        print(
            f"{name} | "
            f"MAE: {metrics['MAE']:.4f} | "
            f"RMSE: {metrics['RMSE']:.4f} | "
            f"R2: {metrics['R2']:.4f}"
        )

        # Crop-wise results
        crop_test = test_df[
            ["Crop", "Yield"]
        ].copy()

        crop_test["Actual"] = y_test
        crop_test["Predicted"] = predictions

        for crop, group in crop_test.groupby("Crop"):

            actual = group["Actual"].to_numpy()
            predicted = group["Predicted"].to_numpy()

            crop_results.append({
                "Model": name,
                "Crop": crop,
                "Records": len(group),
                "MAE": mean_absolute_error(
                    actual, predicted
                ),
                "RMSE": np.sqrt(
                    mean_squared_error(actual, predicted)
                ),
                "R2": (
                    r2_score(actual, predicted)
                    if len(group) >= 2
                    and np.unique(actual).size > 1
                    else np.nan
                )
            })

        trained_models[name] = model

    # Save comparison report
    comparison_df = pd.DataFrame(
        comparison_results
    ).sort_values("RMSE")

    comparison_file = (
        MODEL_DIR / "model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_file,
        index=False
    )

    # Save crop-wise report
    crop_df = pd.DataFrame(crop_results)

    crop_file = (
        MODEL_DIR / "crop_model_comparison.csv"
    )

    crop_df.to_csv(
        crop_file,
        index=False
    )

    # Save preprocessing object
    joblib.dump(
        preprocessor,
        MODEL_DIR / "comparison_preprocessor.pkl"
    )

    # Save model objects
    for name, model in trained_models.items():

        filename = (
            name.lower()
            .replace(" ", "_")
            + "_comparison.pkl"
        )

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

    # Save evaluation information
    report = {
        "dataset": "India Agriculture Crop Production Kaggle",
        "training_period": "1997-2015",
        "testing_period": "2016-2019",
        "training_records_used": int(len(train_df)),
        "testing_records_used": int(len(test_df)),
        "sample_based": True,
        "random_state": RANDOM_STATE,
        "target_transform": "log1p",
        "warning": (
            "Pooled metrics combine different crop yield units. "
            "Use crop-wise results for crop-specific interpretation. "
            "These results use sampled records."
        )
    }

    with open(
        MODEL_DIR / "model_comparison_info.json",
        "w"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n========== MODEL COMPARISON RESULTS ==========")
    print(comparison_df.round(4).to_string(index=False))

    print("\n========== SAVED FILES ==========")
    print("Comparison:", comparison_file)
    print("Crop comparison:", crop_file)
    print("Preprocessor:", MODEL_DIR / "comparison_preprocessor.pkl")
    print("Model information:", MODEL_DIR / "model_comparison_info.json")

    print("\nMODEL COMPARISON COMPLETED!")


if __name__ == "__main__":
    main()
