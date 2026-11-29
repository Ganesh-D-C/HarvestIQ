import numpy as np
import pandas as pd

from pathlib import Path
from src.predict import load_model

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "cleaned_kaggle_crop_data.csv"
OUTPUT_FILE = BASE_DIR / "models" / "actual_vs_predicted.csv"

FEATURES = [
    "State", "District", "Year",
    "Crop", "Season", "Area"
]

def main():
    print("\n========== HARVESTIQ ACTUAL VS PREDICTED ==========")

    df = pd.read_csv(DATA_FILE)

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")

    df = df.dropna(subset=FEATURES + ["Yield"]).copy()
    df = df[(df["Area"] > 0) & (df["Yield"] >= 0)].copy()

    test_df = df[df["Year"].between(2016, 2019)].copy()
    test_df = test_df.reset_index(drop=True)

    print("Testing records:", len(test_df))
    print("Crops:", test_df["Crop"].nunique())

    model = load_model()

    predictions = []

    batch_size = 5000

    for start in range(0, len(test_df), batch_size):
        batch = test_df.iloc[start:start + batch_size]

        predicted_log = model.predict(batch[FEATURES])
        predicted = np.maximum(0, np.expm1(predicted_log))

        predictions.extend(predicted)

        print(
            f"Processed {min(start + batch_size, len(test_df))}"
            f" / {len(test_df)} records"
        )

    results = test_df[
        ["State", "District", "Year", "Crop",
         "Season", "Area", "Production Units", "Yield"]
    ].copy()

    results = results.rename(columns={
        "Yield": "Actual_Yield"
    })

    results["Predicted_Yield"] = predictions

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print("\n========== COMPLETED ==========")
    print("Total records:", len(results))
    print("Output file:", OUTPUT_FILE)
    print("\nSample results:")
    print(results.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
