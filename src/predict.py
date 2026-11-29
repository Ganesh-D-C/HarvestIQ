import joblib
import numpy as np
import pandas as pd

from functools import lru_cache
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "crop_yield_model_kaggle.pkl"
)

FEATURES = [
    "State",
    "District",
    "Year",
    "Crop",
    "Season",
    "Area"
]


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def get_yield_unit(crop):
    crop = crop.strip().lower()

    if crop == "coconut":
        return "nuts/hectare"

    if crop in ["cotton(lint)", "jute", "mesta"]:
        return "bales/hectare"

    return "tonnes/hectare"


def predict_yield(state, district, year, crop, season, area):

    if not state or not district or not crop or not season:
        raise ValueError("Please provide all required fields.")

    year = int(year)
    area = float(area)

    if year < 1997 or year > 2026:
        raise ValueError("Year must be between 1997 and 2026.")

    if area <= 0 or not np.isfinite(area):
        raise ValueError("Area must be a positive number.")

    input_data = pd.DataFrame([{
        "State": str(state).strip(),
        "District": str(district).strip(),
        "Year": year,
        "Crop": str(crop).strip(),
        "Season": str(season).strip(),
        "Area": area
    }], columns=FEATURES)

    model = load_model()

    prediction_log = float(model.predict(input_data)[0])

    prediction = max(0.0, float(np.expm1(prediction_log)))

    if year >= 2020:
        warning = (
            "Experimental estimate: this year is outside "
            "the model's 2016-2019 test period."
        )
    else:
        warning = (
            "Model estimate. It is not an official "
            "government production figure."
        )

    return {
        "prediction": round(prediction, 4),
        "unit": get_yield_unit(crop),
        "algorithm": "XGBoost Regressor",
        "year": year,
        "warning": warning
    }
