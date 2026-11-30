import io
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.disease_guide import DISEASE_GUIDE, get_disease_info
from src.disease_predict import load_disease_assets, predict_disease
from src.explainability import explain_prediction
from src.predict import get_production_unit, get_yield_unit, load_model, predict_yield
from src.preprocessing import preprocess_leaf_image

BASE_DIR = Path(__file__).resolve().parent.parent


class TestHarvestIQPredictions(unittest.TestCase):
    """Unit and pipeline tests for crop yield, SHAP, and disease classification."""

    def test_unit_mapping(self):
        self.assertEqual(get_yield_unit("Coconut"), "nuts/hectare")
        self.assertEqual(get_production_unit("Coconut"), "nuts")
        self.assertEqual(get_yield_unit("Cotton(lint)"), "bales/hectare")
        self.assertEqual(get_production_unit("Jute"), "bales")
        self.assertEqual(get_yield_unit("Rice"), "tonnes/hectare")
        self.assertEqual(get_production_unit("Rice"), "tonnes")

    def test_crop_yield_prediction_and_shap(self):
        result = predict_yield("Maharashtra", "PUNE", 2018, "Rice", "Kharif", 50)
        self.assertGreaterEqual(result["prediction"], 0.0)
        self.assertAlmostEqual(
            result["estimated_production"],
            round(result["prediction"] * 50, 2),
            places=1,
        )
        self.assertEqual(result["unit"], "tonnes/hectare")

        model = load_model()
        input_df = pd.DataFrame(
            [
                {
                    "State": "Maharashtra",
                    "District": "PUNE",
                    "Year": 2018,
                    "Crop": "Rice",
                    "Season": "Kharif",
                    "Area": 50.0,
                }
            ]
        )
        explanation = explain_prediction(model, input_df)
        self.assertIn("baseline", explanation)
        self.assertEqual(len(explanation["explanations"]), 6)
        self.assertIn("summary", explanation)

    def test_crop_yield_validation(self):
        with self.assertRaises(ValueError):
            predict_yield("", "PUNE", 2018, "Rice", "Kharif", 50)
        with self.assertRaises(ValueError):
            predict_yield("Maharashtra", "PUNE", 1980, "Rice", "Kharif", 50)
        with self.assertRaises(ValueError):
            predict_yield("Maharashtra", "PUNE", 2018, "Rice", "Kharif", 0)

    def test_disease_model_and_class_names_alignment(self):
        model, class_names = load_disease_assets()
        self.assertEqual(model.output_shape[-1], len(class_names))
        self.assertEqual(len(class_names), 27)

        class_file = BASE_DIR / "models" / "disease_weighted" / "class_names.json"
        with open(class_file, "r", encoding="utf-8") as fh:
            raw_names = json.load(fh)
        self.assertEqual(class_names, raw_names)

        # Every class name in class_names.json must exist in DISEASE_GUIDE
        for name in class_names:
            self.assertIn(name, DISEASE_GUIDE)
            info = get_disease_info(name)
            self.assertIn("symptoms", info)
            self.assertIn("prevention", info)
            self.assertIn("treatment", info)

    def test_image_preprocessing_and_prediction(self):
        buf = io.BytesIO()
        Image.new("RGBA", (320, 180), (60, 150, 70, 255)).save(buf, format="PNG")
        buf.seek(0)

        arr = preprocess_leaf_image(buf)
        self.assertEqual(arr.shape, (1, 224, 224, 3))
        self.assertEqual(arr.dtype, np.float32)

        buf.seek(0)
        res = predict_disease(buf)
        self.assertTrue(res["success"])
        self.assertEqual(len(res["top_predictions"]), 3)
        confidences = [p["confidence"] for p in res["top_predictions"]]
        self.assertEqual(confidences, sorted(confidences, reverse=True))


if __name__ == "__main__":
    unittest.main()
