import unittest
from pathlib import Path

import pandas as pd

from src.explainability import explain_prediction
from src.predict import get_production_unit, get_yield_unit, load_model, predict_yield


BASE_DIR = Path(__file__).resolve().parent.parent


class TestHarvestIQPredictions(unittest.TestCase):
    """Unit and pipeline tests for crop yield and explainability."""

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

        input_df = pd.DataFrame(
            [{
                "State": "Maharashtra",
                "District": "PUNE",
                "Year": 2018,
                "Crop": "Rice",
                "Season": "Kharif",
                "Area": 50.0,
            }]
        )
        explanation = explain_prediction(load_model(), input_df)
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


if __name__ == "__main__":
    unittest.main()
