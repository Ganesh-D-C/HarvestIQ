import json
import unittest

import app as harvestiq_app


class TestHarvestIQRoutes(unittest.TestCase):
    """Integration tests for all HarvestIQ page and JSON API routes."""

    @classmethod
    def setUpClass(cls):
        harvestiq_app.app.config["TESTING"] = True
        cls.client = harvestiq_app.app.test_client()

    def test_page_routes_return_200_html(self):
        for path in (
            "/",
            "/sustainable-crop-yield-prediction",
            "/financial-records",
            "/data-analytics",
            "/model-performance",
            "/explainable-ai",
            "/actual-vs-predicted",
        ):
            with self.subTest(path=path):
                res = self.client.get(path)
                self.assertEqual(res.status_code, 200)
                self.assertIn("text/html", res.content_type)

    def test_field_profit_planner_and_local_photos_are_present(self):
        prediction_response = self.client.get("/sustainable-crop-yield-prediction")
        prediction_html = prediction_response.get_data(as_text=True)
        for element_id in (
            "fieldName",
            "sellingPrice",
            "saleUnit",
            "areaUnit",
            "seasonCostTotal",
            "brokerForm",
            "brokerBuyPrice",
            "brokerSellPrice",
            "brokerExtraCosts",
        ):
            self.assertIn(f'id="{element_id}"', prediction_html)

        records_response = self.client.get("/financial-records")
        records_html = records_response.get_data(as_text=True)
        for element_id in (
            "fieldYearFilter",
            "fieldActivityFilter",
            "annualRevenue",
            "annualCosts",
            "annualNet",
            "fieldRecordsBody",
        ):
            self.assertIn(f'id="{element_id}"', records_html)

        for image in ("farm-fields.jpg", "farm-harvest.jpg", "crop-growth.jpg"):
            with self.subTest(image=image):
                image_response = self.client.get(f"/static/images/{image}")
                self.assertEqual(image_response.status_code, 200)
                self.assertEqual(image_response.mimetype, "image/jpeg")
                image_response.close()

    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.mimetype, "application/json")
        data = res.get_json()
        self.assertEqual(data["status"], "success")
        self.assertGreater(data["records"], 0)

    def test_options_and_districts(self):
        opt_res = self.client.get("/api/options")
        self.assertEqual(opt_res.status_code, 200)
        options = opt_res.get_json()
        self.assertIn("states", options)
        self.assertIn("crops", options)
        self.assertIn("seasons", options)
        self.assertIn("years", options)
        self.assertGreater(len(options["states"]), 0)

        state = options["states"][0]
        dist_res = self.client.get(f"/api/districts?state={state}")
        self.assertEqual(dist_res.status_code, 200)
        districts = dist_res.get_json()["districts"]
        self.assertIsInstance(districts, list)
        self.assertGreater(len(districts), 0)

        empty_dist = self.client.get("/api/districts")
        self.assertEqual(empty_dist.status_code, 200)
        self.assertEqual(empty_dist.get_json()["districts"], [])

    def test_statistics_and_analytics_endpoints(self):
        stats_res = self.client.get("/api/statistics")
        self.assertEqual(stats_res.status_code, 200)
        stats = stats_res.get_json()
        for key in (
            "records",
            "states",
            "districts",
            "crops",
            "total_production_tonnes",
            "avg_yield_tonnes_per_ha",
            "insights",
        ):
            self.assertIn(key, stats)

        analytics_res = self.client.get("/api/analytics")
        self.assertEqual(analytics_res.status_code, 200)
        analytics = analytics_res.get_json()
        for key in (
            "crop_comparison",
            "state_comparison",
            "production_trends",
            "seasonal_analysis",
        ):
            self.assertIn(key, analytics)
            self.assertGreater(len(analytics[key]), 0)

    def test_importance_and_comparisons(self):
        imp_res = self.client.get("/api/importance")
        self.assertEqual(imp_res.status_code, 200)
        imp = imp_res.get_json()
        self.assertIsInstance(imp, list)
        self.assertGreater(len(imp), 0)

        mc_res = self.client.get("/api/model-comparison")
        self.assertEqual(mc_res.status_code, 200)
        mc = mc_res.get_json()
        self.assertIsInstance(mc, list)
        self.assertGreater(len(mc), 0)

        cc_res = self.client.get("/api/crop-comparison?crop=Rice")
        self.assertEqual(cc_res.status_code, 200)
        cc = cc_res.get_json()
        self.assertIsInstance(cc, list)
        self.assertGreater(len(cc), 0)

        avp_res = self.client.get("/api/actual-vs-predicted?crop=Rice&year=2018")
        self.assertEqual(avp_res.status_code, 200)
        avp = avp_res.get_json()
        self.assertIn("metrics", avp)
        self.assertGreater(avp["records"], 0)

    def test_predict_valid_and_invalid_inputs(self):
        # Valid prediction
        payload = {
            "State": "Maharashtra",
            "District": "PUNE",
            "Crop": "Rice",
            "Year": 2018,
            "Season": "Kharif",
            "Area": 100.0,
        }
        res = self.client.post("/api/predict", json=payload)
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertGreaterEqual(body["prediction"], 0)
        self.assertIn("estimated_production", body)
        self.assertIn("explanations", body)
        self.assertIn("comparison", body)

        # Invalid district mismatch
        bad_district = {**payload, "District": "NON_EXISTENT_DISTRICT"}
        bad_res = self.client.post("/api/predict", json=bad_district)
        self.assertEqual(bad_res.status_code, 400)
        self.assertIn("error", bad_res.get_json())

        # Invalid negative area
        bad_area = {**payload, "Area": -5}
        area_res = self.client.post("/api/predict", json=bad_area)
        self.assertEqual(area_res.status_code, 400)

        # Invalid year
        bad_year = {**payload, "Year": 1950}
        year_res = self.client.post("/api/predict", json=bad_year)
        self.assertEqual(year_res.status_code, 400)


    def test_unknown_api_route_returns_json_404(self):
        res = self.client.get("/api/does-not-exist")
        self.assertEqual(res.status_code, 404)
        self.assertEqual(res.mimetype, "application/json")
        data = json.loads(res.data.decode("utf-8"))
        self.assertFalse(data["success"])
        self.assertIn("error", data)

    def test_disease_feature_is_not_exposed(self):
        page_res = self.client.get("/disease-detection")
        self.assertEqual(page_res.status_code, 404)

        species_res = self.client.get("/api/disease-species")
        self.assertEqual(species_res.status_code, 404)

        predict_res = self.client.post("/api/disease-predict", data={})
        self.assertEqual(predict_res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
