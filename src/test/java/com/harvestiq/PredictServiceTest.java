package com.harvestiq;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PredictServiceTest {
    @Test
    void runsPackagedOnnxModelAndRejectsUnsupportedCategories() throws Exception {
        PredictService predictor = new PredictService();
        try {
            assertTrue(predictor.supportsInputs("Andaman and Nicobar Islands", "NICOBARS", "Arecanut", "Rabi"));
            assertFalse(predictor.supportsInputs("Unknown State", "NICOBARS", "Arecanut", "Rabi"));

            PredictService.Prediction prediction = predictor.predict(
                    "Andaman and Nicobar Islands", "NICOBARS", 2016, "Arecanut", "Rabi", 888.5);

            assertTrue(Double.isFinite(prediction.prediction()));
            assertTrue(prediction.prediction() >= 0);
            assertEquals(prediction.prediction() * 888.5, prediction.estimatedProduction(), 1e-3);
        } finally {
            predictor.close();
        }
    }
}
