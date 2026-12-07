package com.harvestiq;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DataServiceTest {
    @Test
    void streamsPackagedDatasetAndKeepsDashboardAggregatesAvailable() throws Exception {
        DataService data = new DataService();

        assertEquals(345374, data.recordCount());
        assertTrue(data.validState("Andaman and Nicobar Islands"));
        assertTrue(data.validDistrict("Andaman and Nicobar Islands", "NICOBARS"));
        assertTrue(data.validCrop("Arecanut"));
        assertTrue(data.validSeason("Kharif"));
        assertNotNull(data.cropAverage("Arecanut"));
        assertNotNull(data.stateCropAverage("Andaman and Nicobar Islands", "Arecanut"));

        Map<String, Object> statistics = data.statistics();
        assertEquals(data.recordCount(), statistics.get("records"));

        Map<String, Object> analytics = data.analytics();
        assertEquals(12, ((List<?>) analytics.get("crop_comparison")).size());
        assertFalse(((List<?>) analytics.get("production_trends")).isEmpty());
        assertFalse(((List<?>) analytics.get("seasonal_analysis")).isEmpty());
    }
}
