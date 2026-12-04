package com.harvestiq;

import org.springframework.stereotype.Controller;
import org.springframework.web.bind.annotation.GetMapping;

@Controller
public class PageController {
    @GetMapping({"/", "/index"})
    public String home() { return "index"; }
    @GetMapping("/sustainable-crop-yield-prediction")
    public String prediction() { return "crop_yield_prediction"; }
    @GetMapping("/financial-records")
    public String financial() { return "financial_records"; }
    @GetMapping("/data-analytics")
    public String analytics() { return "data_analytics"; }
    @GetMapping("/model-performance")
    public String performance() { return "model_performance"; }
    @GetMapping("/explainable-ai")
    public String explainable() { return "explainable_ai"; }
    @GetMapping("/actual-vs-predicted")
    public String actualVsPredicted() { return "actual_vs_predicted"; }
}
