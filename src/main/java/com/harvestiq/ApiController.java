package com.harvestiq;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.*;

@RestController
@RequestMapping("/api")
public class ApiController {
    private static final Logger LOGGER = LoggerFactory.getLogger(ApiController.class);

    private final DataService data;
    private final PredictService predictor;

    public ApiController(DataService data, PredictService predictor) {
        this.data = data;
        this.predictor = predictor;
    }

    @GetMapping("/health")
    public Map<String,Object> health() {
        return Map.of("status","success","message","HarvestIQ XGBoost backend is running","model","XGBoost Regressor","records",data.recordCount());
    }

    @GetMapping("/options")
    public Map<String,Object> options() {
        return Map.of("states",data.states(),"crops",data.crops(),"seasons",data.seasons(),"years",data.yearOptions());
    }

    @GetMapping("/districts")
    public Map<String,Object> districts(@RequestParam(required=false,defaultValue="") String state) {
        return Map.of("districts", state.isBlank()?List.of():data.districts(state));
    }

    @GetMapping("/statistics")
    public Map<String,Object> statistics() { return data.statistics(); }

    @GetMapping("/analytics")
    public Map<String,Object> analytics() { return data.analytics(); }

    @PostMapping("/predict")
    public ResponseEntity<?> predict(@RequestBody(required=false) Map<String,Object> values) {
        if (values == null) return bad("Invalid JSON request data.");
        try {
            String state = text(values,"State"), district=text(values,"District"), crop=text(values,"Crop"), season=text(values,"Season");
            if (state.isBlank() || district.isBlank() || crop.isBlank() || season.isBlank()) return bad("Please select State, District, Crop and Season.");
            int year=Integer.parseInt(String.valueOf(values.get("Year")));
            double area=Double.parseDouble(String.valueOf(values.get("Area")));
            if (year<1997 || year>2026) return bad("Year must be between 1997 and 2026.");
            if (!Double.isFinite(area)||area<=0||!Float.isFinite((float) area)) return bad("Area must be a positive number within the model's supported range.");
            if (!data.validState(state)) return bad("Invalid state selected.");
            if (!data.validCrop(crop)) return bad("Invalid crop selected.");
            if (!data.validSeason(season)) return bad("Invalid season selected.");
            if (!data.validDistrict(state,district)) return bad("Selected district does not belong to this state.");
            if (!predictor.supportsInputs(state,district,crop,season)) {
                return bad("One or more selected categories are not represented in the trained crop model.");
            }
            PredictService.Prediction result=predictor.predict(state,district,year,crop,season,area);
            double predicted=round(result.prediction(),4);
            double cropAvg=optional(data.cropAverage(crop));
            double stateCropAvg=optional(data.stateCropAverage(state,crop));
            String unit=yieldUnit(crop), productionUnit=productionUnit(crop);
            Map<String,Object> body=new LinkedHashMap<>();
            body.put("prediction",predicted);
            body.put("estimated_production",round(result.estimatedProduction(),2));
            body.put("unit",unit); body.put("production_unit",productionUnit); body.put("algorithm","XGBoost Regressor");
            body.put("warning","The Java ONNX output has not been validated against the original Python model; the packaged holdout reference differs. Treat this estimate as experimental and not as an official government production figure."
                    + (year>=2020?" This year is also outside the model's 2016-2019 test period.":""));
            body.put("explanations",List.of());
            body.put("explanation_summary","Individual SHAP contributions are unavailable because the deployed ONNX model does not include explanation values. Global feature importance is available on the Explainable AI page.");
            body.put("comparison",Map.of("predicted_yield",predicted,"crop_avg_yield",cropAvg,"state_crop_avg_yield",stateCropAvg));
            body.put("recommendation","This is a model-based estimate. Consider local soil, weather and farming conditions before making agricultural decisions.");
            return ResponseEntity.ok(body);
        } catch (NumberFormatException e) { return bad("Please enter valid year and area values."); }
        catch (Exception e) {
            LOGGER.error("Crop yield inference failed.", e);
            return ResponseEntity.status(500).body(Map.of("success",false,"error","Prediction could not be generated. Please try again."));
        }
    }

    @GetMapping("/importance")
    public ResponseEntity<?> importance() throws Exception {
        List<Map<String,Object>> rows=data.csvRows("models/kaggle_feature_importance.csv","Importance");
        List<Map<String,Object>> result=new ArrayList<>();
        for(Map<String,Object> r:rows) result.add(Map.of("feature",String.valueOf(r.get("Feature")),"importance",round(NumberValue(r.get("Importance")),6)));
        return ResponseEntity.ok(result);
    }

    @GetMapping("/model-comparison")
    public ResponseEntity<?> modelComparison() throws Exception {
        return ResponseEntity.ok(data.csvRows("models/model_comparison.csv"));
    }

    @GetMapping("/crop-comparison")
    public ResponseEntity<?> cropComparison(@RequestParam(required=false,defaultValue="") String crop) throws Exception {
        List<Map<String,Object>> rows=data.csvRows("models/crop_model_comparison.csv");
        if (!crop.isBlank()) rows.removeIf(r -> !String.valueOf(r.get("Crop")).equalsIgnoreCase(crop));
        return ResponseEntity.ok(rows);
    }

    @GetMapping("/actual-vs-predicted")
    public ResponseEntity<?> actual(@RequestParam(required=false,defaultValue="") String crop,@RequestParam(required=false,defaultValue="") String year,@RequestParam(required=false,defaultValue="") String state) throws Exception {
        List<Map<String,Object>> rows=data.csvRows("models/actual_vs_predicted.csv","Year","Actual_Yield","Predicted_Yield");
        Set<String> crops=new TreeSet<>(),states=new TreeSet<>(); Set<Integer> years=new TreeSet<>();
        for (Map<String,Object> r : rows) {
            crops.add(String.valueOf(r.get("Crop")));
            states.add(String.valueOf(r.get("State")));
            try {
                years.add((int) Double.parseDouble(String.valueOf(r.get("Year"))));
            } catch (Exception ignored) {
            }
        }
        if(!crop.isBlank())rows.removeIf(r->!String.valueOf(r.get("Crop")).equalsIgnoreCase(crop));
        if(!year.isBlank())try{int y=Integer.parseInt(year);rows.removeIf(r->(int)Double.parseDouble(String.valueOf(r.get("Year")))!=y);}catch(Exception e){return bad("Invalid year parameter.");}
        if(!state.isBlank())rows.removeIf(r->!String.valueOf(r.get("State")).equalsIgnoreCase(state));
        Map<String,Object> result=new LinkedHashMap<>();
        result.put("records",rows.size());
        result.put("filters",Map.of("crops",new ArrayList<>(crops),"years",new ArrayList<>(years),"states",new ArrayList<>(states)));
        if(rows.isEmpty()){result.put("message","No matching records found.");result.put("data",List.of());return ResponseEntity.ok(result);}
        List<Double> actuals=new ArrayList<>(),predicted=new ArrayList<>();for(Map<String,Object> r:rows){actuals.add(NumberValue(r.get("Actual_Yield")));predicted.add(NumberValue(r.get("Predicted_Yield")));}
        double mae=0,mse=0,den=0,actualMean=actuals.stream().mapToDouble(x->x).average().orElse(0);
        for(int i=0;i<rows.size();i++){double error=actuals.get(i)-predicted.get(i);mae+=Math.abs(error);mse+=error*error;den+=(actuals.get(i)-actualMean)*(actuals.get(i)-actualMean);}
        mae/=rows.size();mse/=rows.size();double rmse=Math.sqrt(mse);        double r2=0;
        double residual=0;for(int i=0;i<rows.size();i++){double e=actuals.get(i)-predicted.get(i);residual+=e*e;}r2=den>0?1-residual/den:0;
        result.put("metrics",Map.of("mae",round(mae,4),"mse",round(mse,4),"rmse",round(rmse,4),"r2",round(r2,4)));result.put("data",rows);
        return ResponseEntity.ok(result);
    }

    private ResponseEntity<Map<String,Object>> bad(String message){return ResponseEntity.badRequest().body(Map.of("success",false,"error",message));}
    private String text(Map<String,Object> values,String key){Object v=values.get(key);return v==null?"":String.valueOf(v).trim();}
    private double optional(Double value){return value==null?0:value;}
    private double round(double value,int places){double scale=Math.pow(10,places);return Math.round(value*scale)/scale;}
    private double NumberValue(Object value){try{return Double.parseDouble(String.valueOf(value));}catch(Exception e){return 0;}}
    private String yieldUnit(String crop){String c=crop.toLowerCase();if(c.equals("coconut"))return "nuts/hectare";if(List.of("cotton(lint)","jute","mesta").contains(c))return "bales/hectare";return "tonnes/hectare";}
    private String productionUnit(String crop){String c=crop.toLowerCase();if(c.equals("coconut"))return "nuts";if(List.of("cotton(lint)","jute","mesta").contains(c))return "bales";return "tonnes";}
}
