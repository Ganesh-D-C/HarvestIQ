package com.harvestiq;

import ai.onnxruntime.*;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.stereotype.Service;

import jakarta.annotation.PreDestroy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

@Service
public class PredictService {
    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;
    private final Map<String, Map<String, Integer>> categoricalFeatureIndices;
    private final int yearFeatureIndex;
    private final int areaFeatureIndex;
    private final int inputWidth;
    private final Map<String, Set<String>> categorical;

    public PredictService() throws Exception {
        environment = OrtEnvironment.getEnvironment();
        Path model = Path.of("models/crop_yield_model_kaggle.onnx");
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(1);
            session = environment.createSession(model.toAbsolutePath().toString(), options);
        }
        if (session.getInputNames().size() != 1) {
            throw new IllegalStateException("The crop model must have exactly one input tensor.");
        }
        inputName = session.getInputNames().iterator().next();
        JsonNode meta = new ObjectMapper().readTree(Files.readString(Path.of("models/crop_yield_model_metadata.json")));
        List<String> featureNames = new ArrayList<>();
        meta.get("feature_names").elements().forEachRemaining(n -> featureNames.add(n.asText()));
        if (featureNames.isEmpty() || meta.path("input_width").asInt(-1) != featureNames.size()) {
            throw new IllegalStateException("Crop model feature metadata does not match its input width.");
        }
        inputWidth = featureNames.size();

        Map<String, String> categoricalPrefixes = Map.of(
                "State", "categories__State_",
                "District", "categories__District_",
                "Crop", "categories__Crop_",
                "Season", "categories__Season_");
        Map<String, Map<String, Integer>> featureIndices = new HashMap<>();
        categoricalPrefixes.keySet().forEach(name -> featureIndices.put(name, new HashMap<>()));
        int yearIndex = -1;
        int areaIndex = -1;
        for (int i = 0; i < featureNames.size(); i++) {
            String name = featureNames.get(i);
            if (name.equals("numbers__Year")) {
                yearIndex = i;
            } else if (name.equals("numbers__Area")) {
                areaIndex = i;
            } else {
                for (Map.Entry<String, String> entry : categoricalPrefixes.entrySet()) {
                    if (name.startsWith(entry.getValue())) {
                        featureIndices.get(entry.getKey()).put(name.substring(entry.getValue().length()), i);
                        break;
                    }
                }
            }
        }
        if (yearIndex < 0 || areaIndex < 0
                || featureIndices.values().stream().anyMatch(indices -> indices.isEmpty())) {
            throw new IllegalStateException("Crop model metadata is missing one or more expected features.");
        }
        categoricalFeatureIndices = new HashMap<>();
        featureIndices.forEach((name, indices) -> categoricalFeatureIndices.put(name, Map.copyOf(indices)));
        yearFeatureIndex = yearIndex;
        areaFeatureIndex = areaIndex;

        categorical = new HashMap<>();
        JsonNode categories = meta.get("categorical");
        categories.fieldNames().forEachRemaining(name -> {
            Set<String> values = new HashSet<>();
            categories.get(name).forEach(v -> values.add(v.asText()));
            categorical.put(name, values);
        });

        try (OnnxTensor tensor = OnnxTensor.createTensor(environment, new float[1][featureNames.size()]);
             OrtSession.Result ignored = session.run(Collections.singletonMap(inputName, tensor))) {
            // Initialize the runtime before the first user request.
        }
    }

    public boolean supportsInputs(String state, String district, String crop, String season) {
        return supports("State", state)
                && supports("District", district)
                && supports("Crop", crop)
                && supports("Season", season);
    }

    private boolean supports(String feature, String value) {
        return categorical.getOrDefault(feature, Set.of()).contains(value);
    }

    public Prediction predict(String state, String district, int year, String crop, String season, double area) throws OrtException {
        float[][] input = new float[1][inputWidth];
        setCategory(input, "State", state);
        setCategory(input, "District", district);
        setCategory(input, "Crop", crop);
        setCategory(input, "Season", season);
        input[0][yearFeatureIndex] = year;
        input[0][areaFeatureIndex] = (float) area;
        try (OnnxTensor tensor = OnnxTensor.createTensor(environment, input);
             OrtSession.Result result = session.run(Collections.singletonMap(inputName, tensor))) {
            Object value = result.get(0).getValue();
            float logPrediction;
            if (value instanceof float[]) logPrediction = ((float[]) value)[0];
            else if (value instanceof float[][]) logPrediction = ((float[][]) value)[0][0];
            else logPrediction = Float.parseFloat(value.toString());
            double prediction = Math.max(0.0, Math.expm1(logPrediction));
            double estimatedProduction = prediction * area;
            if (!Double.isFinite(prediction) || !Double.isFinite(estimatedProduction)) {
                throw new IllegalStateException("The crop model returned a non-finite result.");
            }
            return new Prediction(prediction, Math.max(0.0, estimatedProduction));
        }
    }

    private void setCategory(float[][] input, String feature, String value) {
        Integer index = categoricalFeatureIndices.get(feature).get(value);
        if (index == null) {
            throw new IllegalArgumentException("Unsupported " + feature + " value: " + value);
        }
        input[0][index] = 1;
    }

    @PreDestroy
    public void close() throws OrtException {
        session.close();
    }

    public record Prediction(double prediction, double estimatedProduction) {}
}
