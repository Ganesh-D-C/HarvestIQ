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
    private final List<String> featureNames;
    private final Map<String, Set<String>> categorical;

    public PredictService() throws Exception {
        environment = OrtEnvironment.getEnvironment();
        Path model = Path.of("models/crop_yield_model_kaggle.onnx");
        session = environment.createSession(model.toAbsolutePath().toString(), new OrtSession.SessionOptions());
        if (session.getInputNames().size() != 1) {
            throw new IllegalStateException("The crop model must have exactly one input tensor.");
        }
        inputName = session.getInputNames().iterator().next();
        JsonNode meta = new ObjectMapper().readTree(Files.readString(Path.of("models/crop_yield_model_metadata.json")));
        featureNames = new ArrayList<>();
        meta.get("feature_names").elements().forEachRemaining(n -> featureNames.add(n.asText()));
        if (featureNames.isEmpty() || meta.path("input_width").asInt(-1) != featureNames.size()) {
            throw new IllegalStateException("Crop model feature metadata does not match its input width.");
        }
        categorical = new HashMap<>();
        JsonNode categories = meta.get("categorical");
        categories.fieldNames().forEachRemaining(name -> {
            Set<String> values = new HashSet<>();
            categories.get(name).forEach(v -> values.add(v.asText()));
            categorical.put(name, values);
        });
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
        float[][] input = new float[1][featureNames.size()];
        for (int i = 0; i < featureNames.size(); i++) {
            String name = featureNames.get(i);
            if (name.startsWith("categories__State_") && name.substring("categories__State_".length()).equals(state)) input[0][i] = 1;
            else if (name.startsWith("categories__District_") && name.substring("categories__District_".length()).equals(district)) input[0][i] = 1;
            else if (name.startsWith("categories__Crop_") && name.substring("categories__Crop_".length()).equals(crop)) input[0][i] = 1;
            else if (name.startsWith("categories__Season_") && name.substring("categories__Season_".length()).equals(season)) input[0][i] = 1;
            else if (name.equals("numbers__Year")) input[0][i] = year;
            else if (name.equals("numbers__Area")) input[0][i] = (float) area;
        }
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

    @PreDestroy
    public void close() throws OrtException {
        session.close();
    }

    public record Prediction(double prediction, double estimatedProduction) {}
}
