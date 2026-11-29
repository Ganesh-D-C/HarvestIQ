import numpy as np
import pandas as pd
import shap


def explain_prediction(model, input_data):
    """
    Explain one crop-yield prediction using SHAP.
    """

    preprocessor = model.named_steps["preprocessor"]
    xgb_model = model.named_steps["regressor"]

    transformed_input = preprocessor.transform(input_data)

    explainer = shap.TreeExplainer(xgb_model)

    shap_values = explainer.shap_values(transformed_input)

    contributions = np.asarray(shap_values)[0]

    feature_names = preprocessor.get_feature_names_out()

    original_features = {
        "State": 0.0,
        "District": 0.0,
        "Year": 0.0,
        "Crop": 0.0,
        "Season": 0.0,
        "Area": 0.0
    }

    for name, value in zip(feature_names, contributions):
        if name.startswith("categories__State_"):
            original_features["State"] += float(value)

        elif name.startswith("categories__District_"):
            original_features["District"] += float(value)

        elif name.startswith("categories__Crop_"):
            original_features["Crop"] += float(value)

        elif name.startswith("categories__Season_"):
            original_features["Season"] += float(value)

        elif name == "numbers__Year":
            original_features["Year"] += float(value)

        elif name == "numbers__Area":
            original_features["Area"] += float(value)

    baseline_log = float(explainer.expected_value)

    baseline = max(0.0, float(np.expm1(baseline_log)))

    explanations = []

    for feature, impact in original_features.items():
        explanations.append({
            "feature": feature,
            "impact": round(impact, 6)
        })

    explanations.sort(
        key=lambda item: abs(item["impact"]),
        reverse=True
    )

    return {
        "baseline": round(baseline, 4),
        "explanations": explanations
    }
