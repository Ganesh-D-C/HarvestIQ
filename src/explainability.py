import logging
from functools import lru_cache

import numpy as np

try:
    import shap
except ImportError:
    shap = None

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_tree_explainer(xgb_model_id_unused, xgb_model):
    """Cache the SHAP TreeExplainer to avoid recreating it per request."""
    logger.info("Initializing SHAP TreeExplainer")
    return shap.TreeExplainer(xgb_model)


def explain_prediction(model, input_data):
    """
    Explain one crop-yield prediction using SHAP TreeExplainer.
    Returns baseline yield, per-feature log-scale SHAP contributions,
    and a plain-language interpretation summary.
    """
    preprocessor = model.named_steps["preprocessor"]

    if shap is None:
        baseline = 0.0
        explanations = [
            {
                "feature": feature,
                "impact": 0.0,
                "direction": "neutral",
            }
            for feature in ("State", "District", "Year", "Crop", "Season", "Area")
        ]
        return {
            "baseline": baseline,
            "explanations": explanations,
            "summary": "SHAP explanation is unavailable in this runtime. The crop yield prediction remains valid.",
        }

    xgb_model = model.named_steps["regressor"]

    transformed_input = preprocessor.transform(input_data)

    explainer = _get_tree_explainer(id(xgb_model), xgb_model)
    shap_values = explainer.shap_values(transformed_input)

    contributions = np.asarray(shap_values)[0]
    feature_names = preprocessor.get_feature_names_out()

    original_features = {
        "State": 0.0,
        "District": 0.0,
        "Year": 0.0,
        "Crop": 0.0,
        "Season": 0.0,
        "Area": 0.0,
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

    expected = explainer.expected_value
    if isinstance(expected, (list, tuple, np.ndarray)):
        expected = np.asarray(expected).ravel()[0]
    baseline_log = float(expected)
    baseline = max(0.0, float(np.expm1(baseline_log)))

    explanations = [
        {
            "feature": feature,
            "impact": round(impact, 6),
            "direction": "positive" if impact >= 0 else "negative",
        }
        for feature, impact in original_features.items()
    ]

    explanations.sort(key=lambda item: abs(item["impact"]), reverse=True)

    top_positive = [e for e in explanations if e["impact"] > 0]
    top_negative = [e for e in explanations if e["impact"] < 0]

    summary_parts = []
    if top_positive:
        summary_parts.append(
            f"Top positive driver: {top_positive[0]['feature']} (+{top_positive[0]['impact']:.4f} log-scale)."
        )
    if top_negative:
        summary_parts.append(
            f"Top downward driver: {top_negative[0]['feature']} ({top_negative[0]['impact']:.4f} log-scale)."
        )

    return {
        "baseline": round(baseline, 4),
        "explanations": explanations,
        "summary": " ".join(summary_parts) if summary_parts else "Balanced feature contributions around baseline.",
    }
