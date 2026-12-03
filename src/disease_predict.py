import json
import logging
import os
import threading
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Optional

# Configure CPU-friendly TensorFlow defaults if TF fallback is ever triggered
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from PIL import Image

from src.disease_guide import (
    SUPPORTED_PLANTS,
    get_disease_info,
    get_plant_only_info,
    get_uncertain_disease_info,
    get_unsupported_plant_info,
    validate_disease_guide,
)
from src.plant_catalog import PLANT_BY_NAME_LOWER, resolve_plant_species
from src.preprocessing import preprocess_leaf_image

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

TFLITE_MODEL_PATH = BASE_DIR / "models" / "disease_weighted" / "plantdoc_mobilenetv2.tflite"
KERAS_MODEL_PATH = BASE_DIR / "models" / "disease_weighted" / "plantdoc_mobilenetv2.keras"
MODEL_PATH = KERAS_MODEL_PATH
CLASS_PATH = BASE_DIR / "models" / "disease_weighted" / "class_names.json"

IMAGE_SIZE = (224, 224)

# Required diagnostic outcome messages (Cases B, C, D)
CASE_B_DISEASE_UNCERTAIN_MSG = (
    "Plant identified successfully, but the disease could not be determined confidently. "
    "Please upload a clearer image."
)
CASE_C_UNSUPPORTED_PLANT_MSG = (
    "Unable to confidently verify a supported crop in this photo. "
    "It may belong to an unsupported plant outside the 13 trained crops, or require manual crop selection below."
)
CASE_D_INVALID_OR_UNRELATED_MSG = (
    "Unable to identify an agricultural leaf in this image. "
    "Please upload a clear plant leaf photograph."
)
CASE_D_BLURRY_MSG = (
    "Uploaded image appears too blurry for reliable plant and disease analysis. "
    "Please upload a sharp, focused leaf photograph."
)

# Minimum Laplacian variance on 224x224 grayscale to reject severely blurred frames
MIN_SHARPNESS_LAPLACIAN_VAR = 12.0

# Weighted 3-view TTA [full, horizontal_flip, center_80_crop]
_MULTIVIEW_WEIGHTS = np.array([0.45, 0.35, 0.20], dtype=np.float32)

# Calibrated Stage-1 (13-species) & Stage-2 (27-class) thresholds
MIN_PLANT_CONFIDENCE = 0.55
MIN_PLANT_MARGIN = 0.18

MIN_DISEASE_CONFIDENCE = 0.42
MIN_DISEASE_MARGIN = 0.10
MAX_NORMALIZED_ENTROPY = 0.65
MIN_VIEW_DISAGREE_CONFIDENCE = 0.60

_LOAD_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()


class _DiseaseModelRunner:
    """Thread-safe inference wrapper supporting LiteRT/TFLite and Keras backends."""

    def __init__(self, backend_name: str, input_shape, output_shape, infer_fn):
        self.backend_name = backend_name
        self.input_shape = tuple(input_shape)
        self.output_shape = tuple(output_shape)
        self._infer_fn = infer_fn

    def predict_probs(self, batch_array: np.ndarray) -> np.ndarray:
        with _INFER_LOCK:
            return self._infer_fn(batch_array)


@lru_cache(maxsize=1)
def load_class_names():
    """Load and validate disease class names matching model output order and guide."""
    if not CLASS_PATH.exists():
        raise FileNotFoundError(f"Class names file not found: {CLASS_PATH}")

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        names = json.load(file)

    if not isinstance(names, list) or len(names) < 2:
        raise ValueError("class_names.json must contain a list of class names.")

    audit = validate_disease_guide(names)
    if not audit["valid"]:
        logger.warning("Disease guide validation detected gaps: %s", audit)

    return names


def _build_tflite_runner(interpreter, backend_name: str, class_count: int) -> _DiseaseModelRunner:
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    input_index = input_details["index"]
    output_index = output_details["index"]
    in_shape = tuple(int(dim) for dim in input_details["shape"])
    out_shape = tuple(int(dim) for dim in output_details["shape"])

    if out_shape[-1] != class_count:
        raise ValueError(
            f"Model output dimension ({out_shape[-1]}) does not match "
            f"class_names.json length ({class_count})."
        )

    def _infer(batch_array: np.ndarray) -> np.ndarray:
        batch_f32 = np.ascontiguousarray(batch_array, dtype=np.float32)
        outputs = []
        for idx in range(batch_f32.shape[0]):
            interpreter.set_tensor(input_index, batch_f32[idx : idx + 1])
            interpreter.invoke()
            outputs.append(interpreter.get_tensor(output_index)[0].copy())
        return np.asarray(outputs, dtype=np.float32)

    return _DiseaseModelRunner(
        backend_name=backend_name,
        input_shape=(None, *in_shape[1:]),
        output_shape=(None, out_shape[-1]),
        infer_fn=_infer,
    )


@lru_cache(maxsize=1)
def _load_disease_runner() -> _DiseaseModelRunner:
    """Load and cache the disease model using low-memory LiteRT/TFLite when available."""
    class_names = load_class_names()
    num_threads = int(os.environ.get("TF_NUM_INTRAOP_THREADS", "2"))

    if TFLITE_MODEL_PATH.exists():
        try:
            from ai_edge_litert.interpreter import Interpreter

            logger.info("Loading disease TFLite model with ai_edge_litert from %s", TFLITE_MODEL_PATH)
            interpreter = Interpreter(model_path=str(TFLITE_MODEL_PATH), num_threads=num_threads)
            return _build_tflite_runner(interpreter, "ai_edge_litert", len(class_names))
        except ImportError:
            logger.info("ai_edge_litert not installed; checking TensorFlow Lite fallback.")

        try:
            import tensorflow as tf

            logger.info("Loading disease TFLite model with tf.lite.Interpreter from %s", TFLITE_MODEL_PATH)
            interpreter = tf.lite.Interpreter(
                model_path=str(TFLITE_MODEL_PATH),
                num_threads=num_threads,
            )
            return _build_tflite_runner(interpreter, "tf_lite", len(class_names))
        except ImportError:
            pass

    if not KERAS_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Disease model file not found: {TFLITE_MODEL_PATH} or {KERAS_MODEL_PATH}"
        )

    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    logger.info("Loading disease MobileNetV2 Keras model from %s", KERAS_MODEL_PATH)
    loaded_model = tf.keras.models.load_model(KERAS_MODEL_PATH, compile=False)

    output_dim = loaded_model.output_shape[-1]
    if output_dim != len(class_names):
        raise ValueError(
            f"Model output dimension ({output_dim}) does not match "
            f"class_names.json length ({len(class_names)})."
        )

    def _infer_keras(batch_array: np.ndarray) -> np.ndarray:
        return loaded_model(batch_array, training=False).numpy()

    return _DiseaseModelRunner(
        backend_name="tf_keras",
        input_shape=loaded_model.input_shape,
        output_shape=loaded_model.output_shape,
        infer_fn=_infer_keras,
    )


def load_disease_assets():
    """Thread-safe lazy loader returning (model_runner, class_names)."""
    with _LOAD_LOCK:
        model = _load_disease_runner()
        class_names = load_class_names()
        return model, class_names


def _compute_foliage_metrics(image_array: np.ndarray) -> dict:
    """Measure exposure, spatial structure, sharpness, and organic leaf colour presence."""
    img = image_array[0]
    r = img[:, :, 0]
    g = img[:, :, 1]
    b = img[:, :, 2]

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gray_std = float(np.std(gray))
    gray_mean = float(np.mean(gray))

    left = gray[:, :-1].ravel()
    right = gray[:, 1:].ravel()
    top = gray[:-1, :].ravel()
    bottom = gray[1:, :].ravel()

    corr_x = (
        float(np.corrcoef(left.astype(np.float64), right.astype(np.float64))[0, 1])
        if np.std(left) > 1e-3 and np.std(right) > 1e-3
        else 0.0
    )
    corr_y = (
        float(np.corrcoef(top.astype(np.float64), bottom.astype(np.float64))[0, 1])
        if np.std(top) > 1e-3 and np.std(bottom) > 1e-3
        else 0.0
    )

    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1.0), 0.0)

    pure_green = float(np.mean((g > r * 1.02) & (g > b * 1.06) & (sat > 0.10) & (mx > 25)))
    yellow_olive = float(
        np.mean((g > b * 1.15) & (r >= g * 0.85) & (r <= g * 1.15) & (sat > 0.15) & (mx > 35))
    )
    vivid_blue = float(np.mean((b > r + 30.0) & (b > g + 20.0)))

    laplacian = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness_var = float(np.var(laplacian))

    return {
        "gray_std": gray_std,
        "gray_mean": gray_mean,
        "corr_x": corr_x,
        "corr_y": corr_y,
        "pure_green": pure_green,
        "yellow_olive": yellow_olive,
        "vivid_blue": vivid_blue,
        "sharpness_var": sharpness_var,
    }


def _assess_image_suitability(image_array: np.ndarray):
    """
    Screen out blank images, extreme exposure, blur, synthetic noise, or non-leaf photos.
    Returns (is_leaf_candidate, reason, metrics).
    """
    m = _compute_foliage_metrics(image_array)

    if m["gray_std"] < 8.0:
        return False, "uniform_or_blank_image", m

    if m["gray_mean"] < 10.0 or m["gray_mean"] > 248.0:
        return False, "extreme_exposure", m

    if not np.isfinite(m["corr_x"]) or not np.isfinite(m["corr_y"]) or min(m["corr_x"], m["corr_y"]) < 0.35:
        return False, "unstructured_noise_image", m

    if m["sharpness_var"] < MIN_SHARPNESS_LAPLACIAN_VAR:
        return False, "blurry_image", m

    if m["vivid_blue"] > 0.65:
        return False, "non_foliage_color_profile", m

    if m["pure_green"] < 0.035 and m["yellow_olive"] < 0.15:
        return False, "insufficient_foliage_features", m

    return True, "ok", m


def _build_multiview_batch(image_array: np.ndarray) -> np.ndarray:
    """
    Build a 3-view batch [full, horizontal_flip, center_80_crop] for better
    real-world generalization across backgrounds, framing, and orientation.
    """
    h, w = image_array.shape[1], image_array.shape[2]
    y0, y1 = int(h * 0.10), int(h * 0.90)
    x0, x1 = int(w * 0.10), int(w * 0.90)
    center_crop_u8 = np.clip(image_array[0, y0:y1, x0:x1, :], 0, 255).astype(np.uint8)
    center_resized = np.asarray(
        Image.fromarray(center_crop_u8, mode="RGB").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    center_view = np.expand_dims(center_resized, axis=0)
    flipped_view = np.ascontiguousarray(image_array[:, :, ::-1, :])
    return np.concatenate([image_array, flipped_view, center_view], axis=0)


def _aggregate_plant_probabilities(class_names, probs: np.ndarray) -> list:
    """Aggregate 27-class probabilities into per-plant species probability scores."""
    plant_totals = defaultdict(float)
    for idx, cls_name in enumerate(class_names):
        plant_name = get_disease_info(cls_name)["plant_name"]
        plant_totals[plant_name] += float(probs[idx])
    return sorted(plant_totals.items(), key=lambda item: item[1], reverse=True)


def _format_diagnosis_response(
    *,
    result_case: str,
    identified: bool,
    plant_identified: bool,
    uncertain: bool,
    diagnosis_status: str,
    message: str,
    prediction: str,
    confidence: float,
    plant_confidence: float,
    guide: dict,
    warning: str,
    allow_manual_fallback: bool = False,
    rejection_reason: str = "",
) -> dict:
    """Build a strictly non-null, schema-complete diagnosis payload."""
    plant_name = str(guide.get("plant_name") or "Not identified").strip()
    disease_name = str(guide.get("common_disease_name") or "Inconclusive").strip()
    scientific_name = str(guide.get("scientific_name") or "Not applicable").strip()

    payload = {
        "success": True,
        "result_case": result_case,
        "identified": bool(identified),
        "plant_identified": bool(plant_identified),
        "uncertain": bool(uncertain),
        "allow_manual_fallback": bool(allow_manual_fallback),
        "diagnosis_status": str(diagnosis_status or "Inconclusive").strip(),
        "message": str(message or CASE_D_INVALID_OR_UNRELATED_MSG).strip(),
        "prediction": str(prediction or guide.get("canonical_id") or "inconclusive").strip(),
        "plant_name": plant_name,
        "disease_name": disease_name,
        "scientific_name": scientific_name,
        "confidence": round(max(0.0, min(100.0, float(confidence))), 2),
        "plant_confidence": round(max(0.0, min(100.0, float(plant_confidence))), 2),
        "affected_leaf_area": "Not measured.",
        "affected_percentage": "Not measured.",
        "symptoms": list(guide["symptoms"]),
        "possible_causes": str(guide["possible_causes"]),
        "favorable_conditions": str(guide["favorable_conditions"]),
        "recommended_treatment": list(guide["recommended_treatment"]),
        "prevention_methods": list(guide["prevention_methods"]),
        "recovery_recommendations": list(guide["recovery_recommendations"]),
        "references": list(guide["references"]),
        "supported_plants": list(SUPPORTED_PLANTS),
        "disease_info": guide,
        "warning": str(warning).strip(),
    }
    if rejection_reason:
        payload["rejection_reason"] = str(rejection_reason)
    return payload


def predict_disease(image_file, selected_plant: Optional[str] = None):
    """
    Automatic two-stage plant & disease diagnosis pipeline across the 13 supported crops:
      Stage 1: Validate leaf suitability and automatically identify plant species
               (or accept an explicit 13-crop manual fallback when automatic ID is uncertain).
      Stage 2: Route to that plant's validated classes to diagnose disease or healthy leaf.
    """
    try:
        manual_species_entry = None
        if selected_plant is not None and str(selected_plant).strip():
            manual_species_entry = resolve_plant_species(selected_plant)
            if manual_species_entry is None:
                raise ValueError(
                    "Invalid plant species selected. Only the 13 supported crops can be analyzed."
                )

        image_array = preprocess_leaf_image(image_file, target_size=IMAGE_SIZE)

        is_suitable, suitability_reason, metrics = _assess_image_suitability(image_array)
        if not is_suitable:
            logger.info("Case D rejected unsuitable image before inference: %s", suitability_reason)
            guide = get_uncertain_disease_info()
            is_blurry = suitability_reason == "blurry_image"
            return _format_diagnosis_response(
                result_case="case_d_invalid_or_unrelated",
                identified=False,
                plant_identified=False,
                uncertain=True,
                allow_manual_fallback=False,
                diagnosis_status="Blurry image" if is_blurry else "Invalid or unrelated image",
                message=CASE_D_BLURRY_MSG if is_blurry else CASE_D_INVALID_OR_UNRELATED_MSG,
                prediction="blurry_image" if is_blurry else "invalid_or_non_leaf",
                confidence=0.0,
                plant_confidence=0.0,
                guide=guide,
                warning=(
                    "The photograph is out of focus or motion-blurred. Please capture a sharp close-up leaf photo."
                    if is_blurry
                    else "The uploaded file does not appear to contain a clear agricultural plant leaf."
                ),
                rejection_reason=suitability_reason,
            )

        model, class_names = load_disease_assets()

        batch = _build_multiview_batch(image_array)
        batch_probs = model.predict_probs(batch)

        if batch_probs.shape != (3, len(class_names)) or not np.all(np.isfinite(batch_probs)):
            raise RuntimeError("Model returned invalid probability outputs.")

        probs = np.average(batch_probs, axis=0, weights=_MULTIVIEW_WEIGHTS)

        top_class_indices = np.argsort(probs)[::-1][:5]
        logger.info(
            "Disease model top probabilities: %s",
            ", ".join(
                f"{class_names[idx]}={float(probs[idx]):.1%}"
                for idx in top_class_indices
            ),
        )

        plant_ranked = _aggregate_plant_probabilities(class_names, probs)
        plant_prob_map = dict(plant_ranked)
        top_plant, top_plant_prob = plant_ranked[0]
        second_plant_prob = plant_ranked[1][1] if len(plant_ranked) > 1 else 0.0
        plant_margin = top_plant_prob - second_plant_prob

        view_top_plants = [
            _aggregate_plant_probabilities(class_names, batch_probs[i])[0][0]
            for i in range(batch_probs.shape[0])
        ]
        plant_view_votes = view_top_plants.count(top_plant)

        # Reject non-leaf scenes with near-zero green pixels when no species is strongly matched
        if metrics["pure_green"] < 0.035 and top_plant_prob < 0.58:
            logger.info(
                "Case D rejected low-green non-leaf scene: pg=%.3f, top_plant=%s (%.1f%%)",
                metrics["pure_green"],
                top_plant,
                top_plant_prob * 100.0,
            )
            guide = get_uncertain_disease_info()
            return _format_diagnosis_response(
                result_case="case_d_invalid_or_unrelated",
                identified=False,
                plant_identified=False,
                uncertain=True,
                allow_manual_fallback=False,
                diagnosis_status="Invalid or unrelated image",
                message=CASE_D_INVALID_OR_UNRELATED_MSG,
                prediction="invalid_or_non_leaf",
                confidence=0.0,
                plant_confidence=0.0,
                guide=guide,
                warning="Insufficient foliage characteristics detected. Upload a clear close-up photograph of a plant leaf.",
                rejection_reason="low_foliage_and_low_species_score",
            )

        # Determine Stage-1 target crop (automatic or manual 13-crop fallback when uncertain)
        if manual_species_entry is not None:
            target_plant = manual_species_entry["name"]
            target_plant_prob = plant_prob_map.get(target_plant, 0.0)
            # Guard against extreme cross-crop misuse when manual fallback is used
            if (
                top_plant != target_plant
                and top_plant_prob >= 0.68
                and (top_plant_prob - target_plant_prob) >= 0.40
                and plant_view_votes == 3
            ):
                guide = get_unsupported_plant_info()
                return _format_diagnosis_response(
                    result_case="case_c_unsupported_plant",
                    identified=False,
                    plant_identified=False,
                    uncertain=True,
                    allow_manual_fallback=True,
                    diagnosis_status="Crop mismatch",
                    message=(
                        f"Uploaded image appears much closer to {top_plant} ({top_plant_prob * 100:.1f}%) "
                        f"than {target_plant}. Please verify the crop or upload a clearer {target_plant} leaf."
                    ),
                    prediction="crop_mismatch",
                    confidence=top_plant_prob * 100.0,
                    plant_confidence=target_plant_prob * 100.0,
                    guide=guide,
                    warning="Manual crop selection did not align with strong visual species features.",
                    rejection_reason="manual_crop_strong_mismatch",
                )
        else:
            plant_passes = (
                top_plant_prob >= MIN_PLANT_CONFIDENCE
                and plant_margin >= MIN_PLANT_MARGIN
                and plant_view_votes >= 2
            )

            if not plant_passes:
                logger.info(
                    "Case C uncertain/unsupported plant: top_plant=%s (%.1f%%), margin=%.3f, votes=%d/3",
                    top_plant,
                    top_plant_prob * 100.0,
                    plant_margin,
                    plant_view_votes,
                )
                guide = get_unsupported_plant_info()
                return _format_diagnosis_response(
                    result_case="case_c_unsupported_plant",
                    identified=False,
                    plant_identified=False,
                    uncertain=True,
                    allow_manual_fallback=True,
                    diagnosis_status="Plant uncertain / Unsupported crop",
                    message=CASE_C_UNSUPPORTED_PLANT_MSG,
                    prediction="unsupported_or_uncertain_plant",
                    confidence=top_plant_prob * 100.0,
                    plant_confidence=top_plant_prob * 100.0,
                    guide=guide,
                    warning=(
                        "If your leaf belongs to one of the 13 supported crops, select it below to run crop-specific screening."
                    ),
                    rejection_reason="unsupported_or_low_species_confidence",
                )

            target_plant = top_plant
            target_plant_prob = top_plant_prob

        # Stage 2: Route ONLY to the identified/selected supported plant's validated classes
        species_entry = PLANT_BY_NAME_LOWER[target_plant.lower()]
        species_indices = [
            idx
            for idx, cls_name in enumerate(class_names)
            if cls_name in species_entry["validated_all_categories"]
        ]
        disease_indices = [
            idx
            for idx, cls_name in enumerate(class_names)
            if cls_name in species_entry["validated_disease_categories"]
        ]

        # General/healthy-only crops have no disease-specific model categories.
        # Return an honest plant-only result instead of relabeling them as a disease.
        if not disease_indices:
            guide = get_plant_only_info(target_plant)
            effective_conf = float(top_plant_prob * 100.0)
            return _format_diagnosis_response(
                result_case="case_b_plant_identified_disease_uncertain",
                identified=False,
                plant_identified=True,
                uncertain=True,
                allow_manual_fallback=False,
                diagnosis_status="Plant identified; disease-specific screening unavailable",
                message=(
                    f"{target_plant} was identified, but this model has no disease-specific "
                    f"classes for {target_plant}."
                ),
                prediction=guide["canonical_id"],
                confidence=effective_conf,
                plant_confidence=target_plant_prob * 100.0,
                guide=guide,
                warning=(
                    f"{target_plant} has no validated disease categories in the trained 27-class model. "
                    "Use a clear field inspection or consult an agricultural expert."
                ),
                rejection_reason="no_disease_categories_for_supported_crop",
            )

        best_cls_idx = max(species_indices, key=lambda idx: float(probs[idx]))
        best_prob = float(probs[best_cls_idx])
        within_species_prob = best_prob / max(target_plant_prob, 1e-6)

        other_probs = [float(probs[i]) for i in range(len(class_names)) if i != best_cls_idx]
        second_prob = max(other_probs) if other_probs else 0.0
        margin = best_prob - second_prob

        norm_entropy = float(
            -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / np.log(len(class_names))
        )
        view_cls_votes = sum(
            1
            for i in range(batch_probs.shape[0])
            if max(species_indices, key=lambda idx: float(batch_probs[i, idx])) == best_cls_idx
        )

        # When user selected one of the 13 crops via manual fallback, evaluate within-species confidence too
        if manual_species_entry is not None:
            disease_passes = (
                (best_prob >= 0.25 or within_species_prob >= 0.55)
                and (len(species_indices) == 1 or within_species_prob >= 0.48)
                and (view_cls_votes >= 2 or best_prob >= 0.50)
            )
            effective_conf = within_species_prob * 100.0 if best_prob < 0.40 else best_prob * 100.0
        else:
            disease_reasons = []
            if best_prob < MIN_DISEASE_CONFIDENCE:
                disease_reasons.append("low_disease_confidence")
            if margin < MIN_DISEASE_MARGIN and len(species_indices) > 1:
                disease_reasons.append("low_disease_margin")
            if norm_entropy > MAX_NORMALIZED_ENTROPY:
                disease_reasons.append("high_entropy")
            if view_cls_votes < 2 and best_prob < MIN_VIEW_DISAGREE_CONFIDENCE:
                disease_reasons.append("multiview_disagreement")
            disease_passes = len(disease_reasons) == 0
            effective_conf = best_prob * 100.0

        # Case B: Plant identified, disease uncertain
        if not disease_passes:
            guide = get_plant_only_info(target_plant)
            return _format_diagnosis_response(
                result_case="case_b_plant_identified_disease_uncertain",
                identified=False,
                plant_identified=True,
                uncertain=True,
                allow_manual_fallback=False,
                diagnosis_status="Plant identified; disease uncertain",
                message=CASE_B_DISEASE_UNCERTAIN_MSG,
                prediction=guide["canonical_id"],
                confidence=effective_conf,
                plant_confidence=target_plant_prob * 100.0,
                guide=guide,
                warning=(
                    f"Crop identified as {target_plant}, but disease certainty was insufficient for a confirmed diagnosis."
                ),
                rejection_reason="disease_confidence_insufficient",
            )

        # Case A: Reliable plant + disease / healthy prediction
        predicted_class = class_names[best_cls_idx]
        guide = get_disease_info(predicted_class)
        status = "Healthy Leaf" if guide["is_healthy_category"] else "Disease Detected"

        return _format_diagnosis_response(
            result_case="case_a_reliable_prediction",
            identified=True,
            plant_identified=True,
            uncertain=False,
            allow_manual_fallback=False,
            diagnosis_status=status,
            message="Plant species and foliar condition screened successfully.",
            prediction=predicted_class,
            confidence=effective_conf,
            plant_confidence=target_plant_prob * 100.0,
            guide=guide,
            warning=(
                "AI screening aid only: trained on 27 PlantDoc categories across 13 crops "
                "(~50.81% benchmark disease accuracy, 71.95% species accuracy on 246 test images). "
                "Confirm with a qualified agricultural expert before applying treatments."
            ),
        )

    except ValueError as error:
        logger.warning("Invalid disease image input: %s", error)
        return {
            "success": False,
            "error_type": "validation_error",
            "error": str(error) or "Invalid image file provided.",
        }

    except FileNotFoundError as error:
        logger.error("Disease model asset missing: %s", error)
        return {
            "success": False,
            "error_type": "model_error",
            "error": "Disease detection model files are missing on the server.",
        }

    except MemoryError:
        logger.exception("Out of memory during disease prediction")
        return {
            "success": False,
            "error_type": "memory_error",
            "error": "Server memory limit reached while processing image. Try a smaller image.",
        }

    except TimeoutError:
        logger.exception("Timeout during disease prediction")
        return {
            "success": False,
            "error_type": "timeout_error",
            "error": "Image analysis timed out. Please try again.",
        }

    except Exception as error:
        logger.exception("Unexpected error during disease prediction")
        return {
            "success": False,
            "error_type": "prediction_error",
            "error": f"Unable to analyze image: {error}",
        }
