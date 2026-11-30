import json
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

# Configure CPU-friendly TensorFlow defaults before importing TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

from src.disease_guide import get_disease_info
from src.preprocessing import preprocess_leaf_image

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "disease_weighted" / "plantdoc_mobilenetv2.keras"
CLASS_PATH = BASE_DIR / "models" / "disease_weighted" / "class_names.json"

IMAGE_SIZE = (224, 224)

_LOAD_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def load_class_names():
    """Load and validate disease class names matching model output order."""
    if not CLASS_PATH.exists():
        raise FileNotFoundError(f"Class names file not found: {CLASS_PATH}")

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        names = json.load(file)

    if not isinstance(names, list) or len(names) < 2:
        raise ValueError("class_names.json must contain a list of class names.")

    return names


@lru_cache(maxsize=1)
def _load_keras_model():
    """Load and cache the trained MobileNetV2 disease classification model on CPU."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Disease model file not found: {MODEL_PATH}")

    import tensorflow as tf

    # Keep TensorFlow thread usage modest for memory-constrained CPU hosts (e.g. Render)
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    logger.info("Loading disease MobileNetV2 model from %s", MODEL_PATH)
    loaded_model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    class_names = load_class_names()
    output_dim = loaded_model.output_shape[-1]
    if output_dim != len(class_names):
        raise ValueError(
            f"Model output dimension ({output_dim}) does not match "
            f"class_names.json length ({len(class_names)})."
        )

    return loaded_model


def load_disease_assets():
    """Thread-safe lazy loader returning (model, class_names)."""
    with _LOAD_LOCK:
        model = _load_keras_model()
        class_names = load_class_names()
        return model, class_names


def predict_disease(image_file):
    """
    Classify a leaf image into one of the 27 PlantDoc categories.
    Returns a structured dictionary with success flag, top 3 predictions,
    disease guide details, warning, and error_type on failure.
    """
    try:
        image_array = preprocess_leaf_image(image_file, target_size=IMAGE_SIZE)
        model, class_names = load_disease_assets()

        predictions = model.predict(image_array, verbose=0)[0]
        top_indices = np.argsort(predictions)[::-1][:3]

        results = [
            {
                "disease": class_names[int(index)],
                "confidence": round(float(predictions[index]) * 100, 2),
            }
            for index in top_indices
        ]

        disease_info = get_disease_info(results[0]["disease"])

        return {
            "success": True,
            "prediction": results[0]["disease"],
            "confidence": results[0]["confidence"],
            "top_predictions": results,
            "disease_info": disease_info,
            "warning": (
                "Experimental AI screening only. This MobileNetV2 model recognizes "
                "27 PlantDoc leaf categories (~50.81% test accuracy). Always confirm "
                "with a qualified agricultural expert before applying treatments."
            ),
        }

    except ValueError as error:
        logger.warning("Invalid disease image input: %s", error)
        return {
            "success": False,
            "error_type": "validation_error",
            "error": str(error),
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
