import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "disease_clean" / "plantdoc_mobilenetv2.keras"
CLASS_PATH = BASE_DIR / "models" / "disease_clean" / "class_names.json"

IMAGE_SIZE = (224, 224)

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r", encoding="utf-8") as file:
    CLASS_NAMES = json.load(file)


def predict_disease(image_file):
    try:
        with Image.open(image_file) as original:
            image = ImageOps.exif_transpose(original)
            image = image.convert("RGB")
            image = image.resize(IMAGE_SIZE)

            image_array = np.asarray(image, dtype=np.float32)

        image_array = np.expand_dims(image_array, axis=0)

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

        predictions = model.predict(image_array, verbose=0)[0]

        top_indices = np.argsort(predictions)[::-1][:3]

        results = []

        for index in top_indices:
            results.append({
                "disease": CLASS_NAMES[int(index)],
                "confidence": round(float(predictions[index]) * 100, 2)
            })

        return {
            "success": True,
            "prediction": results[0]["disease"],
            "confidence": results[0]["confidence"],
            "top_predictions": results,
            "warning": (
                "Experimental prediction only. This model recognizes "
                "only its 27 trained categories. Confirm with an "
                "agricultural expert."
            )
        }

    except Exception as error:
        return {
            "success": False,
            "error": str(error)
        }
