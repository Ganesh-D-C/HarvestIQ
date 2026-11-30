"""
Data and image preprocessing helpers for HarvestIQ.

Note: Image preprocessing intentionally produces float32 RGB arrays in [0, 255]
at (224, 224) because the trained MobileNetV2 Keras model contains
`mobilenet_v2.preprocess_input` inside its saved layer graph.
"""

from pathlib import Path
from typing import BinaryIO, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

REQUIRED_CROP_COLUMNS = [
    "State",
    "District",
    "Crop",
    "Year",
    "Season",
    "Area",
    "Yield",
]

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)


def load_and_validate_crop_dataset(
    csv_path: Union[str, Path]
) -> pd.DataFrame:
    """Load the cleaned crop production dataset and validate schema/types."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Crop dataset not found: {path}")

    df = pd.read_csv(path)

    missing_cols = [
        col for col in REQUIRED_CROP_COLUMNS if col not in df.columns
    ]
    if missing_cols:
        raise ValueError(
            f"Dataset missing required columns: {', '.join(missing_cols)}"
        )

    df = df.dropna(subset=REQUIRED_CROP_COLUMNS).copy()

    for col in ("State", "District", "Crop", "Season"):
        df[col] = df[col].astype(str).str.strip()

    if "Year_Label" not in df.columns:
        df["Year_Label"] = df["Year"].astype(str)

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
    df["Yield"] = pd.to_numeric(df["Yield"], errors="coerce")

    if "Production" in df.columns:
        df["Production"] = pd.to_numeric(df["Production"], errors="coerce")

    df = df.dropna(subset=["Year", "Area", "Yield"]).copy()
    df["Year"] = df["Year"].astype(int)
    df = df[(df["Area"] > 0) & (df["Yield"] >= 0)].copy()

    return df


def preprocess_leaf_image(
    image_file: Union[str, Path, BinaryIO],
    target_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """
    Validate and preprocess an uploaded leaf image for MobileNetV2 inference.

    Returns a (1, H, W, 3) float32 numpy array in [0, 255] RGB order, matching
    the exact input pipeline used during `train_disease_model_weighted.py`.
    """
    if image_file is None:
        raise ValueError("No image file was provided.")

    try:
        if hasattr(image_file, "seek"):
            image_file.seek(0)

        with Image.open(image_file) as original:
            original.load()
            image = ImageOps.exif_transpose(original)
            image = image.convert("RGB")
            image = image.resize(target_size, Image.Resampling.BILINEAR)
            image_array = np.asarray(image, dtype=np.float32)

    except UnidentifiedImageError as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG or PNG."
        ) from exc
    except OSError as exc:
        raise ValueError(
            "Could not read the uploaded image. Please try another JPG or PNG."
        ) from exc

    if image_array.ndim != 3 or image_array.shape[2] != 3:
        raise ValueError("Processed image must have 3 RGB channels.")

    return np.expand_dims(image_array, axis=0)
