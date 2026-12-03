"""
Data and image preprocessing helpers for HarvestIQ.

Note: Image preprocessing intentionally produces float32 RGB arrays in [0, 255]
at (224, 224) because the trained MobileNetV2 model contains
`mobilenet_v2.preprocess_input` inside its saved graph.
"""

import io
import logging
from pathlib import Path
from typing import BinaryIO, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Allow modern high-resolution mobile camera images while guarding against pixel bombs
Image.MAX_IMAGE_PIXELS = 50_000_000

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False

REQUIRED_CROP_COLUMNS = [
    "State",
    "District",
    "Crop",
    "Year",
    "Season",
    "Area",
    "Yield",
]

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)
MIN_IMAGE_DIMENSION = 32
MAX_IMAGE_UPLOAD_BYTES = 16 * 1024 * 1024

_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"}


def _detect_magic_format(header: bytes) -> Optional[str]:
    """Identify common image container formats from leading magic bytes."""
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if len(header) >= 12 and header[4:8] == b"ftyp" and header[8:12] in _HEIF_BRANDS:
        return "heif"
    if header.startswith(b"RIFF") and len(header) >= 12 and header[8:12] == b"WEBP":
        return "webp"
    if header.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if header.startswith(b"BM"):
        return "bmp"
    return None


def read_and_validate_upload(
    file_storage,
    max_bytes: int = MAX_IMAGE_UPLOAD_BYTES,
) -> bytes:
    """
    Safely read an uploaded Flask FileStorage stream and validate size and format.
    Handles non-seekable streams, missing mobile extensions, and HEIC headers.
    """
    if file_storage is None:
        raise ValueError("No image file was uploaded.")

    filename = (getattr(file_storage, "filename", None) or "").strip()
    ext = Path(filename).suffix.lower() if filename else ""

    stream = getattr(file_storage, "stream", file_storage)
    try:
        if hasattr(stream, "seek"):
            stream.seek(0)
    except (OSError, io.UnsupportedOperation):
        pass

    data = stream.read(max_bytes + 1)
    if not data:
        raise ValueError("Uploaded image file is empty.")

    if len(data) > max_bytes:
        limit_mb = max_bytes // (1024 * 1024)
        raise ValueError(f"Uploaded image exceeds the {limit_mb} MB maximum size limit.")

    magic_fmt = _detect_magic_format(data[:32])

    if ext in {".heic", ".heif"} or magic_fmt == "heif":
        if not HEIF_SUPPORTED:
            raise ValueError(
                "HEIC/HEIF images are not supported on this server. "
                "Please upload a JPG or PNG image."
            )
        return data

    # Reject explicitly unsupported extensions unless magic bytes prove a supported photo
    if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            "Unsupported file format. Please upload a JPG, JPEG, PNG, or HEIC image."
        )

    if magic_fmt in {"webp", "gif", "bmp"}:
        raise ValueError(
            f"{magic_fmt.upper()} images are not supported. "
            "Please upload a JPG, JPEG, PNG, or HEIC image."
        )

    if not ext and magic_fmt not in {"jpeg", "png", "heif"}:
        raise ValueError(
            "Unsupported or unrecognized image format. Please upload a JPG, JPEG, or PNG image."
        )

    return data


def load_and_validate_crop_dataset(
    csv_path: Union[str, Path],
    optimize_memory: bool = False,
) -> pd.DataFrame:
    """Load the cleaned crop production dataset and validate schema/types."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Crop dataset not found: {path}")

    read_kwargs = {}
    if optimize_memory:
        read_kwargs["dtype"] = {
            "State": "category",
            "District": "category",
            "Crop": "category",
            "Season": "category",
            "Area Units": "category",
            "Production Units": "category",
            "Year_Label": "category",
            "Year": "float32",
            "Area": "float32",
            "Production": "float32",
            "Yield": "float32",
        }

    df = pd.read_csv(path, **read_kwargs)

    missing_cols = [
        col for col in REQUIRED_CROP_COLUMNS if col not in df.columns
    ]
    if missing_cols:
        raise ValueError(
            f"Dataset missing required columns: {', '.join(missing_cols)}"
        )

    df = df.dropna(subset=REQUIRED_CROP_COLUMNS).copy()

    for col in ("State", "District", "Crop", "Season"):
        if optimize_memory:
            df[col] = df[col].astype(str).str.strip().astype("category")
        else:
            df[col] = df[col].astype(str).str.strip()

    if "Year_Label" not in df.columns:
        df["Year_Label"] = df["Year"].astype(int).astype(str)

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Area"] = pd.to_numeric(df["Area"], errors="coerce")
    df["Yield"] = pd.to_numeric(df["Yield"], errors="coerce")

    if "Production" in df.columns:
        df["Production"] = pd.to_numeric(df["Production"], errors="coerce")

    df = df.dropna(subset=["Year", "Area", "Yield"]).copy()
    df["Year"] = df["Year"].astype(np.int32 if optimize_memory else int)
    df = df[(df["Area"] > 0) & (df["Yield"] >= 0)].copy()

    return df


def preprocess_leaf_image(
    image_file: Union[str, Path, bytes, BinaryIO],
    target_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> np.ndarray:
    """
    Validate and preprocess an uploaded leaf image for MobileNetV2 inference.

    Returns a (1, H, W, 3) float32 numpy array in [0, 255] RGB order, matching
    the exact input pipeline used during `train_disease_model_weighted.py`.
    """
    if image_file is None:
        raise ValueError("No image file was provided.")

    source: Union[str, Path, BinaryIO]
    if isinstance(image_file, (bytes, bytearray)):
        if len(image_file) == 0:
            raise ValueError("Uploaded image file is empty.")
        source = io.BytesIO(image_file)
    else:
        source = image_file

    try:
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except (OSError, io.UnsupportedOperation):
                pass

        if hasattr(source, "read"):
            header = source.read(32)
            if not header:
                raise ValueError("Uploaded image file is empty.")
            if _detect_magic_format(header) == "heif" and not HEIF_SUPPORTED:
                raise ValueError(
                    "HEIC/HEIF images are not supported on this server. "
                    "Please upload a JPG or PNG image."
                )
            if hasattr(source, "seek"):
                source.seek(0)

        with Image.open(source) as original:
            width, height = original.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ValueError(
                    f"Image resolution ({width}x{height}) is too small. "
                    "Please upload a clear leaf photo (at least 32x32 pixels)."
                )

            # Downscale huge mobile camera JPEGs during DCT decode to prevent OOM
            if original.format == "JPEG" and max(width, height) > 1024:
                original.draft("RGB", (512, 512))

            original.load()
            transposed = ImageOps.exif_transpose(original)
            try:
                rgb_image = transposed.convert("RGB")
                try:
                    resized = rgb_image.resize(target_size, Image.Resampling.BILINEAR)
                    try:
                        image_array = np.asarray(resized, dtype=np.float32)
                    finally:
                        resized.close()
                finally:
                    if rgb_image is not transposed:
                        rgb_image.close()
            finally:
                if transposed is not original:
                    transposed.close()

    except Image.DecompressionBombError as exc:
        raise ValueError(
            "Image dimensions are too large to process safely. Please upload a smaller image."
        ) from exc
    except UnidentifiedImageError as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, PNG, or HEIC image."
        ) from exc
    except OSError as exc:
        raise ValueError(
            "Could not read the uploaded image. Please try another JPG or PNG."
        ) from exc

    if image_array.ndim != 3 or image_array.shape[2] != 3:
        raise ValueError("Processed image must have 3 RGB channels.")

    return np.expand_dims(image_array, axis=0)
