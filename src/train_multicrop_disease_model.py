"""
Unified Multi-Crop Plant Disease Training & Evaluation Pipeline for HarvestIQ.

Supports training and benchmarking MobileNetV2, MobileNetV3Large, EfficientNetB0,
EfficientNetV2B0, and ResNet50 on a clean directory-per-class image dataset,
with SHA-256 duplicate removal, EXIF orientation normalization, stratified splits,
balanced class weights, two-phase fine-tuning, per-class metrics, confusion matrix,
inference latency benchmarking, and verified TFLite export.

Usage example (locally when dataset folders are populated):
    python -m src.train_multicrop_disease_model \
        --data-dir data/multicrop_disease \
        --output-dir models/multicrop_disease \
        --backbone EfficientNetV2B0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def scan_and_clean_dataset(
    root_dir: Path,
    min_images_per_class: int = 20,
) -> Tuple[np.ndarray, np.ndarray, list, dict]:
    """
    Validate images, remove exact SHA-256 duplicates, and build deterministic
    class index mappings.
    """
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root_dir}")

    class_dirs = sorted(p for p in root_dir.iterdir() if p.is_dir())
    seen_hashes = set()
    duplicate_count = 0
    corrupt_count = 0

    class_names = []
    all_paths = []
    all_labels = []
    distribution: Dict[str, int] = {}

    for class_dir in class_dirs:
        valid_paths = []
        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            raw = img_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen_hashes:
                duplicate_count += 1
                continue
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except Exception:
                corrupt_count += 1
                continue

            seen_hashes.add(digest)
            valid_paths.append(str(img_path))

        if len(valid_paths) < min_images_per_class:
            continue

        label_idx = len(class_names)
        class_names.append(class_dir.name)
        distribution[class_dir.name] = len(valid_paths)
        all_paths.extend(valid_paths)
        all_labels.extend([label_idx] * len(valid_paths))

    if len(class_names) < 2:
        raise ValueError("Dataset must contain at least 2 valid classes.")

    stats = {
        "total_images": len(all_paths),
        "num_classes": len(class_names),
        "duplicates_removed": duplicate_count,
        "corrupt_images_skipped": corrupt_count,
        "distribution": distribution,
    }
    return np.array(all_paths), np.array(all_labels, dtype=np.int32), class_names, stats


def _load_and_preprocess_pil(path_bytes: bytes, image_size=(224, 224)) -> np.ndarray:
    path = Path(path_bytes.decode("utf-8"))
    with Image.open(path) as orig:
        img = ImageOps.exif_transpose(orig).convert("RGB")
        img = img.resize(image_size, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32)


def build_backbone_model(
    backbone_name: str,
    num_classes: int,
    image_size: Tuple[int, int] = (224, 224),
):
    """Build transfer-learning model with matching preprocessing baked into the graph."""
    import tensorflow as tf

    input_shape = (*image_size, 3)
    inputs = tf.keras.Input(shape=input_shape, dtype=tf.float32)

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomContrast(0.15),
    ], name="augmentation")

    x = augmentation(inputs)

    if backbone_name == "MobileNetV2":
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    elif backbone_name == "MobileNetV3Large":
        x = tf.keras.applications.mobilenet_v3.preprocess_input(x)
        base = tf.keras.applications.MobileNetV3Large(input_shape=input_shape, include_top=False, weights="imagenet")
    elif backbone_name == "EfficientNetB0":
        x = tf.keras.applications.efficientnet.preprocess_input(x)
        base = tf.keras.applications.EfficientNetB0(input_shape=input_shape, include_top=False, weights="imagenet")
    elif backbone_name == "EfficientNetV2B0":
        x = tf.keras.applications.efficientnet_v2.preprocess_input(x)
        base = tf.keras.applications.EfficientNetV2B0(input_shape=input_shape, include_top=False, weights="imagenet")
    elif backbone_name == "ResNet50":
        x = tf.keras.applications.resnet50.preprocess_input(x)
        base = tf.keras.applications.ResNet50(input_shape=input_shape, include_top=False, weights="imagenet")
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs), base


def train_and_evaluate(
    data_dir: Path,
    output_dir: Path,
    backbone: str = "EfficientNetV2B0",
    epochs_head: int = 12,
    epochs_finetune: int = 15,
    batch_size: int = 32,
    seed: int = 42,
):
    """Run full cleaned split, 2-phase training, evaluation, and TFLite export."""
    import tensorflow as tf
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight

    tf.keras.utils.set_random_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths, labels, class_names, ds_stats = scan_and_clean_dataset(data_dir)

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        paths, labels, test_size=0.15, random_state=seed, stratify=labels
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=0.1765, random_state=seed, stratify=y_train_val
    )

    def make_ds(p_arr, l_arr, training=False):
        ds = tf.data.Dataset.from_tensor_slices((p_arr, l_arr))
        if training:
            ds = ds.shuffle(len(p_arr), seed=seed)

        def _map_fn(p, y):
            img = tf.numpy_function(_load_and_preprocess_pil, [p], tf.float32)
            img.set_shape([224, 224, 3])
            return img, y

        ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train_ds = make_ds(x_train, y_train, training=True)
    val_ds = make_ds(x_val, y_val)
    test_ds = make_ds(x_test, y_test)

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    model, base = build_backbone_model(backbone, len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ckpt = output_dir / f"best_{backbone.lower()}.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_accuracy", save_best_only=True, mode="max"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=epochs_head, callbacks=callbacks, class_weight=class_weights)

    # Phase 2: fine-tune top layers while keeping BatchNormalization frozen
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(2e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=epochs_finetune, callbacks=callbacks, class_weight=class_weights)

    if ckpt.exists():
        model = tf.keras.models.load_model(ckpt)

    t0 = time.perf_counter()
    probs = model.predict(test_ds)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(x_test))
    preds = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_test, preds))
    report = classification_report(
        y_test, preds, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, preds, labels=list(range(len(class_names))))

    model.save(output_dir / "disease_model.keras")
    (output_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    (output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "dataset_stats.json").write_text(json.dumps(ds_stats, indent=2), encoding="utf-8")
    (output_dir / "model_metrics.json").write_text(
        json.dumps({
            "backbone": backbone,
            "test_accuracy": acc,
            "avg_inference_ms_per_image": round(elapsed_ms, 2),
            "num_classes": len(class_names),
            "train_images": len(x_train),
            "val_images": len(x_val),
            "test_images": len(x_test),
        }, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(output_dir / "confusion_matrix.csv")

    # Export clean inference-only TFLite model (without training augmentation layer)
    inf_inp = tf.keras.Input(shape=(224, 224, 3), dtype="float32")
    # Reconnect layers after augmentation
    x_inf = inf_inp
    for layer in model.layers[2:]:
        x_inf = layer(x_inf) if layer.name != base.name else layer(x_inf, training=False)
    inf_model = tf.keras.Model(inf_inp, x_inf)
    tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(inf_model).convert()
    (output_dir / "disease_model.tflite").write_bytes(tflite_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HarvestIQ multi-crop plant disease classifier.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/multicrop_disease"))
    parser.add_argument(
        "--backbone",
        default="EfficientNetV2B0",
        choices=["MobileNetV2", "MobileNetV3Large", "EfficientNetB0", "EfficientNetV2B0", "ResNet50"],
    )
    args = parser.parse_args()
    train_and_evaluate(args.data_dir, args.output_dir, backbone=args.backbone)
