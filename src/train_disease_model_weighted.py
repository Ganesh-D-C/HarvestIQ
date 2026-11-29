
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "data" / "disease_images_clean" / "train"
TEST_DIR = BASE_DIR / "data" / "disease_images_clean" / "test"

OUTPUT_DIR = BASE_DIR / "models" / "disease_weighted"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 12
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# ==========================================
# CHECK DATASET
# ==========================================

if not TRAIN_DIR.exists() or not TEST_DIR.exists():
    raise FileNotFoundError("Disease dataset folders not found.")

train_classes = {
    folder.name for folder in TRAIN_DIR.iterdir() if folder.is_dir()
}

test_classes = {
    folder.name for folder in TEST_DIR.iterdir() if folder.is_dir()
}

# Only use categories available in both folders.
class_names = sorted(train_classes.intersection(test_classes))

if len(class_names) < 2:
    raise ValueError("Not enough common disease categories.")

print("\nDisease categories:", len(class_names))
print("Excluded training categories:", sorted(train_classes - set(class_names)))

# ==========================================
# COLLECT IMAGE PATHS AND LABELS
# ==========================================

valid_extensions = {".jpg", ".jpeg", ".png"}

def collect_images(directory):
    paths = []
    labels = []

    for label, class_name in enumerate(class_names):
        class_dir = directory / class_name

        if not class_dir.exists():
            continue

        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in valid_extensions:
                paths.append(str(image_path))
                labels.append(label)

    return np.array(paths), np.array(labels, dtype=np.int32)


train_paths, train_labels = collect_images(TRAIN_DIR)
test_paths, test_labels = collect_images(TEST_DIR)

print("\nTraining images:", len(train_paths))
print("Testing images:", len(test_paths))

if len(train_paths) == 0 or len(test_paths) == 0:
    raise ValueError("No images found in the dataset.")

# ==========================================
# TRAIN / VALIDATION SPLIT
# ==========================================

x_train, x_val, y_train, y_val = train_test_split(
    train_paths,
    train_labels,
    test_size=0.20,
    random_state=SEED,
    stratify=train_labels
)

print("Training split:", len(x_train))
print("Validation split:", len(x_val))

# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    return image, label


def make_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = make_dataset(x_train, y_train, training=True)
val_ds = make_dataset(x_val, y_val)
test_ds = make_dataset(test_paths, test_labels)

# Calculate balanced weights using training split only.
class_ids = np.unique(y_train)

weight_values = compute_class_weight(
    class_weight="balanced",
    classes=class_ids,
    y=y_train
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(class_ids, weight_values)
}

print("\nCLASS WEIGHTS")
for class_id, weight in class_weights.items():
    print(f"{class_names[class_id]}: {weight:.3f}")

# ==========================================
# MOBILENETV2 TRANSFER LEARNING
# ==========================================

print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10)
])

inputs = tf.keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.30)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# TRAINING CALLBACKS
# ==========================================

checkpoint_path = OUTPUT_DIR / "best_disease_model.keras"

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )
]

# ==========================================
# TRAIN MODEL
# ==========================================

print("\nStarting disease model training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)

# ==========================================
# LOAD BEST MODEL
# ==========================================

if checkpoint_path.exists():
    model = tf.keras.models.load_model(checkpoint_path)

# ==========================================
# TEST EVALUATION
# ==========================================

print("\nEvaluating on test images...")

test_loss, test_accuracy = model.evaluate(test_ds)

predictions = model.predict(test_ds)

predicted_labels = np.argmax(predictions, axis=1)

final_accuracy = accuracy_score(
    test_labels,
    predicted_labels
)

report = classification_report(
    test_labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    test_labels,
    predicted_labels,
    labels=list(range(len(class_names)))
)

# ==========================================
# SAVE MODEL AND RESULTS
# ==========================================

final_model_path = OUTPUT_DIR / "plantdoc_mobilenetv2.keras"

model.save(final_model_path)

with open(OUTPUT_DIR / "class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

with open(OUTPUT_DIR / "evaluation_report.json", "w") as file:
    json.dump(report, file, indent=4)

with open(OUTPUT_DIR / "model_metrics.json", "w") as file:
    json.dump({
        "test_accuracy": float(final_accuracy),
        "test_loss": float(test_loss),
        "number_of_classes": len(class_names),
        "training_images": len(x_train),
        "validation_images": len(x_val),
        "testing_images": len(test_paths)
    }, file, indent=4)

pd.DataFrame(
    matrix,
    index=class_names,
    columns=class_names
).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

print("\n================================")
print("DISEASE MODEL TRAINING COMPLETE")
print("================================")
print("Test accuracy:", round(final_accuracy * 100, 2), "%")
print("Test loss:", round(float(test_loss), 4))
print("Classes:", len(class_names))
print("Model saved:", final_model_path)
print("Results saved:", OUTPUT_DIR)
