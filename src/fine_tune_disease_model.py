
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_DIR = BASE_DIR / "data/disease_images/train"
TEST_DIR = BASE_DIR / "data/disease_images/test"
MODEL_DIR = BASE_DIR / "models/disease"

MODEL_PATH = MODEL_DIR / "best_disease_model.keras"
OUTPUT_PATH = MODEL_DIR / "plantdoc_mobilenetv2_finetuned.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# Get common categories
train_classes = {
    p.name for p in TRAIN_DIR.iterdir() if p.is_dir()
}
test_classes = {
    p.name for p in TEST_DIR.iterdir() if p.is_dir()
}

class_names = sorted(train_classes.intersection(test_classes))

# Collect image paths and labels
extensions = {".jpg", ".jpeg", ".png"}

def collect_images(directory):
    paths, labels = [], []

    for label, name in enumerate(class_names):
        folder = directory / name

        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in extensions:
                paths.append(str(path))
                labels.append(label)

    return np.array(paths), np.array(labels, dtype=np.int32)


train_paths, train_labels = collect_images(TRAIN_DIR)
test_paths, test_labels = collect_images(TEST_DIR)

x_train, x_val, y_train, y_val = train_test_split(
    train_paths,
    train_labels,
    test_size=0.20,
    random_state=SEED,
    stratify=train_labels
)

# Image loading
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, label


def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(len(paths), seed=SEED)

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(x_train, y_train, True)
val_ds = make_dataset(x_val, y_val)
test_ds = make_dataset(test_paths, test_labels)

# Calculate class weights
classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}

# Load previously trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

# Unfreeze only the last 30 MobileNetV2 layers
base_model = model.get_layer("mobilenetv2_1.00_224")
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(OUTPUT_PATH),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max"
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    )
]

# Fine-tune
print("\nStarting fine-tuning...")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# Load best fine-tuned model
if OUTPUT_PATH.exists():
    model = tf.keras.models.load_model(OUTPUT_PATH)

# Evaluate on the separate test dataset
print("\nEvaluating fine-tuned model...")

test_loss, _ = model.evaluate(test_ds)

probabilities = model.predict(test_ds)
predicted_labels = np.argmax(probabilities, axis=1)

accuracy = accuracy_score(test_labels, predicted_labels)

report = classification_report(
    test_labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

with open(
    MODEL_DIR / "evaluation_report_finetuned.json", "w"
) as file:
    json.dump(report, file, indent=4)

with open(
    MODEL_DIR / "finetuned_metrics.json", "w"
) as file:
    json.dump({
        "test_accuracy": float(accuracy),
        "test_loss": float(test_loss),
        "number_of_classes": len(class_names),
        "test_images": len(test_labels)
    }, file, indent=4)

with open(MODEL_DIR / "class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("\nFINE-TUNING COMPLETE")
print("Test accuracy:", round(accuracy * 100, 2), "%")
print("Test loss:", round(float(test_loss), 4))
print("Saved model:", OUTPUT_PATH)

