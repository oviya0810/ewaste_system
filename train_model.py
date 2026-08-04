"""
train_model.py
──────────────
Train a CNN (MobileNetV2 transfer-learning) to classify e-waste images.

Dataset folder expected layout
───────────────────────────────
dataset/
  train/
    Battery/
    PCB/
    Mobile Phone/
    Laptop/
    Charger/
    Cable/
    Keyboard/
    Mouse/
    Monitor/
    Other E-Waste/
  val/      (same sub-folders)

Run
───
  python train_model.py

The trained model is saved as  model.h5  in the same directory.
"""

import os
import sys
import json
import numpy as np

# ── Check TensorFlow ───────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    print(f"[INFO] TensorFlow {tf.__version__} loaded.")
except ImportError:
    sys.exit("[ERROR] TensorFlow is not installed. Run:  pip install tensorflow")

# ── Configuration ──────────────────────────────────────────────────────────────
IMG_SIZE    = 224          # MobileNetV2 default
BATCH_SIZE  = 32
EPOCHS      = 30           # increase for better accuracy
LR          = 1e-4
DATASET_DIR = "dataset"

CATEGORIES = [
    "Battery", "PCB", "Mobile Phone", "Laptop", "Charger",
    "Cable", "Keyboard", "Mouse", "Monitor", "Other E-Waste"
]
NUM_CLASSES = len(CATEGORIES)


def verify_dataset():
    """Ensure the expected folder structure exists."""
    for split in ("train", "val"):
        for cat in CATEGORIES:
            path = os.path.join(DATASET_DIR, split, cat)
            if not os.path.isdir(path):
                print(f"[WARN] Missing directory: {path}")


def build_model():
    """MobileNetV2 with a custom classification head."""
    base = MobileNetV2(
        weights     = "imagenet",
        include_top = False,
        input_shape = (IMG_SIZE, IMG_SIZE, 3)
    )
    # Freeze all base layers initially
    base.trainable = False

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ], name="ewaste_cnn")

    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=LR),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )
    return model


def create_data_generators():
    """Create augmented train and clean val data generators."""
    train_gen = ImageDataGenerator(
        rescale          = 1.0 / 255,
        rotation_range   = 20,
        width_shift_range= 0.15,
        height_shift_range=0.15,
        shear_range      = 0.1,
        zoom_range       = 0.2,
        horizontal_flip  = True,
        fill_mode        = 'nearest'
    )
    val_gen = ImageDataGenerator(rescale=1.0 / 255)

    train_data = train_gen.flow_from_directory(
        os.path.join(DATASET_DIR, "train"),
        target_size = (IMG_SIZE, IMG_SIZE),
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        classes     = CATEGORIES,
        shuffle     = True
    )
    val_data = val_gen.flow_from_directory(
        os.path.join(DATASET_DIR, "val"),
        target_size = (IMG_SIZE, IMG_SIZE),
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        classes     = CATEGORIES,
        shuffle     = False
    )
    return train_data, val_data


def fine_tune(model, train_data, val_data):
    """Unfreeze the top 30 layers of MobileNetV2 for fine-tuning."""
    base = model.layers[0]
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=LR / 10),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )
    fine_callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7),
        ModelCheckpoint('model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    model.fit(
        train_data,
        validation_data = val_data,
        epochs          = 15,
        callbacks       = fine_callbacks,
        verbose         = 1
    )
    return model


def train():
    print("=" * 60)
    print(" E-Waste CNN — Training Script")
    print("=" * 60)

    # ── Check dataset exists ───────────────────────────────────────
    if not os.path.isdir(DATASET_DIR):
        print(f"\n[ERROR] Dataset directory '{DATASET_DIR}/' not found.")
        print("\nCreate the structure:\n")
        print("  dataset/train/<category>/  (≥50 images per class)")
        print("  dataset/val/<category>/    (≥10 images per class)")
        print("\nCategories:", ", ".join(CATEGORIES))
        print("\nAlternative: Download a sample e-waste dataset from Kaggle.")
        print("  https://www.kaggle.com/datasets/akshatgupta7/garbage-classification")
        sys.exit(1)

    verify_dataset()

    # ── Data generators ────────────────────────────────────────────
    print("\n[INFO] Loading data generators ...")
    train_data, val_data = create_data_generators()
    print(f"  Train samples : {train_data.samples}")
    print(f"  Val samples   : {val_data.samples}")

    # ── Build model ────────────────────────────────────────────────
    print("\n[INFO] Building model ...")
    model = build_model()
    model.summary()

    # ── Phase 1: Train head only ───────────────────────────────────
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7),
        ModelCheckpoint('model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]
    print("\n[Phase 1] Training classification head ...")
    history = model.fit(
        train_data,
        validation_data = val_data,
        epochs          = EPOCHS,
        callbacks       = callbacks,
        verbose         = 1
    )

    # ── Phase 2: Fine-tune ─────────────────────────────────────────
    print("\n[Phase 2] Fine-tuning top layers ...")
    model = fine_tune(model, train_data, val_data)

    # ── Save final model ───────────────────────────────────────────
    model.save('model.h5')
    print("\n[INFO] Model saved to model.h5")

    # ── Save class mapping ─────────────────────────────────────────
    with open('class_indices.json', 'w') as f:
        json.dump({v: k for k, v in train_data.class_indices.items()}, f, indent=2)
    print("[INFO] Class indices saved to class_indices.json")

    # ── Quick eval ─────────────────────────────────────────────────
    print("\n[INFO] Evaluating on validation set ...")
    loss, acc = model.evaluate(val_data, verbose=0)
    print(f"  Val Loss     : {loss:.4f}")
    print(f"  Val Accuracy : {acc * 100:.2f}%")
    print("\n[DONE] Training complete.")


if __name__ == '__main__':
    train()
