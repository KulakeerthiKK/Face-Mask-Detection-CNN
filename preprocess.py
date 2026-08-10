import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ============================================================
# FACE MASK DETECTION - DATA PREPROCESSING
# ============================================================

# Dataset location
DATASET_PATH = "dataset/data"

# Image configuration
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# ============================================================
# CHECK DATASET
# ============================================================

WITH_MASK_PATH = os.path.join(
    DATASET_PATH,
    "with_mask"
)

WITHOUT_MASK_PATH = os.path.join(
    DATASET_PATH,
    "without_mask"
)

if not os.path.exists(WITH_MASK_PATH):
    raise FileNotFoundError(
        f"With-mask folder not found: {WITH_MASK_PATH}"
    )

if not os.path.exists(WITHOUT_MASK_PATH):
    raise FileNotFoundError(
        f"Without-mask folder not found: {WITHOUT_MASK_PATH}"
    )

print("=" * 70)
print("FACE MASK DETECTION - PREPROCESSING")
print("=" * 70)

print(f"\nDataset path: {DATASET_PATH}")

# ============================================================
# DATA AUGMENTATION
# ============================================================

train_datagen = ImageDataGenerator(

    rescale=1.0 / 255.0,

    rotation_range=15,

    width_shift_range=0.10,

    height_shift_range=0.10,

    shear_range=0.10,

    zoom_range=0.15,

    horizontal_flip=True,

    brightness_range=(0.85, 1.15),

    fill_mode="nearest",

    validation_split=0.20
)

# Validation data should only be normalized
validation_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.20
)

# ============================================================
# TRAINING GENERATOR
# ============================================================

train_generator = train_datagen.flow_from_directory(

    DATASET_PATH,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="binary",

    subset="training",

    shuffle=True,

    seed=SEED
)

# ============================================================
# VALIDATION GENERATOR
# ============================================================

validation_generator = validation_datagen.flow_from_directory(

    DATASET_PATH,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="binary",

    subset="validation",

    shuffle=False
)

# ============================================================
# DISPLAY INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING INFORMATION")
print("=" * 70)

print(
    f"\nTraining images   : {train_generator.samples}"
)

print(
    f"Validation images : {validation_generator.samples}"
)

print(
    f"Image size        : {IMG_SIZE}"
)

print(
    f"Batch size        : {BATCH_SIZE}"
)

print(
    f"Number of classes : {len(train_generator.class_indices)}"
)

print(
    f"\nClass mapping:"
)

print(
    train_generator.class_indices
)

# ============================================================
# VERIFY A BATCH
# ============================================================

images, labels = next(train_generator)

print("\n" + "=" * 70)
print("BATCH VERIFICATION")
print("=" * 70)

print(
    f"\nImage batch shape : {images.shape}"
)

print(
    f"Label batch shape : {labels.shape}"
)

print(
    f"Pixel minimum     : {images.min():.4f}"
)

print(
    f"Pixel maximum     : {images.max():.4f}"
)

print("\n✅ Preprocessing completed successfully.")