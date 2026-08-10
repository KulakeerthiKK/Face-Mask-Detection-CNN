import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = "dataset/data"
MODEL_DIR = "model"

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 5

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "face_mask_model.h5"
)

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# DATA AUGMENTATION
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,

    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=0.10,
    zoom_range=0.15,
    horizontal_flip=True,

    validation_split=0.20
)


# ============================================================
# TRAINING DATA
# ============================================================

train_generator = train_datagen.flow_from_directory(

    DATASET_DIR,

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    class_mode="binary",

    subset="training",

    shuffle=True
)


# ============================================================
# VALIDATION DATA
# ============================================================

validation_generator = train_datagen.flow_from_directory(

    DATASET_DIR,

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    class_mode="binary",

    subset="validation",

    shuffle=False
)


# ============================================================
# PRINT CLASS INFORMATION
# ============================================================

print("\n==========================================")
print("CLASS INFORMATION")
print("==========================================")

print(train_generator.class_indices)

print(
    "Training images:",
    train_generator.samples
)

print(
    "Validation images:",
    validation_generator.samples
)


# ============================================================
# CNN MODEL
# ============================================================

model = Sequential([

    # --------------------------------------------------------
    # Block 1
    # --------------------------------------------------------

    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    ),

    BatchNormalization(),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Dropout(0.25),


    # --------------------------------------------------------
    # Block 2
    # --------------------------------------------------------

    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Dropout(0.25),


    # --------------------------------------------------------
    # Block 3
    # --------------------------------------------------------

    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Dropout(0.30),


    # --------------------------------------------------------
    # Block 4
    # --------------------------------------------------------

    Conv2D(
        256,
        (3, 3),
        activation="relu"
    ),

    BatchNormalization(),

    MaxPooling2D(
        pool_size=(2, 2)
    ),

    Dropout(0.30),


    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    Flatten(),

    Dense(
        256,
        activation="relu"
    ),

    BatchNormalization(),

    Dropout(0.50),

    Dense(
        1,
        activation="sigmoid"
    )
])


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\n==========================================")
print("MODEL ARCHITECTURE")
print("==========================================")

model.summary()


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="binary_crossentropy",

    metrics=["accuracy"]
)


# ============================================================
# CALLBACKS
# ============================================================

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True,

    verbose=1
)


model_checkpoint = ModelCheckpoint(

    MODEL_PATH,

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1
)


reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=0.000001,

    verbose=1
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n==========================================")
print("STARTING TRAINING")
print("==========================================\n")

history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    callbacks=[
        early_stopping,
        model_checkpoint,
        reduce_lr
    ]
)


# ============================================================
# FINAL RESULTS
# ============================================================

print("\n==========================================")
print("TRAINING COMPLETE")
print("==========================================")

print(
    "Best model saved at:",
    MODEL_PATH
)

print(
    "Best validation accuracy:",
    max(history.history["val_accuracy"]) * 100,
    "%"
)

print(
    "Best training accuracy:",
    max(history.history["accuracy"]) * 100,
    "%"
)

print("\n==========================================")
print("DONE")
print("==========================================")