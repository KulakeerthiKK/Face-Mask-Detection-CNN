import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ============================================================
# FACE MASK DETECTION - MODEL EVALUATION
# ============================================================

DATASET_PATH = "dataset/data"

MODEL_PATH = "model/face_mask_detection_cnn.keras"

IMG_SIZE = (224, 224)

BATCH_SIZE = 32


# ============================================================
# CHECK MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )


print("=" * 70)
print("FACE MASK DETECTION - MODEL EVALUATION")
print("=" * 70)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading trained CNN...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("✅ Model loaded successfully.")


# ============================================================
# CREATE TEST/EVALUATION GENERATOR
# ============================================================

datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)


test_generator = datagen.flow_from_directory(

    DATASET_PATH,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="binary",

    shuffle=False
)


print("\nClass mapping:")
print(test_generator.class_indices)


# ============================================================
# MODEL PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

probabilities = model.predict(
    test_generator,
    verbose=1
)


# Convert probabilities into class labels
predicted_classes = (
    probabilities.ravel() >= 0.5
).astype(int)


true_classes = (
    test_generator.classes
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    true_classes,
    predicted_classes
)


print("\n" + "=" * 70)
print("MODEL ACCURACY")
print("=" * 70)

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

class_names = [
    "With Mask",
    "Without Mask"
]

report = classification_report(

    true_classes,

    predicted_classes,

    target_names=class_names,

    digits=4
)

print("\n" + report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    true_classes,
    predicted_classes
)


print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print("\n", cm)


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(8, 6)
)

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    xticklabels=class_names,

    yticklabels=class_names

)

plt.title(
    "Face Mask Detection - Confusion Matrix"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.tight_layout()

plt.show()


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

os.makedirs(
    "results",
    exist_ok=True
)

plt.figure(
    figsize=(8, 6)
)

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    xticklabels=class_names,

    yticklabels=class_names

)

plt.title(
    "Face Mask Detection - Confusion Matrix"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.close()


print(
    "\n✅ Confusion matrix saved to:"
)

print(
    "results/confusion_matrix.png"
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

with open(
    "results/classification_report.txt",
    "w"
) as file:

    file.write(
        "FACE MASK DETECTION - CLASSIFICATION REPORT\n"
    )

    file.write(
        "=" * 60 + "\n\n"
    )

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(
        report
    )


print(
    "\n✅ Classification report saved to:"
)

print(
    "results/classification_report.txt"
)


print("\n" + "=" * 70)
print("🎉 MODEL EVALUATION COMPLETED")
print("=" * 70)