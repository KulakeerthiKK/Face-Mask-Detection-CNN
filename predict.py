import os
import numpy as np
import tensorflow as tf
from PIL import Image

# ============================================================
# FACE MASK DETECTION - SINGLE IMAGE PREDICTION
# ============================================================

MODEL_PATH = "model/face_mask_model.h5"

# IMPORTANT:
# The model was trained using 128 x 128 images
IMG_SIZE = (128, 128)

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("FACE MASK DETECTION")
print("=" * 70)

print("\nLoading trained CNN...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")
print("Model input shape:", model.input_shape)

# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found:\n{image_path}"
        )

    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    image = Image.open(image_path).convert("RGB")

    # --------------------------------------------------------
    # RESIZE TO THE SAME SIZE USED DURING TRAINING
    # --------------------------------------------------------

    image = image.resize(IMG_SIZE)

    # --------------------------------------------------------
    # CONVERT TO NUMPY
    # --------------------------------------------------------

    image_array = np.array(image, dtype=np.float32)

    # --------------------------------------------------------
    # NORMALIZE
    # Same as:
    # rescale=1.0 / 255
    # used during training
    # --------------------------------------------------------

    image_array = image_array / 255.0

    # --------------------------------------------------------
    # ADD BATCH DIMENSION
    # --------------------------------------------------------

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    probability = model.predict(
        image_array,
        verbose=0
    )[0][0]

    # --------------------------------------------------------
    # CLASS MAPPING
    #
    # flow_from_directory() sorts folder names alphabetically.
    #
    # with_mask    -> 0
    # without_mask -> 1
    # --------------------------------------------------------

    if probability >= 0.5:

        label = "Without Mask"

        confidence = probability * 100

    else:

        label = "With Mask"

        confidence = (1 - probability) * 100

    return label, confidence, probability


# ============================================================
# TEST PREDICTION
# ============================================================

if __name__ == "__main__":

    image_path = input(
        "\nEnter the path of an image: "
    ).strip().strip('"')

    try:

        label, confidence, probability = predict_image(
            image_path
        )

        print("\n" + "=" * 70)
        print("PREDICTION RESULT")
        print("=" * 70)

        print(f"\nResult        : {label}")
        print(f"Confidence    : {confidence:.2f}%")
        print(f"Raw probability: {probability:.4f}")

        print("\n" + "=" * 70)

    except Exception as e:

        print("\nPrediction failed:")
        print(e)