import os
import uuid

import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image


# ============================================================
# FACE MASK DETECTION WEB APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "model/face_mask_model.h5"

UPLOAD_FOLDER = "static/uploads"

IMG_SIZE = (128, 128)

ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "webp"
}


os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("FACE MASK DETECTION WEB APPLICATION")
print("=" * 70)

print("\nLoading trained CNN model...")

try:

    model = tf.keras.models.load_model(MODEL_PATH)

    print("✅ CNN model loaded successfully.")

except Exception as e:

    print("❌ Failed to load model.")
    print(e)

    model = None


# ============================================================
# ALLOWED FILE CHECK
# ============================================================

def allowed_file(filename):

    return (
        "." in filename
        and
        filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ============================================================
# IMAGE PREDICTION
# ============================================================

def predict_image(image_path):

    if model is None:

        raise RuntimeError(
            "CNN model could not be loaded."
        )


    # --------------------------------------------------------
    # LOAD IMAGE
    # --------------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")


    # --------------------------------------------------------
    # RESIZE
    # --------------------------------------------------------

    image = image.resize(
        IMG_SIZE
    )


    # --------------------------------------------------------
    # CONVERT TO NUMPY
    # --------------------------------------------------------

    image_array = np.array(
        image,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # NORMALIZATION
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
    # MODEL PREDICTION
    # --------------------------------------------------------

    probability = model.predict(
        image_array,
        verbose=0
    )[0][0]


    print("\nModel probability:", probability)


    # ========================================================
    # CLASS MAPPING
    #
    # Training generator:
    #
    # with_mask    = 0
    # without_mask = 1
    #
    # Sigmoid output:
    #
    # close to 0 -> with_mask
    # close to 1 -> without_mask
    # ========================================================

    if probability >= 0.5:

        label = "Without Mask"

        confidence = probability * 100

        status = "danger"

    else:

        label = "With Mask"

        confidence = (1 - probability) * 100

        status = "success"


    return label, confidence, status


# ============================================================
# HOME PAGE
# ============================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def index():

    result = None
    confidence = None
    status = None
    image_url = None
    error = None


    # ========================================================
    # POST REQUEST
    # ========================================================

    if request.method == "POST":


        # ----------------------------------------------------
        # CHECK IMAGE FIELD
        # ----------------------------------------------------

        if "image" not in request.files:

            error = "Please select an image."

            return render_template(
                "index.html",
                error=error
            )


        file = request.files["image"]


        # ----------------------------------------------------
        # CHECK EMPTY FILE
        # ----------------------------------------------------

        if file.filename == "":

            error = "Please select an image."

            return render_template(
                "index.html",
                error=error
            )


        # ----------------------------------------------------
        # CHECK FILE TYPE
        # ----------------------------------------------------

        if not allowed_file(file.filename):

            error = (
                "Invalid file type. "
                "Please upload JPG, JPEG, PNG or WEBP."
            )

            return render_template(
                "index.html",
                error=error
            )


        # ----------------------------------------------------
        # CREATE SAFE UNIQUE FILENAME
        # ----------------------------------------------------

        original_name = secure_filename(
            file.filename
        )

        extension = original_name.rsplit(
            ".",
            1
        )[1].lower()


        filename = (
            str(uuid.uuid4())
            + "."
            + extension
        )


        image_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )


        # ----------------------------------------------------
        # SAVE IMAGE
        # ----------------------------------------------------

        file.save(
            image_path
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        try:

            result, confidence, status = predict_image(
                image_path
            )


            image_url = (
                "/"
                + image_path.replace(
                    "\\",
                    "/"
                )
            )


        except Exception as e:

            print("\nPrediction error:")
            print(e)

            error = (
                "Prediction failed: "
                + str(e)
            )


    # ========================================================
    # RENDER PAGE
    # ========================================================

    return render_template(
        "index.html",

        result=result,

        confidence=confidence,

        status=status,

        image_url=image_url,

        error=error
    )


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("SERVER STARTING")
    print("=" * 70)

    print(
        "\nOpen your browser:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print("\n")


    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )