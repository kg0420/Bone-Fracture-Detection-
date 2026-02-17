import os
import cv2
import numpy as np
from flask import Flask, render_template, request
import tensorflow as tf
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ===============================
# Load Keras model
# ===============================
MODEL_PATH = "bone_Fracture_model.keras"
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# ===============================
# Class labels
# ===============================
class_names = [
    'ELBOW_fracture', 'ELBOW_normal',
    'FINGER_fracture', 'FINGER_normal',
    'FOREARM_fracture', 'FOREARM_normal',
    'HAND_fracture', 'HAND_normal',
    'HUMERUS_fracture', 'HUMERUS_normal',
    'SHOULDER_fracture', 'SHOULDER_normal',
    'WRIST_fracture', 'WRIST_normal'
]

CONFIDENCE_THRESHOLD = 30.0

# ===============================
# Upload config
# ===============================
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ===============================
# Routes
# ===============================
@app.route("/", methods=["GET", "POST"])
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_path = None
    low_confidence = False

    if request.method == "POST":
        try:
            file = request.files.get("image")

            if file is None or file.filename == "":
                return render_template("index.html", error="No file selected")

            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            image_path = f"uploads/{filename}"

            # ---- Safe image reading ----
            image = cv2.imread(save_path)

            if image is None:
                return render_template("index.html", error="Invalid image file")

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (256, 256))
            image = image.astype(np.float32) / 255.0
            image = np.expand_dims(image, axis=0)

            preds = model.predict(image, verbose=0)
            class_id = int(np.argmax(preds))
            confidence = float(preds[0][class_id] * 100)

            if confidence >= CONFIDENCE_THRESHOLD:
                prediction = class_names[class_id]
            else:
                low_confidence = True

        except Exception as e:
            print("ERROR:", e)
            return render_template("index.html", error=str(e))

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path,
        low_confidence=low_confidence
    )


# ===============================
# Main
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
