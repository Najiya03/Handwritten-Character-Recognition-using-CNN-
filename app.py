from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
from preprocess import preprocess_image
import os
import cv2

app = Flask(__name__)

# -------- Load TensorFlow SavedModel --------
model = tf.saved_model.load("saved_model")
infer = model.signatures["serving_default"]

print("Model loaded successfully")
print(infer.structured_input_signature)

# -------- FIXED EMNIST MAPPING (ORDERED LIST) --------
mapping = []

with open("emnist-balanced-mapping.txt") as f:
    for line in f:
        label, ascii_code = line.split()
        mapping.append(chr(int(ascii_code)))

print("Mapping loaded. Total classes:", len(mapping))


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    confidence = None
    filepath = None
    processed_path = None

    if request.method == "POST":

        file = request.files["image"]

        # Save uploaded file
        filepath = os.path.join("static", file.filename)
        file.save(filepath)

        # -------- Preprocess --------
        img, processed = preprocess_image(filepath)

        # Save processed image
        processed_path = os.path.join("static", "processed.png")
        cv2.imwrite(processed_path, processed)

        # -------- Model Prediction --------
        pred = infer(input_layer=tf.constant(img))
        pred = list(pred.values())[0].numpy()

        predicted_class = int(np.argmax(pred))
        confidence = round(float(np.max(pred)) * 100, 2)

        top3 = np.argsort(pred[0])[-3:][::-1]

        print("\nTop 3 Predictions:")
        for i in top3:
            print("Index:", i, "Char:", mapping[i], "Confidence:", pred[0][i])

        # -------- CORRECT LABEL MAPPING --------
        if predicted_class < len(mapping):
            prediction = mapping[predicted_class]
        else:
            prediction = "?"

        # Debug (optional)
        print("Predicted index:", predicted_class)
        print("Predicted char:", prediction)
        print("Confidence:", confidence)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=filepath,
        processed_path=processed_path
    )


import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port)