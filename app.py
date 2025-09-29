from flask import Flask, request, render_template, url_for
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Path to save uploaded files
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load the trained model
model = load_model("brain_tumor_model.h5")  # Replace with your model filename
class_names = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# Route for the homepage
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    uploaded_image_url = None

    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", prediction="No file uploaded.")

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", prediction="No file selected.")

        if file:
            # Save the file to static/uploads
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)
            uploaded_image_url = url_for("static", filename=f"uploads/{file.filename}")

            # Preprocess the image
            img = load_img(file_path, target_size=(224, 224))
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            predictions = model.predict(img_array)
            predicted_class = class_names[np.argmax(predictions)]

            # Display prediction
            prediction = f"The uploaded image is predicted to be: {predicted_class}"

    return render_template("index.html", prediction=prediction, uploaded_image_url=uploaded_image_url)

# Main entry point
if __name__ == "__main__":
    # Ensure static/uploads folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)

    app.run(debug=True)
