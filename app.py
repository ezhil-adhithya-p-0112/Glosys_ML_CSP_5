from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("models/best_car_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    buying = int(request.form["buying"])
    maint = int(request.form["maint"])
    doors = int(request.form["doors"])
    persons = int(request.form["persons"])
    lug_boot = int(request.form["lug_boot"])
    safety = int(request.form["safety"])

    features = np.array([[buying, maint, doors, persons, lug_boot, safety]])
    prediction = model.predict(features)[0]

    class_map = {
        0: "Unacceptable",
        1: "Acceptable",
        2: "Good",
        3: "Very Good"
    }

    result = class_map.get(prediction, "Unknown")

    return render_template(
        "index.html",
        prediction_text=result
    )

if __name__ == "__main__":
    app.run(debug=True)
