from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get input values from form
    data = [float(x) for x in request.form.values()]
    input_data = np.array([data])

    # Predict probability
    prob = model.predict_proba(input_data)[0][1]  # diabetes probability
    risk = round(prob * 100, 2)

    # Risk level
    if risk < 30:
        level = "Low"
        suggestion = "Maintain healthy lifestyle 👍"
    elif risk < 60:
        level = "Medium"
        suggestion = "Start improving diet and exercise ⚠️"
    else:
        level = "High"
        suggestion = "Consult doctor + strict diet & exercise 🚨"

    return render_template("index.html",
                       prediction_text=f"Diabetes Risk: {risk}%",
                       level=level,
                       suggestion=suggestion)
if __name__ == "__main__":
    app.run(debug=True)