from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    print(os.listdir("templates"))
    return render_template("index.html")  

@app.route('/predict', methods=['POST'])
def predict():
    income = float(request.form['income'])
    owner = float(request.form['owner'])
    year = float(request.form['year'])

    # Prepare input
    features = np.array([[income, owner, year]])

    prediction = model.predict(features)

    return render_template(
        "index.html",
        prediction_text=f"Price: ₹{prediction[0]:,.0f}"
    )


if __name__ == "__main__":
    app.run(debug=True)