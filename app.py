import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from train import train

os.chdir(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists("model.joblib"):
    train()
bundle = joblib.load("model.joblib")
app = Flask(__name__)

@app.get("/")
def home():
    return render_template("index.html", accuracy=f"{bundle['accuracy']:.1%}")

@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    try:
        row = {
            "pclass": int(data["pclass"]), "sex": data["sex"], "age": float(data["age"]),
            "sibsp": int(data["sibsp"]), "parch": int(data["parch"]),
            "fare": float(data["fare"]), "embarked": data["embarked"],
        }
    except (TypeError, KeyError, ValueError):
        return jsonify(error="Saari fields sahi se bhariye."), 400
    valid = (row["pclass"] in (1, 2, 3) and row["sex"] in ("male", "female")
             and row["embarked"] in ("S", "C", "Q") and 0 <= row["age"] <= 100
             and 0 <= row["sibsp"] <= 10 and 0 <= row["parch"] <= 10
             and 0 <= row["fare"] <= 600)
    if not valid:
        return jsonify(error="Koi value range ke bahar hai."), 400
    row["alone"] = row["sibsp"] + row["parch"] == 0
    probability = float(bundle["model"].predict_proba(pd.DataFrame([row], dtype=object))[0][1])
    return jsonify(survived=probability >= 0.5, probability=probability)

if __name__ == "__main__":
    app.run(port=5000)
