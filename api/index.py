from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request
ROOT=Path(__file__).resolve().parent.parent
MODEL=ROOT/"models"/"best_model.joblib"
FEATURES=["pl_bmasse","pl_orbper","pl_orbsmax","pl_insol","pl_eqt","st_teff","st_rad","st_mass","st_met"]
app=Flask(__name__)
@app.get("/api/health")
def health(): return jsonify({"status":"ok","project":"ALT-F4 Project 2"})
@app.post("/api/predict")
def predict():
    data=request.get_json(silent=True)
    if not isinstance(data,dict): return jsonify({"error":"Send a JSON object with the nine feature fields."}),400
    try:
        frame=pd.DataFrame([{k:data.get(k) for k in FEATURES}],columns=FEATURES).apply(pd.to_numeric,errors="coerce")
        model=joblib.load(MODEL); label=int(model.predict(frame)[0]); probs=model.predict_proba(frame)[0]; classes=list(model.classes_)
        return jsonify({"predicted_class":"small_size" if label==1 else "larger_size","probability_small_size":float(probs[classes.index(1)]),"note":"Size category only; this does not establish planetary composition."})
    except FileNotFoundError: return jsonify({"error":"models/best_model.joblib is missing."}),503
    except Exception as exc: return jsonify({"error":str(exc)}),400

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
