"""
app.py - Flask API for the NYC taxi fare model (XGBoost).

Endpoints
  GET  /health   liveness + artifact status + model metrics
  GET  /schema   what /predict expects
  POST /predict  predict the fare for one or many rides

Artifacts (exported from the training notebook, see export_artifacts_cell.py) live in ./artifacts/
"""
import json
import os

import numpy as np
import xgboost as xgb
from flask import Flask, jsonify, request

import features

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
MAX_BATCH = 1000
app = Flask(__name__)

# ---------------- load artifacts once ----------------
try:
    booster = xgb.Booster()
    booster.load_model(os.path.join(ART, "model.ubj"))
    booster.set_param({"nthread": 1})
    with open(os.path.join(ART, "feature_config.json")) as f:
        CFG = json.load(f)
    INPUT_COLS = CFG["input_cols"]
    INPUT_DTYPES = CFG["input_dtypes"]
    LOADED, LOAD_ERROR = True, None
except Exception as e:  # keep the app alive so /health can explain what is wrong
    booster = CFG = INPUT_COLS = INPUT_DTYPES = None
    LOADED, LOAD_ERROR = False, f"{type(e).__name__}: {e}"


def predict_records(records):
    X, warnings = features.build_features(records, INPUT_COLS, INPUT_DTYPES)
    preds = booster.predict(xgb.DMatrix(X))
    preds = np.clip(preds, 0, None)
    return [round(float(p), 2) for p in preds], warnings


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if LOADED else "artifacts_missing",
        "artifacts_loaded": LOADED,
        "error": LOAD_ERROR,
        "metrics": CFG.get("metrics") if CFG else None,
        "trained_on": CFG.get("train_date_range") if CFG else None,
    }), (200 if LOADED else 503)


@app.route("/schema", methods=["GET"])
def schema():
    b = features.BOUNDARY
    return jsonify({
        "required_fields": features.REQUIRED,
        "notes": {
            "pickup_datetime": "string, e.g. '2015-01-27 13:08:24' (the clock time is used as given)",
            "coordinates": (f"longitude {b['min_longitude']} to {b['max_longitude']}, "
                            f"latitude {b['min_latitude']} to {b['max_latitude']}"),
            "passenger_count": "whole number, 1 to 6",
            "batch": f"send a JSON list of rides (max {MAX_BATCH})",
        },
        "example": {
            "pickup_datetime": "2015-01-27 13:08:24",
            "pickup_longitude": -73.97332,
            "pickup_latitude": 40.763805,
            "dropoff_longitude": -73.98143,
            "dropoff_latitude": 40.743835,
            "passenger_count": 1,
        },
    })


@app.route("/predict", methods=["POST"])
def predict():
    if not LOADED:
        return jsonify({"error": "Artifacts not loaded.", "detail": LOAD_ERROR}), 503
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be JSON."}), 400
    is_batch = isinstance(payload, list)
    records = payload if is_batch else [payload]
    if len(records) > MAX_BATCH:
        return jsonify({"error": f"Too many records (max {MAX_BATCH})."}), 400
    try:
        preds, warnings = predict_records(records)
    except (ValueError, KeyError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception:  # noqa: BLE001
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed."}), 500

    body = {"predictions": preds} if is_batch else {"predicted_fare": preds[0]}
    if warnings:
        body["warnings"] = warnings
    return jsonify(body)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
