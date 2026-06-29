"""
=============================================================
  CropCast — Flask REST API
=============================================================
  Serves the ML prediction API AND the frontend dashboard
  from a single process — no separate http.server needed.

  RUN:
    cd cropcast/
    python app.py

  Then open:  http://localhost:8080
=============================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Ensure config is importable from any working directory ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config.settings import (
    CROP_TYPES, SOIL_TYPES, REGIONS,
    FEATURE_RANGES, CONFIDENCE_LEVEL,
    CONF_THRESHOLDS, MODEL_DIR, ARTEFACT_FILES,
    API_HOST, API_PORT, API_DEBUG,
    TEMPLATES_DIR, STATIC_DIR,
)

# ════════════════════════════════════════════════════════
# LOAD MODELS
# ════════════════════════════════════════════════════════

DEMO_MODE = False

try:
    best_model = joblib.load(os.path.join(MODEL_DIR, ARTEFACT_FILES["best_model"]))
    rf_model   = joblib.load(os.path.join(MODEL_DIR, ARTEFACT_FILES["rf_model"]))
    scaler     = joblib.load(os.path.join(MODEL_DIR, ARTEFACT_FILES["scaler"]))
    encoders   = joblib.load(os.path.join(MODEL_DIR, ARTEFACT_FILES["encoders"]))
    feat_cols  = joblib.load(os.path.join(MODEL_DIR, ARTEFACT_FILES["feat_cols"]))
    print("✅  Models loaded from artefacts.")
except FileNotFoundError:
    print("⚠️   model_artefacts/ not found — running in DEMO mode.")
    print("    Run  python ml_pipeline.py  first to train models.")
    DEMO_MODE = True


# ════════════════════════════════════════════════════════
# FLASK APP
# ════════════════════════════════════════════════════════

app = Flask(
    __name__,
    template_folder=TEMPLATES_DIR,
    static_folder=STATIC_DIR,
)
CORS(app)


# ════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════

def validate_input(data: dict) -> tuple:
    """Validate and parse a single prediction request body.

    Returns (parsed_dict, error_string).
    error_string is "" on success.
    """
    required_fields = (
        ["crop_type", "soil_type", "region"]
        + list(FEATURE_RANGES.keys())
    )
    for field in required_fields:
        if field not in data:
            return None, f"Missing required field: '{field}'"

    if data["crop_type"] not in CROP_TYPES:
        return None, f"crop_type must be one of {CROP_TYPES}"
    if data["soil_type"] not in SOIL_TYPES:
        return None, f"soil_type must be one of {SOIL_TYPES}"
    if data["region"] not in REGIONS:
        return None, f"region must be one of {REGIONS}"

    parsed = {k: data[k] for k in ["crop_type", "soil_type", "region"]}
    for field, (lo, hi) in FEATURE_RANGES.items():
        try:
            v = float(data[field])
        except (TypeError, ValueError):
            return None, f"'{field}' must be a number"
        if not (lo <= v <= hi):
            return None, f"'{field}' out of range [{lo}, {hi}]"
        parsed[field] = v

    return parsed, ""


def build_feature_row(parsed: dict) -> np.ndarray:
    """Convert a validated input dict → scaled feature row for the model."""
    row = {
        "Crop_Type_enc"  : encoders["crop"].transform([parsed["crop_type"]])[0],
        "Soil_Type_enc"  : encoders["soil"].transform([parsed["soil_type"]])[0],
        "Region_enc"     : encoders["region"].transform([parsed["region"]])[0],
        "Rainfall_mm"    : parsed["rainfall_mm"],
        "Temperature_C"  : parsed["temperature_c"],
        "Humidity_pct"   : parsed["humidity_pct"],
        "Soil_pH"        : parsed["soil_ph"],
        "Nitrogen_kg"    : parsed["nitrogen_kg"],
        "Phosphorus_kg"  : parsed["phosphorus_kg"],
        "Potassium_kg"   : parsed["potassium_kg"],
        "Fertilizer_kg"  : parsed["fertilizer_kg"],
        "Pesticide_kg"   : parsed["pesticide_kg"],
        "Area_ha"        : parsed["area_ha"],
    }
    df_row = pd.DataFrame([row])[feat_cols]
    return scaler.transform(df_row)


def rf_uncertainty(X_row: np.ndarray) -> dict:
    """Compute 90% prediction interval from all RF tree estimators."""
    preds = np.array([t.predict(X_row)[0] for t in rf_model.estimators_])
    alpha = 1 - CONFIDENCE_LEVEL
    return {
        "mean"      : float(preds.mean()),
        "std"       : float(preds.std()),
        "lower"     : float(np.percentile(preds, 100 * alpha / 2)),
        "upper"     : float(np.percentile(preds, 100 * (1 - alpha / 2))),
        "confidence": CONFIDENCE_LEVEL,
    }


def confidence_label(uncertainty: dict) -> str:
    """Map coefficient of variation to High / Medium / Low."""
    cv = uncertainty["std"] / max(uncertainty["mean"], 0.01)
    if cv < CONF_THRESHOLDS["High"]:
        return "High"
    if cv < CONF_THRESHOLDS["Medium"]:
        return "Medium"
    return "Low"


def demo_predict(parsed: dict) -> dict:
    """Return a plausible demo prediction when real models are absent."""
    base = {
        "Rice": 4.5, "Wheat": 3.2, "Maize": 5.8,
        "Soybean": 2.8, "Cotton": 2.1, "Sugarcane": 60.0, "Barley": 3.0,
    }
    y = base[parsed["crop_type"]] + np.random.normal(0, 0.2)
    return {
        "yield_ton_ha" : round(float(y), 3),
        "uncertainty"  : {
            "mean": round(float(y), 3), "std": 0.25,
            "lower": round(y - 0.5, 3), "upper": round(y + 0.5, 3),
            "confidence": CONFIDENCE_LEVEL,
        },
        "confidence_label" : "Medium",
        "model_used"       : "DemoModel",
        "demo_mode"        : True,
    }


# ════════════════════════════════════════════════════════
# ROUTES — FRONTEND
# ════════════════════════════════════════════════════════

@app.route("/")
def index():
    """Serve the main dashboard HTML."""
    return send_from_directory(TEMPLATES_DIR, "dashboard_v2.html")


@app.route("/static/<path:filename>")
def serve_static(filename):
    """Serve JS / CSS assets."""
    return send_from_directory(STATIC_DIR, filename)


# ════════════════════════════════════════════════════════
# ROUTES — API
# ════════════════════════════════════════════════════════

@app.route("/health", methods=["GET"])
def health():
    """Health check — used by the dashboard status indicator."""
    return jsonify({"status": "ok", "demo_mode": DEMO_MODE})


@app.route("/model_info", methods=["GET"])
def model_info():
    """Return model metadata and valid input options."""
    return jsonify({
        "crop_types" : CROP_TYPES,
        "soil_types" : SOIL_TYPES,
        "regions"    : REGIONS,
        "demo_mode"  : DEMO_MODE,
        "model"      : (type(best_model).__name__ if not DEMO_MODE
                        else "DemoModel"),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """Single prediction endpoint.

    Accepts JSON body, returns yield + uncertainty.
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON body"}), 400

    parsed, err = validate_input(data)
    if err:
        return jsonify({"error": err}), 422

    if DEMO_MODE:
        return jsonify(demo_predict(parsed))

    X          = build_feature_row(parsed)
    yield_pred = float(best_model.predict(X)[0])
    unc        = rf_uncertainty(X)

    return jsonify({
        "yield_ton_ha"     : round(yield_pred, 3),
        "uncertainty"      : unc,
        "confidence_label" : confidence_label(unc),
        "model_used"       : type(best_model).__name__,
        "demo_mode"        : False,
    })


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """Batch prediction endpoint — accepts a JSON array of inputs."""
    data = request.get_json(silent=True)
    if not isinstance(data, list):
        return jsonify({"error": "Expected a JSON array of input objects"}), 400

    outputs = []
    for i, item in enumerate(data):
        parsed, err = validate_input(item)
        if err:
            outputs.append({"index": i, "error": err})
            continue

        if DEMO_MODE:
            outputs.append({"index": i, **demo_predict(parsed)})
            continue

        X = build_feature_row(parsed)
        outputs.append({
            "index"        : i,
            "yield_ton_ha" : round(float(best_model.predict(X)[0]), 3),
            "uncertainty"  : rf_uncertainty(X),
        })

    return jsonify(outputs)


# ════════════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🌾  CropCast API starting …")
    print(f"\n    ✅ Open in browser → http://localhost:{API_PORT}\n")
    print(f"    POST /predict        →  single prediction")
    print(f" 
    POST /predict_batch  →  batch predictions")
    print(f"    GET  /health         →  health check")
    print(f"    GET  /model_info     →  model metadata")
    app.run(host=API_HOST, port=API_PORT, debug=API_DEBUG)
