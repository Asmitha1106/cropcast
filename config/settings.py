"""
CropCast — Central Configuration
All paths, constants, and model parameters live here.
"""

import os

# ── Paths ──────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR      = os.path.join(BASE_DIR, "model_artefacts")
PLOTS_DIR      = os.path.join(BASE_DIR, "plots")
DATA_DIR       = os.path.join(BASE_DIR, "data")
STATIC_DIR     = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR  = os.path.join(BASE_DIR, "templates")

# ── Dataset ────────────────────────────────────────────
DATA_FILE      = os.path.join(DATA_DIR, "crop_yield_data.csv")
N_SAMPLES      = 2000
RANDOM_SEED    = 42
TEST_SIZE      = 0.20
CV_FOLDS       = 5

# ── Domain constants ───────────────────────────────────
CROP_TYPES = ["Rice", "Wheat", "Maize", "Soybean", "Cotton", "Sugarcane", "Barley"]
SOIL_TYPES = ["Loamy", "Sandy", "Clay", "Silty", "Peaty"]
REGIONS    = ["North", "South", "East", "West", "Central"]

# ── Feature input ranges (for validation) ─────────────
FEATURE_RANGES = {
    "rainfall_mm"   : (0,    3000),
    "temperature_c" : (-10,  60),
    "humidity_pct"  : (0,    100),
    "soil_ph"       : (0,    14),
    "nitrogen_kg"   : (0,    500),
    "phosphorus_kg" : (0,    300),
    "potassium_kg"  : (0,    300),
    "fertilizer_kg" : (0,    1000),
    "pesticide_kg"  : (0,    20),
    "area_ha"       : (0.01, 10000),
}

# ── Uncertainty ────────────────────────────────────────
CONFIDENCE_LEVEL  = 0.90
MC_ITERATIONS     = 500
MC_NOISE_STD      = 0.05

CONF_THRESHOLDS = {
    "High"   : 0.05,   # CV < 5%
    "Medium" : 0.12,   # CV < 12%
    # else → Low
}

# ── API ────────────────────────────────────────────────
API_HOST  = "0.0.0.0"
API_PORT  = 8080
API_DEBUG = True

# ── Model artefact filenames ───────────────────────────
ARTEFACT_FILES = {
    "best_model" : "best_model.pkl",
    "rf_model"   : "rf_model.pkl",
    "scaler"     : "scaler.pkl",
    "encoders"   : "encoders.pkl",
    "feat_cols"  : "feature_cols.pkl",
}
