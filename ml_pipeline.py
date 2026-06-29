"""
=============================================================
  CropCast — ML Pipeline
=============================================================
  Trains 7 regression models on synthetic crop yield data,
  evaluates with cross-validation, quantifies uncertainty
  via ensemble prediction intervals + Monte Carlo dropout,
  saves plots and model artefacts.

  RUN:
    cd cropcast/
    python ml_pipeline.py

  OUTPUT:
    data/crop_yield_data.csv
    plots/  (5 PNGs)
    model_artefacts/  (5 .pkl files)
=============================================================
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, BayesianRidge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
)
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Make imports work whether run from project root or subfolder ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config.settings import (
    CROP_TYPES, SOIL_TYPES, REGIONS,
    N_SAMPLES, RANDOM_SEED, TEST_SIZE, CV_FOLDS,
    DATA_FILE, PLOTS_DIR, MODEL_DIR, DATA_DIR,
    ARTEFACT_FILES,
)

warnings.filterwarnings("ignore")
np.random.seed(RANDOM_SEED)


# ════════════════════════════════════════════════════════
# 1.  SYNTHETIC DATASET GENERATION
# ════════════════════════════════════════════════════════

def generate_dataset(n: int = N_SAMPLES) -> pd.DataFrame:
    """
    Generate a physics-inspired synthetic crop yield dataset.
    Replace this function with a real CSV loader for production use.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    crop = rng.choice(CROP_TYPES, n)
    soil = rng.choice(SOIL_TYPES, n)
    reg  = rng.choice(REGIONS, n)

    rain  = rng.normal(800,  200, n).clip(200,  1800)
    temp  = rng.normal(25,   5,   n).clip(10,   45)
    hum   = rng.normal(65,   15,  n).clip(20,   100)
    ph    = rng.normal(6.5,  1.0, n).clip(4.0,  9.0)
    nitro = rng.normal(50,   15,  n).clip(10,   120)
    phos  = rng.normal(30,   10,  n).clip(5,    80)
    pota  = rng.normal(40,   12,  n).clip(10,   100)
    fert  = rng.normal(150,  40,  n).clip(50,   350)
    area  = rng.uniform(0.5, 20,  n)
    pest  = rng.normal(1.5,  0.5, n).clip(0.1,  5.0)

    base_yield = {
        "Rice": 4.5, "Wheat": 3.2, "Maize": 5.8,
        "Soybean": 2.8, "Cotton": 2.1, "Sugarcane": 60.0, "Barley": 3.0,
    }
    base = np.array([base_yield[c] for c in crop])

    rain_eff = np.where(rain < 500, -0.5, np.where(rain > 1400, -0.3,  0.3))
    temp_eff = np.where(temp < 15,  -0.4, np.where(temp > 38,   -0.6,  0.2))
    ph_eff   = np.where((ph >= 6) & (ph <= 7.5), 0.25, -0.15)
    nut_eff  = 0.005 * nitro + 0.003 * phos + 0.004 * pota
    fert_eff = 0.004 * fert
    hum_eff  = np.where((hum >= 50) & (hum <= 80), 0.1, -0.1)
    noise    = rng.normal(0, 0.3, n)

    y = (base + rain_eff + temp_eff + ph_eff + nut_eff
         + fert_eff + hum_eff + noise).clip(0.5, 100)

    return pd.DataFrame({
        "Crop_Type"   : crop,
        "Soil_Type"   : soil,
        "Region"      : reg,
        "Rainfall_mm" : rain.round(2),
        "Temperature_C": temp.round(2),
        "Humidity_pct": hum.round(2),
        "Soil_pH"     : ph.round(2),
        "Nitrogen_kg" : nitro.round(2),
        "Phosphorus_kg": phos.round(2),
        "Potassium_kg": pota.round(2),
        "Fertilizer_kg": fert.round(2),
        "Pesticide_kg": pest.round(2),
        "Area_ha"     : area.round(2),
        "Yield_ton_ha": y.round(3),
    })


# ════════════════════════════════════════════════════════
# 2.  PREPROCESSING
# ════════════════════════════════════════════════════════

def preprocess(df: pd.DataFrame):
    """
    Encode categorical features and scale numerics.

    Returns:
        X_scaled   : pd.DataFrame — scaled feature matrix
        y          : pd.Series   — target (Yield_ton_ha)
        scaler     : StandardScaler (fitted)
        encoders   : dict of LabelEncoders
        feat_cols  : list[str]
    """
    df = df.copy()

    le_crop   = LabelEncoder().fit(CROP_TYPES)
    le_soil   = LabelEncoder().fit(SOIL_TYPES)
    le_region = LabelEncoder().fit(REGIONS)

    df["Crop_Type_enc"] = le_crop.transform(df["Crop_Type"])
    df["Soil_Type_enc"] = le_soil.transform(df["Soil_Type"])
    df["Region_enc"]    = le_region.transform(df["Region"])

    feat_cols = [
        "Crop_Type_enc", "Soil_Type_enc", "Region_enc",
        "Rainfall_mm", "Temperature_C", "Humidity_pct", "Soil_pH",
        "Nitrogen_kg", "Phosphorus_kg", "Potassium_kg",
        "Fertilizer_kg", "Pesticide_kg", "Area_ha",
    ]

    X = df[feat_cols]
    y = df["Yield_ton_ha"]

    scaler   = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feat_cols)
    encoders = {"crop": le_crop, "soil": le_soil, "region": le_region}

    return X_scaled, y, scaler, encoders, feat_cols


# ════════════════════════════════════════════════════════
# 3.  MODEL DEFINITIONS
# ════════════════════════════════════════════════════════

def get_models() -> dict:
    """Return a dict of all candidate models."""
    return {
        "Linear Regression" : LinearRegression(),
        "Bayesian Ridge"    : BayesianRidge(),
        "Decision Tree"     : DecisionTreeRegressor(max_depth=8, random_state=RANDOM_SEED),
        "Random Forest"     : RandomForestRegressor(
                                  n_estimators=150, max_depth=12,
                                  random_state=RANDOM_SEED, n_jobs=-1),
        "Extra Trees"       : ExtraTreesRegressor(
                                  n_estimators=150,
                                  random_state=RANDOM_SEED, n_jobs=-1),
        "SVR"               : SVR(kernel="rbf", C=10, epsilon=0.2),
        "Gradient Boosting" : GradientBoostingRegressor(
                                  n_estimators=200, learning_rate=0.08,
                                  max_depth=5, random_state=RANDOM_SEED),
    }


# ════════════════════════════════════════════════════════
# 4.  TRAINING & EVALUATION
# ════════════════════════════════════════════════════════

def evaluate_models(X_train, X_test, y_train, y_test) -> dict:
    """
    Train every model, compute MAE / RMSE / R² / CV-R².

    Returns:
        results : dict  {model_name: {model, MAE, RMSE, R2, CV_R2, y_pred}}
    """
    models  = get_models()
    results = {}
    kf      = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    print(f"\n{'Model':<22}{'MAE':>8}{'RMSE':>9}{'R²':>8}  {'CV-R²':>9}")
    print("=" * 58)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2   = r2_score(y_test, y_pred)
        cv   = cross_val_score(
                   model, X_train, y_train,
                   cv=kf, scoring="r2", n_jobs=-1).mean()

        results[name] = {
            "model"  : model,
            "MAE"    : mae,
            "RMSE"   : rmse,
            "R2"     : r2,
            "CV_R2"  : cv,
            "y_pred" : y_pred,
        }
        print(f"{name:<22}{mae:>8.4f}{rmse:>9.4f}{r2:>8.4f}  {cv:>9.4f}")

    print("=" * 58)
    return results


# ════════════════════════════════════════════════════════
# 5.  UNCERTAINTY QUANTIFICATION
# ════════════════════════════════════════════════════════

def predict_with_uncertainty(rf, X_test, conf: float = 0.90):
    """
    Build prediction intervals from the RF tree ensemble.

    Returns:
        mean, std, lower, upper, width  (all np.ndarrays)
    """
    tree_preds = np.array([t.predict(X_test) for t in rf.estimators_])
    alpha      = 1 - conf
    lower      = np.percentile(tree_preds, 100 * alpha / 2,       axis=0)
    upper      = np.percentile(tree_preds, 100 * (1 - alpha / 2), axis=0)
    return (
        tree_preds.mean(0),
        tree_preds.std(0),
        lower,
        upper,
        upper - lower,
    )


def monte_carlo(model, X_sample: np.ndarray,
                noise_std: float = 0.05, n_iter: int = 500) -> dict:
    """
    Simulate input uncertainty via Gaussian noise injection.

    Returns dict with base, mean, std, p5, p95.
    """
    base  = model.predict(X_sample)[0]
    preds = np.array([
        model.predict(X_sample + np.random.normal(0, noise_std, X_sample.shape))[0]
        for _ in range(n_iter)
    ])
    return {
        "base" : float(base),
        "mean" : float(preds.mean()),
        "std"  : float(preds.std()),
        "p5"   : float(np.percentile(preds, 5)),
        "p95"  : float(np.percentile(preds, 95)),
    }


# ════════════════════════════════════════════════════════
# 6.  PLOTTING
# ════════════════════════════════════════════════════════

def plot_all(df, results, X_test, y_test, feat_cols,
             out: str = PLOTS_DIR) -> None:
    """Save 5 diagnostic plots to the plots/ directory."""
    os.makedirs(out, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    df2 = df[df.Crop_Type != "Sugarcane"]   # exclude outlier scale

    # 1 — EDA
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    sns.boxplot(data=df2, x="Crop_Type", y="Yield_ton_ha",
                ax=ax[0], palette="Set2")
    ax[0].set(title="Yield Distribution by Crop",
              xlabel="Crop", ylabel="Yield (ton/ha)")
    ax[0].tick_params(axis="x", rotation=30)

    cols = ["Rainfall_mm", "Temperature_C", "Humidity_pct",
            "Soil_pH", "Nitrogen_kg", "Fertilizer_kg", "Yield_ton_ha"]
    sns.heatmap(df2[cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", ax=ax[1], linewidths=0.5)
    ax[1].set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "1_eda.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # 2 — Model comparison
    names = list(results.keys())
    c     = sns.color_palette("Set1", len(names))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax2, (vals, ttl) in zip(axes, [
        ([results[n]["R2"]   for n in names], "R² (↑ better)"),
        ([results[n]["MAE"]  for n in names], "MAE (↓ better)"),
        ([results[n]["RMSE"] for n in names], "RMSE (↓ better)"),
    ]):
        bars = ax2.bar(range(len(names)), vals, color=c, edgecolor="white")
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax2.set_title(ttl)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2,
                     b.get_height() + 0.001,
                     f"{v:.3f}", ha="center", fontsize=7)
    plt.suptitle("Model Performance Comparison",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "2_model_comparison.png"),
                dpi=120, bbox_inches="tight")
    plt.close()

    # 3 — Actual vs Predicted
    best = max(results, key=lambda n: results[n]["R2"])
    yp   = results[best]["y_pred"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_test, yp, alpha=0.4, s=15, color="steelblue")
    lims = [min(y_test.min(), yp.min()), max(y_test.max(), yp.max())]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Perfect fit")
    axes[0].set(xlabel="Actual (ton/ha)", ylabel="Predicted (ton/ha)",
                title=f"{best}  R²={results[best]['R2']:.4f}")
    axes[0].legend()
    res = y_test.values - yp
    axes[1].hist(res, bins=50, color="coral", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="black", linestyle="--", lw=1.5)
    axes[1].set(xlabel="Residual (ton/ha)", ylabel="Count",
                title=f"{best} — Residuals")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "3_actual_vs_predicted.png"),
                dpi=120, bbox_inches="tight")
    plt.close()

    # 4 — Uncertainty intervals
    rf = results["Random Forest"]["model"]
    m, s, lo, hi, _ = predict_with_uncertainty(rf, X_test)
    idx = y_test.values.argsort()[:100]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(range(100), lo[idx], hi[idx],
                    alpha=0.25, color="royalblue", label="90% PI")
    ax.plot(range(100), m[idx], color="royalblue", lw=1.5, label="RF Prediction")
    ax.scatter(range(100), y_test.values[idx],
               s=18, color="tomato", zorder=5, label="Actual")
    ax.set(xlabel="Sample", ylabel="Yield (ton/ha)",
           title="RF Prediction Intervals (90% Confidence)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "4_uncertainty.png"),
                dpi=120, bbox_inches="tight")
    plt.close()

    # 5 — Feature importance
    imp = rf.feature_importances_
    fd  = (pd.DataFrame({"Feature": feat_cols, "Importance": imp})
             .sort_values("Importance"))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(fd["Feature"], fd["Importance"],
            color=sns.color_palette("viridis", len(fd)))
    ax.set(title="RF Feature Importances",
           xlabel="Mean Decrease in Impurity")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "5_feature_importance.png"),
                dpi=120, bbox_inches="tight")
    plt.close()

    print(f"✅  Plots saved → '{out}/'")


# ════════════════════════════════════════════════════════
# 7.  SAVE ARTEFACTS
# ════════════════════════════════════════════════════════

def save_artefacts(results, scaler, encoders, feat_cols,
                   out: str = MODEL_DIR) -> None:
    """Persist the best model, RF model, scaler, encoders, and feature list."""
    os.makedirs(out, exist_ok=True)
    best = max(results, key=lambda n: results[n]["R2"])

    joblib.dump(results[best]["model"],           os.path.join(out, ARTEFACT_FILES["best_model"]))
    joblib.dump(results["Random Forest"]["model"],os.path.join(out, ARTEFACT_FILES["rf_model"]))
    joblib.dump(scaler,                           os.path.join(out, ARTEFACT_FILES["scaler"]))
    joblib.dump(encoders,                         os.path.join(out, ARTEFACT_FILES["encoders"]))
    joblib.dump(feat_cols,                        os.path.join(out, ARTEFACT_FILES["feat_cols"]))

    print(f"✅  Artefacts saved → '{out}/'")
    print(f"    Best model: {best}  |  R² = {results[best]['R2']:.4f}")


# ════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🌾  CropCast — ML Pipeline")
    print("=" * 45)

    print("\n[1/6] Generating dataset …")
    os.makedirs(DATA_DIR, exist_ok=True)
    df = generate_dataset()
    df.to_csv(DATA_FILE, index=False)
    print(f"      Rows: {len(df)}  |  Saved → {DATA_FILE}")

    print("\n[2/6] Preprocessing …")
    X, y, scaler, encoders, feat_cols = preprocess(df)
    X_train, X_test, y_train, y_test  = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    print(f"      Train: {X_train.shape}  |  Test: {X_test.shape}")

    print("\n[3/6] Training & evaluating models …")
    results = evaluate_models(X_train, X_test, y_train, y_test)

    print("\n[4/6] Prediction intervals (Random Forest ensemble) …")
    rf = results["Random Forest"]["model"]
    m, s, lo, hi, w = predict_with_uncertainty(rf, X_test)
    cov = np.mean((y_test.values >= lo) & (y_test.values <= hi))
    print(f"      Coverage: {cov * 100:.1f}%  |  Mean width: {w.mean():.3f} ton/ha")

    print("\n[5/6] Monte Carlo uncertainty (500 iterations) …")
    mc = monte_carlo(rf, X_test.iloc[[0]].values)
    print(f"      Base={mc['base']:.3f}  MC mean={mc['mean']:.3f}"
          f"±{mc['std']:.3f}  90%PI=[{mc['p5']:.3f}, {mc['p95']:.3f}]")

    print("\n[6/6] Saving plots and model artefacts …")
    plot_all(df, results, X_test, y_test, feat_cols)
    save_artefacts(results, scaler, encoders, feat_cols)

    print("\n🎉  Pipeline complete!")
