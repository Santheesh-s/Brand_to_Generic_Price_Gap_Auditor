"""
03_driver_model.py
------------------
Train explainable ML models (Linear Regression baseline vs XGBoost Regressor)
using ONLY non-price features to predict log(price_premium_ratio).
Generate SHAP global summary and feature importance bar plots.

Outputs:
    - outputs/model_metrics.json
    - outputs/shap_summary.png
    - outputs/shap_bar.png
    - outputs/xgb_driver_model.joblib
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Build ONLY non-price features to predict y = log(price_premium_ratio).
    Features:
      - manufacturer_name (frequency-encoded + top-30 categorical)
      - competing_brand_count
      - dosage_form
      - num_ingredients
      - is_fdc
      - therapeutic_category
    """
    valid = df[
        df["price_premium_ratio"].notna()
        & np.isfinite(df["price_premium_ratio"])
        & (df["price_premium_ratio"] > 0)
    ].copy()

    # Cap extreme parsing outliers in target only at 99.9th percentile for stable training?
    # Keep raw rows for honest reporting, just clip extreme > 100x impossible ratio errors if any.
    valid = valid[valid["price_premium_ratio"] <= 500].copy()

    y = np.log(valid["price_premium_ratio"].astype(float))

    # Frequency encoding for manufacturer (non-price feature)
    mfg_counts = valid["manufacturer_name"].value_counts()
    top_mfgs = set(mfg_counts.head(30).index)

    X = pd.DataFrame(index=valid.index)
    X["manufacturer_freq"] = valid["manufacturer_name"].map(mfg_counts).astype(float)
    X["manufacturer_top"] = valid["manufacturer_name"].where(valid["manufacturer_name"].isin(top_mfgs), "Other")
    X["competing_brand_count"] = valid["competing_brand_count"].fillna(1).astype(float)
    X["num_ingredients"] = valid["num_ingredients"].fillna(1).astype(float)
    X["is_fdc"] = valid["is_fdc"].fillna(0).astype(int)
    X["dosage_form"] = valid["dosage_form"].fillna("other").astype(str)
    X["therapeutic_category"] = valid["therapeutic_category"].fillna("Other / General").astype(str)

    meta = {
        "rows_used": int(len(valid)),
        "top_manufacturers": sorted(top_mfgs),
        "numeric_features": ["manufacturer_freq", "competing_brand_count", "num_ingredients", "is_fdc"],
        "categorical_features": ["dosage_form", "therapeutic_category", "manufacturer_top"],
    }
    return X, y, meta


def main() -> None:
    print("=" * 70)
    print("STEP 3: Training Explainable Price-Premium Driver Model + SHAP")
    print("=" * 70)

    df = pd.read_csv(OUTPUT_DIR / "scored_medicines.csv", low_memory=False)
    X, y, meta = build_feature_matrix(df)
    print(f"Prepared {len(X):,} valid rows | Target mean(log ratio)={y.mean():.4f}, std={y.std():.4f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    num_cols = meta["numeric_features"]
    cat_cols = meta["categorical_features"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )

    # 1. Baseline: Linear Regression (Ridge with tiny alpha for numerical stability on one-hot cols)
    print("\nTraining Linear Regression baseline...")
    lr_pipe = Pipeline([
        ("prep", preprocessor),
        ("model", Ridge(alpha=1.0)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_pred = lr_pipe.predict(X_test)
    lr_rmse = float(np.sqrt(mean_squared_error(y_test, lr_pred)))
    lr_r2 = float(r2_score(y_test, lr_pred))
    print(f"  Linear Regression -> RMSE: {lr_rmse:.4f} | R²: {lr_r2:.4f}")

    # 2. XGBoost Regressor
    print("\nTraining XGBoost Regressor...")
    xgb_prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    X_train_enc = xgb_prep.fit_transform(X_train)
    X_test_enc = xgb_prep.transform(X_test)

    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in xgb_prep.get_feature_names_out()
    ]

    xgb_model = XGBRegressor(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_model.fit(X_train_enc, y_train)
    xgb_pred = xgb_model.predict(X_test_enc)
    xgb_rmse = float(np.sqrt(mean_squared_error(y_test, xgb_pred)))
    xgb_r2 = float(r2_score(y_test, xgb_pred))
    print(f"  XGBoost Regressor -> RMSE: {xgb_rmse:.4f} | R²: {xgb_r2:.4f}")

    # Save trained bundle
    model_bundle = {
        "preprocessor": xgb_prep,
        "model": xgb_model,
        "feature_names": feature_names,
        "meta": meta,
    }
    model_path = OUTPUT_DIR / "xgb_driver_model.joblib"
    joblib.dump(model_bundle, model_path)
    print(f"Saved model bundle -> {model_path}")

    # Save metrics JSON
    metrics = {
        "dataset": {
            "total_rows_used": meta["rows_used"],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "target": "log(price_premium_ratio)",
            "features": num_cols + cat_cols,
        },
        "linear_regression": {
            "rmse": round(lr_rmse, 4),
            "r2": round(lr_r2, 4),
        },
        "xgboost": {
            "rmse": round(xgb_rmse, 4),
            "r2": round(xgb_r2, 4),
        },
        "improvement": {
            "rmse_reduction": round(lr_rmse - xgb_rmse, 4),
            "r2_gain": round(xgb_r2 - lr_r2, 4),
        },
    }

    # 3. SHAP Explanations (TreeExplainer on sample of test set for speed & clarity)
    print("\nComputing SHAP values with TreeExplainer...")
    rng = np.random.default_rng(42)
    sample_size = min(3000, len(X_test_enc))
    sample_idx = rng.choice(len(X_test_enc), size=sample_size, replace=False)
    X_sample = X_test_enc[sample_idx]
    X_sample_df = pd.DataFrame(X_sample, columns=feature_names)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_sample_df)

    # Top global feature importances (mean |SHAP|)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:15]
    metrics["top_shap_features"] = [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in top_idx
    ]

    metrics_path = OUTPUT_DIR / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics -> {metrics_path}")

    # Plot 1: SHAP Summary (Beeswarm)
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, X_sample_df, max_display=15, show=False)
    plt.title("SHAP Summary: Drivers of log(Price-Premium Ratio)", fontsize=13, pad=12)
    plt.tight_layout()
    summary_path = OUTPUT_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary plot -> {summary_path}")

    # Plot 2: SHAP Bar (Global Feature Importance)
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(shap_values, X_sample_df, plot_type="bar", max_display=15, show=False)
    plt.title("SHAP Feature Importance (Mean |SHAP Value|)", fontsize=13, pad=12)
    plt.tight_layout()
    bar_path = OUTPUT_DIR / "shap_bar.png"
    plt.savefig(bar_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP bar plot -> {bar_path}")

    print("\nTop 10 SHAP drivers:")
    for item in metrics["top_shap_features"][:10]:
        print(f"  {item['feature']:42s} : {item['mean_abs_shap']:.4f}")


if __name__ == "__main__":
    main()
