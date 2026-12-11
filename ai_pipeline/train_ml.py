"""
Train the 22-feature liver cirrhosis stage classifier ensemble.

Sources
-------
  datasets/final_train.csv   — 16 524 SMOTENC-balanced rows, 4 classes (0-3)

Models trained
--------------
  XGBoost        (xgb_model.pkl)   weight 0.30
  LightGBM       (lgbm_model.pkl)  weight 0.30
  GradientBoosting (gb_model.pkl)  weight 0.25
  RandomForest   (rf_model.pkl)    weight 0.15

After training, ALL models are always promoted to backend/models/.

Usage
-----
  python ai_pipeline/train_ml.py
"""

import json
import logging
import shutil
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[1]
DATA_PATH  = ROOT / "datasets" / "final_train.csv"
MODELS_DIR = ROOT / "backend" / "models"

# ── Feature schema (must match prepare_dataset.py and models_handler.py) ─────
FEATURES = [
    "Age", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema",
    "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
    "SGOT", "Tryglicerides", "Platelets", "Prothrombin",
    "N_Days", "Log_NDays",
    "FIB4", "APRI", "ALBI", "Bili_Alb", "PT_proxy",
]

STAGE_LABELS = {
    "0": "Stage 1 - Mild Fibrosis",
    "1": "Stage 2 - Moderate Fibrosis",
    "2": "Stage 3 - Severe Fibrosis",
    "3": "Stage 4 - Cirrhosis",
}

ENSEMBLE_WEIGHTS = {
    "xgb_model":  0.30,
    "lgbm_model": 0.30,
    "gb_model":   0.25,
    "rf_model":   0.15,
}


# ── Data loading ──────────────────────────────────────────────────────────────

def load_dataset():
    """Load final_train.csv and return X, y with 22 features."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH}\n"
            "Run ai_pipeline/prepare_dataset.py first."
        )
    df = pd.read_csv(DATA_PATH)

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features in training data: {missing}")

    X = df[FEATURES].copy().astype(np.float32)
    y = df["Stage"].astype(int).values

    # Clip derived features to same bounds used in models_handler
    X["FIB4"]     = X["FIB4"].clip(0, 50)
    X["APRI"]     = X["APRI"].clip(0, 20)
    X["ALBI"]     = X["ALBI"].clip(-4, 2)
    X["Bili_Alb"] = X["Bili_Alb"].clip(0, 30)
    X["PT_proxy"] = X["PT_proxy"].clip(0.5, 2.5)

    logger.info("Dataset: %d rows, %d features", len(df), len(FEATURES))
    dist = pd.Series(y).value_counts().sort_index().to_dict()
    logger.info("Stage distribution: %s", dist)
    return X, y


# ── Model definitions ─────────────────────────────────────────────────────────

def build_models():
    """
    Return dict of {name: model} with tuned hyperparameters.
    Parameters chosen for the balanced 16k dataset — prioritise per-class F1
    over raw accuracy so minority patterns (Stage 1 real data) are learned.
    """
    return {
        "xgb_model": xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=4,
            eval_metric="mlogloss",
            tree_method="hist",
            n_estimators=400,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            use_label_encoder=False,
        ),
        "lgbm_model": lgb.LGBMClassifier(
            objective="multiclass",
            num_class=4,
            metric="multi_logloss",
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=50,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "gb_model": HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=20,
            l2_regularization=0.5,
            random_state=42,
        ),
        "rf_model": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }


# ── Training helpers ──────────────────────────────────────────────────────────

def ensemble_predict_proba(models: dict, scaler: StandardScaler, X: np.ndarray):
    """Weighted soft-vote across all trained models."""
    probas  = []
    weights = []
    for name, model in models.items():
        X_s = scaler.transform(X)
        X_s = np.clip(X_s, -4, 4)       # same clip used in models_handler
        p = model.predict_proba(X_s)
        probas.append(p)
        weights.append(ENSEMBLE_WEIGHTS[name])
    total_w = sum(weights)
    blended = sum(w * p for w, p in zip(weights, probas)) / total_w
    return blended / blended.sum(axis=1, keepdims=True)


def cv_score(model, X_scaled: np.ndarray, y: np.ndarray, cv=5) -> float:
    """Return mean stratified k-fold accuracy."""
    skf    = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_scaled, y, cv=skf,
                              scoring="accuracy", n_jobs=-1)
    return float(scores.mean())


# ── Main training ─────────────────────────────────────────────────────────────

def train():
    logger.info("=" * 60)
    logger.info("TRAINING 22-FEATURE LIVER CIRRHOSIS ENSEMBLE")
    logger.info("=" * 60)

    X, y = load_dataset()

    # Impute and scale on full dataset first (for final model),
    # then split for hold-out evaluation.
    imputer   = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    scaler    = StandardScaler()
    X_scaled  = scaler.fit_transform(X_imputed)
    X_scaled  = np.clip(X_scaled, -4, 4)

    X_train_s, X_test_s, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42, stratify=y
    )
    logger.info("Train: %d  Test: %d", len(y_train), len(y_test))

    models      = build_models()
    cv_scores   = {}
    trained     = {}

    for name, model in models.items():
        logger.info("Training %s ...", name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train_s, y_train)
        cv    = cv_score(model, X_train_s, y_train, cv=5)
        cv_scores[name] = round(cv, 4)
        trained[name]   = model
        logger.info("  %s: CV acc=%.4f", name, cv)

    # Ensemble evaluation on held-out test set
    probas  = []
    weights = []
    for name, model in trained.items():
        probas.append(model.predict_proba(X_test_s))
        weights.append(ENSEMBLE_WEIGHTS[name])
    total_w     = sum(weights)
    blended     = sum(w * p for w, p in zip(weights, probas)) / total_w
    blended    /= blended.sum(axis=1, keepdims=True)
    y_pred      = np.argmax(blended, axis=1)

    accuracy    = float(accuracy_score(y_test, y_pred))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    try:
        auc = float(roc_auc_score(
            y_test, blended, multi_class="ovr", average="weighted"
        ))
    except Exception:
        auc = 0.0

    report = classification_report(
        y_test, y_pred,
        labels=[0, 1, 2, 3],
        target_names=["Stage1", "Stage2", "Stage3", "Stage4"],
        zero_division=0,
    )

    logger.info("\n%s", "=" * 60)
    logger.info("ENSEMBLE RESULTS ON HELD-OUT TEST SET")
    logger.info("  Accuracy     : %.4f (%.1f%%)", accuracy, accuracy * 100)
    logger.info("  Weighted F1  : %.4f", f1_weighted)
    logger.info("  Weighted AUC : %.4f", auc)
    logger.info("\nPer-class report:\n%s", report)

    # ── Refit on ALL data before saving ───────────────────────────────────
    logger.info("Refitting on full dataset before saving...")
    for name, model in trained.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_scaled, y)
        logger.info("  %s refitted on %d rows", name, len(y))

    # ── XGBoost feature importance ─────────────────────────────────────────
    xgb_model = trained.get("xgb_model")
    feature_importance = {}
    if xgb_model is not None:
        fi = xgb_model.feature_importances_
        feature_importance = {f: round(float(v), 6) for f, v in zip(FEATURES, fi)}

    # ── Save all models + scaler ───────────────────────────────────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler,  MODELS_DIR / "symptom_scaler.pkl")
    logger.info("Saved symptom_scaler.pkl")

    for name, model in trained.items():
        out = MODELS_DIR / f"{name}.pkl"
        joblib.dump(model, out)
        logger.info("Saved %s", out.name)

    # ── Save metadata ──────────────────────────────────────────────────────
    metadata = {
        "features":          FEATURES,
        "n_features":        len(FEATURES),
        "n_classes":         4,
        "stage_labels":      STAGE_LABELS,
        "dataset":           str(DATA_PATH.relative_to(ROOT)),
        "total_samples":     int(len(y)),
        "train_size":        int(len(y_train)),
        "test_size":         int(len(y_test)),
        "accuracy_test":     round(accuracy, 6),
        "f1_weighted":       round(f1_weighted, 6),
        "auc_weighted":      round(auc, 6),
        "cv_accuracy_by_model": cv_scores,
        "ensemble_weights":  ENSEMBLE_WEIGHTS,
        "feature_importance": feature_importance,
    }
    meta_path = MODELS_DIR / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved model_metadata.json  (accuracy=%.1f%%)", accuracy * 100)

    # ── Save results summary ───────────────────────────────────────────────
    results_path = MODELS_DIR / "retraining_results.json"
    results_path.write_text(json.dumps({
        **metadata,
        "classification_report": report,
    }, indent=2), encoding="utf-8")

    logger.info("\n%s", "=" * 60)
    logger.info("ALL MODELS PROMOTED TO backend/models/")
    logger.info("Accuracy: %.1f%%   F1: %.4f   AUC: %.4f",
                accuracy * 100, f1_weighted, auc)
    logger.info("=" * 60)
    return metadata


if __name__ == "__main__":
    train()
