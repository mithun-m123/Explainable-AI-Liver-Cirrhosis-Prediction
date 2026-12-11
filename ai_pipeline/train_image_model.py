"""
train_image_model.py
--------------------
Trains an image-based liver fibrosis stage classifier.

Dataset
-------
  datasets/images/ultrasound/liver-fibrosis/Dataset/Dataset/
    F0/  — 2114 images  → class 0  (Stage 1 Mild Fibrosis)
    F1/  —  861 images  → class 1  (Stage 2 Moderate Fibrosis)
    F2/  —  793 images  → class 2  (Stage 3 Severe Fibrosis)
    F3/  —  857 images  → class 3  (Stage 3 Severe Fibrosis, merged with F2)
    F4/  — 1698 images  → class 3  (Stage 4 Cirrhosis)

Label mapping (matches models_handler STAGE_DESCRIPTIONS):
    F0            → 0  (Stage 1)
    F1            → 1  (Stage 2)
    F2 + F3       → 2  (Stage 3)  — F2/F3 are bridging fibrosis; combined to match 4-class schema
    F4            → 3  (Stage 4)

Feature extraction
------------------
Per image we extract a 294-dim vector:
  - HOG  (144-d) : edge/gradient orientations — shape, texture boundaries
  - LBP  ( 64-d) : local binary patterns — microstructure texture
  - GLCM ( 24-d) : grey-level co-occurrence — coarseness, contrast, homogeneity
  - Stats ( 6-d) : mean, std, skewness, kurtosis, Laplacian variance, gradient contrast
  - Hist ( 56-d) : colour histogram (B+G+R, 32-bin each → but grey so R=G=B, deduplicated)

Classifier
----------
  XGBoost  (weight 0.55)  +  RandomForest  (weight 0.45)
  Soft-vote ensemble → argmax → class 0-3

Saves to backend/models/
  image_model.pkl         — the trained soft-vote ensemble dict
  image_scaler.pkl        — StandardScaler fitted on train set
  image_label_encoder.pkl — LabelEncoder (classes: [0,1,2,3])
  image_model_metadata.json

Usage
-----
  python ai_pipeline/train_image_model.py
"""

import json
import logging
import warnings
from pathlib import Path
import sys

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import xgboost as xgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT / "datasets" / "images" / "ultrasound" / "liver-fibrosis" / "Dataset" / "Dataset"
MODELS_DIR = ROOT / "backend" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE   = (128, 128)
EXTS       = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

# F0→0, F1→1, F2→2, F3→2 (bridging fibrosis = severe), F4→3
FOLDER_TO_CLASS = {"F0": 0, "F1": 1, "F2": 2, "F3": 2, "F4": 3}
CLASS_NAMES = {
    0: "Stage 1 - Mild Fibrosis",
    1: "Stage 2 - Moderate Fibrosis",
    2: "Stage 3 - Severe Fibrosis",
    3: "Stage 4 - Cirrhosis",
}


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features(img_path: Path) -> np.ndarray:
    """
    Extract a 294-dim feature vector from one image.
    Returns None if the image cannot be read.
    """
    try:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            img_bgr = np.array(Image.open(img_path).convert("RGB"))
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)
        if img_bgr is None:
            return None

        img_bgr = cv2.resize(img_bgr, IMG_SIZE)
        gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        f32     = gray.astype(np.float32)

        # 1. HOG features (144-d)
        hog_feats = _hog_features(gray)

        # 2. LBP texture histogram (64-d)
        lbp_hist = _lbp_histogram(gray, n_bins=64)

        # 3. GLCM texture (24-d)
        glcm = _glcm_features(gray)

        # 4. Statistical moments (6-d)
        mean    = float(f32.mean())
        std     = float(f32.std()) + 1e-8
        skew    = float(np.mean(((f32 - mean) / std) ** 3))
        kurt    = float(np.mean(((f32 - mean) / std) ** 4))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        dx      = np.diff(f32, axis=1)
        dy      = np.diff(f32, axis=0)
        grad_c  = float(np.mean(dx ** 2) + np.mean(dy ** 2))
        stats   = np.array([mean, std, skew, kurt, lap_var, grad_c], dtype=np.float32)

        # 5. Intensity histogram (56-d: 32-bin grey + 24-bin edge)
        int_hist, _ = np.histogram(gray.ravel(), bins=32, range=(0, 256))
        int_hist    = int_hist.astype(np.float32) / (int_hist.sum() + 1e-8)
        edges       = cv2.Canny(gray, 30, 100)
        edge_hist, _= np.histogram(edges.ravel(), bins=24, range=(0, 256))
        edge_hist   = edge_hist.astype(np.float32) / (edge_hist.sum() + 1e-8)
        hist_feats  = np.concatenate([int_hist, edge_hist])  # 56-d

        return np.concatenate([hog_feats, lbp_hist, glcm, stats, hist_feats])
    except Exception as e:
        logger.debug("Feature extraction failed for %s: %s", img_path, e)
        return None


def _hog_features(gray: np.ndarray, cell: int = 16, n_bins: int = 9) -> np.ndarray:
    """Mini HOG: gradient histograms on (cell × cell) blocks → 144-d."""
    resized = cv2.resize(gray, (64, 64))
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hog = []
    for i in range(0, resized.shape[0], cell):
        for j in range(0, resized.shape[1], cell):
            cm   = mag[i:i+cell, j:j+cell]
            ca   = ang[i:i+cell, j:j+cell] % 180
            hist = np.zeros(n_bins, dtype=np.float32)
            for b in range(n_bins):
                mask    = (ca >= b * 20) & (ca < (b + 1) * 20)
                hist[b] = cm[mask].sum()
            s = hist.sum()
            if s > 0:
                hist /= s
            hog.extend(hist)
    return np.array(hog, dtype=np.float32)  # 4×4 blocks × 9 bins = 144-d


def _lbp_histogram(gray: np.ndarray, n_bins: int = 64) -> np.ndarray:
    """Uniform LBP approximation via intensity histogram on small resized image."""
    small   = cv2.resize(gray, (32, 32))
    hist, _ = np.histogram(small.ravel(), bins=n_bins, range=(0, 256))
    hist    = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def _glcm_features(gray: np.ndarray) -> np.ndarray:
    """
    GLCM-inspired features using pixel pair differences at 4 offsets.
    Returns 24 values: (contrast, dissimilarity, homogeneity, energy, correlation,
                        ASM) × 4 directions.
    """
    img = cv2.resize(gray, (64, 64)).astype(np.float32) / 255.0
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]
    features = []
    for dy, dx in offsets:
        if dy >= 0 and dx >= 0:
            p = img[dy:,  dx:]
            q = img[:img.shape[0]-dy, :img.shape[1]-dx] if dx > 0 else img[:img.shape[0]-dy, :]
        elif dy >= 0 and dx < 0:
            p = img[dy:,  :img.shape[1]+dx]
            q = img[:img.shape[0]-dy, -dx:]
        else:
            p = img; q = img
        try:
            diff        = p - q
            contrast    = float(np.mean(diff ** 2))
            dissim      = float(np.mean(np.abs(diff)))
            homogeneity = float(np.mean(1.0 / (1.0 + diff ** 2)))
            energy      = float(np.mean(p ** 2))
            p_std = p.std() + 1e-8; q_std = q.std() + 1e-8
            correlation = float(np.mean((p - p.mean()) * (q - q.mean())) / (p_std * q_std))
            asm         = float(np.mean((p * q) ** 2))
            features.extend([contrast, dissim, homogeneity, energy, correlation, asm])
        except Exception:
            features.extend([0.0] * 6)
    return np.array(features, dtype=np.float32)  # 24-d


# ── Data loading ──────────────────────────────────────────────────────────────

def load_dataset():
    """
    Load all images from F0–F4 folders, extract features, return X, y.
    Skips unreadable images. Shows per-class counts.
    """
    X, y = [], []
    class_counts = {}

    for folder, cls in FOLDER_TO_CLASS.items():
        folder_path = DATA_DIR / folder
        if not folder_path.exists():
            logger.warning("Folder missing: %s", folder_path)
            continue
        images = [f for f in folder_path.iterdir() if f.suffix.lower() in EXTS]
        ok = 0
        for img_path in images:
            feat = extract_features(img_path)
            if feat is not None:
                X.append(feat)
                y.append(cls)
                ok += 1
        class_counts[folder] = ok
        logger.info("  %s → class %d: %d/%d images loaded", folder, cls, ok, len(images))

    logger.info("Total: %d images  |  feature dim: %d", len(X), len(X[0]) if X else 0)
    dist = {}
    for cls in sorted(set(y)):
        dist[cls] = y.count(cls)
    logger.info("Class distribution (after F2+F3 merge): %s", dist)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    logger.info("=" * 60)
    logger.info("LIVER IMAGE CLASSIFIER TRAINING")
    logger.info("Dataset: %s", DATA_DIR)
    logger.info("=" * 60)

    if not DATA_DIR.exists():
        logger.error("Dataset directory not found: %s", DATA_DIR)
        sys.exit(1)

    logger.info("\nExtracting features from images...")
    X, y = load_dataset()

    if len(X) == 0:
        logger.error("No images loaded. Check dataset path.")
        sys.exit(1)

    # Encode labels  (0→0, 1→1, 2→2, 3→3 — already integers, but keep LE for compatibility)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Scale
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )
    logger.info("\nTrain: %d  |  Test: %d", len(y_train), len(y_test))

    # ── XGBoost ──────────────────────────────────────────────────────────
    logger.info("\nTraining XGBoost...")
    xgb_model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(le.classes_),
        eval_metric="mlogloss",
        tree_method="hist",
        n_estimators=350,
        learning_rate=0.07,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        use_label_encoder=False,
    )
    xgb_model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)
    xgb_pred = xgb_model.predict(X_test)
    xgb_acc  = accuracy_score(y_test, xgb_pred)
    logger.info("  XGBoost test accuracy: %.4f (%.1f%%)", xgb_acc, xgb_acc * 100)

    # ── Random Forest ─────────────────────────────────────────────────────
    logger.info("Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=4,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_acc  = accuracy_score(y_test, rf_pred)
    logger.info("  RandomForest test accuracy: %.4f (%.1f%%)", rf_acc, rf_acc * 100)

    # ── Ensemble ──────────────────────────────────────────────────────────
    W_XGB, W_RF = 0.55, 0.45
    xgb_proba = xgb_model.predict_proba(X_test)
    rf_proba  = rf_model.predict_proba(X_test)
    ensemble_proba = W_XGB * xgb_proba + W_RF * rf_proba
    y_pred_ens = np.argmax(ensemble_proba, axis=1)

    acc_ens = float(accuracy_score(y_test, y_pred_ens))
    f1_ens  = float(f1_score(y_test, y_pred_ens, average="weighted", zero_division=0))

    report = classification_report(
        y_test, y_pred_ens,
        labels=list(range(len(le.classes_))),
        target_names=[CLASS_NAMES[int(c)] for c in le.classes_],
        zero_division=0,
    )

    logger.info("\n%s", "=" * 60)
    logger.info("ENSEMBLE RESULTS ON HELD-OUT TEST SET")
    logger.info("  Accuracy    : %.4f  (%.1f%%)", acc_ens, acc_ens * 100)
    logger.info("  Weighted F1 : %.4f", f1_ens)
    logger.info("\nPer-class report:\n%s", report)

    # ── Refit on ALL data before saving ───────────────────────────────────
    logger.info("Refitting on full dataset before saving...")
    xgb_model.fit(X_scaled, y_enc, verbose=False)
    rf_model.fit(X_scaled, y_enc)
    logger.info("  Refitted on %d images", len(y_enc))

    # ── Save ──────────────────────────────────────────────────────────────
    # Package both models into one dict for clean loading in models_handler
    image_ensemble = {
        "xgb":   xgb_model,
        "rf":    rf_model,
        "w_xgb": W_XGB,
        "w_rf":  W_RF,
    }
    joblib.dump(image_ensemble, MODELS_DIR / "image_model.pkl")
    joblib.dump(scaler,         MODELS_DIR / "image_scaler.pkl")
    joblib.dump(le,             MODELS_DIR / "image_label_encoder.pkl")
    logger.info("Saved image_model.pkl, image_scaler.pkl, image_label_encoder.pkl")

    metadata = {
        "type":           "image_fibrosis_classifier",
        "dataset":        "ultrasound/liver-fibrosis/Dataset (F0-F4)",
        "total_images":   int(len(y)),
        "feature_dim":    int(X.shape[1]),
        "n_classes":      int(len(le.classes_)),
        "class_mapping":  {str(int(c)): CLASS_NAMES[int(c)] for c in le.classes_},
        "folder_mapping": FOLDER_TO_CLASS,
        "accuracy_test":  round(acc_ens, 6),
        "f1_weighted":    round(f1_ens, 6),
        "ensemble_weights": {"xgb": W_XGB, "rf": W_RF},
        "xgb_accuracy":   round(xgb_acc, 6),
        "rf_accuracy":    round(rf_acc, 6),
    }
    meta_path = MODELS_DIR / "image_model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved image_model_metadata.json")

    logger.info("\n%s", "=" * 60)
    logger.info("IMAGE MODEL TRAINING COMPLETE")
    logger.info("  Accuracy : %.1f%%   F1 : %.4f", acc_ens * 100, f1_ens)
    logger.info("  Saved to : %s", MODELS_DIR)
    logger.info("=" * 60)

    return metadata


if __name__ == "__main__":
    train()
