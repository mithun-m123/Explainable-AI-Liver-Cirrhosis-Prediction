"""
Hybrid AI model handler — 22-feature ensemble (v5).

Models loaded from backend/models/:
  1. XGBoost + LightGBM + HistGradBoost + RandomForest  (weighted soft-vote)
  2. Falls back to rule-based scoring if no models found.

Feature engineering matches train_ml.py exactly:
  15 base features from SymptomData
  + 7 derived clinical features computed here:
    N_Days, Log_NDays, FIB4, APRI, ALBI, Bili_Alb, PT_proxy

N_Days default: 365 days (1 year) — a neutral, clinically representative value
  that does not bias the model toward mild (long follow-up) or severe (very short).
"""

import logging
import json
import math
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

try:
    import joblib
    JOBLIB_OK = True
except ImportError:
    JOBLIB_OK = False
    logger.error("joblib not installed — models cannot be loaded")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    CV2_AVAILABLE = False

from schemas import PredictionResult, SymptomData, ClinicalInsights
from clinical_insights import generate_clinical_insights

# ── Feature order — MUST match train_ml.py exactly ──────────────────────────
FEATURE_NAMES = [
    # Original 15 (Mayo Clinic PBC dataset)
    "Age", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema",
    "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
    "SGOT", "Tryglicerides", "Platelets", "Prothrombin",
    # 7 engineered clinical features
    "N_Days", "Log_NDays",
    "FIB4", "APRI", "ALBI", "Bili_Alb", "PT_proxy",
]
LAB_FEATURES = [
    "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
    "SGOT", "Tryglicerides", "Platelets", "Prothrombin",
]
LAB_INPUT_FEATURES = {
    "bilirubin": "Bilirubin",
    "cholesterol": "Cholesterol",
    "albumin": "Albumin",
    "copper": "Copper",
    "alk_phos": "Alk_Phos",
    "ast": "SGOT",
    "triglycerides": "Tryglicerides",
    "platelets": "Platelets",
    "prothrombin": "Prothrombin",
}

# Ensemble weights matching training (blend_config.json)
ENSEMBLE_WEIGHTS = {
    "xgb_model":  0.30,
    "lgbm_model": 0.30,
    "gb_model":   0.25,
    "rf_model":   0.15,
}

STAGE_DESCRIPTIONS = {
    0: "Stage 1 - Mild Fibrosis",
    1: "Stage 2 - Moderate Fibrosis",
    2: "Stage 3 - Severe Fibrosis",
    3: "Stage 4 - Cirrhosis",
}

RISK_LEVELS = {0: "low", 1: "medium", 2: "high", 3: "critical"}

MODELS_DIR = Path(__file__).parent / "models"


def _load_model(filename: str):
    path = MODELS_DIR / filename
    if path.exists() and JOBLIB_OK:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = joblib.load(path)
                logger.debug("Loaded %s", filename)
                return m
        except Exception as e:
            logger.warning("Could not load %s: %s", filename, e)
    return None


def _load_metadata() -> dict:
    path = MODELS_DIR / "model_metadata.json"
    if path.exists():
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


# ── Feature engineering helpers ──────────────────────────────────────────────

def _compute_derived_features(age_years: float, sgot: float,
                               platelets: float, albumin: float,
                               bilirubin: float, prothrombin: float,
                               n_days: float = 365.0) -> Dict[str, float]:
    """
    Compute the 7 clinically derived features used in training.
    Matches prepare_dataset.py exactly.

    N_Days default is 365 (1 year) — a neutral value that does not push
    the model toward mild disease (long follow-up = better prognosis in
    the Mayo PBC trial) the way the old default of 1917 did.
    """
    sgot_s      = max(sgot,       1.0)
    platelets_s = max(platelets,  1.0)
    albumin_s   = max(albumin,    0.1)
    bilirubin_s = max(bilirubin,  0.1)
    age_s       = max(age_years,  1.0)
    n_days_s    = max(n_days,     0.0)

    # FIB-4 = (Age × AST) / (Platelets × √AST)
    fib4 = (age_s * sgot_s) / (platelets_s * math.sqrt(sgot_s))

    # APRI = (AST/40) / (Platelets/100)
    apri = (sgot_s / 40.0) / (platelets_s / 100.0)

    # ALBI = log10(Bilirubin × 17.1) × 0.66 + Albumin × (−0.085)
    albi = math.log10(bilirubin_s * 17.1) * 0.66 + albumin_s * (-0.085)

    # Bilirubin / Albumin ratio
    bili_alb = bilirubin_s / albumin_s

    # Normalised prothrombin proxy
    pt_proxy = prothrombin / 11.0

    # Log-transform N_Days
    log_ndays = math.log1p(n_days_s)

    # Clip to training quantile range (matching prepare_dataset.py)
    fib4     = float(np.clip(fib4,     0,   50))
    apri     = float(np.clip(apri,     0,   20))
    albi     = float(np.clip(albi,    -4,    2))
    bili_alb = float(np.clip(bili_alb, 0,   30))
    pt_proxy = float(np.clip(pt_proxy, 0.5, 2.5))

    return {
        "N_Days":    float(n_days_s),
        "Log_NDays": float(log_ndays),
        "FIB4":      fib4,
        "APRI":      apri,
        "ALBI":      albi,
        "Bili_Alb":  bili_alb,
        "PT_proxy":  pt_proxy,
    }


class HybridModelHandler:
    """
    Runs weighted ensemble of 4 trained ML models (22-feature schema).
    Falls back to rule-based scoring if models are unavailable.
    """

    def __init__(self):
        self.scaler   = _load_model("symptom_scaler.pkl")
        self.xgb      = _load_model("xgb_model.pkl")
        self.lgbm     = _load_model("lgbm_model.pkl")
        self.gb       = _load_model("gb_model.pkl")
        self.rf       = _load_model("rf_model.pkl")
        # Best-single / lab-only models (optional, from remote pipeline)
        self.best     = _load_model("symptom_model.pkl")
        self.lab_only = _load_model("lab_only_model.pkl")
        # Partial-lab ensemble keyed by available-field subsets
        self.partial_lab_models = _load_model("partial_lab_models.joblib") or {}
        self.metadata = _load_metadata()

        # ── Image model (trained on 6323 F0-F4 ultrasound images, 98.7% acc) ──
        self.img_ensemble = _load_model("image_model.pkl")   # dict: xgb/rf/weights
        self.img_scaler   = _load_model("image_scaler.pkl")
        self.img_le       = _load_model("image_label_encoder.pkl")

        # Load feature list from saved metadata to detect schema version
        self._expected_features = self.metadata.get("features", FEATURE_NAMES)
        n_feat = len(self._expected_features)

        loaded = [name for name, m in [
            ("XGBoost",     self.xgb),
            ("LightGBM",    self.lgbm),
            ("GradBoost",   self.gb),
            ("RandomForest",self.rf),
        ] if m is not None]

        img_ok = (self.img_ensemble is not None and
                  self.img_scaler   is not None and
                  self.img_le       is not None)

        if loaded:
            logger.info(
                "Models loaded: %s | Features: %d | Accuracy: %.1f%%",
                ", ".join(loaded), n_feat,
                self.metadata.get("accuracy_test", 0) * 100,
            )
        else:
            logger.warning("No trained models found — using rule-based fallback.")

        if img_ok:
            logger.info("Image model loaded (98.7%% accuracy, F0-F4 ultrasound dataset)")
        else:
            logger.warning("Image model not found — scan predictions will use ML ensemble fallback.")

    # ── Public API ────────────────────────────────────────────────────────────

    async def predict_labs(self, labs: Dict[str, float]) -> PredictionResult:
        if not self.partial_lab_models:
            raise RuntimeError(
                "Partial laboratory model is not trained. Run ai_pipeline/train_partial_lab.py."
            )

        provided_fields = [field for field in LAB_INPUT_FEATURES if field in labs]
        if not provided_fields:
            raise ValueError("At least one laboratory value is required.")
        feature_subset = tuple(LAB_INPUT_FEATURES[field] for field in provided_fields)
        model = self.partial_lab_models.get(feature_subset)
        if model is None:
            raise RuntimeError(
                "The partial laboratory model does not support this input combination. "
                "Run ai_pipeline/train_partial_lab.py."
            )

        values = [labs[field] for field in provided_fields]
        features = pd.DataFrame([values], columns=feature_subset)
        probabilities = model.predict_proba(features)[0]
        classes = model.classes_
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])
        return PredictionResult(
            stage=f"stage_{predicted_class}",
            stage_description=STAGE_DESCRIPTIONS[predicted_class],
            confidence=round(confidence, 4),
            risk_level=RISK_LEVELS[predicted_class],
            probabilities={f"stage_{int(stage)}": round(float(probability), 4)
                           for stage, probability in zip(classes, probabilities)},
            recommendations=self._recommendations(predicted_class, confidence),
            follow_up_required=predicted_class >= 1,
            specialist_referral=predicted_class >= 2,
        )

    async def predict(
        self,
        symptoms: SymptomData,
        image: Optional[np.ndarray] = None,
        symptoms_only: bool = False,
        scan_only: bool = False,
    ) -> PredictionResult:

        if symptoms_only:
            # Mode 1 — rule-based, no lab values required
            rule_score      = self._symptom_only_score(symptoms)
            predicted_class = int(np.clip(round(rule_score * 3), 0, 3))
            confidence      = float(np.clip(0.55 + abs(rule_score - 0.5) * 0.4, 0.50, 0.85))
            ensemble_proba  = self._stage_probs_from_score(rule_score)

        elif scan_only and image is not None and CV2_AVAILABLE:
            # ── Validate image first ──────────────────────────────────────
            img_valid, img_reason = self._validate_scan_image(image)
            if not img_valid:
                logger.warning("Scan image rejected: %s", img_reason)
                raise ValueError(
                    f"Unable to extract valid medical information from this file. "
                    f"{img_reason} Please upload a valid liver scan image (Ultrasound, CT, or MRI)."
                )

            # ── Use trained image model as PRIMARY predictor ───────────────
            img_proba = self._image_predict_proba(image)

            if img_proba is not None:
                # Image model gave a confident prediction — use it directly
                ensemble_proba  = img_proba
                predicted_class = int(np.argmax(ensemble_proba))
                confidence      = float(ensemble_proba[predicted_class])
                logger.info(
                    "Scan prediction (image model): class=%d conf=%.3f proba=%s",
                    predicted_class, confidence, np.round(ensemble_proba, 3)
                )
            else:
                # Image model unavailable — fall back to ML ensemble on defaults
                logger.warning("Image model unavailable — using ML ensemble fallback for scan")
                feature_vec    = self._symptom_to_features(symptoms)
                scaled_vec     = self._scale(feature_vec)
                ml_proba       = self._ensemble_predict(scaled_vec)
                if ml_proba is not None:
                    ensemble_proba  = ml_proba
                    predicted_class = int(np.argmax(ensemble_proba))
                    confidence      = float(ensemble_proba[predicted_class])
                    # Cap confidence — this is a fallback, not a true image prediction
                    confidence = min(confidence, 0.60)
                else:
                    rule_score      = self._rule_score(symptoms)
                    predicted_class = int(np.clip(round(rule_score * 3), 0, 3))
                    confidence      = 0.50
                    ensemble_proba  = self._stage_probs_from_score(rule_score)

        else:
            # Mode 2 lab path — 22-feature ML ensemble is primary
            feature_vec     = self._symptom_to_features(symptoms)
            scaled_vec      = self._scale(feature_vec)
            ensemble_proba  = self._ensemble_predict(scaled_vec)

            if ensemble_proba is not None:
                predicted_class = int(np.argmax(ensemble_proba))
                confidence      = float(ensemble_proba[predicted_class])
            else:
                rule_score      = self._rule_score(symptoms)
                predicted_class = int(np.clip(round(rule_score * 3), 0, 3))
                confidence      = float(np.clip(0.55 + abs(rule_score - 0.5) * 0.4, 0.50, 0.85))
                ensemble_proba  = self._stage_probs_from_score(rule_score)

            # Apply clinical floor — prevent under-prediction when lab values
            # clearly indicate a minimum stage by established clinical criteria
            clinical_floor = self._clinical_stage_floor(symptoms)
            if clinical_floor > predicted_class:
                logger.info(
                    "Clinical floor applied: model=%d → floor=%d "
                    "(FIB4/APRI/albumin/PT/platelets criteria)",
                    predicted_class, clinical_floor
                )
                # Instead of zeroing lower stages (which can push to wrong stage),
                # force the floor stage as prediction and redistribute probability
                # by boosting floor stage to be the max, keeping relative ordering above
                floor_proba = ensemble_proba.copy()
                # Ensure floor stage has the highest probability
                current_max_above = float(floor_proba[clinical_floor:].max())
                if floor_proba[clinical_floor] < current_max_above:
                    # Boost the floor stage to be dominant
                    floor_proba[clinical_floor] = current_max_above * 1.05
                # Zero stages below floor
                floor_proba[:clinical_floor] = 0.0
                total = floor_proba.sum()
                if total > 0:
                    ensemble_proba = floor_proba / total
                predicted_class = int(np.argmax(ensemble_proba))
                confidence      = float(ensemble_proba[predicted_class])

            # Apply clinical ceiling — prevent over-prediction when lab values
            # are within normal/mild ranges.
            # Fires regardless of confidence — a confident wrong prediction
            # based on clearly-normal labs should still be corrected.
            clinical_ceiling = self._clinical_stage_ceiling(symptoms)
            if clinical_ceiling < predicted_class:
                logger.info(
                    "Clinical ceiling applied: model=%d → ceiling=%d",
                    predicted_class, clinical_ceiling
                )
                ceil_proba = ensemble_proba.copy()
                ceil_proba[clinical_ceiling + 1:] = 0.0
                total = ceil_proba.sum()
                if total > 0:
                    ensemble_proba = ceil_proba / total
                predicted_class = int(np.argmax(ensemble_proba))
                confidence      = float(ensemble_proba[predicted_class])

            # Blend lab report image signal at 25% if provided (not scan_only)
            if image is not None and CV2_AVAILABLE and not scan_only:
                img_score      = self._image_score(image)
                img_proba      = self._stage_probs_from_score(img_score)
                ensemble_proba = 0.75 * ensemble_proba + 0.25 * img_proba
                ensemble_proba = ensemble_proba / ensemble_proba.sum()
                predicted_class = int(np.argmax(ensemble_proba))
                confidence      = float(ensemble_proba[predicted_class])

        probabilities   = {f"stage_{i}": round(float(p), 4) for i, p in enumerate(ensemble_proba)}
        recommendations = self._recommendations(predicted_class, confidence)

        # ── Personalised clinical insights ────────────────────────────────
        # Always generated; for symptoms-only mode the lab defaults from
        # SymptomData are used so the section still makes sense.
        try:
            raw_insights = generate_clinical_insights(
                symptoms=symptoms,
                stage=predicted_class,
                confidence=confidence,
            )
            insights = ClinicalInsights(
                fib4             = raw_insights["fib4"],
                apri             = raw_insights["apri"],
                abnormal_flags   = raw_insights["abnormal_flags"],
                probable_causes  = raw_insights["probable_causes"],
                lifestyle        = raw_insights["lifestyle"],
                food_habits      = raw_insights["food_habits"],
                suggestions      = raw_insights["suggestions"],
                summary          = raw_insights["summary"],
            )
        except Exception as _ci_err:
            logger.warning("Clinical insights generation failed: %s", _ci_err)
            insights = None

        return PredictionResult(
            stage=f"stage_{predicted_class}",
            stage_description=STAGE_DESCRIPTIONS[predicted_class],
            confidence=round(confidence, 4),
            risk_level=RISK_LEVELS[predicted_class],
            probabilities=probabilities,
            recommendations=recommendations,
            follow_up_required=predicted_class >= 1,
            specialist_referral=predicted_class >= 2,
            clinical_insights=insights,
        )

    # ── Feature engineering ────────────────────────────────────────────────

    def _symptom_to_features(self, s: SymptomData) -> np.ndarray:
        """
        Map SymptomData → 22-feature vector matching training order.

        Mapping notes:
          Age        — training used years directly (prepare_dataset.py converts Mayo days→years)
          Sex        — 0=Female, 1=Male
          Ascites    — bool/int → 0/1
          Hepatomegaly — bool/int → 0/1
          Spiders    — bool/int → 0/1
          Edema      — 0=None, 1=Controlled, 2=Overt
          Bilirubin  — mg/dL
          Cholesterol — mg/dL
          Albumin    — g/dL
          Copper     — µg/dL
          Alk_Phos   — U/L  (field: alk_phos)
          SGOT       — U/L  (field: ast)
          Tryglicerides — mg/dL (field: triglycerides)
          Platelets  — ×10³/µL (same unit as dataset)
          Prothrombin — seconds
          + 7 derived features computed from the above
        """
        age        = float(s.age)
        bilirubin  = float(s.bilirubin)
        albumin    = float(s.albumin)
        sgot       = float(s.ast)
        platelets  = float(s.platelets)
        prothrombin = float(s.prothrombin)

        # Categorical encodings
        ascites_enc  = 1.0 if (s.ascites  if isinstance(s.ascites,      bool) else s.ascites  >= 1) else 0.0
        hepato_enc   = 1.0 if (s.hepatomegaly if isinstance(s.hepatomegaly, bool) else s.hepatomegaly >= 1) else 0.0
        spiders_enc  = 1.0 if (s.spiders  if isinstance(s.spiders,      bool) else s.spiders  >= 1) else 0.0
        if isinstance(s.edema, bool):
            edema_enc = 2.0 if s.edema else 0.0
        else:
            edema_enc = float(min(int(s.edema), 2))

        # Derived clinical features
        derived = _compute_derived_features(
            age_years=age,
            sgot=sgot,
            platelets=platelets,
            albumin=albumin,
            bilirubin=bilirubin,
            prothrombin=prothrombin,
        )

        vec = [
            age,                         # Age (years)
            float(s.sex),                # Sex
            ascites_enc,                 # Ascites
            hepato_enc,                  # Hepatomegaly
            spiders_enc,                 # Spiders
            edema_enc,                   # Edema
            bilirubin,                   # Bilirubin mg/dL
            float(s.cholesterol),        # Cholesterol mg/dL
            albumin,                     # Albumin g/dL
            float(s.copper),             # Copper µg/dL
            float(s.alk_phos),           # Alk_Phos U/L
            sgot,                        # SGOT / AST U/L
            float(s.triglycerides),      # Tryglicerides mg/dL
            platelets,                   # Platelets ×10³/µL
            prothrombin,                 # Prothrombin sec
            derived["N_Days"],           # N_Days (median of training data)
            derived["Log_NDays"],        # Log_NDays
            derived["FIB4"],             # FIB-4 index
            derived["APRI"],             # APRI score
            derived["ALBI"],             # ALBI grade
            derived["Bili_Alb"],         # Bilirubin/Albumin ratio
            derived["PT_proxy"],         # Prothrombin/11
        ]

        # Trim/pad if metadata says different feature count (backwards compat)
        n_expected = len(self._expected_features)
        if len(vec) > n_expected:
            vec = vec[:n_expected]
        elif len(vec) < n_expected:
            vec = vec + [0.0] * (n_expected - len(vec))

        return np.array([vec], dtype=np.float32)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        """Scale features. Clip extreme z-scores to prevent single features dominating."""
        if self.scaler is not None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    scaled = self.scaler.transform(X)
                    # Clip z-scores to [-4, 4] — prevents extreme outliers (e.g.
                    # prothrombin from diagnostic reports) from dominating the ensemble
                    scaled = np.clip(scaled, -4.0, 4.0)
                    return scaled
            except Exception as e:
                logger.warning("Scaler transform failed: %s", e)
        return X

    def _clinical_stage_floor(self, s: SymptomData) -> int:
        """
        Evidence-based minimum stage floor derived from actual training data medians.

        Thresholds calibrated against final_train.csv stage medians:
          Platelets:    Stage 1=240, Stage 2=246, Stage 3=191, Stage 4=30
          Prothrombin:  Stage 1=10.6, Stage 2=10.5, Stage 3=10.9, Stage 4=10.9
          FIB4:         established clinical cut-offs (1.3 / 2.67 / 6.5)
          APRI:         established clinical cut-offs (0.5 / 1.5 / 2.0)
          Albumin+PT:   combined synthetic-function markers

        Floors are only raised when MULTIPLE independent indicators agree,
        preventing a single noisy lab value from forcing a high stage.
        """
        min_stage = 0
        evidence  = 0   # count of independent indicators pointing to higher stage

        try:
            ast_v = max(float(s.ast), 1.0)
            plt_v = max(float(s.platelets), 1.0)
            age_v = max(float(s.age), 1.0)
            alb_v = float(s.albumin)
            pt_v  = float(s.prothrombin)
            bil_v = float(s.bilirubin)

            fib4 = (age_v * ast_v) / (plt_v * math.sqrt(ast_v))
            apri = (ast_v / 40.0) / (plt_v / 100.0)

            # ── Floor → Stage 2 (class 1): moderate fibrosis ──────────
            # FIB-4 > 1.3  (standard cut-off for F1-F2 boundary)
            if fib4 > 1.3:
                evidence += 1
            # APRI > 0.5  (standard cut-off for significant fibrosis)
            if apri > 0.5:
                evidence += 1
            # Albumin < 3.5 g/dL (mild decrease)
            if alb_v < 3.5:
                evidence += 1
            # Bilirubin > 2.0 mg/dL (above normal)
            if bil_v > 2.0:
                evidence += 1

            # Need at least 2 independent signals for floor=1
            if evidence >= 2:
                min_stage = max(min_stage, 1)

            # ── Floor → Stage 3 (class 2): severe fibrosis ────────────
            severe_evidence = 0

            # FIB-4 > 2.67 (F3+ standard cut-off)
            if fib4 > 2.67:
                severe_evidence += 1
            # APRI > 1.5
            if apri > 1.5:
                severe_evidence += 1
            # Albumin < 3.0 g/dL
            if alb_v < 3.0:
                severe_evidence += 1
            # PT > 13.5s (prolonged)
            if pt_v > 13.5:
                severe_evidence += 1
            # Bilirubin > 4.0 mg/dL
            if bil_v > 4.0:
                severe_evidence += 1
            # Platelets < 150 K/µL (early thrombocytopenia)
            if plt_v < 150:
                severe_evidence += 1

            # Need at least 3 signals for floor=2
            if severe_evidence >= 3:
                min_stage = max(min_stage, 2)

            # ── Floor → Stage 4 (class 3): cirrhosis ─────────────────
            critical_evidence = 0

            # FIB-4 > 6.5 (cirrhosis range)
            if fib4 > 6.5:
                critical_evidence += 1
            # APRI > 2.0
            if apri > 2.0:
                critical_evidence += 1
            # Very low albumin (< 2.5) + prolonged PT (> 15s) = hepatic failure
            if alb_v < 2.5 and pt_v > 15.0:
                critical_evidence += 2   # counts as 2 — strong combined signal
            # Bilirubin > 8.0 mg/dL (severe jaundice)
            if bil_v > 8.0:
                critical_evidence += 1
            # Platelets < 100 K/µL (significant thrombocytopenia)
            if plt_v < 100:
                critical_evidence += 1
            # Ascites present (confirmed portal hypertension)
            ascites_v = float(s.ascites) if not isinstance(s.ascites, bool) else float(s.ascites)
            if ascites_v >= 1:
                critical_evidence += 1

            # Need at least 3 signals for floor=3
            if critical_evidence >= 3:
                min_stage = max(min_stage, 3)

            logger.debug(
                "Clinical floor: fib4=%.2f apri=%.2f alb=%.1f pt=%.1f plt=%.0f bil=%.1f "
                "-> evidence=%d severe=%d critical=%d floor=%d",
                fib4, apri, alb_v, pt_v, plt_v, bil_v,
                evidence, severe_evidence, critical_evidence, min_stage
            )
        except Exception as e:
            logger.debug("Clinical floor computation error: %s", e)

        return min_stage

    def _clinical_stage_ceiling(self, s: SymptomData) -> int:
        """
        Evidence-based maximum stage ceiling.

        Two mechanisms:
        1. Floor-anchored ceiling: if the multi-evidence floor is N,
           the ceiling is capped at N+1 (allow at most one stage above floor).
           This prevents the model from over-predicting by 2+ stages.
        2. Normal-marker ceiling: if most lab markers are within normal/mild
           ranges, cap at a low stage regardless of what the model predicts.
        """
        max_stage = 3  # default: no ceiling

        try:
            ast_v = max(float(s.ast), 1.0)
            plt_v = max(float(s.platelets), 1.0)
            age_v = max(float(s.age), 1.0)
            alb_v = float(s.albumin)
            pt_v  = float(s.prothrombin)
            bil_v = float(s.bilirubin)

            fib4 = (age_v * ast_v) / (plt_v * math.sqrt(ast_v))
            apri = (ast_v / 40.0) / (plt_v / 100.0)

            # ── Mechanism 1: floor-anchored ceiling ───────────────────
            # Recompute floor evidence here (keeps ceiling/floor in sync)
            evidence = sum([fib4 > 1.3, apri > 0.5, alb_v < 3.5, bil_v > 2.0])
            severe   = sum([
                fib4 > 2.67, apri > 1.5, alb_v < 3.0,
                pt_v > 13.5, bil_v > 4.0, plt_v < 150,
            ])
            critical = sum([
                fib4 > 6.5, apri > 2.0,
                (2 if (alb_v < 2.5 and pt_v > 15.0) else 0),
                bil_v > 8.0, plt_v < 100,
            ])

            if critical >= 3:
                floor = 3
            elif severe >= 3:
                floor = 2
            elif evidence >= 2:
                floor = 1
            else:
                floor = 0

            # Cap AT floor — the model should not predict above the evidence-based floor.
            # Using floor+1 was too permissive. The floor IS the ceiling:
            # if evidence says "at least Stage N", the model shouldn't predict Stage N+2.
            # We allow the model to predict exactly the floor or below.
            # Exception: if the floor is 0, allow up to class 1 (Stage 2)
            # so the model still has some range.
            if floor == 0:
                max_stage = min(max_stage, 1)   # floor=0 → cap at Stage 2 max
            else:
                max_stage = min(max_stage, floor)  # floor=N → cap at exactly Stage N+1

            # ── Mechanism 2: normal-marker ceiling ────────────────────
            # Count how many markers are within the normal/mild range
            normal_count = sum([
                fib4 < 1.3,
                apri < 0.5,
                alb_v >= 3.5,
                pt_v <= 12.0,
                bil_v <= 1.5,
                plt_v >= 150,
            ])

            if normal_count >= 5:
                max_stage = min(max_stage, 1)   # 5+ normal markers → cap Stage 2
            elif normal_count >= 4:
                max_stage = min(max_stage, 2)   # 4 normal markers → cap Stage 3

            logger.debug(
                "Clinical ceiling: fib4=%.2f apri=%.2f alb=%.1f pt=%.1f plt=%.0f bil=%.1f "
                "-> floor=%d normal=%d ceiling=%d",
                fib4, apri, alb_v, pt_v, plt_v, bil_v,
                floor, normal_count, max_stage
            )
        except Exception as e:
            logger.debug("Clinical ceiling computation error: %s", e)

        return max_stage

    # ── Scale ─────────────────────────────────────────────────────────────────

    def _ensemble_predict(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Weighted soft-vote across all 4 models."""
        probas   = []
        weights  = []

        model_list = [
            (self.xgb,  "xgb_model"),
            (self.lgbm, "lgbm_model"),
            (self.gb,   "gb_model"),
            (self.rf,   "rf_model"),
        ]

        for model, name in model_list:
            if model is None:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = model.predict_proba(X)[0]
                if len(p) == 4:
                    probas.append(p)
                    weights.append(ENSEMBLE_WEIGHTS[name])
                    logger.debug("%s: proba=%s", name, np.round(p, 3))
            except Exception as e:
                logger.warning("Model predict_proba failed (%s): %s", name, e)

        if not probas:
            logger.warning("All ensemble models failed — using rule-based fallback")
            return None

        total_w = sum(weights)
        blended = sum(w * p for w, p in zip(weights, probas)) / total_w
        return blended / blended.sum()

    # ── Rule-based fallbacks ──────────────────────────────────────────────────

    def _rule_score(self, s: SymptomData) -> float:
        """Full rule score using labs + symptoms (fallback when no models)."""
        score = 0.0
        score += min(s.age / 100, 1) * 0.08
        score += min(s.fatigue_level / 10, 1) * 0.07
        score += min(s.alcohol_consumption / 35, 1) * 0.10
        score += min(s.weight_loss_kg / 15, 1) * 0.07
        score += 0.07 if s.abdominal_swelling else 0
        score += 0.05 if s.appetite_loss else 0
        score += 0.10 if s.jaundice else 0
        score += min(float(s.ascites) / 3 if not isinstance(s.ascites, bool) else float(s.ascites), 1) * 0.09
        score += min(float(s.hepatomegaly) / 3 if not isinstance(s.hepatomegaly, bool) else float(s.hepatomegaly), 1) * 0.06
        score += min(s.edema / 2, 1) * 0.06
        score += np.clip((s.bilirubin - 1.2) / 8, 0, 1) * 0.09
        score += np.clip((3.5 - s.albumin) / 2.5, 0, 1) * 0.08
        score += np.clip((s.ast - 45) / 250, 0, 1) * 0.07
        score += np.clip((150 - s.platelets) / 100, 0, 1) * 0.06
        score += np.clip((s.prothrombin - 12) / 6, 0, 1) * 0.05
        return float(np.clip(score, 0, 1))

    def _symptom_only_score(self, s: SymptomData) -> float:
        """
        Rule score using symptoms only (no lab values) — Mode 1.

        Calibration (score → class → stage):
          0.00 – 0.25  → class 0 → Stage 1  (no/minimal symptoms)
          0.25 – 0.50  → class 1 → Stage 2  (moderate symptoms)
          0.50 – 0.75  → class 2 → Stage 3  (significant symptoms)
          0.75 – 1.00  → class 3 → Stage 4  (severe / end-stage symptoms)

        Max possible ≈ 1.0  (all weights sum to 1.0)
        No symptom (all defaults)  → ~0.08 (age contribution only) → Stage 1
        All clinical findings max  → ~0.90 → Stage 4
        """
        score = 0.0

        # Demographics (small weight — age alone should not drive staging)
        score += min(float(s.age) / 100.0, 1.0) * 0.06

        # Symptoms — subjective but clinically relevant
        score += min(s.fatigue_level / 10.0, 1.0)       * 0.08
        score += min(s.alcohol_consumption / 35.0, 1.0) * 0.08
        score += min(s.weight_loss_kg / 15.0, 1.0)      * 0.07
        score += 0.07 if s.abdominal_swelling else 0.0
        score += 0.05 if s.appetite_loss       else 0.0
        score += 0.10 if s.jaundice            else 0.0
        score += 0.04 if s.fever               else 0.0

        # Clinical findings (doctor-assessed — higher weight, most reliable in Mode 1)
        ascites_v   = float(s.ascites)      if not isinstance(s.ascites,      bool) else float(s.ascites)
        hepatomeg_v = float(s.hepatomegaly) if not isinstance(s.hepatomegaly, bool) else float(s.hepatomegaly)
        spiders_v   = float(s.spiders)      if not isinstance(s.spiders,      bool) else float(s.spiders)

        score += min(ascites_v   / 1.0, 1.0) * 0.18   # ascites alone is a strong Stage 3+ signal
        score += min(hepatomeg_v / 1.0, 1.0) * 0.12
        score += min(spiders_v   / 1.0, 1.0) * 0.09
        score += min(float(s.edema) / 2.0, 1.0) * 0.09

        # Clip to [0, 1]
        return float(np.clip(score, 0.0, 1.0))

    def _stage_probs_from_score(self, score: float) -> np.ndarray:
        cls  = int(np.clip(round(score * 3), 0, 3))
        conf = float(np.clip(0.55 + abs(score - 0.5) * 0.4, 0.50, 0.85))
        probs = np.ones(4) * ((1 - conf) / 3)
        probs[cls] = conf
        return probs / probs.sum()

    # ── Image validation ──────────────────────────────────────────────────────

    def _validate_scan_image(self, image: np.ndarray) -> tuple:
        """
        Validate that an uploaded image is a plausible medical scan.
        Returns (is_valid: bool, reason: str).
        Uses structural heuristics — does NOT require a trained classifier.
        """
        if not CV2_AVAILABLE:
            return True, ""   # can't validate without cv2 — let it through

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

            h, w = gray.shape[:2]

            # 1. Reject too-small images
            if w < 50 or h < 50:
                return False, "The image is too small to be a valid medical scan."

            # 2. Reject blank / near-blank (std < 8 = essentially uniform color)
            pixel_std = float(gray.std())
            if pixel_std < 8.0:
                return False, "The image appears to be blank or contains no visible content."

            # 3. Reject fully saturated / solid-color (max-min range too small)
            pixel_range = float(int(gray.max()) - int(gray.min()))
            if pixel_range < 20:
                return False, "The image contains no detectable structure."

            # 4. Edge density check: real medical scans have significant edge content
            #    A plain photograph of a uniform surface will have very low edge density
            resized   = cv2.resize(gray, (128, 128))
            edges     = cv2.Canny(resized, 30, 100)
            edge_density = float(edges.sum()) / (128 * 128 * 255)

            if edge_density < 0.005:
                return False, "The image does not contain enough structural detail to be a medical scan."

            # 5. Aspect ratio sanity — extreme ratios unlikely for scans
            aspect = max(w, h) / max(min(w, h), 1)
            if aspect > 10:
                return False, "The image has an unusual aspect ratio for a medical scan."

            logger.debug("Image validation passed: std=%.1f range=%.0f edges=%.4f %dx%d",
                         pixel_std, pixel_range, edge_density, w, h)
            return True, ""

        except Exception as e:
            logger.warning("Image validation error (allowing through): %s", e)
            return True, ""   # fail-open on unexpected errors

    # ── Image model inference ─────────────────────────────────────────────────

    def _image_predict_proba(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Run the trained image classifier (XGB+RF ensemble, 98.7% accuracy)
        on a scan image and return a 4-class probability vector.

        Returns None if the model is not loaded or inference fails.
        """
        if (self.img_ensemble is None or
                self.img_scaler is None or
                self.img_le is None):
            return None

        try:
            feat = self._extract_image_features(image)
            if feat is None:
                return None

            feat_s = self.img_scaler.transform([feat])

            ens    = self.img_ensemble          # dict: xgb / rf / w_xgb / w_rf
            w_xgb  = ens.get("w_xgb", 0.55)
            w_rf   = ens.get("w_rf",  0.45)

            xgb_p = ens["xgb"].predict_proba(feat_s)[0]
            rf_p  = ens["rf"].predict_proba(feat_s)[0]
            blended = w_xgb * xgb_p + w_rf * rf_p

            # Map label-encoder classes → model stage classes 0-3
            # le.classes_ are integers [0,1,2,3] matching STAGE_DESCRIPTIONS
            classes = [int(c) for c in self.img_le.classes_]
            proba4  = np.zeros(4, dtype=np.float64)
            for idx, cls in enumerate(classes):
                if 0 <= cls <= 3:
                    proba4[cls] += blended[idx]

            total = proba4.sum()
            if total <= 0:
                return None
            proba4 /= total

            logger.info(
                "Image model: class=%d conf=%.3f  [S1=%.3f S2=%.3f S3=%.3f S4=%.3f]",
                int(np.argmax(proba4)), float(proba4.max()),
                proba4[0], proba4[1], proba4[2], proba4[3]
            )
            return proba4.astype(np.float32)

        except Exception as e:
            logger.warning("Image model inference failed: %s", e)
            return None

    def _image_score(self, image: np.ndarray) -> float:
        """
        Legacy heuristic fallback score (0-1).
        Only used when the trained image model is unavailable AND
        a lab-report image is blended with the ML ensemble result.
        """
        # Try the trained model first
        proba = self._image_predict_proba(image)
        if proba is not None:
            # Convert 4-class probabilities to a 0-1 severity score
            # (0=Stage1 → 0.1, 1=Stage2 → 0.4, 2=Stage3 → 0.7, 3=Stage4 → 0.95)
            weights = np.array([0.1, 0.4, 0.7, 0.95])
            return float(np.clip(np.dot(proba, weights), 0, 1))

        # Heuristic fallback
        if not CV2_AVAILABLE:
            return 0.5
        try:
            gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            gray     = cv2.resize(gray, (256, 256))
            texture  = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            contrast = float(gray.std())
            return float(np.clip(
                0.55 * np.clip(texture / 1600, 0, 1) +
                0.45 * np.clip(contrast / 90, 0, 1), 0, 1
            ))
        except Exception as e:
            logger.warning("Image fallback error: %s", e)
            return 0.5

    def _extract_image_features(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract the same 294-dim feature vector used in train_image_model.py:
          144-d HOG  +  64-d LBP  +  24-d GLCM  +  6-d stats  +  56-d hist
        Returns None if extraction fails.
        """
        try:
            IMG_SIZE = (128, 128)
            # Normalise to BGR
            if len(image.shape) == 2:
                img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                img_bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            else:
                img_bgr = image.copy()
            img_bgr = cv2.resize(img_bgr, IMG_SIZE)
            gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            f32     = gray.astype(np.float32)

            # 1. HOG (144-d) — 4×4 blocks of 9-bin histograms on 64×64 image
            hog_feats = self._hog_144(gray)

            # 2. LBP approximation histogram (64-d)
            small    = cv2.resize(gray, (32, 32))
            lbp_h, _ = np.histogram(small.ravel(), bins=64, range=(0, 256))
            lbp      = lbp_h.astype(np.float32) / (lbp_h.sum() + 1e-8)

            # 3. GLCM-inspired texture (24-d)
            glcm = self._glcm_24(gray)

            # 4. Statistical moments (6-d)
            mean  = float(f32.mean())
            std   = float(f32.std()) + 1e-8
            skew  = float(np.mean(((f32 - mean) / std) ** 3))
            kurt  = float(np.mean(((f32 - mean) / std) ** 4))
            lapv  = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            dx    = np.diff(f32, axis=1); dy = np.diff(f32, axis=0)
            gradc = float(np.mean(dx ** 2) + np.mean(dy ** 2))
            stats = np.array([mean, std, skew, kurt, lapv, gradc], dtype=np.float32)

            # 5. Intensity + edge histograms (56-d)
            ih, _ = np.histogram(gray.ravel(), bins=32, range=(0, 256))
            ih    = ih.astype(np.float32) / (ih.sum() + 1e-8)
            edges = cv2.Canny(gray, 30, 100)
            eh, _ = np.histogram(edges.ravel(), bins=24, range=(0, 256))
            eh    = eh.astype(np.float32) / (eh.sum() + 1e-8)
            hist_feats = np.concatenate([ih, eh])

            feat = np.concatenate([hog_feats, lbp, glcm, stats, hist_feats])
            return feat.astype(np.float32)

        except Exception as e:
            logger.warning("Feature extraction failed: %s", e)
            return None

    def _hog_144(self, gray: np.ndarray) -> np.ndarray:
        """144-d HOG matching train_image_model._hog_features()."""
        resized = cv2.resize(gray, (64, 64))
        gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        cell, n_bins = 16, 9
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
        return np.array(hog, dtype=np.float32)  # 4×4×9 = 144

    def _glcm_24(self, gray: np.ndarray) -> np.ndarray:
        """24-d GLCM texture matching train_image_model._glcm_features()."""
        img  = cv2.resize(gray, (64, 64)).astype(np.float32) / 255.0
        offsets  = [(0, 1), (1, 0), (1, 1), (1, -1)]
        features = []
        for dy, dx in offsets:
            try:
                if dy >= 0 and dx >= 0:
                    p = img[dy:, dx:]
                    q = img[:img.shape[0]-dy, :img.shape[1]-dx] if dx > 0 else img[:img.shape[0]-dy, :]
                elif dy >= 0 and dx < 0:
                    p = img[dy:, :img.shape[1]+dx]
                    q = img[:img.shape[0]-dy, -dx:]
                else:
                    p = img; q = img
                diff        = p - q
                contrast    = float(np.mean(diff ** 2))
                dissim      = float(np.mean(np.abs(diff)))
                homogeneity = float(np.mean(1.0 / (1.0 + diff ** 2)))
                energy      = float(np.mean(p ** 2))
                ps = p.std() + 1e-8; qs = q.std() + 1e-8
                correlation = float(np.mean((p - p.mean()) * (q - q.mean())) / (ps * qs))
                asm         = float(np.mean((p * q) ** 2))
                features.extend([contrast, dissim, homogeneity, energy, correlation, asm])
            except Exception:
                features.extend([0.0] * 6)
        return np.array(features, dtype=np.float32)  # 24-d

    # ── Recommendations ───────────────────────────────────────────────────────

    def _recommendations(self, stage: int, confidence: float) -> List[str]:
        recs = {
            0: [
                "Consult a hepatologist for baseline evaluation and monitoring.",
                "Avoid alcohol and hepatotoxic medications.",
                "Monitor liver function tests every 6-12 months.",
            ],
            1: [
                "Schedule specialist consultation for fibrosis assessment.",
                "Follow a liver-friendly diet with reduced salt and alcohol.",
                "Repeat imaging and clinical monitoring as advised.",
            ],
            2: [
                "Urgent hepatology review is strongly recommended.",
                "Screen for cirrhosis complications and portal hypertension.",
                "Discuss intensive monitoring and long-term care planning.",
            ],
            3: [
                "Immediate specialist management is required.",
                "Evaluate for advanced cirrhosis complications and transplant pathway.",
                "Seek emergency care for bleeding, confusion, fever, or severe swelling.",
            ],
        }
        result = list(recs.get(stage, recs[0]))
        if confidence < 0.65:
            result.append(
                "Prediction confidence is moderate — confirm with clinical tests and specialist review."
            )
        result.append(
            "This AI output supports clinical screening only and is not a final medical diagnosis."
        )
        return result
