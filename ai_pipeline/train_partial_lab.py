"""Train lab-stage classifiers for every non-empty subset of available labs."""

import itertools
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "datasets" / "cirrhosis.csv"
MODEL_PATH = ROOT / "backend" / "models" / "partial_lab_models.joblib"
METADATA_PATH = ROOT / "backend" / "models" / "partial_lab_metadata.json"
LAB_FEATURES = [
    "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
    "SGOT", "Tryglicerides", "Platelets", "Prothrombin",
]


def _new_model():
    return make_pipeline(
        StandardScaler(),
        GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=1,
            random_state=42,
        ),
    )


def train():
    data = pd.read_csv(DATA_PATH).dropna(subset=["Stage"])
    features = data[LAB_FEATURES].apply(pd.to_numeric, errors="coerce")
    target = data["Stage"].astype(int) - 1
    models = {}
    evaluation = {}

    for size in range(1, len(LAB_FEATURES) + 1):
        size_scores = []
        for subset in itertools.combinations(LAB_FEATURES, size):
            complete = features[list(subset)].notna().all(axis=1)
            subset_features = features.loc[complete, list(subset)]
            subset_target = target.loc[complete]
            if subset_target.nunique() != 4:
                raise ValueError(f"{subset} does not contain all four target stages.")

            train_x, test_x, train_y, test_y = train_test_split(
                subset_features,
                subset_target,
                test_size=0.2,
                random_state=42,
                stratify=subset_target,
            )
            evaluation_model = _new_model()
            evaluation_model.fit(train_x, train_y)
            test_prediction = evaluation_model.predict(test_x)
            size_scores.append({
                "samples": int(len(subset_target)),
                "accuracy": float(accuracy_score(test_y, test_prediction)),
                "weighted_f1": float(f1_score(
                    test_y, test_prediction, average="weighted", zero_division=0
                )),
            })

            final_model = _new_model()
            final_model.fit(subset_features, subset_target)
            models[subset] = final_model

        evaluation[str(size)] = {
            "subset_count": len(size_scores),
            "mean_accuracy": sum(item["accuracy"] for item in size_scores) / len(size_scores),
            "mean_weighted_f1": sum(item["weighted_f1"] for item in size_scores) / len(size_scores),
            "min_training_samples": min(item["samples"] for item in size_scores),
            "max_training_samples": max(item["samples"] for item in size_scores),
        }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, MODEL_PATH, compress=3)
    METADATA_PATH.write_text(json.dumps({
        "dataset": "datasets/cirrhosis.csv",
        "features": LAB_FEATURES,
        "training_strategy": "One classifier per non-empty available-feature subset; train only on rows complete for that subset.",
        "subset_models": len(models),
        "evaluation": evaluation,
    }, indent=2), encoding="utf-8")
    print(f"Trained {len(models)} feature-subset models.")
    for size, metrics in evaluation.items():
        print(
            f"{size} available lab(s): mean held-out accuracy "
            f"{metrics['mean_accuracy']:.3f}, weighted F1 "
            f"{metrics['mean_weighted_f1']:.3f}"
        )
    print(f"Saved models to {MODEL_PATH.relative_to(ROOT)}")
    return evaluation


if __name__ == "__main__":
    train()
