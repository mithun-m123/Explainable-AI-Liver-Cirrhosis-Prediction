"""Train an experimental F0-F4 classifier from the Kaggle ultrasound dataset."""

import argparse
import hashlib
import json
import logging
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ultrasound_features import extract_features

LOGGER = logging.getLogger("train_ultrasound_fibrosis")
STAGES = ["F0", "F1", "F2", "F3", "F4"]
DATASET_REF = "vibhingupta028/liver-histopathology-fibrosis-ultrasound-images"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_REF}"


def load_images(archive: zipfile.ZipFile) -> tuple[np.ndarray, np.ndarray, dict]:
    candidates = []
    stem_stages = defaultdict(set)
    for member in archive.namelist():
        match = re.fullmatch(
            r"Dataset/Dataset/(F[0-4])/([^/]+\.(?:jpe?g|png|bmp|tiff?))",
            member,
            re.IGNORECASE,
        )
        if match:
            stage, filename = match.groups()
            stage = stage.upper()
            stem_stages[Path(filename).stem.lower()].add(stage)
            candidates.append((member, stage, Path(filename).stem.lower()))

    conflicting_stems = {stem for stem, stages in stem_stages.items() if len(stages) > 1}
    if conflicting_stems:
        LOGGER.warning(
            "Excluding %d filenames present under multiple stage labels.",
            len(conflicting_stems),
        )

    features = []
    labels = []
    seen_hashes = set()
    skipped_conflicts = 0
    skipped_duplicates = 0
    skipped_invalid = 0
    accepted_counts = Counter()

    for index, (member, stage, stem) in enumerate(candidates, start=1):
        if stem in conflicting_stems:
            skipped_conflicts += 1
            continue
        image_bytes = archive.read(member)
        digest = hashlib.sha256(image_bytes).digest()
        if digest in seen_hashes:
            skipped_duplicates += 1
            continue
        seen_hashes.add(digest)
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            skipped_invalid += 1
            continue
        try:
            features.append(extract_features(image))
        except ValueError:
            skipped_invalid += 1
            continue
        labels.append(stage)
        accepted_counts[stage] += 1

        if index % 500 == 0 or index == len(candidates):
            LOGGER.info("Processed %d/%d ultrasound images", index, len(candidates))

    if set(labels) != set(STAGES):
        raise RuntimeError(f"Expected images for all F0-F4 stages; found: {dict(accepted_counts)}")
    if min(accepted_counts.values()) < 2:
        raise RuntimeError("At least two images per stage are needed for a stratified holdout.")

    metadata = {
        "dataset": DATASET_REF,
        "dataset_url": DATASET_URL,
        "dataset_license": "CC BY-SA 4.0 as declared on Kaggle; attribute the source and share adaptations alike.",
        "modality": "liver ultrasound JPG/PNG",
        "stages": STAGES,
        "accepted_image_counts": dict(accepted_counts),
        "excluded_conflicting_filename_images": skipped_conflicts,
        "excluded_duplicate_images": skipped_duplicates,
        "excluded_invalid_images": skipped_invalid,
        "split_method": "stratified image-level 80/20 split; patient IDs are not supplied in the archive",
        "patient_disjoint_test_split": False,
        "clinical_notice": (
            "Experimental image classifier trained on a community-hosted dataset. "
            "The archive does not expose patient identifiers, so validation is image-level "
            "and may not be patient-disjoint. Not for clinical diagnosis."
        ),
    }
    return np.asarray(features, dtype=np.float32), np.asarray(labels), metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-zip",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "datasets"
        / "ultrasound_source"
        / "fibrosis_ultrasound.zip",
        help="Path to the Kaggle ultrasound dataset ZIP.",
    )
    args = parser.parse_args()
    if not args.data_zip.is_file():
        parser.error(f"Dataset ZIP not found: {args.data_zip}")

    with zipfile.ZipFile(args.data_zip) as archive:
        X, y, metadata = load_images(archive)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    model = make_pipeline(
        StandardScaler(),
        SVC(
            C=3,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    )
    LOGGER.info("Training on %d images; holding out %d images.", len(y_train), len(y_test))
    cv_scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
        n_jobs=1,
    )
    LOGGER.info(
        "Training cross-validation: macro F1 %.3f, accuracy %.3f",
        float(cv_scores["test_f1_macro"].mean()),
        float(cv_scores["test_accuracy"].mean()),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report = classification_report(y_test, predictions, labels=STAGES, zero_division=0, output_dict=True)
    metadata.update({
        "model_type": "experimental five-class ultrasound fibrosis classifier",
        "algorithm": "RBF SVC with standardized HOG, texture, color and intensity histogram features",
        "image_size": [128, 128],
        "feature_count": int(X.shape[1]),
        "training_images": int(len(y_train)),
        "test_images": int(len(y_test)),
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "training_cv_accuracy_mean": float(cv_scores["test_accuracy"].mean()),
        "training_cv_accuracy_std": float(cv_scores["test_accuracy"].std()),
        "training_cv_macro_f1_mean": float(cv_scores["test_f1_macro"].mean()),
        "training_cv_macro_f1_std": float(cv_scores["test_f1_macro"].std()),
        "classification_report": report,
        "confusion_matrix_labels": STAGES,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=STAGES).tolist(),
    })

    models_dir = Path(__file__).resolve().parent.parent / "backend" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "ultrasound_fibrosis_classifier.joblib"
    metadata_path = models_dir / "ultrasound_fibrosis_metadata.json"
    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    LOGGER.info("Saved model to %s", model_path)
    LOGGER.info("Held-out evaluation: %s", json.dumps(report, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
