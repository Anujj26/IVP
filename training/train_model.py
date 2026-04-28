from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend.app.config import Settings
from backend.app.pipeline import DrowsinessPipeline


def resolve_dataset(dataset_path: str | None) -> Path:
    if dataset_path:
        return Path(dataset_path).expanduser().resolve()

    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover - optional setup dependency
        raise RuntimeError("Install kagglehub or pass --dataset-path to train locally.") from exc

    root = Path(kagglehub.dataset_download("ismailnasri20/driver-drowsiness-dataset-ddd"))
    return root / "Driver Drowsiness Dataset (DDD)"


def collect_samples(dataset_root: Path, limit_per_class: int) -> list[tuple[Path, int]]:
    drowsy = sorted((dataset_root / "Drowsy").glob("*.*"))
    alert = sorted((dataset_root / "Non Drowsy").glob("*.*"))

    if not drowsy or not alert:
        raise RuntimeError(f"Dataset folders are missing under {dataset_root}.")

    selected_drowsy = random.sample(drowsy, min(limit_per_class, len(drowsy)))
    selected_alert = random.sample(alert, min(limit_per_class, len(alert)))
    samples = [(path, 1) for path in selected_drowsy] + [(path, 0) for path in selected_alert]
    random.shuffle(samples)
    return samples


def batch_extract(pipeline: DrowsinessPipeline, samples: list[tuple[Path, int]]) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    features, labels = [], []
    for image_path, label in samples:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        vector, _ = pipeline.extract_feature_vector(image)
        features.append(vector)
        labels.append(label)
    return np.asarray(features), np.asarray(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train landmark-derived drowsiness model artifacts.")
    parser.add_argument("--dataset-path", type=str, default=None, help="Path to the DDD dataset root.")
    parser.add_argument("--limit-per-class", type=int, default=4000, help="Max images to use per class.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    settings = Settings()
    dataset_root = resolve_dataset(args.dataset_path)
    samples = collect_samples(dataset_root, args.limit_per_class)
    pipeline = DrowsinessPipeline(settings)
    X, y = batch_extract(pipeline, samples)

    if len(X) == 0:
        raise RuntimeError("No usable images were found for feature extraction.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=args.seed,
    )

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=args.seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=args.seed
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.1, random_state=args.seed
        ),
    }

    best_name = ""
    best_model = None
    best_accuracy = -1.0
    best_f1 = -1.0

    for name, model in classifiers.items():
        model.fit(X_train_scaled, y_train)
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test_scaled)[:, 1]
            predictions = (probabilities > settings.probability_threshold).astype(int)
        else:
            predictions = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions, average="macro")
        print(f"{name:20s} accuracy={accuracy:.4f} f1={f1:.4f}")
        if accuracy > best_accuracy:
            best_name = name
            best_model = model
            best_accuracy = accuracy
            best_f1 = f1

    if hasattr(best_model, "predict_proba"):
        best_probabilities = best_model.predict_proba(X_test_scaled)[:, 1]
        best_predictions = (best_probabilities > settings.probability_threshold).astype(int)
    else:
        best_predictions = best_model.predict(X_test_scaled)

    tn, fp, fn, tp = confusion_matrix(y_test, best_predictions).ravel()
    false_negative_rate = fn / max(fn + tp, 1)

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, settings.models_dir / "model.joblib")
    joblib.dump(scaler, settings.models_dir / "scaler.joblib")
    metadata = {
        "classifier_name": best_name,
        "accuracy": best_accuracy * 100.0,
        "macro_f1": best_f1,
        "default_threshold": settings.default_threshold,
        "probability_threshold": settings.probability_threshold,
        "eye_closed_ratio_threshold": settings.eye_closed_ratio_threshold,
        "false_negative_rate": false_negative_rate * 100.0,
        "dataset_root": str(dataset_root),
        "limit_per_class": args.limit_per_class,
    }
    (settings.models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved model artifacts to {settings.models_dir}")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
