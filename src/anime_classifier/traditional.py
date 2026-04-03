from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from .data import ImageRecord, stratified_sample
from .evaluation import compute_classification_metrics, save_confusion_matrix
from .features import build_feature_matrix


@dataclass
class TraditionalConfig:
    model_name: str = "svm"
    train_ratio: float = 1.0
    use_class_weight: bool = False
    pca_components: float | None = None
    random_state: int = 42
    image_size: tuple[int, int] = (128, 128)
    histogram_bins: int = 16


def _build_classifier(config: TraditionalConfig):
    if config.model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            random_state=config.random_state,
            n_jobs=-1,
            class_weight="balanced_subsample" if config.use_class_weight else None,
        )

    return SVC(
        kernel="rbf",
        C=3.0,
        gamma="scale",
        probability=True,
        class_weight="balanced" if config.use_class_weight else None,
        random_state=config.random_state,
    )


def train_and_evaluate_traditional(
    train_records: list[ImageRecord],
    val_records: list[ImageRecord],
    class_names: list[str],
    config: TraditionalConfig,
    output_dir: Path,
) -> dict[str, object]:
    sampled_train_records = stratified_sample(train_records, config.train_ratio, seed=config.random_state)
    x_train, y_train_labels, feature_time = build_feature_matrix(
        sampled_train_records,
        image_size=config.image_size,
        bins=config.histogram_bins,
    )
    x_val, y_val_labels, _ = build_feature_matrix(val_records, image_size=config.image_size, bins=config.histogram_bins)

    label_encoder = LabelEncoder()
    label_encoder.fit(class_names)
    y_train = label_encoder.transform(y_train_labels)
    y_val = label_encoder.transform(y_val_labels)

    steps: list[tuple[str, object]] = [("scaler", StandardScaler())]
    if config.pca_components is not None:
        steps.append(("pca", PCA(n_components=config.pca_components, random_state=config.random_state)))
    steps.append(("classifier", _build_classifier(config)))
    pipeline = Pipeline(steps)

    training_started_at = time.perf_counter()
    pipeline.fit(x_train, y_train)
    training_elapsed = time.perf_counter() - training_started_at

    y_pred = pipeline.predict(x_val)
    y_prob = pipeline.predict_proba(x_val) if hasattr(pipeline, "predict_proba") else None
    metrics = compute_classification_metrics(y_val, y_pred, y_prob, labels=range(len(class_names)))

    confusion = np.zeros((len(class_names), len(class_names)), dtype=int)
    for true_label, predicted_label in zip(y_val, y_pred, strict=False):
        confusion[true_label, predicted_label] += 1

    run_name = (
        f"traditional_{config.model_name}_ratio_{config.train_ratio:.2f}_"
        f"weighted_{int(config.use_class_weight)}_pca_{config.pca_components or 'none'}"
    )
    save_confusion_matrix(
        confusion,
        class_names,
        output_dir / "confusion_matrices" / f"{run_name}.png",
        title=run_name,
    )

    return {
        "run_name": run_name,
        "model_family": "traditional",
        "model_name": config.model_name,
        "train_ratio": config.train_ratio,
        "use_class_weight": config.use_class_weight,
        "pca_components": config.pca_components,
        "feature_seconds": round(feature_time, 4),
        "train_seconds": round(training_elapsed, 4),
        **metrics,
    }
