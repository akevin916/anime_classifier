from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.preprocessing import label_binarize


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: np.ndarray | None,
    labels: Sequence[int],
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    if y_prob is None:
        metrics["auroc_macro_ovr"] = None
        return metrics

    try:
        y_true_binary = label_binarize(y_true, classes=list(labels))
        metrics["auroc_macro_ovr"] = float(
            roc_auc_score(y_true_binary, y_prob, average="macro", multi_class="ovr")
        )
    except ValueError:
        metrics["auroc_macro_ovr"] = None
    return metrics


def save_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(max(8, len(class_names) * 0.7), max(6, len(class_names) * 0.6)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_training_curve(history: dict[str, list[float]], output_path: Path, title: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.get("train_loss", []), label="Train loss")
    plt.plot(epochs, history.get("val_loss", []), label="Val loss")
    plt.title(f"{title} loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.get("train_accuracy", []), label="Train accuracy")
    plt.plot(epochs, history.get("val_accuracy", []), label="Val accuracy")
    plt.title(f"{title} accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_results_csv(results: Sequence[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        return

    fieldnames: list[str] = []
    for result in results:
        for key in result.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def save_results_json(results: Sequence[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(list(results), handle, indent=2)


def plot_data_amount_summary(results: Sequence[dict[str, object]], output_path: Path) -> None:
    data_rows = [row for row in results if row.get("experiment_group") == "data_amount"]
    if not data_rows:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    models = sorted({row["model_family"] for row in data_rows})
    for model_family in models:
        model_rows = sorted(
            [row for row in data_rows if row["model_family"] == model_family],
            key=lambda item: float(item["train_ratio"]),
        )
        plt.plot(
            [float(row["train_ratio"]) for row in model_rows],
            [float(row["accuracy"]) for row in model_rows],
            marker="o",
            label=str(model_family),
        )
    plt.xlabel("Training data ratio")
    plt.ylabel("Validation accuracy")
    plt.title("Impact of training data amount")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
