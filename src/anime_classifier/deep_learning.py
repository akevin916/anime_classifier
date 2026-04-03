from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from .data import ImageClassificationDataset, ImageRecord, label_counts, stratified_sample
from .evaluation import compute_classification_metrics, save_confusion_matrix, save_training_curve


@dataclass
class DeepLearningConfig:
    backbone: str = "efficientnet_b0"
    train_ratio: float = 1.0
    use_class_weight: bool = False
    use_augmentation: bool = False
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-4
    image_size: int = 224
    random_state: int = 42
    device: str | None = None


def _resolve_device(requested_device: str | None) -> torch.device:
    if requested_device is not None:
        requested_device = requested_device.strip().lower()

    if requested_device in {"cuda", "gpu"}:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "GPU was requested but CUDA is not available. "
                "Install a CUDA-enabled PyTorch build and verify your NVIDIA driver."
            )
        return torch.device("cuda")

    if requested_device == "cpu":
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_transforms(image_size: int, augment: bool):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if augment:
        return transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _build_model(backbone: str, num_classes: int) -> nn.Module:
    if backbone != "efficientnet_b0":
        raise ValueError(f"Unsupported backbone: {backbone}. Only efficientnet_b0 is enabled in this project.")

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def _compute_class_weight_tensor(records: list[ImageRecord], label_to_index: dict[str, int], device: torch.device):
    counts = label_counts(records)
    total = sum(counts.values())
    weights = []
    for label, index in sorted(label_to_index.items(), key=lambda item: item[1]):
        weights.append(total / (len(label_to_index) * counts[label]))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _run_epoch(model, loader, criterion, optimizer, device, train_mode: bool):
    if train_mode:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []
    all_probabilities: list[np.ndarray] = []

    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            if train_mode:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, targets)

            if train_mode:
                loss.backward()
                optimizer.step()

            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (predictions == targets).sum().item()
            total_examples += batch_size
            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_probabilities.extend(probabilities.detach().cpu().numpy())

    history = {
        "loss": total_loss / max(1, total_examples),
        "accuracy": total_correct / max(1, total_examples),
        "targets": all_targets,
        "predictions": all_predictions,
        "probabilities": np.asarray(all_probabilities),
    }
    return history


def train_and_evaluate_deep_learning(
    train_records: list[ImageRecord],
    val_records: list[ImageRecord],
    class_names: list[str],
    config: DeepLearningConfig,
    output_dir: Path,
    log_prefix: str = "",
) -> dict[str, object]:
    _seed_everything(config.random_state)
    sampled_train_records = stratified_sample(train_records, config.train_ratio, seed=config.random_state)
    device = _resolve_device(config.device)
    cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    print(
        f"{log_prefix}device={device.type} | cuda_available={torch.cuda.is_available()} | "
        f"cuda_device={cuda_name}"
    )

    label_to_index = {label: index for index, label in enumerate(class_names)}
    train_dataset = ImageClassificationDataset(
        sampled_train_records,
        label_to_index=label_to_index,
        transform=_build_transforms(config.image_size, augment=config.use_augmentation),
    )
    val_dataset = ImageClassificationDataset(
        val_records,
        label_to_index=label_to_index,
        transform=_build_transforms(config.image_size, augment=False),
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    model = _build_model(config.backbone, num_classes=len(class_names)).to(device)
    class_weights = None
    if config.use_class_weight:
        class_weights = _compute_class_weight_tensor(sampled_train_records, label_to_index, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    training_started_at = time.perf_counter()

    for epoch_index in range(config.epochs):
        train_epoch = _run_epoch(model, train_loader, criterion, optimizer, device, train_mode=True)
        val_epoch = _run_epoch(model, val_loader, criterion, optimizer, device, train_mode=False)
        history["train_loss"].append(train_epoch["loss"])
        history["val_loss"].append(val_epoch["loss"])
        history["train_accuracy"].append(train_epoch["accuracy"])
        history["val_accuracy"].append(val_epoch["accuracy"])
        print(
            f"{log_prefix}epoch {epoch_index + 1}/{config.epochs} | "
            f"train_loss={train_epoch['loss']:.4f} val_loss={val_epoch['loss']:.4f} | "
            f"train_acc={train_epoch['accuracy']:.4f} val_acc={val_epoch['accuracy']:.4f}"
        )

    training_elapsed = time.perf_counter() - training_started_at
    final_val = _run_epoch(model, val_loader, criterion, optimizer, device, train_mode=False)
    metrics = compute_classification_metrics(
        final_val["targets"],
        final_val["predictions"],
        final_val["probabilities"],
        labels=range(len(class_names)),
    )

    confusion = np.zeros((len(class_names), len(class_names)), dtype=int)
    for true_label, predicted_label in zip(final_val["targets"], final_val["predictions"], strict=False):
        confusion[true_label, predicted_label] += 1

    run_name = (
        f"deep_{config.backbone}_ratio_{config.train_ratio:.2f}_"
        f"weighted_{int(config.use_class_weight)}_aug_{int(config.use_augmentation)}"
    )
    save_confusion_matrix(
        confusion,
        class_names,
        output_dir / "confusion_matrices" / f"{run_name}.png",
        title=run_name,
    )
    save_training_curve(history, output_dir / "training_curves" / f"{run_name}.png", title=run_name)

    return {
        "run_name": run_name,
        "model_family": "deep_learning",
        "model_name": config.backbone,
        "train_ratio": config.train_ratio,
        "use_class_weight": config.use_class_weight,
        "use_augmentation": config.use_augmentation,
        "epochs": config.epochs,
        "train_seconds": round(training_elapsed, 4),
        **metrics,
    }
