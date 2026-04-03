import argparse
import pathlib
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms


@dataclass
class Config:
    seed: int
    num_workers: int
    image_size: int
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    model_name: str
    label_smoothing: float
    mixup_alpha: float
    train_data_dir: str
    val_data_dir: str
    checkpoint_dir: str
    best_model_name: str


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, val_tf


def build_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    counts = Counter(dataset.targets)
    class_weight = {cls: 1.0 / count for cls, count in counts.items()}
    sample_weights = [class_weight[t] for t in dataset.targets]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if alpha <= 0.0:
        return x, y, y, 1.0

    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, float(lam)


def mixup_criterion(criterion: nn.Module, pred: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float) -> torch.Tensor:
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    mixup_alpha: float,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        x_mix, y_a, y_b, lam = mixup_data(x, y, alpha=mixup_alpha)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_mix)
        loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        pred = logits.argmax(dim=1)
        # Accuracy is approximate under mixup; still useful as trend.
        correct += (pred == y).sum().item()
        total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def load_config(path: pathlib.Path) -> Config:
    d: Dict = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Config(**d)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train anime character classifier")
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("configs/train_config.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf, val_tf = get_transforms(cfg.image_size)
    train_ds = datasets.ImageFolder(cfg.train_data_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(cfg.val_data_dir, transform=val_tf)

    sampler = build_sampler(train_ds)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = timm.create_model(cfg.model_name, pretrained=True, num_classes=len(train_ds.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    ckpt_dir = pathlib.Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / cfg.best_model_name

    best_acc = 0.0

    print(f"[INFO] classes={train_ds.classes}")
    print(f"[INFO] train={len(train_ds)} val={len(val_ds)} device={device}")

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            mixup_alpha=cfg.mixup_alpha,
        )
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"[EPOCH {epoch:02d}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
        )

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": train_ds.classes,
                    "config": cfg.__dict__,
                    "best_val_acc": best_acc,
                },
                best_path,
            )
            print(f"[SAVE] best model -> {best_path} (acc={best_acc:.4f})")

    print(f"[DONE] best_val_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
