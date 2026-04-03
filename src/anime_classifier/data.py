from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file()


def collect_records(root: Path) -> list[ImageRecord]:
    root = Path(root)
    records: list[ImageRecord] = []
    if not root.exists():
        return records

    for class_dir in sorted(item for item in root.iterdir() if item.is_dir()):
        for image_path in sorted(class_dir.iterdir()):
            if is_image_file(image_path):
                records.append(ImageRecord(path=image_path, label=class_dir.name))
    return records


def label_counts(records: Sequence[ImageRecord]) -> Counter:
    return Counter(record.label for record in records)


def common_labels(train_records: Sequence[ImageRecord], val_records: Sequence[ImageRecord]) -> list[str]:
    return sorted(set(record.label for record in train_records) & set(record.label for record in val_records))


def filter_to_labels(records: Sequence[ImageRecord], labels: Iterable[str]) -> list[ImageRecord]:
    label_set = set(labels)
    return [record for record in records if record.label in label_set]


def stratified_sample(records: Sequence[ImageRecord], ratio: float, seed: int) -> list[ImageRecord]:
    if ratio >= 1.0:
        return list(records)

    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[record.label].append(record)

    rng = random.Random(seed)
    sampled: list[ImageRecord] = []
    for label, items in grouped.items():
        shuffled = list(items)
        rng.shuffle(shuffled)
        sample_size = max(1, int(round(len(shuffled) * ratio)))
        sample_size = min(sample_size, len(shuffled))
        sampled.extend(shuffled[:sample_size])
    return sampled


def validate_train_val_split(train_root: Path, val_root: Path) -> tuple[list[ImageRecord], list[ImageRecord], list[str]]:
    train_records = collect_records(train_root)
    val_records = collect_records(val_root)

    if not train_records:
        raise ValueError(f"No training images found under {train_root}")
    if not val_records:
        raise ValueError(f"No validation images found under {val_root}")

    labels = common_labels(train_records, val_records)
    if len(labels) < 2:
        train_labels = sorted({record.label for record in train_records})
        val_labels = sorted({record.label for record in val_records})
        raise ValueError(
            "Training and validation splits do not share enough labels for classification. "
            f"Train labels: {train_labels}. Validation labels: {val_labels}. "
            "Rebuild processed data from raw data with scripts/prepare_dataset.py."
        )

    filtered_train = filter_to_labels(train_records, labels)
    filtered_val = filter_to_labels(val_records, labels)
    return filtered_train, filtered_val, labels


def _copy_records(records: Sequence[ImageRecord], destination_root: Path, split_name: str) -> None:
    for record in records:
        destination_dir = destination_root / split_name / record.label
        destination_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(record.path, destination_dir / record.path.name)


def _write_manifest(processed_dir: Path, train_records: Sequence[ImageRecord], val_records: Sequence[ImageRecord]) -> None:
    manifest_path = processed_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "label", "path"])
        writer.writeheader()
        for split_name, records in (("train", train_records), ("val", val_records)):
            for record in records:
                writer.writerow({
                    "split": split_name,
                    "label": record.label,
                    "path": str(record.path),
                })


def _build_fold_metadata(records: Sequence[ImageRecord], k_folds: int, seed: int) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        grouped[record.label].append(record)

    rng = random.Random(seed)
    fold_buckets: list[list[ImageRecord]] = [[] for _ in range(k_folds)]
    for items in grouped.values():
        shuffled = list(items)
        rng.shuffle(shuffled)
        for index, record in enumerate(shuffled):
            fold_buckets[index % k_folds].append(record)

    fold_metadata: dict[str, list[dict[str, str]]] = {}
    for fold_index in range(k_folds):
        fold_name = f"fold_{fold_index + 1}"
        fold_metadata[fold_name] = [
            {"path": str(record.path), "label": record.label}
            for record in sorted(fold_buckets[fold_index], key=lambda item: (item.label, str(item.path)))
        ]
    return fold_metadata


def prepare_processed_dataset(
    raw_dir: Path,
    processed_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
    min_images_per_class: int = 2,
    max_images_per_class: int | None = None,
    k_folds: int = 5,
) -> dict[str, object]:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    if not raw_dir.exists():
        raise ValueError(f"Raw data directory does not exist: {raw_dir}")

    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    (processed_dir / "train").mkdir(parents=True, exist_ok=True)
    (processed_dir / "val").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    train_records: list[ImageRecord] = []
    val_records: list[ImageRecord] = []
    all_records: list[ImageRecord] = []
    summary: dict[str, dict[str, int]] = {}

    for class_dir in sorted(item for item in raw_dir.iterdir() if item.is_dir()):
        image_paths = [path for path in sorted(class_dir.iterdir()) if is_image_file(path)]
        if len(image_paths) < min_images_per_class:
            continue
        if max_images_per_class is not None:
            image_paths = image_paths[:max_images_per_class]

        rng.shuffle(image_paths)
        val_count = max(1, int(round(len(image_paths) * val_ratio)))
        val_count = min(val_count, len(image_paths) - 1)
        train_paths = image_paths[val_count:]
        val_paths = image_paths[:val_count]

        class_train_records = [ImageRecord(path=path, label=class_dir.name) for path in train_paths]
        class_val_records = [ImageRecord(path=path, label=class_dir.name) for path in val_paths]
        train_records.extend(class_train_records)
        val_records.extend(class_val_records)
        all_records.extend(class_train_records)
        all_records.extend(class_val_records)
        summary[class_dir.name] = {"train": len(class_train_records), "val": len(class_val_records)}

    _copy_records(train_records, processed_dir, "train")
    _copy_records(val_records, processed_dir, "val")
    _write_manifest(processed_dir, train_records, val_records)

    folds_path = processed_dir / "folds.json"
    with folds_path.open("w", encoding="utf-8") as handle:
        json.dump(_build_fold_metadata(all_records, k_folds=k_folds, seed=seed), handle, indent=2)

    return {
        "processed_dir": str(processed_dir),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "class_summary": summary,
        "folds_path": str(folds_path),
    }


class ImageClassificationDataset(Dataset):
    def __init__(self, records: Sequence[ImageRecord], label_to_index: dict[str, int], transform=None):
        self.records = list(records)
        self.label_to_index = dict(label_to_index)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.label_to_index[record.label]
