import argparse
import pathlib
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import imagehash
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from tqdm import tqdm

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class ImageItem:
    path: pathlib.Path
    label: str
    phash: imagehash.ImageHash


def list_images(root: pathlib.Path) -> Dict[str, List[pathlib.Path]]:
    data: Dict[str, List[pathlib.Path]] = {}
    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue
        images = [p for p in label_dir.rglob("*") if p.suffix.lower() in VALID_EXTENSIONS]
        if images:
            data[label_dir.name] = images
    return data


def compute_hash(path: pathlib.Path) -> imagehash.ImageHash:
    with Image.open(path) as img:
        img = img.convert("RGB")
        return imagehash.phash(img)


def validate_and_hash(data: Dict[str, List[pathlib.Path]]) -> List[ImageItem]:
    items: List[ImageItem] = []
    for label, paths in data.items():
        for p in tqdm(paths, desc=f"hashing:{label}"):
            try:
                h = compute_hash(p)
                items.append(ImageItem(path=p, label=label, phash=h))
            except (UnidentifiedImageError, OSError, ValueError):
                continue
    return items


def dedupe(items: List[ImageItem], hamming_threshold: int) -> List[ImageItem]:
    by_label: Dict[str, List[ImageItem]] = defaultdict(list)
    for item in items:
        by_label[item.label].append(item)

    kept: List[ImageItem] = []

    # Per-class dedupe first to remove near-identical frame sequences.
    for label, cls_items in by_label.items():
        cls_kept: List[ImageItem] = []
        for item in cls_items:
            duplicated = False
            for existing in cls_kept:
                if item.phash - existing.phash <= hamming_threshold:
                    duplicated = True
                    break
            if not duplicated:
                cls_kept.append(item)
        kept.extend(cls_kept)
        print(f"[INFO] label={label} before={len(cls_items)} after={len(cls_kept)}")

    return kept


def stratified_split(
    items: List[ImageItem],
    val_ratio: float,
    seed: int,
) -> Tuple[List[ImageItem], List[ImageItem]]:
    labels = [x.label for x in items]
    train_idx, val_idx = train_test_split(
        list(range(len(items))),
        test_size=val_ratio,
        random_state=seed,
        stratify=labels,
    )
    train_items = [items[i] for i in train_idx]
    val_items = [items[i] for i in val_idx]
    return train_items, val_items


def copy_split(items: List[ImageItem], out_root: pathlib.Path, split_name: str) -> None:
    for item in items:
        out_dir = out_root / split_name / item.label
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / item.path.name
        if target.exists():
            stem = target.stem
            suffix = target.suffix
            idx = 1
            while target.exists():
                target = out_dir / f"{stem}_{idx}{suffix}"
                idx += 1
        shutil.copy2(item.path, target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and split anime dataset")
    parser.add_argument("--input", type=pathlib.Path, default=pathlib.Path("data/raw"), help="Raw data root")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("data/processed"), help="Processed data root")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio")
    parser.add_argument("--hamming-threshold", type=int, default=4, help="pHash hamming threshold")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--clear-output", action="store_true", help="Delete output folder before writing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    if not args.input.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input}")

    if args.clear_output and args.output.exists():
        shutil.rmtree(args.output)

    data = list_images(args.input)
    if not data:
        raise RuntimeError("No class folders or images found in input directory")

    items = validate_and_hash(data)
    if len(items) < 10:
        raise RuntimeError("Too few valid images after validation")

    deduped = dedupe(items, hamming_threshold=args.hamming_threshold)
    train_items, val_items = stratified_split(deduped, args.val_ratio, args.seed)

    copy_split(train_items, args.output, "train")
    copy_split(val_items, args.output, "val")

    print(f"[DONE] train={len(train_items)}, val={len(val_items)}, total={len(deduped)}")


if __name__ == "__main__":
    main()
