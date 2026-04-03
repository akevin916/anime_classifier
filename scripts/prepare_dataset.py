from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anime_classifier.experiments import prepare_dataset_if_requested, save_preparation_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare processed train/val splits from raw image folders.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-images-per-class", type=int, default=5)
    parser.add_argument("--max-images-per-class", type=int, default=None)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--report-path", type=Path, default=ROOT / "outputs" / "prepare_dataset_report.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = prepare_dataset_if_requested(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        val_ratio=args.val_ratio,
        seed=args.seed,
        min_images_per_class=args.min_images_per_class,
        max_images_per_class=args.max_images_per_class,
        k_folds=args.k_folds,
    )
    save_preparation_report(report, args.report_path)
    print(f"Processed dataset created at: {args.processed_dir}")
    print(f"Preparation report saved to: {args.report_path}")


if __name__ == "__main__":
    main()
