from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anime_classifier.experiments import run_all_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full experiment suite for anime character classification.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "experiments")
    parser.add_argument("--traditional-model", choices=["svm"], default="svm")
    parser.add_argument("--cnn-backbone", choices=["efficientnet_b0"], default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_all_experiments(
        data_root=args.data_root,
        output_dir=args.output_dir,
        traditional_model=args.traditional_model,
        cnn_backbone=args.cnn_backbone,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device=None if args.device == "auto" else args.device,
    )
    print(f"Completed {len(results)} experiment runs.")
    print(f"Results saved under: {args.output_dir}")


if __name__ == "__main__":
    main()
