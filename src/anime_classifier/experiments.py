from __future__ import annotations

import json
import time
from pathlib import Path

from .data import prepare_processed_dataset, validate_train_val_split
from .deep_learning import DeepLearningConfig, train_and_evaluate_deep_learning
from .evaluation import plot_data_amount_summary, save_results_csv, save_results_json
from .traditional import TraditionalConfig, train_and_evaluate_traditional


def _print_run_summary(run_index: int, total_runs: int, group_name: str, result: dict[str, object]) -> None:
    print(
        f"[{run_index}/{total_runs}] {group_name} | {result['run_name']} | "
        f"acc={result.get('accuracy')} f1={result.get('f1_macro')} "
        f"auroc={result.get('auroc_macro_ovr')}"
    )


def run_all_experiments(
    data_root: str | Path,
    output_dir: str | Path,
    traditional_model: str = "svm",
    cnn_backbone: str = "efficientnet_b0",
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    seed: int = 42,
    device: str | None = None,
) -> list[dict[str, object]]:
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    if traditional_model != "svm":
        raise ValueError(f"Unsupported traditional model: {traditional_model}. Only svm is enabled in this project.")
    if cnn_backbone != "efficientnet_b0":
        raise ValueError(f"Unsupported CNN backbone: {cnn_backbone}. Only efficientnet_b0 is enabled in this project.")
    train_records, val_records, class_names = validate_train_val_split(data_root / "train", data_root / "val")
    total_runs = 15
    run_index = 0
    started_at = time.perf_counter()

    results: list[dict[str, object]] = []

    for ratio in (0.2, 0.5, 0.8, 1.0):
        print(f"Starting data_amount traditional run (ratio={ratio:.2f})...")
        traditional_result = train_and_evaluate_traditional(
            train_records,
            val_records,
            class_names,
            config=TraditionalConfig(model_name=traditional_model, train_ratio=ratio, random_state=seed),
            output_dir=output_dir,
        )
        traditional_result["experiment_group"] = "data_amount"
        results.append(traditional_result)
        run_index += 1
        _print_run_summary(run_index, total_runs, "data_amount", traditional_result)

        print(f"Starting data_amount deep run (ratio={ratio:.2f})...")
        deep_result = train_and_evaluate_deep_learning(
            train_records,
            val_records,
            class_names,
            config=DeepLearningConfig(
                backbone=cnn_backbone,
                train_ratio=ratio,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                random_state=seed,
                device=device,
            ),
            output_dir=output_dir,
            log_prefix=f"[run {run_index + 1}/{total_runs}] ",
        )
        deep_result["experiment_group"] = "data_amount"
        results.append(deep_result)
        run_index += 1
        _print_run_summary(run_index, total_runs, "data_amount", deep_result)

    for use_class_weight in (False, True):
        print(f"Starting data_balance traditional run (class_weight={use_class_weight})...")
        traditional_result = train_and_evaluate_traditional(
            train_records,
            val_records,
            class_names,
            config=TraditionalConfig(
                model_name=traditional_model,
                train_ratio=1.0,
                use_class_weight=use_class_weight,
                random_state=seed,
            ),
            output_dir=output_dir,
        )
        traditional_result["experiment_group"] = "data_balance"
        results.append(traditional_result)
        run_index += 1
        _print_run_summary(run_index, total_runs, "data_balance", traditional_result)

        print(f"Starting data_balance deep run (class_weight={use_class_weight})...")
        deep_result = train_and_evaluate_deep_learning(
            train_records,
            val_records,
            class_names,
            config=DeepLearningConfig(
                backbone=cnn_backbone,
                train_ratio=1.0,
                use_class_weight=use_class_weight,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                random_state=seed,
                device=device,
            ),
            output_dir=output_dir,
            log_prefix=f"[run {run_index + 1}/{total_runs}] ",
        )
        deep_result["experiment_group"] = "data_balance"
        results.append(deep_result)
        run_index += 1
        _print_run_summary(run_index, total_runs, "data_balance", deep_result)

    for use_augmentation in (False, True):
        print(f"Starting augmentation deep run (use_augmentation={use_augmentation})...")
        deep_result = train_and_evaluate_deep_learning(
            train_records,
            val_records,
            class_names,
            config=DeepLearningConfig(
                backbone=cnn_backbone,
                train_ratio=1.0,
                use_augmentation=use_augmentation,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                random_state=seed,
                device=device,
            ),
            output_dir=output_dir,
            log_prefix=f"[run {run_index + 1}/{total_runs}] ",
        )
        deep_result["experiment_group"] = "augmentation"
        results.append(deep_result)
        run_index += 1
        _print_run_summary(run_index, total_runs, "augmentation", deep_result)

    for pca_components in (None, 0.95, 0.99):
        print(f"Starting dimensionality_reduction traditional run (pca={pca_components})...")
        traditional_result = train_and_evaluate_traditional(
            train_records,
            val_records,
            class_names,
            config=TraditionalConfig(
                model_name=traditional_model,
                train_ratio=1.0,
                pca_components=pca_components,
                random_state=seed,
            ),
            output_dir=output_dir,
        )
        traditional_result["experiment_group"] = "dimensionality_reduction"
        results.append(traditional_result)
        run_index += 1
        _print_run_summary(run_index, total_runs, "dimensionality_reduction", traditional_result)

    save_results_csv(results, output_dir / "summary.csv")
    save_results_json(results, output_dir / "summary.json")
    plot_data_amount_summary(results, output_dir / "plots" / "data_amount_accuracy.png")
    elapsed = time.perf_counter() - started_at
    print(f"All experiments finished in {elapsed:.2f} seconds. Results saved to: {output_dir}")
    return results


def prepare_dataset_if_requested(
    raw_dir: str | Path,
    processed_dir: str | Path,
    val_ratio: float,
    seed: int,
    min_images_per_class: int,
    max_images_per_class: int | None,
    k_folds: int,
) -> dict[str, object]:
    return prepare_processed_dataset(
        raw_dir=Path(raw_dir),
        processed_dir=Path(processed_dir),
        val_ratio=val_ratio,
        seed=seed,
        min_images_per_class=min_images_per_class,
        max_images_per_class=max_images_per_class,
        k_folds=k_folds,
    )


def save_preparation_report(report: dict[str, object], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
