from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_DIR = (
    PROJECT_ROOT
    / "02_data"
    / "processed"
    / "litnet_10pct"
    / "catboost_label__clean"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "06_experiments" / "tree_baselines_litnet_10pct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train separate Random Forest and XGBoost baselines on the "
            "preprocessed LITNET-2020 10% splits."
        )
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=25_000,
        help=(
            "Maximum stratified training rows for this run. Set to 0 to use "
            "the full training split."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=25_000)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_tensor(path: Path) -> torch.Tensor:
    if not path.is_file():
        raise FileNotFoundError(f"Required tensor not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def stratified_sample_indices(
    labels: np.ndarray,
    sample_size: int,
    num_classes: int,
    seed: int,
) -> np.ndarray:
    class_counts = np.bincount(labels, minlength=num_classes)
    if np.any(class_counts == 0):
        raise ValueError("The training split is missing one or more mapped classes.")
    if sample_size < num_classes:
        raise ValueError(
            f"Sample size must be at least {num_classes} to include every class."
        )
    if sample_size >= len(labels):
        return np.arange(len(labels), dtype=np.int64)

    ideal_counts = class_counts * (sample_size / len(labels))
    sample_counts = np.maximum(np.floor(ideal_counts).astype(np.int64), 1)
    remainders = ideal_counts - np.floor(ideal_counts)
    assigned = int(sample_counts.sum())

    if assigned > sample_size:
        for class_id in np.argsort(remainders):
            while sample_counts[class_id] > 1 and assigned > sample_size:
                sample_counts[class_id] -= 1
                assigned -= 1
    elif assigned < sample_size:
        for class_id in np.argsort(-remainders):
            if assigned == sample_size:
                break
            sample_counts[class_id] += 1
            assigned += 1

    if assigned != sample_size or np.any(sample_counts > class_counts):
        raise ValueError("Could not allocate the stratified training sample.")

    rng = np.random.default_rng(seed)
    selected = []
    for class_id, count in enumerate(sample_counts):
        class_indices = np.flatnonzero(labels == class_id)
        selected.append(
            rng.choice(class_indices, size=int(count), replace=False)
        )
    result = np.concatenate(selected)
    rng.shuffle(result)
    return result


def predict_in_batches(model: Any, features: np.ndarray, batch_size: int) -> np.ndarray:
    predictions = np.empty(len(features), dtype=np.int64)
    for start in range(0, len(features), batch_size):
        end = min(start + batch_size, len(features))
        predictions[start:end] = model.predict(features[start:end])
    return predictions


def summarize_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_ids: list[int],
    class_names: list[str],
) -> tuple[dict[str, float], pd.DataFrame]:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=class_ids,
        zero_division=0,
    )
    summary = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(
            precision_recall_fscore_support(
                labels,
                predictions,
                labels=class_ids,
                average="weighted",
                zero_division=0,
            )[2]
        ),
    }
    per_class = pd.DataFrame(
        {
            "class_id": class_ids,
            "class_name": class_names,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )
    return summary, per_class


def save_and_print_metrics(
    model_name: str,
    model: Any,
    fit_seconds: float,
    training_rows: int,
    available_training_rows: int,
    seed: int,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_ids: list[int],
    class_names: list[str],
    output_dir: Path,
    batch_size: int,
) -> None:
    print(f"\nEvaluating {model_name} on validation split...", flush=True)
    val_predictions = predict_in_batches(model, X_val, batch_size)
    val_summary, _ = summarize_metrics(
        y_val, val_predictions, class_ids, class_names
    )
    del val_predictions

    print(f"Evaluating {model_name} on test split...", flush=True)
    test_predictions = predict_in_batches(model, X_test, batch_size)
    test_summary, per_class = summarize_metrics(
        y_test, test_predictions, class_ids, class_names
    )
    report = classification_report(
        y_test,
        test_predictions,
        labels=class_ids,
        target_names=class_names,
        zero_division=0,
        digits=4,
    )

    print(f"\n{model_name} test metrics")
    print(f"Accuracy:     {test_summary['accuracy']:.4f}")
    print(f"Macro F1:     {test_summary['macro_f1']:.4f}")
    print(f"Weighted F1:  {test_summary['weighted_f1']:.4f}")
    print("\nPer-class test report:")
    print(report)

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = model_name.lower().replace(" ", "_")
    result = {
        "model": model_name,
        "fit_seconds": fit_seconds,
        "training_rows": training_rows,
        "available_training_rows": available_training_rows,
        "seed": seed,
        "test_rows": int(len(y_test)),
        "validation_metrics": val_summary,
        "test_metrics": test_summary,
        "classification_report": classification_report(
            y_test,
            test_predictions,
            labels=class_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    }
    (output_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    per_class.to_csv(output_dir / f"{prefix}_per_class.csv", index=False)
    pd.DataFrame(
        confusion_matrix(y_test, test_predictions, labels=class_ids),
        index=class_names,
        columns=class_names,
    ).to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
    del test_predictions


def main() -> None:
    args = parse_args()
    if args.max_train_rows < 0:
        raise ValueError("--max-train-rows must be zero or a positive integer.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be a positive integer.")
    if args.n_jobs < 1:
        raise ValueError("--n-jobs must be a positive integer.")

    processed_dir = args.processed_dir.resolve()
    output_dir = args.output_dir.resolve()
    mapping_path = processed_dir / "label_mapping.csv"
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Label mapping not found: {mapping_path}")
    mapping = pd.read_csv(mapping_path).sort_values("class_id")
    class_ids = mapping["class_id"].astype(int).tolist()
    class_names = mapping["class_name"].astype(str).tolist()
    if class_ids != list(range(len(class_ids))):
        raise ValueError("Class IDs must be contiguous and start at zero.")

    print(f"Loading preprocessed splits from: {processed_dir}", flush=True)
    X_train_tensor = load_tensor(processed_dir / "X_train.pt")
    y_train_tensor = load_tensor(processed_dir / "y_train.pt")
    X_val_tensor = load_tensor(processed_dir / "X_val.pt")
    y_val_tensor = load_tensor(processed_dir / "y_val.pt")
    X_test_tensor = load_tensor(processed_dir / "X_test.pt")
    y_test_tensor = load_tensor(processed_dir / "y_test.pt")

    if X_train_tensor.ndim != 2 or X_train_tensor.shape[1] == 0:
        raise ValueError("Training features must be a non-empty 2D tensor.")
    if len(X_train_tensor) != len(y_train_tensor):
        raise ValueError("Training feature and label row counts do not match.")
    if len(X_val_tensor) != len(y_val_tensor):
        raise ValueError("Validation feature and label row counts do not match.")
    if len(X_test_tensor) != len(y_test_tensor):
        raise ValueError("Test feature and label row counts do not match.")

    y_train = y_train_tensor.numpy()
    y_val = y_val_tensor.numpy()
    y_test = y_test_tensor.numpy()
    if not np.isin(y_train, class_ids).all():
        raise ValueError("Training labels do not match label_mapping.csv.")
    if not np.isin(y_val, class_ids).all() or not np.isin(y_test, class_ids).all():
        raise ValueError("Validation/test labels do not match label_mapping.csv.")

    if args.max_train_rows and args.max_train_rows < len(y_train):
        selected_indices = stratified_sample_indices(
            labels=y_train,
            sample_size=args.max_train_rows,
            num_classes=len(class_ids),
            seed=args.seed,
        )
        X_train = X_train_tensor[torch.from_numpy(selected_indices)].numpy()
        y_fit = y_train[selected_indices]
    else:
        X_train = X_train_tensor.numpy()
        y_fit = y_train

    X_val = X_val_tensor.numpy()
    X_test = X_test_tensor.numpy()
    print(
        f"Training rows used: {len(y_fit):,} / {len(y_train):,} "
        f"(stratified sample; validation={len(y_val):,}, test={len(y_test):,})",
        flush=True,
    )
    if len(y_fit) < len(y_train):
        print(
            "Note: metrics describe models trained on the capped training sample, "
            "not the full 10% training split.",
            flush=True,
        )

    random_forest = RandomForestClassifier(
        n_estimators=32,
        max_depth=12,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=args.n_jobs,
        random_state=args.seed,
    )
    print("\nFitting Random Forest...", flush=True)
    started = time.perf_counter()
    random_forest.fit(X_train, y_fit)
    rf_fit_seconds = time.perf_counter() - started
    save_and_print_metrics(
        "Random Forest",
        random_forest,
        rf_fit_seconds,
        len(y_fit),
        len(y_train),
        args.seed,
        X_val,
        y_val,
        X_test,
        y_test,
        class_ids,
        class_names,
        output_dir,
        args.batch_size,
    )
    del random_forest
    gc.collect()

    xgboost_model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(class_ids),
        eval_metric="mlogloss",
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        n_jobs=args.n_jobs,
        random_state=args.seed,
        verbosity=0,
    )
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_fit)
    print("\nFitting XGBoost...", flush=True)
    started = time.perf_counter()
    xgboost_model.fit(X_train, y_fit, sample_weight=sample_weights, verbose=False)
    xgb_fit_seconds = time.perf_counter() - started
    save_and_print_metrics(
        "XGBoost",
        xgboost_model,
        xgb_fit_seconds,
        len(y_fit),
        len(y_train),
        args.seed,
        X_val,
        y_val,
        X_test,
        y_test,
        class_ids,
        class_names,
        output_dir,
        args.batch_size,
    )
    print(f"\nMetrics and reports saved to: {output_dir}")


if __name__ == "__main__":
    main()
