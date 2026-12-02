from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
import torch

from src.evaluation.inference import load_checkpoint
from src.models.halccon_fixed_litnet import HALCCONMulticlass


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "02_data" / "processed" / "litnet_1pct" / "catboost_label__clean"
DEFAULT_INPUT = ROOT / "1pct_files" / "litnet_1pct_2.csv"


def classification_metrics(
    confusion: list[list[int]],
    labels: list[str],
) -> dict[str, object]:
    supports = [sum(row) for row in confusion]
    predicted_counts = [
        sum(confusion[row][column] for row in range(len(labels)))
        for column in range(len(labels))
    ]
    per_class = {}
    precisions = []
    recalls = []
    f1_scores = []
    for index, label in enumerate(labels):
        true_positive = confusion[index][index]
        precision = true_positive / predicted_counts[index] if predicted_counts[index] else 0.0
        recall = true_positive / supports[index] if supports[index] else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": supports[index],
        }

    evaluated = sum(supports)
    if not evaluated:
        return {
            "evaluated_rows": 0,
            "accuracy": None,
            "macro_avg": None,
            "weighted_avg": None,
            "per_class": per_class,
            "confusion_matrix": {"labels": labels, "values": confusion},
        }

    diagonal = sum(confusion[index][index] for index in range(len(labels)))

    def average(values: list[float], weighted: bool) -> float:
        if weighted:
            return sum(value * count for value, count in zip(values, supports)) / evaluated
        return sum(values) / len(values)

    return {
        "evaluated_rows": evaluated,
        "accuracy": diagonal / evaluated,
        "macro_avg": {
            "precision": average(precisions, False),
            "recall": average(recalls, False),
            "f1_score": average(f1_scores, False),
        },
        "weighted_avg": {
            "precision": average(precisions, True),
            "recall": average(recalls, True),
            "f1_score": average(f1_scores, True),
        },
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "values": confusion},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a LITNET 1% CSV and run the HALCCon checkpoint."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "local_predictions.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Input CSV not found: {args.input}")
    if args.max_rows is not None and args.max_rows < 1:
        raise ValueError("--max-rows must be a positive integer.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be a positive integer.")

    required_artifacts = (
        "feature_list.csv",
        "feature_scaler.csv",
        "feature_encoder.joblib",
        "preprocess_metadata.json",
        "label_mapping.csv",
    )
    missing = [name for name in required_artifacts if not (ARTIFACTS / name).is_file()]
    checkpoint_path = ROOT / "results" / "halccon" / "best.ckpt"
    if missing or not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing model files: {', '.join(missing + ([str(checkpoint_path)] if not checkpoint_path.is_file() else []))}"
        )

    feature_columns = pd.read_csv(ARTIFACTS / "feature_list.csv")["feature"].astype(str).tolist()
    scaler = pd.read_csv(ARTIFACTS / "feature_scaler.csv")
    if scaler["feature"].astype(str).tolist() != feature_columns:
        raise ValueError("Scaler feature order does not match feature_list.csv.")
    feature_min = pd.Series(scaler["min"].to_numpy(), index=feature_columns)
    feature_max = pd.Series(scaler["max"].to_numpy(), index=feature_columns)

    metadata = json.loads(
        (ARTIFACTS / "preprocess_metadata.json").read_text(encoding="utf-8")
    )
    target_column = str(metadata.get("target_column", "attack_t"))
    encoder = joblib.load(ARTIFACTS / "feature_encoder.joblib")
    if not hasattr(encoder, "min_group_lumping_"):
        encoder.min_group_lumping_ = {}
    if not hasattr(encoder, "keep_components"):
        encoder.keep_components = False

    mapping = pd.read_csv(ARTIFACTS / "label_mapping.csv")
    label_by_id = {
        int(row.class_id): str(row.class_name)
        for row in mapping.itertuples(index=False)
    }
    if sorted(label_by_id) != list(range(len(label_by_id))):
        raise ValueError("Label IDs must be contiguous and start at zero.")
    label_to_id = {label: class_id for class_id, label in label_by_id.items()}
    labels = [label_by_id[class_id] for class_id in range(len(label_by_id))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HALCCONMulticlass(
        input_dim=len(feature_columns),
        num_classes=len(label_by_id),
    )
    model = load_checkpoint(model, checkpoint_path, device)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    total = unknown_target_rows = 0
    confusion = [[0 for _ in labels] for _ in labels]
    has_target = False
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = None
        for frame in pd.read_csv(
            args.input,
            chunksize=args.batch_size,
            nrows=args.max_rows,
            low_memory=False,
        ):
            frame.columns = [
                str(column).strip().replace(" ", "") for column in frame.columns
            ]
            missing_features = [name for name in feature_columns if name not in frame]
            if missing_features:
                raise ValueError(
                    "Input CSV is missing model features: "
                    + ", ".join(missing_features)
                )

            has_target = target_column in frame.columns
            encoded = encoder.transform(frame[feature_columns].copy())
            encoded = encoded.loc[:, feature_columns]
            denominator = (feature_max - feature_min).replace(0, 1.0)
            normalized = (encoded - feature_min) / denominator
            values = torch.from_numpy(normalized.to_numpy(dtype="float32")).to(device)
            with torch.inference_mode():
                probabilities = torch.softmax(model(values), dim=1)
                confidences, predicted_ids = probabilities.max(dim=1)

            output_columns = ["row_number", "src_ip", "dst_ip"]
            if has_target:
                output_columns.append("actual_label")
            output_columns.extend(["predicted_label", "confidence"])
            if writer is None:
                writer = csv.DictWriter(output_file, fieldnames=output_columns)
                writer.writeheader()

            predicted_ids_list = predicted_ids.cpu().tolist()
            confidence_list = confidences.cpu().tolist()
            for offset, (predicted_id, confidence) in enumerate(
                zip(predicted_ids_list, confidence_list)
            ):
                predicted_label = label_by_id[predicted_id]
                counts[predicted_label] += 1
                row = {
                    "row_number": total + offset + 1,
                    "src_ip": frame.iloc[offset].get("sa", ""),
                    "dst_ip": frame.iloc[offset].get("da", ""),
                    "predicted_label": predicted_label,
                    "confidence": f"{confidence:.6f}",
                }
                if has_target:
                    actual_label = str(frame.iloc[offset][target_column])
                    row["actual_label"] = actual_label
                    actual_id = label_to_id.get(actual_label)
                    if actual_id is None:
                        unknown_target_rows += 1
                    else:
                        confusion[actual_id][predicted_id] += 1
                writer.writerow(row)
            total += len(frame)

    if total == 0:
        raise ValueError("Input CSV contains no data rows.")
    metrics = (
        classification_metrics(confusion, labels)
        if has_target
        else None
    )
    summary = {
        "input": str(args.input.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "device": str(device),
        "rows_processed": total,
        "unknown_target_rows": unknown_target_rows,
        "metrics": metrics,
        "prediction_counts": dict(counts),
        "predictions_csv": str(args.output.resolve()),
    }
    summary_path = args.output.with_name(f"{args.output.stem}_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Processed rows: {total}")
    print(f"Predictions CSV: {args.output.resolve()}")
    print(f"Metrics JSON: {summary_path.resolve()}")
    if metrics is None:
        print(f"No '{target_column}' column found; evaluation metrics unavailable.")
        return

    print(f"Evaluated rows: {metrics['evaluated_rows']}")
    print(f"Unknown target labels: {unknown_target_rows}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    for average_name in ("macro_avg", "weighted_avg"):
        average = metrics[average_name]
        print(
            f"{average_name.replace('_', ' ').title()}: "
            f"precision={average['precision']:.4f}, "
            f"recall={average['recall']:.4f}, "
            f"F1={average['f1_score']:.4f}"
        )
    print("\nPer-class metrics:")
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    for label, scores in metrics["per_class"].items():
        print(
            f"{label:<18} {scores['precision']:>10.4f} "
            f"{scores['recall']:>10.4f} {scores['f1_score']:>10.4f} "
            f"{scores['support']:>10}"
        )


if __name__ == "__main__":
    main()
