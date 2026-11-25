from __future__ import annotations

import csv
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parent
HALCCON_ROOT = Path(
    os.getenv("HALCCON_PROJECT_DIR", str(PROJECT_ROOT / "halccon-ids-reproducibility"))
).resolve()
ARTIFACT_DIR = Path(
    os.getenv(
        "NIDS_MODEL_ARTIFACTS",
        str(HALCCON_ROOT / "02_data" / "processed" / "litnet_1pct" / "catboost_label__clean"),
    )
).resolve()
CHECKPOINT_PATH = Path(
    os.getenv("NIDS_MODEL_CHECKPOINT", str(HALCCON_ROOT / "results" / "halccon" / "best.ckpt"))
).resolve()
DETECTOR_LOAD_LOCK = Lock()


def _restore_feature_encoder_runtime_defaults(encoder):
    if not hasattr(encoder, "min_group_lumping_"):
        encoder.min_group_lumping_ = {}
    if not hasattr(encoder, "keep_components"):
        encoder.keep_components = False
    return encoder


def _load_label_classes(artifact_dir: Path, joblib_module) -> list[str]:
    mapping_path = artifact_dir / "label_mapping.csv"
    if mapping_path.is_file():
        with mapping_path.open("r", encoding="utf-8", newline="") as mapping_file:
            reader = csv.DictReader(mapping_file)
            if not {"class_name", "class_id"}.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"Label mapping must contain class_name and class_id: {mapping_path}"
                )
            mapping = {}
            for row in reader:
                try:
                    class_id = int(row["class_id"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid class_id in label mapping: {mapping_path}"
                    ) from exc
                class_name = row["class_name"]
                if class_id < 0 or not class_name or class_id in mapping:
                    raise ValueError(f"Invalid label mapping entry: {mapping_path}")
                mapping[class_id] = class_name

        if not mapping or sorted(mapping) != list(range(len(mapping))):
            raise ValueError(f"Label mapping class_ids must be contiguous from zero: {mapping_path}")
        labels = [mapping[class_id] for class_id in range(len(mapping))]
        if len(set(labels)) != len(labels):
            raise ValueError(f"Label mapping class names must be unique: {mapping_path}")
        return labels

    encoder_path = artifact_dir / "label_encoder.joblib"
    if not encoder_path.is_file():
        raise FileNotFoundError(
            f"Model artifacts are missing both label_mapping.csv and label_encoder.joblib in {artifact_dir}"
        )
    label_encoder = joblib_module.load(encoder_path)
    return [str(label) for label in label_encoder.classes_]


@lru_cache(maxsize=1)
def _load_detector():
    if not HALCCON_ROOT.is_dir():
        raise FileNotFoundError(f"HALCCon project directory not found: {HALCCON_ROOT}")

    required_files = (
        ARTIFACT_DIR / "feature_list.csv",
        ARTIFACT_DIR / "feature_scaler.csv",
        ARTIFACT_DIR / "feature_encoder.joblib",
        ARTIFACT_DIR / "preprocess_metadata.json",
        CHECKPOINT_PATH,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Model artifacts are incomplete. Missing: " + ", ".join(missing)
        )

    if str(HALCCON_ROOT) not in sys.path:
        sys.path.insert(0, str(HALCCON_ROOT))

    import json

    import joblib
    import pandas as pd
    import torch
    from src.evaluation.inference import load_checkpoint
    from src.models.halccon_fixed_litnet import HALCCONMulticlass

    feature_columns = pd.read_csv(ARTIFACT_DIR / "feature_list.csv")["feature"].astype(str).tolist()
    scaler = pd.read_csv(ARTIFACT_DIR / "feature_scaler.csv")
    if scaler["feature"].astype(str).tolist() != feature_columns:
        raise ValueError("Feature scaler order does not match the model feature list")

    labels = _load_label_classes(ARTIFACT_DIR, joblib)
    feature_encoder = _restore_feature_encoder_runtime_defaults(
        joblib.load(ARTIFACT_DIR / "feature_encoder.joblib")
    )
    metadata = json.loads((ARTIFACT_DIR / "preprocess_metadata.json").read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HALCCONMulticlass(input_dim=len(feature_columns), num_classes=len(labels))
    model = load_checkpoint(model, CHECKPOINT_PATH, device)

    return {
        "torch": torch,
        "pandas": pd,
        "model": model,
        "device": device,
        "feature_columns": feature_columns,
        "feature_encoder": feature_encoder,
        "feature_min": pd.Series(scaler["min"].to_numpy(), index=feature_columns),
        "feature_max": pd.Series(scaler["max"].to_numpy(), index=feature_columns),
        "labels": labels,
        "label_ids": {label: index for index, label in enumerate(labels)},
        "target_column": str(metadata.get("target_column", "attack_t")),
    }


def _column_name(columns: list[str], names: tuple[str, ...]) -> str | None:
    by_normalized = {str(column).strip().replace(" ", "").casefold(): str(column) for column in columns}
    for name in names:
        match = by_normalized.get(name.replace(" ", "").casefold())
        if match is not None:
            return match
    return None


def _text(value, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip()
    return default if not text or text.casefold() in {"nan", "<na>"} else text


def scan_litnet_csv(
    csv_path: str | Path,
    on_progress: Callable[[int], None] | None = None,
    total_rows: int | None = None,
) -> dict:
    with DETECTOR_LOAD_LOCK:
        runtime = _load_detector()
    pd = runtime["pandas"]
    torch = runtime["torch"]
    feature_columns = runtime["feature_columns"]
    labels = runtime["labels"]
    label_ids = runtime["label_ids"]
    target_column = runtime["target_column"]
    benign_ids = {
        index for index, label in enumerate(labels)
        if label.strip().casefold() in {"none", "benign", "normal", "0"}
    }
    if not benign_ids:
        raise ValueError("The model label mapping does not identify a benign class")

    if total_rows is None:
        with Path(csv_path).open("rb") as source:
            total_rows = max(sum(1 for _ in source) - 1, 0)
    if total_rows == 0:
        raise ValueError("The uploaded CSV contains no data rows")

    prediction_counts = Counter()
    true_ids: list[int] = []
    predicted_for_metrics: list[int] = []
    unknown_target_rows = 0
    threats = []
    rows_scanned = 0
    source_aliases = ("sa", "src_ip", "source_ip", "source ip")
    destination_aliases = ("da", "dst_ip", "destination_ip", "destination ip")
    timestamp_aliases = ("timestamp", "ts", "time")

    for frame in pd.read_csv(csv_path, chunksize=4096, low_memory=False):
        frame.columns = [
            str(column).strip().replace(" ", "")
            for column in frame.columns
        ]
        missing = [column for column in feature_columns if column not in frame.columns]
        if missing:
            raise ValueError(
                "Uploaded CSV is missing model features: " + ", ".join(missing)
            )

        target_name = _column_name(frame.columns.tolist(), (target_column, "attack_t", "label", "class"))
        source_name = _column_name(frame.columns.tolist(), source_aliases)
        destination_name = _column_name(frame.columns.tolist(), destination_aliases)
        timestamp_name = _column_name(frame.columns.tolist(), timestamp_aliases)

        encoded = runtime["feature_encoder"].transform(frame[feature_columns].copy())
        encoded = encoded.loc[:, feature_columns]
        denominator = (runtime["feature_max"] - runtime["feature_min"]).replace(0, 1.0)
        normalized = (encoded - runtime["feature_min"]) / denominator
        values = normalized.to_numpy(dtype="float32")

        batch_predictions = []
        batch_confidences = []
        with torch.no_grad():
            for start in range(0, len(values), 1024):
                inputs = torch.from_numpy(values[start:start + 1024]).to(runtime["device"])
                probabilities = torch.softmax(runtime["model"](inputs), dim=1)
                confidence, predicted = probabilities.max(dim=1)
                batch_predictions.extend(predicted.cpu().tolist())
                batch_confidences.extend(confidence.cpu().tolist())

        true_labels = None
        if target_name is not None:
            true_labels = frame[target_name].astype(str).str.strip().tolist()

        for offset, (predicted_id, confidence) in enumerate(
            zip(batch_predictions, batch_confidences)
        ):
            row = frame.iloc[offset]
            row_number = rows_scanned + offset + 1
            predicted_label = labels[predicted_id]
            prediction_counts[predicted_label] += 1

            if true_labels is not None:
                true_id = label_ids.get(true_labels[offset])
                if true_id is None:
                    unknown_target_rows += 1
                else:
                    true_ids.append(true_id)
                    predicted_for_metrics.append(predicted_id)

            if predicted_id not in benign_ids:
                threats.append({
                    "row_number": row_number,
                    "detection_label": predicted_label,
                    "confidence": float(confidence),
                    "src_ip": _text(row[source_name], "unknown") if source_name else "unknown",
                    "dst_ip": _text(row[destination_name], "unknown") if destination_name else "unknown",
                    "timestamp": _text(row[timestamp_name], "") if timestamp_name else "",
                })

        rows_scanned += len(frame)
        if on_progress is not None:
            on_progress(min(rows_scanned, total_rows))

    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    per_class = []
    confusion = []
    accuracy = macro_precision = macro_recall = macro_f1 = weighted_f1 = None
    if true_ids:
        metric_labels = list(range(len(labels)))
        precision, recall, f1, support = precision_recall_fscore_support(
            true_ids,
            predicted_for_metrics,
            labels=metric_labels,
            zero_division=0,
        )
        accuracy = sum(
            actual == predicted
            for actual, predicted in zip(true_ids, predicted_for_metrics)
        ) / len(true_ids)
        macro_precision = float(precision.mean())
        macro_recall = float(recall.mean())
        macro_f1 = float(f1.mean())
        weighted_f1 = float(
            sum(float(score) * int(count) for score, count in zip(f1, support))
            / max(sum(support), 1)
        )
        per_class = [
            {
                "label": labels[index],
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index in metric_labels
        ]
        confusion = confusion_matrix(
            true_ids,
            predicted_for_metrics,
            labels=metric_labels,
        ).tolist()

    metrics = {
        "rows_analyzed": rows_scanned,
        "scored_rows": len(true_ids),
        "unknown_target_rows": unknown_target_rows,
        "threats": len(threats),
        "benign": rows_scanned - len(threats),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "prediction_distribution": [
            {"label": label, "count": prediction_counts[label]}
            for label in labels
        ],
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "values": confusion},
    }
    return {"metrics": metrics, "threats": threats}
