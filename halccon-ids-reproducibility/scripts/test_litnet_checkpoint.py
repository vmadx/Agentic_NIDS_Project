from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.inference import load_checkpoint, predict
from src.models.halccon_fixed_litnet import HALCCONMulticlass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the HALCCon checkpoint against a preprocessed LITNET test tensor."
    )
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="results/litnet_checkpoint_test.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=13)
    parser.add_argument("--api-url", default="")
    parser.add_argument("--post-threat-limit", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    processed_dir = Path(args.processed_dir)
    checkpoint = Path(args.checkpoint)
    X_test = torch.load(processed_dir / "X_test.pt", map_location="cpu", weights_only=True)
    y_test = torch.load(processed_dir / "y_test.pt", map_location="cpu", weights_only=True)

    mapping_path = processed_dir / "label_mapping.csv"
    if not mapping_path.exists():
        raise FileNotFoundError(mapping_path)
    import pandas as pd

    mapping = pd.read_csv(mapping_path)
    encoded_to_label = dict(zip(mapping.iloc[:, 1], mapping.iloc[:, 0]))

    input_dim = X_test.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HALCCONMulticlass(input_dim=input_dim, num_classes=args.num_classes)
    model = load_checkpoint(model, checkpoint, device)
    loader = DataLoader(TensorDataset(X_test, y_test), batch_size=args.batch_size)
    y_true, y_pred = predict(model, loader, device)

    predictions = []
    for true_id, predicted_id in zip(y_true, y_pred):
        predictions.append({
            "true_label": encoded_to_label.get(true_id, str(true_id)),
            "predicted_label": encoded_to_label.get(predicted_id, str(predicted_id)),
            "correct": true_id == predicted_id,
        })

    correct = sum(row["correct"] for row in predictions)
    benign_labels = {"0", "benign", "none"}
    threats = [
        row for row in predictions
        if str(row["predicted_label"]).casefold() not in benign_labels
    ]
    result = {
        "checkpoint": str(checkpoint),
        "processed_dir": str(processed_dir),
        "device": str(device),
        "test_samples": len(predictions),
        "correct": correct,
        "accuracy": correct / len(predictions) if predictions else 0.0,
        "detected_threats": len(threats),
        "predictions": predictions[:1000],
    }

    if args.api_url:
        posted = 0
        for index, prediction in enumerate(threats):
            if posted >= args.post_threat_limit:
                break
            payload = {
                "alert_id": f"LITNET-1P-{index + 1:06d}",
                "timestamp": "",
                "src_ip": f"10.0.{(index // 250) + 1}.{(index % 250) + 1}",
                "dst_ip": "192.168.10.50",
                "detection_label": str(prediction["predicted_label"]),
                "confidence": 0.95,
                "features": {},
            }
            request = urllib.request.Request(
                args.api_url.rstrip("/") + "/api/v1/alerts",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=10) as response:
                    response.read()
                posted += 1
            except Exception as error:
                print(f"Could not post alert {payload['alert_id']}: {error}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "test_samples": result["test_samples"],
        "accuracy": result["accuracy"],
        "detected_threats": result["detected_threats"],
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
