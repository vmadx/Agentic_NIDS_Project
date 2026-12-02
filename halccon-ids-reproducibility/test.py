from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(command: list[str]) -> None:
    print("\n>>> " + " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a 1 percent LITNET sample, preprocess it, test best.ckpt, and optionally post threats."
    )
    parser.add_argument(
        "--source",
        default=r"C:\Users\keertana\Desktop\litnet2020\ALLinONE\allFlows.csv",
    )
    parser.add_argument(
        "--sample",
        default=r"02_data\raw\litnet_1pct.csv",
    )
    parser.add_argument("--fraction", type=float, default=0.01)
    parser.add_argument("--target", default="attack_t")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint",
        default=r"results\halccon\best.ckpt",
    )
    parser.add_argument(
        "--output",
        default=r"results\litnet_checkpoint_test.json",
    )
    parser.add_argument("--api-url", default="")
    parser.add_argument("--post-threat-limit", type=int, default=100)
    parser.add_argument(
        "--skip-sample",
        action="store_true",
        help="Reuse an existing 1 percent CSV instead of creating it.",
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Reuse existing splits and processed tensors.",
    )
    parser.add_argument(
        "--no-agent-post",
        action="store_true",
        help="Run checkpoint testing without posting threats to FastAPI.",
    )
    return parser.parse_args()


def wait_for_api(api_url: str) -> bool:
    health_url = api_url.rstrip("/") + "/api/v1/health"
    try:
        with urllib.request.urlopen(health_url, timeout=3) as response:
            return response.status == 200
    except Exception:
        return False


def main():
    args = parse_args()
    sample_path = (ROOT / args.sample).resolve()

    if not args.skip_sample:
        run([
            sys.executable,
            str(ROOT / "scripts/create_litnet_sample.py"),
            "--source", args.source,
            "--output", str(sample_path),
            "--fraction", str(args.fraction),
            "--target", args.target,
            "--seed", str(args.seed),
        ])
    elif not sample_path.is_file():
        raise FileNotFoundError(
            f"Missing 1% sample: {sample_path}. Remove --skip-sample to create it."
        )

    if not args.skip_preprocess:
        run([
            sys.executable,
            str(ROOT / "scripts/create_splits.py"),
            "--config", "configs/litnet.yaml",
        ])
        run([
            sys.executable,
            str(ROOT / "scripts/preprocess_variant.py"),
            "--config", "configs/litnet.yaml",
            "--variant", "catboost_label",
        ])

    processed_dir = ROOT / "02_data/processed/litnet_1pct/catboost_label__clean"
    checkpoint = (ROOT / args.checkpoint).resolve()
    output = (ROOT / args.output).resolve()

    test_command = [
        sys.executable,
        str(ROOT / "scripts/test_litnet_checkpoint.py"),
        "--processed-dir", str(processed_dir),
        "--checkpoint", str(checkpoint),
        "--output", str(output),
    ]

    if not args.no_agent_post:
        api_url = args.api_url or "http://127.0.0.1:8000"
        if wait_for_api(api_url):
            test_command.extend([
                "--api-url", api_url,
                "--post-threat-limit", str(args.post_threat_limit),
            ])
        else:
            print(
                "\n[WARNING] FastAPI is not reachable at "
                f"{api_url}. Continuing with local checkpoint testing only."
            )

    run(test_command)

    print("\nCompleted test pipeline.")
    print(json.dumps({
        "sample_csv": str(sample_path),
        "processed_dir": str(processed_dir),
        "checkpoint": str(checkpoint),
        "result": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
