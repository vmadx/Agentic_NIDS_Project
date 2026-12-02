from __future__ import annotations

import argparse
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a reproducible class-stratified LITNET-2020 CSV."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fraction", type=float, default=0.01)
    parser.add_argument("--target", default="attack_t")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=250_000)
    return parser.parse_args()


def _read_chunks(source: Path, chunk_size: int):
    reader = pd.read_csv(source, chunksize=chunk_size, low_memory=False)
    try:
        for chunk in reader:
            chunk.columns = chunk.columns.str.strip().str.replace(" ", "", regex=False)
            yield chunk
    finally:
        reader.close()


def _count_classes(source: Path, target: str, chunk_size: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    for chunk in _read_chunks(source, chunk_size):
        if target not in chunk.columns:
            raise KeyError(f"Missing target column: {target}")
        counts.update(chunk[target].astype(str).str.strip().value_counts().to_dict())
    return counts


def _allocate_class_counts(
    counts: Counter[str], fraction: float
) -> dict[str, int]:
    total_rows = sum(counts.values())
    sample_total = int(round(total_rows * fraction))
    if not counts:
        raise ValueError("Source CSV contains no data rows.")
    if sample_total < len(counts):
        raise ValueError(
            f"The requested sample ({sample_total} rows) cannot include all "
            f"{len(counts)} classes."
        )

    ideal_counts = {label: count * fraction for label, count in counts.items()}
    targets = {
        label: max(1, int(ideal_count))
        for label, ideal_count in ideal_counts.items()
    }
    assigned = sum(targets.values())
    remainders = {
        label: ideal_count - int(ideal_count)
        for label, ideal_count in ideal_counts.items()
    }

    if assigned > sample_total:
        for label in sorted(counts, key=lambda item: (remainders[item], item)):
            while targets[label] > 1 and assigned > sample_total:
                targets[label] -= 1
                assigned -= 1
    elif assigned < sample_total:
        for label in sorted(
            counts, key=lambda item: (-remainders[item], item)
        ):
            if assigned == sample_total:
                break
            targets[label] += 1
            assigned += 1

    if assigned != sample_total:
        raise ValueError("Could not allocate the requested sample across classes.")
    return targets


def create_stratified_sample(
    source: Path,
    output: Path,
    fraction: float,
    target: str,
    seed: int,
    chunk_size: int,
) -> tuple[Counter[str], Counter[str]]:
    source = source.resolve(strict=True)
    output = output.resolve()
    if source == output:
        raise ValueError("Output path must differ from the source path.")
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    if chunk_size < 1:
        raise ValueError("chunk-size must be a positive integer.")

    print("Pass 1/2: counting source rows by class.", flush=True)
    source_counts = _count_classes(source, target, chunk_size)
    if not source_counts:
        raise ValueError("Source CSV contains no data rows.")
    target_counts = _allocate_class_counts(source_counts, fraction)

    remaining_rows = source_counts.copy()
    remaining_to_sample = target_counts.copy()
    sampled_counts: Counter[str] = Counter()
    rng = np.random.default_rng(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    os.close(file_descriptor)
    temporary_output = Path(temporary_name)
    header_written = False

    try:
        print("Pass 2/2: selecting a stratified sample.", flush=True)
        for chunk in _read_chunks(source, chunk_size):
            if target not in chunk.columns:
                raise KeyError(f"Missing target column: {target}")
            chunk[target] = chunk[target].astype(str).str.strip()
            selected_positions = []

            for label, group in chunk.groupby(target, sort=False):
                if label not in remaining_rows:
                    raise ValueError(
                        f"Source changed between passes; found new class: {label}"
                    )

                population_left = remaining_rows[label]
                sample_left = remaining_to_sample[label]
                group_size = len(group)
                if group_size > population_left:
                    raise ValueError(
                        f"Source changed between passes for class: {label}"
                    )
                selected_size = int(
                    rng.hypergeometric(
                        sample_left,
                        population_left - sample_left,
                        group_size,
                    )
                )
                if selected_size:
                    selected_positions.extend(
                        group.index[
                            rng.choice(group_size, size=selected_size, replace=False)
                        ].tolist()
                    )
                remaining_rows[label] -= group_size
                remaining_to_sample[label] -= selected_size
                sampled_counts[label] += selected_size

            if selected_positions:
                chunk.loc[sorted(selected_positions)].to_csv(
                    temporary_output,
                    mode="a" if header_written else "w",
                    header=not header_written,
                    index=False,
                )
                header_written = True

        if any(remaining_rows.values()):
            raise ValueError("Source changed between passes; class row counts differ.")
        if sampled_counts != Counter(target_counts):
            raise ValueError("Sampling did not produce the allocated class counts.")
        os.replace(temporary_output, output)
    finally:
        if temporary_output.exists():
            temporary_output.unlink()

    return source_counts, sampled_counts


def main() -> None:
    args = parse_args()
    source_counts, sampled_counts = create_stratified_sample(
        source=Path(args.source),
        output=Path(args.output),
        fraction=args.fraction,
        target=args.target,
        seed=args.seed,
        chunk_size=args.chunk_size,
    )

    print(f"Created: {Path(args.output).resolve()}")
    print(f"Source rows: {sum(source_counts.values()):,}")
    print(f"Sample rows: {sum(sampled_counts.values()):,}")
    print("Class distribution (sample/source):")
    for label in sorted(source_counts):
        print(f"  {label}: {sampled_counts[label]:,} / {source_counts[label]:,}")


if __name__ == "__main__":
    main()
