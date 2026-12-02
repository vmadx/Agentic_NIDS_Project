# src/data/splitters.py Este archivo hará el split estratificado reproducible a partir del CSV oficial de la muestra 10%.
#leer la muestra oficial 10%
#partirla de forma estratificada
#guardar train.csv, val.csv, test.csv
#guardar evidencia de distribución por clase
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, Tuple
from collections import Counter

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.io import write_json


def load_source_dataframe(source_csv: str | Path) -> pd.DataFrame:
    source_csv = Path(source_csv)
    if not source_csv.exists():
        raise FileNotFoundError(f"No se encontró el archivo fuente: {source_csv}")
    return pd.read_csv(source_csv)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(" ", "", regex=False)
    return df


def clean_target_labels(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    df = df.copy()
    if target_column not in df.columns:
        raise KeyError(f"La columna target '{target_column}' no existe en el DataFrame.")
    df[target_column] = df[target_column].astype(str).str.strip()
    return df


def create_stratified_sample(
    df: pd.DataFrame,
    target_column: str,
    sample_fraction: float,
    random_seed: int,
) -> pd.DataFrame:
    if not (0.0 < sample_fraction < 1.0):
        raise ValueError("sample_fraction debe estar en el intervalo (0, 1).")
    if target_column not in df.columns:
        raise KeyError(f"La columna target '{target_column}' no existe en el DataFrame.")

    df = clean_column_names(df)
    df = clean_target_labels(df, target_column)

    _, sample_df = train_test_split(
        df,
        test_size=sample_fraction,
        stratify=df[target_column],
        random_state=random_seed,
    )
    return sample_df


def stratified_train_val_test_split(
    df: pd.DataFrame,
    target_column: str,
    train_size: float,
    val_size: float,
    test_size: float,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-8:
        raise ValueError("train_size + val_size + test_size debe sumar 1.0")

    if target_column not in df.columns:
        raise KeyError(f"La columna target '{target_column}' no existe en el DataFrame.")

    df = clean_column_names(df)
    df = clean_target_labels(df, target_column)

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_size),
        stratify=df[target_column],
        random_state=random_seed,
    )

    val_relative = val_size / (val_size + test_size)

    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_relative),
        stratify=temp_df[target_column],
        random_state=random_seed,
    )

    return train_df, val_df, test_df


def official_train_test_with_internal_val_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str,
    train_size_within_official_train: float,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0.0 < train_size_within_official_train < 1.0):
        raise ValueError("train_size_within_official_train debe estar en el intervalo (0, 1).")

    train_df = clean_column_names(train_df)
    test_df = clean_column_names(test_df)

    train_df = clean_target_labels(train_df, target_column)
    test_df = clean_target_labels(test_df, target_column)

    if target_column not in train_df.columns:
        raise KeyError(f"La columna target '{target_column}' no existe en el training-set oficial.")
    if target_column not in test_df.columns:
        raise KeyError(f"La columna target '{target_column}' no existe en el testing-set oficial.")

    train_part, val_part = train_test_split(
        train_df,
        test_size=(1.0 - train_size_within_official_train),
        stratify=train_df[target_column],
        random_state=random_seed,
    )

    return train_part, val_part, test_df


def class_distribution(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    counts = df[target_column].value_counts(dropna=False).sort_index()
    proportions = df[target_column].value_counts(normalize=True, dropna=False).sort_index()

    return pd.DataFrame({
        "class": counts.index,
        "count": counts.values,
        "proportion": proportions.values,
    })


def save_split_outputs(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str,
    splits_dir: str | Path,
) -> Dict[str, Path]:
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    train_dist = class_distribution(train_df, target_column)
    val_dist = class_distribution(val_df, target_column)
    test_dist = class_distribution(test_df, target_column)

    train_dist.to_csv(splits_dir / "train_distribution.csv", index=False)
    val_dist.to_csv(splits_dir / "val_distribution.csv", index=False)
    test_dist.to_csv(splits_dir / "test_distribution.csv", index=False)

    write_json(
        {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "target_column": target_column,
        },
        splits_dir / "split_summary.json",
    )

    return {
        "train_csv": train_csv,
        "val_csv": val_csv,
        "test_csv": test_csv,
    }


def append_csv(df: pd.DataFrame, path: Path, write_header: bool) -> None:
    df.to_csv(path, mode="w" if write_header else "a", header=write_header, index=False)


def iter_csv_chunks(source_csv: str | Path, chunk_size: int = 250_000) -> Iterator[pd.DataFrame]:
    yield from pd.read_csv(source_csv, chunksize=chunk_size, low_memory=False)


def create_stratified_sample_chunked(
    source_csv: str | Path,
    sample_csv: str | Path,
    target_column: str,
    sample_fraction: float,
    random_seed: int,
) -> int:
    if not (0.0 < sample_fraction < 1.0):
        raise ValueError("sample_fraction debe estar en el intervalo (0, 1).")

    sample_csv = Path(sample_csv)
    sample_csv.parent.mkdir(parents=True, exist_ok=True)
    if sample_csv.exists():
        sample_csv.unlink()

    total_sampled = 0
    write_header = True
    for chunk_index, chunk in enumerate(iter_csv_chunks(source_csv)):
        chunk = clean_column_names(chunk)
        if target_column not in chunk.columns:
            raise KeyError(f"La columna target '{target_column}' no existe en el DataFrame.")
        chunk = clean_target_labels(chunk, target_column)

        if chunk[target_column].nunique() == 1:
            _, sampled = train_test_split(
                chunk,
                test_size=sample_fraction,
                random_state=random_seed + chunk_index,
            )
        else:
            _, sampled = train_test_split(
                chunk,
                test_size=sample_fraction,
                stratify=chunk[target_column],
                random_state=random_seed + chunk_index,
            )

        append_csv(sampled, sample_csv, write_header)
        write_header = False
        total_sampled += len(sampled)

    return total_sampled


def split_csv_chunked(
    source_csv: str | Path,
    splits_dir: str | Path,
    target_column: str,
    train_size: float,
    val_size: float,
    test_size: float,
    random_seed: int,
) -> Dict[str, int]:
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-8:
        raise ValueError("train_size + val_size + test_size debe sumar 1.0")

    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"
    for path in (train_csv, val_csv, test_csv):
        if path.exists():
            path.unlink()

    counts = {
        "train": 0,
        "val": 0,
        "test": 0,
    }
    distributions = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }
    train_header = val_header = test_header = True
    val_relative = val_size / (val_size + test_size)

    for chunk_index, chunk in enumerate(iter_csv_chunks(source_csv)):
        chunk = clean_column_names(chunk)
        chunk = clean_target_labels(chunk, target_column)
        class_counts = chunk[target_column].value_counts()

        if len(class_counts) > 1 and class_counts.min() >= 2:
            train_df, temp_df = train_test_split(
                chunk,
                test_size=(1.0 - train_size),
                stratify=chunk[target_column],
                random_state=random_seed + chunk_index,
            )
            if len(temp_df[target_column].unique()) > 1 and temp_df[target_column].value_counts().min() >= 2:
                val_df, test_df = train_test_split(
                    temp_df,
                    test_size=(1.0 - val_relative),
                    stratify=temp_df[target_column],
                    random_state=random_seed + chunk_index,
                )
            else:
                val_df, test_df = train_test_split(
                    temp_df,
                    test_size=(1.0 - val_relative),
                    random_state=random_seed + chunk_index,
                )
        else:
            train_df, temp_df = train_test_split(
                chunk,
                test_size=(1.0 - train_size),
                random_state=random_seed + chunk_index,
            )
            val_df, test_df = train_test_split(
                temp_df,
                test_size=(1.0 - val_relative),
                random_state=random_seed + chunk_index,
            )

        append_csv(train_df, train_csv, train_header)
        append_csv(val_df, val_csv, val_header)
        append_csv(test_df, test_csv, test_header)
        train_header = val_header = test_header = False

        counts["train"] += len(train_df)
        counts["val"] += len(val_df)
        counts["test"] += len(test_df)
        distributions["train"].update(train_df[target_column].astype(str))
        distributions["val"].update(val_df[target_column].astype(str))
        distributions["test"].update(test_df[target_column].astype(str))

    for name in ("train", "val", "test"):
        labels = sorted(distributions[name])
        pd.DataFrame({
            "class": labels,
            "count": [distributions[name][label] for label in labels],
            "proportion": [distributions[name][label] / counts[name] for label in labels],
        }).to_csv(splits_dir / f"{name}_distribution.csv", index=False)

    write_json(
        {
            "n_train": counts["train"],
            "n_val": counts["val"],
            "n_test": counts["test"],
            "target_column": target_column,
        },
        splits_dir / "split_summary.json",
    )
    return counts


def create_and_save_stratified_splits(data_config: dict) -> Dict[str, Path]:
    source_csv = data_config["paths"]["source_csv"]
    splits_dir = data_config["paths"]["splits_dir"]
    target_column = data_config["target"]["column"]

    split_cfg = data_config["split"]

    sampling_cfg = data_config.get("sampling", {})
    if sampling_cfg.get("enabled", False):
        sample_csv = Path(data_config["paths"]["sample_csv"])
        create_stratified_sample_chunked(
            source_csv=source_csv,
            sample_csv=sample_csv,
            target_column=target_column,
            sample_fraction=sampling_cfg["sample_fraction"],
            random_seed=sampling_cfg["random_seed"],
        )
        source_for_split = sample_csv
    else:
        source_for_split = Path(source_csv)

    split_csv_chunked(
        source_csv=source_for_split,
        splits_dir=splits_dir,
        target_column=target_column,
        train_size=split_cfg["train_size"],
        val_size=split_cfg["val_size"],
        test_size=split_cfg["test_size"],
        random_seed=split_cfg["random_seed"],
    )
    return {
        "train_csv": Path(splits_dir) / "train.csv",
        "val_csv": Path(splits_dir) / "val.csv",
        "test_csv": Path(splits_dir) / "test.csv",
    }


def create_and_save_official_train_test_with_internal_val_splits(data_config: dict) -> Dict[str, Path]:
    source_train_csv = data_config["paths"]["source_train_csv"]
    source_test_csv = data_config["paths"]["source_test_csv"]
    splits_dir = data_config["paths"]["splits_dir"]
    target_column = data_config["target"]["column"]

    split_cfg = data_config["split"]

    train_df = load_source_dataframe(source_train_csv)
    test_df = load_source_dataframe(source_test_csv)

    train_part, val_part, test_part = official_train_test_with_internal_val_split(
        train_df=train_df,
        test_df=test_df,
        target_column=target_column,
        train_size_within_official_train=split_cfg["train_size_within_official_train"],
        random_seed=split_cfg["random_seed"],
    )

    return save_split_outputs(
        train_df=train_part,
        val_df=val_part,
        test_df=test_part,
        target_column=target_column,
        splits_dir=splits_dir,
    )


def create_and_save_splits(data_config: dict) -> Dict[str, Path]:
    strategy = data_config["split"]["strategy"]

    if strategy == "stratified":
        return create_and_save_stratified_splits(data_config)

    if strategy == "official_train_test_with_internal_val":
        return create_and_save_official_train_test_with_internal_val_splits(data_config)

    raise ValueError(f"Estrategia de split no soportada: {strategy}")

