"""Carga y validación de los datos.

Formato: train.csv, val.csv, test.csv (UTF-8, con encabezado)
    id        entero único por par
    reference oración original
    input     oración sospechosa
    label     1 = copia, 0 = no copia
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["id", "reference", "input", "label"]
SPLITS = ("train", "val", "test")


class DataFormatError(ValueError):
    """El CSV no trae las columnas, los ids, las etiquetas o el texto esperados."""


def validate(df: pd.DataFrame, name: str = "data") -> pd.DataFrame:
    """Rechaza columnas faltantes, nulos, ids repetidos, etiquetas fuera de {0, 1} o texto vacío."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataFormatError(f"{name}: faltan columnas {missing}")
    if df[["reference", "input", "label"]].isna().any().any():
        raise DataFormatError(f"{name}: hay valores vacíos")
    if df["id"].duplicated().any():
        raise DataFormatError(f"{name}: hay ids duplicados")
    labels = set(df["label"].unique())
    if not labels <= {0, 1}:
        raise DataFormatError(f"{name}: etiquetas inválidas {labels - {0, 1}}")
    empty = (df["reference"].str.strip() == "") | (df["input"].str.strip() == "")
    if empty.any():
        raise DataFormatError(f"{name}: {int(empty.sum())} filas con texto vacío")
    return df


def load_split(data_dir: str | Path, split: str) -> pd.DataFrame:
    """Lee `{split}.csv` en UTF-8 y lo valida. `split` es train, val o test."""
    path = Path(data_dir) / f"{split}.csv"
    df = pd.read_csv(path, encoding="utf-8")
    df["reference"] = df["reference"].astype(str)
    df["input"] = df["input"].astype(str)
    df["label"] = df["label"].astype(int)
    return validate(df, path.name)


def load_all(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Los tres splits, con llaves `train`, `val` y `test`."""
    return {s: load_split(data_dir, s) for s in SPLITS}


def describe(splits: dict[str, pd.DataFrame]) -> str:
    """Una línea por split: pares, copias y no copias."""
    lines = []
    for name, df in splits.items():
        counts = df["label"].value_counts().to_dict()
        lines.append(
            f"{name:5s}: {len(df):>7,} pares | copia={counts.get(1, 0):,} | no copia={counts.get(0, 0):,}"
        )
    return "\n".join(lines)
