from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd


REQUIRED_COLUMNS = ["城市分类", "导购姓名", "DA工号", "城市", "款号", "必买理由"]


def normalize_column_name(column: object) -> str:
    """Normalize loose Excel/CSV headers without changing business meaning."""
    return str(column).strip().replace("\ufeff", "")


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [normalize_column_name(col) for col in normalized.columns]

    for col in normalized.columns:
        if normalized[col].dtype == "object":
            normalized[col] = normalized[col].fillna("").map(lambda x: str(x).strip())
        else:
            normalized[col] = normalized[col].fillna("")

    normalized = normalized.dropna(how="all").reset_index(drop=True)
    return normalized


def validate_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in REQUIRED_COLUMNS if col not in df.columns]


def read_data(file: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    name = filename or getattr(file, "name", None) or str(file)
    suffix = Path(name).suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(file)
    elif suffix in {".csv", ".txt"}:
        df = pd.read_csv(file, encoding="utf-8-sig")
    else:
        raise ValueError("仅支持 CSV、TXT、XLSX、XLS 文件。")

    df = normalize_dataframe(df)
    missing = validate_columns(df)
    if missing:
        raise ValueError(f"文件缺少必需字段：{', '.join(missing)}")

    return df


def load_sample_data(path: str | Path = "data/sample_data_input.csv") -> pd.DataFrame:
    return read_data(Path(path))
