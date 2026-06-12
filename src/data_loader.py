"""Read/write helpers for the raw and processed Parquet files.

The notebook should not be opening paths by hand. These functions exist
so the I/O is consistent, paths are relative to the project root, and
callers can be patched in tests.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.constants import (
    ACCESS_PARQUET,
    DATA_PROCESSED,
    DATA_RAW,
    SURVEILLANCE_PARQUET,
)

# Filenames allowed for read/write. Anything else is a typo and we want
# to fail loudly rather than silently create a new file.
_KNOWN_FILES = {SURVEILLANCE_PARQUET, ACCESS_PARQUET}


def _resolve(name: str, base: Path) -> Path:
    """Return ``base/name`` after asserting the name is recognised."""
    if name not in _KNOWN_FILES:
        raise ValueError(
            f"Unknown dataset '{name}'. Expected one of {sorted(_KNOWN_FILES)}."
        )
    return base / name


def read_raw(name: str) -> pd.DataFrame:
    """Read a raw Parquet file by short name (e.g. 'surveillance_events.parquet')."""
    return pd.read_parquet(_resolve(name, DATA_RAW))


def read_processed(name: str) -> pd.DataFrame:
    """Read a processed Parquet file by short name."""
    return pd.read_parquet(_resolve(name, DATA_PROCESSED))


def write_processed(df: pd.DataFrame, name: str) -> Path:
    """Write ``df`` to Parquet and CSV in ``data/processed/`` and return the Parquet path."""
    parquet_path = _resolve(name, DATA_PROCESSED).with_suffix(".parquet")
    csv_path = parquet_path.with_suffix(".csv")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    return parquet_path


def list_raw() -> list[Path]:
    """List the raw Parquet files that actually exist on disk.

    Useful for the notebook's first cell: 'what do I have to work with?'.
    """
    return sorted(p for p in DATA_RAW.glob("*.parquet") if p.is_file())


def assert_columns(df: pd.DataFrame, expected: Iterable[str], *, name: str) -> None:
    """Raise if ``df`` is missing any of ``expected`` columns.

    Keeps a single, friendly error message at the call site instead of a
    deep KeyError traceback three frames later.
    """
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")
