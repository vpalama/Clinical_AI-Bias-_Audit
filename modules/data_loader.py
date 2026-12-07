"""Read CSV bytes into a DataFrame and compute the SHA-256 fingerprint."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd

from modules.models import LoadedDataset


class DataLoadError(Exception):
    """Raised with a user-friendly message when a file cannot be read as CSV."""


def sha256_bytes(raw: bytes) -> str:
    """SHA-256 hex digest of the exact file bytes."""
    return hashlib.sha256(raw).hexdigest()


def load_csv_bytes(raw: bytes, filename: str, source: str = "upload") -> LoadedDataset:
    """Parse raw CSV bytes. The fingerprint is computed from the original bytes."""
    if not raw or not raw.strip():
        raise DataLoadError("The file is empty.")
    text = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:  # pragma: no cover - latin-1 decodes any byte sequence
        raise DataLoadError("The file could not be decoded as text.")
    try:
        df = pd.read_csv(io.StringIO(text), skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError("The file contains no data.") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise DataLoadError(f"The file is not a readable CSV: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    return LoadedDataset(filename=filename, sha256=sha256_bytes(raw), source=source, df=df)


def load_csv_path(path: Path, source: str = "sample") -> LoadedDataset:
    """Load a CSV from disk."""
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(f"Sample dataset not found at {path}.")
    return load_csv_bytes(path.read_bytes(), path.name, source=source)
