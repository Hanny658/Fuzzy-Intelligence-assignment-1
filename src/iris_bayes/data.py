"""Loading of the Anderson/Fisher Iris dataset as distributed for AI6124 Assignment 1.

The attribute and class names used throughout this package follow the header of
``dataset.txt`` verbatim (SW, SL, PW, PL; 1 = Setosa, 2 = Virginica, 3 = Versicolor),
because that is the labelling the assignment is marked against.  See the report for a
note on how this labelling relates to the canonical Fisher ordering.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Attribute codes in the column order of the data file.
ATTRIBUTES: list[str] = ["SW", "SL", "PW", "PL"]

#: Long names as given in the data-file header.
ATTRIBUTE_NAMES: dict[str, str] = {
    "SW": "Sepal Width",
    "SL": "Sepal Length",
    "PW": "Petal Width",
    "PL": "Petal Length",
}

#: Numeric class codes (as stored in the file) in increasing order.
CLASSES: list[int] = [1, 2, 3]

#: Class names as given in the data-file header, indexed like :data:`CLASSES`.
CLASS_NAMES: dict[int, str] = {1: "Setosa", 2: "Virginica", 3: "Versicolor"}

#: Number of header lines to skip in ``dataset.txt``.
_HEADER_LINES = 4

EXPECTED_SAMPLES = 150
EXPECTED_PER_CLASS = 50


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_dataset_path() -> Path:
    """Return ``<repo root>/dataset.txt``."""
    return repo_root() / "dataset.txt"


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the dataset into a DataFrame with columns SW, SL, PW, PL, Class.

    The data are read exactly as stored (150 rows, one decimal place); nothing is
    resampled, shuffled or dropped.  Basic integrity checks guard against a corrupted
    file.
    """
    path = Path(path) if path is not None else default_dataset_path()
    df = pd.read_csv(
        path,
        sep="\t",
        skiprows=_HEADER_LINES,
        header=None,
        names=[*ATTRIBUTES, "Class"],
        dtype=float,
    )
    df["Class"] = df["Class"].round().astype(int)

    if len(df) != EXPECTED_SAMPLES:
        raise ValueError(f"expected {EXPECTED_SAMPLES} samples, found {len(df)}")
    counts = df["Class"].value_counts().to_dict()
    if counts != {c: EXPECTED_PER_CLASS for c in CLASSES}:
        raise ValueError(f"unexpected class counts: {counts}")
    if df[ATTRIBUTES].isna().any().any():
        raise ValueError("dataset contains missing values")

    df.index = np.arange(1, len(df) + 1)
    df.index.name = "Sample"
    return df
