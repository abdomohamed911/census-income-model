"""Load and clean the UCI Adult census data.

The two files that ship with the dataset are used as they are: adult.data is the
training split (32,561 rows) and adult.test is the held-out split (16,281 rows),
so the test numbers are on rows the model never saw and the split is the one the
dataset authors defined.

Cleaning:
  * column names come from adult.names, the files have no header
  * every field is stripped of the spaces that follow each comma
  * "?" is the dataset's missing marker, so it becomes NaN and is imputed
  * the test file labels end with a full stop ("<=50K."), which is stripped

Three columns are dropped from the features on purpose:
  * fnlwgt is a census sampling weight, not a fact about a person
  * sex and race are protected attributes; a model trained on them would learn
    1994 pay gaps rather than qualifications, so they are excluded
  * relationship is excluded too, because Husband/Wife encodes sex again
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_week",
    "native_country",
    "income",
]

NUMERIC = ["age", "education_num", "capital_gain", "capital_loss", "hours_week"]
CATEGORICAL = ["workclass", "education", "marital_status", "occupation", "native_country"]
EXCLUDED = ["fnlwgt", "sex", "race", "relationship"]


def read_file(name: str) -> pd.DataFrame:
    frame = pd.read_csv(RAW / name, header=None, names=COLUMNS, skipinitialspace=True, na_values="?")
    frame = frame.apply(lambda column: column.str.strip() if column.dtype == object else column)
    frame["income"] = frame["income"].str.rstrip(".")
    return frame.dropna(subset=["income"]).reset_index(drop=True)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Two small pieces of feature work on top of the raw columns."""
    frame = frame.copy()
    frame["has_capital_gain"] = (frame["capital_gain"] > 0).astype(int)
    frame["hours_band"] = pd.cut(
        frame["hours_week"],
        bins=[0, 24, 34, 40, 49, 100],
        labels=["part_time", "short_week", "full_time", "long_week", "very_long"],
    ).astype(str)
    return frame


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = add_features(read_file("adult.data"))
    test = add_features(read_file("adult.test"))
    return train, test


def feature_columns() -> tuple[list[str], list[str]]:
    numeric = NUMERIC + ["has_capital_gain"]
    categorical = CATEGORICAL + ["hours_band"]
    return numeric, categorical


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    numeric, categorical = feature_columns()
    features = frame[numeric + categorical]
    target = (frame["income"] == ">50K").astype(int)
    return features, target
