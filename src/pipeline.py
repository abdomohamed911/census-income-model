"""Preprocessing and the two candidate models."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import feature_columns

SEED = 0


def build_preprocessor() -> ColumnTransformer:
    numeric, categorical = feature_columns()
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ]
    )


def candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", LogisticRegression(max_iter=2000, random_state=SEED)),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300, learning_rate=0.08, random_state=SEED
                    ),
                ),
            ]
        ),
    }
