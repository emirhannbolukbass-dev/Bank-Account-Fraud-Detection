"""Leakage-free preprocessing and feature-engineering scikit-learn Pipeline.

All learned statistics (medians, scalers, one-hot categories, feature selectors)
are fitted strictly inside each training fold.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    MINUS_ONE_MISSING_COLS,
    NEGATIVE_MISSING_COLS,
    NUMERIC_COLS,
)

ENGINEERED_COLS = [
    "velocity_ratio_6h_24h",
    "velocity_ratio_24h_4w",
    "credit_limit_to_income",
]


class BAFDomainCleanerAndFeatures(BaseEstimator, TransformerMixin):
    """Recode BAF sentinel missing values and add leakage-free domain ratios.

    Rules verified on the training split (months 0-5):
    - Exact -1 sentinel values in count columns -> NaN.
    - Negative (< 0) sentinel values in continuous columns (`intended_balcon_amount`,
      `session_length_in_minutes`) -> NaN.
    - Optional domain ratio features computed strictly from application-time columns.
    """

    def __init__(self, add_engineered_features: bool = True) -> None:
        self.add_engineered_features = add_engineered_features

    def fit(self, X: pd.DataFrame, y: Any = None) -> "BAFDomainCleanerAndFeatures":
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        for col in MINUS_ONE_MISSING_COLS:
            if col in df.columns:
                df[col] = df[col].astype(np.float64)
                df.loc[df[col] == -1, col] = np.nan

        for col in NEGATIVE_MISSING_COLS:
            if col in df.columns:
                df[col] = df[col].astype(np.float64)
                df.loc[df[col] < 0, col] = np.nan

        if self.add_engineered_features:
            v6 = np.maximum(df["velocity_6h"].to_numpy(dtype=np.float64), 0.0)
            v24 = np.maximum(df["velocity_24h"].to_numpy(dtype=np.float64), 0.0)
            v4w = np.maximum(df["velocity_4w"].to_numpy(dtype=np.float64), 0.0)
            inc = np.maximum(df["income"].to_numpy(dtype=np.float64), 0.0)
            lim = np.maximum(df["proposed_credit_limit"].to_numpy(dtype=np.float64), 0.0)

            df["velocity_ratio_6h_24h"] = v6 / (v24 + 1.0)
            df["velocity_ratio_24h_4w"] = v24 / (v4w + 1.0)
            df["credit_limit_to_income"] = lim / (inc + 0.05)

        return df


def build_preprocessor(
    scale_numeric: bool = True,
    add_engineered_features: bool = True,
) -> Pipeline:
    """Create the common preprocessing Pipeline (safe to use inside CV folds)."""
    num_cols = list(NUMERIC_COLS) + (list(ENGINEERED_COLS) if add_engineered_features else [])

    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    bin_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("bin", bin_pipe, list(BINARY_COLS)),
            ("cat", cat_pipe, list(CATEGORICAL_COLS)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        [
            ("domain", BAFDomainCleanerAndFeatures(add_engineered_features=add_engineered_features)),
            ("columns", col_transformer),
        ]
    )


def build_model_pipeline(
    estimator: BaseEstimator,
    scale_numeric: bool = True,
    feature_selector: Optional[BaseEstimator] = None,
    add_engineered_features: bool = True,
    memory: Any = None,
) -> Pipeline:
    """Assemble full Pipeline: common preprocessing -> optional selector -> estimator."""
    steps = [
        (
            "preprocess",
            build_preprocessor(
                scale_numeric=scale_numeric,
                add_engineered_features=add_engineered_features,
            ),
        )
    ]
    if feature_selector is not None:
        steps.append(("selector", feature_selector))
    steps.append(("model", estimator))
    return Pipeline(steps, memory=memory)


def get_preprocessed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Extract readable feature names after the `preprocess` step (and `selector` if present)."""
    col_tr = fitted_pipeline.named_steps["preprocess"].named_steps["columns"]
    names = list(col_tr.get_feature_names_out())
    if "selector" in fitted_pipeline.named_steps:
        sel = fitted_pipeline.named_steps["selector"]
        if hasattr(sel, "get_support"):
            mask = sel.get_support()
            names = [n for n, keep in zip(names, mask) if keep]
        elif hasattr(sel, "n_components_"):
            names = [f"PC{i+1}" for i in range(int(sel.n_components_))]
    return names
