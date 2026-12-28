"""Data loading, shared train/test splitting, and CV fold definitions.

Ensures every team member uses the exact same train/test split and cross-validation
indices, preventing data leakage and guaranteeing fair model comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    DATA_PATH,
    DROPPED_COLS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    SPLIT_MODE,
    STRATIFIED_N_SPLITS,
    STRATIFIED_TEST_SIZE,
    TARGET_COL,
    TEMPORAL_CV_FOLDS,
    TEST_MONTHS,
    TIME_COL,
    TRAIN_MONTHS,
)


def load_raw_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load Base.csv from a relative path and verify basic integrity."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Veri dosyasi bulunamadi: {csv_path}. "
            "Lutfen README.md'deki Kaggle talimatlarina gore Base.csv dosyasini "
            "data/Base.csv konumuna yerlestirin."
        )
    return pd.read_csv(csv_path)


def get_train_test_split(
    df: pd.DataFrame,
    mode: str = SPLIT_MODE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train and hold-out test sets.

    Returns
    -------
    X_train, X_test, y_train, y_test, df_train_meta, df_test_meta
        X_train and X_test have target and dropped columns removed.
        df_train_meta / df_test_meta preserve `month` and `customer_age` for CV and fairness checks.
    """
    if mode == "temporal":
        train_mask = df[TIME_COL].isin(TRAIN_MONTHS).to_numpy()
        test_mask = df[TIME_COL].isin(TEST_MONTHS).to_numpy()
        train_df = df.loc[train_mask].reset_index(drop=True)
        test_df = df.loc[test_mask].reset_index(drop=True)
    elif mode == "stratified":
        train_df, test_df = train_test_split(
            df,
            test_size=STRATIFIED_TEST_SIZE,
            stratify=df[TARGET_COL],
            random_state=RANDOM_STATE,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
    else:
        raise ValueError(f"Gecersiz SPLIT_MODE: {mode}. 'temporal' veya 'stratified' olmali.")

    meta_cols = [TIME_COL, "customer_age"]
    df_train_meta = train_df[meta_cols].copy()
    df_test_meta = test_df[meta_cols].copy()

    y_train = train_df[TARGET_COL].astype(int).copy()
    y_test = test_df[TARGET_COL].astype(int).copy()

    drop_list = [TARGET_COL] + [c for c in DROPPED_COLS if c in train_df.columns]
    X_train = train_df.drop(columns=drop_list).copy()
    X_test = test_df.drop(columns=drop_list).copy()

    return X_train, X_test, y_train, y_test, df_train_meta, df_test_meta


def get_cv_splits(
    y_train: pd.Series,
    df_train_meta: pd.DataFrame,
    mode: str = SPLIT_MODE,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build deterministic CV splits on the training set only.

    - In `temporal` mode: expanding forward-chaining splits on `month`
      (0-2 -> 3, 0-3 -> 4, 0-4 -> 5), preventing future leakage.
    - In `stratified` mode: StratifiedKFold(n_splits=5, shuffle=True, random_state=42).
    """
    if mode == "temporal":
        months = df_train_meta[TIME_COL].to_numpy()
        splits: List[Tuple[np.ndarray, np.ndarray]] = []
        for tr_months, val_months in TEMPORAL_CV_FOLDS:
            tr_idx = np.where(np.isin(months, tr_months))[0]
            val_idx = np.where(np.isin(months, val_months))[0]
            splits.append((tr_idx, val_idx))
        return splits
    if mode == "stratified":
        skf = StratifiedKFold(
            n_splits=STRATIFIED_N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )
        dummy_x = np.zeros(len(y_train), dtype=np.int8)
        return list(skf.split(dummy_x, y_train.to_numpy()))
    raise ValueError(f"Gecersiz SPLIT_MODE: {mode}")


def save_split_metadata(
    y_train: pd.Series,
    y_test: pd.Series,
    df_train_meta: pd.DataFrame,
    df_test_meta: pd.DataFrame,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    mode: str = SPLIT_MODE,
    output_path: Path | None = None,
) -> Path:
    """Save deterministic split configuration & fold sizes for reproducibility."""
    out = output_path or (OUTPUTS_DIR / "tables" / "split_protocol.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    folds_summary = []
    for i, (tr_idx, val_idx) in enumerate(cv_splits, start=1):
        folds_summary.append(
            {
                "fold": i,
                "train_size": int(len(tr_idx)),
                "train_pos": int(y_train.iloc[tr_idx].sum()),
                "train_pos_rate": round(float(y_train.iloc[tr_idx].mean()), 6),
                "val_size": int(len(val_idx)),
                "val_pos": int(y_train.iloc[val_idx].sum()),
                "val_pos_rate": round(float(y_train.iloc[val_idx].mean()), 6),
                "train_months": sorted(df_train_meta.iloc[tr_idx][TIME_COL].unique().tolist()),
                "val_months": sorted(df_train_meta.iloc[val_idx][TIME_COL].unique().tolist()),
            }
        )

    payload = {
        "split_mode": mode,
        "random_state": RANDOM_STATE,
        "train_size": int(len(y_train)),
        "train_pos": int(y_train.sum()),
        "train_pos_rate": round(float(y_train.mean()), 6),
        "train_months": sorted(df_train_meta[TIME_COL].unique().tolist()),
        "test_size": int(len(y_test)),
        "test_pos": int(y_test.sum()),
        "test_pos_rate": round(float(y_test.mean()), 6),
        "test_months": sorted(df_test_meta[TIME_COL].unique().tolist()),
        "cv_folds": folds_summary,
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
