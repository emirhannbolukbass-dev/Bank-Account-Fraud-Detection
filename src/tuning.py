"""Shared hyperparameter tuning utilities (GridSearchCV / RandomizedSearchCV).

Strictly fits on the training split using the team's common CV splits, optimizes
the primary metric (PR-AUC), and keeps `return_train_score=True` for overfitting checks.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, make_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from src.config import RANDOM_STATE

PR_AUC_SCORER = make_scorer(average_precision_score, response_method=("predict_proba", "decision_function"))


def tune_pipeline(
    pipeline: Any,
    param_grid: Dict[str, List[Any]] | List[Dict[str, List[Any]]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    n_iter: int | None = None,
    n_jobs: int = -1,
) -> Dict[str, Any]:
    """Run GridSearchCV (or RandomizedSearchCV when n_iter is set) on training CV only."""
    t0 = time.perf_counter()
    if n_iter is None:
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=PR_AUC_SCORER,
            cv=cv_splits,
            refit=False,
            return_train_score=True,
            n_jobs=n_jobs,
            verbose=0,
        )
    else:
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=PR_AUC_SCORER,
            cv=cv_splits,
            refit=False,
            return_train_score=True,
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
            verbose=0,
        )

    search.fit(X_train, y_train.to_numpy(dtype=int))
    elapsed = time.perf_counter() - t0
    best_idx = int(search.best_index_)
    cv_res = search.cv_results_

    return {
        "best_params": dict(search.best_params_),
        "best_cv_val_pr_auc": float(search.best_score_),
        "best_cv_val_pr_auc_std": float(cv_res["std_test_score"][best_idx]),
        "best_cv_train_pr_auc": float(cv_res["mean_train_score"][best_idx]),
        "tuning_time_sec": round(float(elapsed), 2),
        "cv_results_df": pd.DataFrame(cv_res),
    }
