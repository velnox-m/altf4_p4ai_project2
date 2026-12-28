from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series
    groups_test: pd.Series


def grouped_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = config.N_SPLITS,
    random_state: int = config.RANDOM_STATE,
) -> DatasetSplit:
    """Create a stratified holdout while keeping each host star in one split."""
    if not (len(X) == len(y) == len(groups)):
        raise ValueError("Features, target and groups must have the same number of rows.")
    if groups.isna().any():
        raise ValueError("Host-star group values must not be missing.")
    if groups.nunique() < n_splits:
        raise ValueError("There must be at least as many host stars as split folds.")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    train_indices, test_indices = next(splitter.split(X, y, groups))

    train_groups = groups.iloc[train_indices]
    test_groups = groups.iloc[test_indices]
    overlap = set(train_groups).intersection(test_groups)
    if overlap:
        raise RuntimeError("Host-star leakage detected between training and test sets.")

    if y.iloc[train_indices].nunique() != 2 or y.iloc[test_indices].nunique() != 2:
        raise ValueError("Both classes must be present in the training and test sets.")

    return DatasetSplit(
        X_train=X.iloc[train_indices].copy(),
        X_test=X.iloc[test_indices].copy(),
        y_train=y.iloc[train_indices].copy(),
        y_test=y.iloc[test_indices].copy(),
        groups_train=train_groups.copy(),
        groups_test=test_groups.copy(),
    )
