import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


REQUIRED_COLUMNS = [
    config.ID_COLUMN,
    config.HOST_COLUMN,
    config.DISCOVERY_METHOD_COLUMN,
    config.RADIUS_COLUMN,
    config.TARGET_COLUMN,
    *config.FEATURE_COLUMNS,
]


def load_dataset(database_path: Path | str = config.DATABASE_PATH):
    """Load transit planets and return features, target labels and host groups."""
    path = Path(database_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Database not found: {path}. Place the Project 1 exoplanets.db in data/."
        )

    with closing(sqlite3.connect(path)) as connection:
        available_columns = {
            row[1] for row in connection.execute(f"PRAGMA table_info({config.TABLE_NAME})")
        }
        if not available_columns:
            raise ValueError(f"The database does not contain a '{config.TABLE_NAME}' table.")
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in available_columns]
        if missing_columns:
            raise ValueError(f"The database is missing required columns: {missing_columns}")

        columns = ", ".join(f'"{column}"' for column in REQUIRED_COLUMNS)
        query = (
            f"SELECT {columns} FROM {config.TABLE_NAME} "
            f"WHERE {config.DISCOVERY_METHOD_COLUMN} = ? "
            f"ORDER BY {config.ID_COLUMN}"
        )
        dataframe = pd.read_sql_query(query, connection, params=(config.TRAINING_METHOD,))

    if dataframe[config.ID_COLUMN].duplicated().any():
        raise ValueError("Planet identifiers must be unique.")

    if dataframe.empty:
        raise ValueError(f"No records found for discovery method '{config.TRAINING_METHOD}'.")

    if dataframe[[config.HOST_COLUMN, config.TARGET_COLUMN]].isna().any().any():
        raise ValueError("Host names and target labels must not be missing.")

    dataframe[config.FEATURE_COLUMNS] = dataframe[config.FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    dataframe[config.FEATURE_COLUMNS] = dataframe[config.FEATURE_COLUMNS].replace(
        [np.inf, -np.inf], np.nan
    )

    target_values = set(dataframe[config.TARGET_COLUMN].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(f"Target values must be 0 or 1; found {sorted(target_values)}.")
    if len(target_values) != 2:
        raise ValueError("Both size classes must be present in the dataset.")

    if (dataframe[config.RADIUS_COLUMN] <= 0).any():
        raise ValueError("Planetary radii must be positive.")

    expected_target = (dataframe[config.RADIUS_COLUMN] < config.RADIUS_THRESHOLD).astype("int64")
    if not expected_target.equals(dataframe[config.TARGET_COLUMN].astype("int64")):
        raise ValueError("The target labels do not match the Project 1 radius threshold.")

    features = dataframe[config.FEATURE_COLUMNS].copy()
    target = dataframe[config.TARGET_COLUMN].astype("int64").copy()
    groups = dataframe[config.HOST_COLUMN].astype(str).copy()

    return features, target, groups
