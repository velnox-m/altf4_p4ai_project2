import sqlite3
import unittest
from contextlib import closing

import pandas as pd

from src import config
from src.data import load_dataset


class DatasetTests(unittest.TestCase):
    def test_loads_transit_planets(self):
        X, y, groups = load_dataset()
        self.assertGreater(len(X), 1000)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(groups))
        self.assertEqual(list(X.columns), config.FEATURE_COLUMNS)
        self.assertEqual(set(y.unique()), {0, 1})

    def test_radius_and_identifiers_are_not_features(self):
        X, _, _ = load_dataset()
        self.assertNotIn(config.RADIUS_COLUMN, X.columns)
        self.assertNotIn("pl_name", X.columns)
        self.assertNotIn(config.HOST_COLUMN, X.columns)
        self.assertNotIn(config.TARGET_COLUMN, X.columns)

    def test_mass_missing_values_are_preserved_for_pipeline_imputation(self):
        X, _, _ = load_dataset()
        self.assertTrue(X["pl_bmasse"].isna().any())

    def test_database_target_matches_radius_threshold(self):
        with closing(sqlite3.connect(config.DATABASE_PATH)) as connection:
            records = pd.read_sql_query(
                "SELECT pl_rade, is_terrestrial FROM exoplanets WHERE discoverymethod = ?",
                connection,
                params=(config.TRAINING_METHOD,),
            )
        expected = (records["pl_rade"] < config.RADIUS_THRESHOLD).astype(int)
        self.assertTrue(expected.equals(records["is_terrestrial"].astype(int)))


if __name__ == "__main__":
    unittest.main()
