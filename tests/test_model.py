import unittest
from math import prod

from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.model import build_pipeline, build_search


class ModelPipelineTests(unittest.TestCase):
    def test_preprocessing_is_inside_pipeline(self):
        pipeline = build_pipeline()
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIsInstance(pipeline.named_steps["imputer"], SimpleImputer)
        self.assertIn("scaler", pipeline.named_steps)
        self.assertIn("classifier", pipeline.named_steps)

    def test_grid_search_uses_group_aware_cross_validation(self):
        search = build_search()
        self.assertIsInstance(search, GridSearchCV)
        self.assertIsInstance(search.cv, StratifiedGroupKFold)
        self.assertEqual(search.scoring, "f1")
        self.assertTrue(search.refit)

    def test_search_covers_two_classifiers(self):
        search = build_search()
        classifiers = {
            type(parameters["classifier"][0]).__name__
            for parameters in search.param_grid
        }
        self.assertEqual(classifiers, {"LogisticRegression", "RandomForestClassifier"})
        candidate_count = sum(
            prod(len(values) for values in grid.values())
            for grid in search.param_grid
        )
        self.assertEqual(candidate_count, 5)


if __name__ == "__main__":
    unittest.main()
