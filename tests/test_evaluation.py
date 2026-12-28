import unittest

import pandas as pd
from sklearn.dummy import DummyClassifier

from src.evaluation import calculate_metrics


class EvaluationTests(unittest.TestCase):
    def test_metrics_include_small_size_class(self):
        X = pd.DataFrame({"feature": [0, 1, 2, 3, 4, 5]})
        y = pd.Series([0, 0, 0, 1, 1, 1])
        model = DummyClassifier(strategy="most_frequent").fit(X, y)
        metrics = calculate_metrics(model, X, y)
        self.assertIn("f1_small_size", metrics)
        self.assertIn("roc_auc", metrics)
        self.assertEqual(metrics["f1_small_size"], 0.0)


if __name__ == "__main__":
    unittest.main()
