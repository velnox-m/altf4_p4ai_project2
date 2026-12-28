import unittest

from src.data import load_dataset
from src.split import grouped_train_test_split


class GroupSplitTests(unittest.TestCase):
    def test_host_stars_do_not_cross_splits(self):
        X, y, groups = load_dataset()
        split = grouped_train_test_split(X, y, groups)
        self.assertTrue(set(split.groups_train).isdisjoint(set(split.groups_test)))
        self.assertEqual(set(split.y_train.unique()), {0, 1})
        self.assertEqual(set(split.y_test.unique()), {0, 1})

    def test_split_keeps_rows_aligned(self):
        X, y, groups = load_dataset()
        split = grouped_train_test_split(X, y, groups)
        self.assertEqual(len(split.X_train), len(split.y_train))
        self.assertEqual(len(split.X_train), len(split.groups_train))
        self.assertEqual(len(split.X_test), len(split.y_test))
        self.assertEqual(len(split.X_test), len(split.groups_test))


if __name__ == "__main__":
    unittest.main()
