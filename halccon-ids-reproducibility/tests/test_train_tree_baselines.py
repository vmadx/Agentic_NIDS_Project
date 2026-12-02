import unittest

import numpy as np

from src.training.train_tree_baselines import stratified_sample_indices


class StratifiedSampleIndicesTests(unittest.TestCase):
    def test_includes_every_class_and_is_reproducible(self):
        labels = np.array([0] * 30 + [1] * 10 + [2] * 3 + [3] * 2 + [4])

        first = stratified_sample_indices(labels, 10, 5, seed=42)
        second = stratified_sample_indices(labels, 10, 5, seed=42)

        self.assertEqual(len(first), 10)
        self.assertEqual(len(np.unique(first)), 10)
        self.assertEqual(set(labels[first]), set(range(5)))
        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
