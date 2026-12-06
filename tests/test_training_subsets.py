"""Training-size subsets contain exactly the number of reviews that was asked for."""

import unittest

import pandas as pd

from ml_semester_project.experiment_runner import (
    EXPERIMENT_PLAN,
    _stratified_training_subset,
    training_subset_size,
)

POOL_ROWS = 22_500


def make_pool(rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review_id": range(rows),
            "text": ["review"] * rows,
            "label": [index % 2 for index in range(rows)],
        }
    )


class TrainingSubsetSizeTest(unittest.TestCase):
    def test_seventy_percent_of_the_real_pool_is_15750_reviews(self):
        self.assertEqual(training_subset_size(POOL_ROWS, 0.7), 15_750)
        subset = _stratified_training_subset(make_pool(POOL_ROWS), 0.7, seed=420)
        self.assertEqual(len(subset), 15_750)

    def test_every_planned_fraction_gives_exactly_its_share_of_the_pool(self):
        pool = make_pool(POOL_ROWS)
        for fraction in EXPERIMENT_PLAN.training_fractions:
            expected = round(fraction * POOL_ROWS)
            with self.subTest(fraction=fraction):
                self.assertEqual(training_subset_size(POOL_ROWS, fraction), expected)
                self.assertEqual(
                    len(_stratified_training_subset(pool, fraction, seed=421)),
                    expected,
                )

    def test_subsets_stay_balanced_and_differ_between_seeds(self):
        pool = make_pool(1000)
        first = _stratified_training_subset(pool, 0.3, seed=1)
        second = _stratified_training_subset(pool, 0.3, seed=2)
        self.assertEqual(first["label"].mean(), 0.5)
        self.assertNotEqual(set(first["review_id"]), set(second["review_id"]))
        self.assertEqual(first["review_id"].nunique(), len(first))

    def test_small_training_sizes_are_supported(self):
        pool = make_pool(POOL_ROWS)
        for fraction, rows in ((0.01, 225), (0.02, 450), (0.05, 1125)):
            with self.subTest(fraction=fraction):
                subset = _stratified_training_subset(pool, fraction, seed=420)
                self.assertEqual(len(subset), rows)
                # An odd number of reviews cannot be split exactly 50/50.
                self.assertAlmostEqual(subset["label"].mean(), 0.5, delta=1 / rows)

    def test_a_fraction_that_rounds_to_the_whole_pool_keeps_every_review(self):
        pool = make_pool(100)
        subset = _stratified_training_subset(pool, 0.999, seed=3)
        self.assertEqual(set(subset["review_id"]), set(pool["review_id"]))

    def test_invalid_fractions_are_rejected(self):
        for fraction in (0, -0.1, 1.5):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    training_subset_size(100, fraction)
                with self.assertRaises(ValueError):
                    _stratified_training_subset(make_pool(100), fraction, seed=0)


if __name__ == "__main__":
    unittest.main()
