import unittest

import numpy as np
import pandas as pd

from ml_semester_project.uncertainty import (
    accuracy_intervals,
    bootstrap_interval,
    paired_differences,
)
from ml_semester_project.uncertainty_report import build_report


def make_predictions(rows, accuracies, seeds=(1, 2, 3), rng_seed=0, **extra):
    """Predictions for models whose per-review correctness is drawn at random."""
    rng = np.random.default_rng(rng_seed)
    true_label = rng.integers(0, 2, size=rows)
    frames = []
    for model_name, accuracy in accuracies.items():
        for seed in seeds:
            correct = rng.random(rows) < accuracy
            frames.append(
                pd.DataFrame(
                    {
                        "evaluation_set": "test",
                        "model_name": model_name,
                        "seed": seed,
                        "review_id": np.arange(rows),
                        "true_label": true_label,
                        "predicted_label": np.where(correct, true_label, 1 - true_label),
                        **extra,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


class BootstrapIntervalTest(unittest.TestCase):
    def test_constant_values_have_a_zero_width_interval(self):
        low, high = bootstrap_interval(np.full(50, 0.7))
        self.assertAlmostEqual(low, 0.7)
        self.assertAlmostEqual(high, 0.7)

    def test_interval_matches_the_binomial_standard_error(self):
        rng = np.random.default_rng(3)
        values = (rng.random(2000) < 0.8).astype(float)
        low, high = bootstrap_interval(values)
        expected_width = 2 * 1.96 * np.sqrt(0.8 * 0.2 / 2000)
        self.assertLess(low, values.mean())
        self.assertGreater(high, values.mean())
        self.assertAlmostEqual(high - low, expected_width, delta=0.006)

    def test_same_seed_same_interval_and_more_reviews_narrower(self):
        rng = np.random.default_rng(4)
        small = (rng.random(300) < 0.7).astype(float)
        large = (rng.random(30_000) < 0.7).astype(float)
        self.assertEqual(bootstrap_interval(small, seed=5), bootstrap_interval(small, seed=5))
        small_low, small_high = bootstrap_interval(small)
        large_low, large_high = bootstrap_interval(large)
        self.assertLess(large_high - large_low, (small_high - small_low) / 5)

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            bootstrap_interval(np.array([]))
        with self.assertRaises(ValueError):
            bootstrap_interval(np.ones((2, 2)))
        with self.assertRaises(ValueError):
            bootstrap_interval(np.ones(3), confidence=1.5)


class AccuracyIntervalsTest(unittest.TestCase):
    def test_reports_accuracy_interval_reviews_and_seeds_per_model(self):
        predictions = make_predictions(3000, {"strong": 0.9, "weak": 0.6})
        table = accuracy_intervals(predictions).set_index("model_name")
        self.assertEqual(table.loc["strong", "reviews"], 3000)
        self.assertEqual(table.loc["strong", "seeds"], 3)
        self.assertAlmostEqual(table.loc["strong", "accuracy"], 0.9, delta=0.02)
        self.assertAlmostEqual(table.loc["weak", "accuracy"], 0.6, delta=0.03)
        for name in table.index:
            self.assertLess(table.loc[name, "ci_low"], table.loc[name, "accuracy"])
            self.assertGreater(table.loc[name, "ci_high"], table.loc[name, "accuracy"])

    def test_accuracy_equals_the_mean_over_seeds_of_each_seeds_accuracy(self):
        predictions = make_predictions(500, {"model": 0.8}, rng_seed=9)
        per_seed = (
            predictions.assign(
                correct=predictions["true_label"] == predictions["predicted_label"]
            )
            .groupby("seed")["correct"]
            .mean()
        )
        table = accuracy_intervals(predictions)
        self.assertAlmostEqual(table.loc[0, "accuracy"], per_seed.mean())

    def test_extra_group_columns_give_one_row_per_condition(self):
        low = make_predictions(400, {"model": 0.6}, train_fraction=0.1)
        high = make_predictions(400, {"model": 0.9}, train_fraction=1.0, rng_seed=1)
        table = accuracy_intervals(
            pd.concat([low, high]), ["model_name", "train_fraction"]
        )
        self.assertEqual(table["train_fraction"].tolist(), [0.1, 1.0])
        self.assertLess(table.loc[0, "accuracy"], table.loc[1, "accuracy"])

    def test_mixed_evaluation_sets_and_missing_columns_are_rejected(self):
        predictions = make_predictions(50, {"model": 0.8})
        mixed = predictions.copy()
        mixed.loc[0, "evaluation_set"] = "validation"
        with self.assertRaisesRegex(ValueError, "mix evaluation sets"):
            accuracy_intervals(mixed)
        with self.assertRaisesRegex(ValueError, "missing columns"):
            accuracy_intervals(predictions.drop(columns="review_id"))


class PairedDifferencesTest(unittest.TestCase):
    def test_a_clearly_better_model_is_flagged_and_the_sign_is_a_minus_b(self):
        predictions = make_predictions(5000, {"better": 0.9, "worse": 0.8})
        row = paired_differences(predictions).iloc[0]
        self.assertEqual((row["a"], row["b"]), ("better", "worse"))
        self.assertAlmostEqual(row["difference"], 0.1, delta=0.02)
        self.assertGreater(row["ci_low"], 0)
        self.assertTrue(row["different"])

    def test_identical_predictions_are_not_different(self):
        predictions = make_predictions(300, {"first": 0.8})
        twin = predictions.assign(model_name="second")
        row = paired_differences(pd.concat([predictions, twin])).iloc[0]
        self.assertEqual(row["difference"], 0)
        self.assertFalse(row["different"])

    def test_similar_models_with_noise_only_are_not_different(self):
        predictions = make_predictions(400, {"first": 0.8, "second": 0.8}, rng_seed=7)
        self.assertFalse(paired_differences(predictions).iloc[0]["different"])

    def test_pairing_gives_a_narrower_interval_than_two_separate_intervals(self):
        base = make_predictions(4000, {"first": 0.8}, rng_seed=11)
        second = base.copy()
        second["model_name"] = "second"
        flipped = second.index[::50]
        second.loc[flipped, "predicted_label"] = 1 - second.loc[
            flipped, "predicted_label"
        ]
        predictions = pd.concat([base, second], ignore_index=True)

        separate = accuracy_intervals(predictions)
        separate_width = np.sqrt(
            ((separate["ci_high"] - separate["ci_low"]) ** 2).sum()
        )
        row = paired_differences(predictions).iloc[0]
        self.assertLess(row["ci_high"] - row["ci_low"], separate_width / 3)

    def test_comparison_inside_each_condition_and_by_another_column(self):
        predictions = pd.concat(
            [
                make_predictions(300, {"model": 0.7}, features="unigram"),
                make_predictions(300, {"model": 0.9}, features="bigram", rng_seed=2),
            ]
        )
        table = paired_differences(
            predictions, compare_column="features", group_columns=["model_name"]
        )
        self.assertEqual(len(table), 1)
        self.assertEqual((table.loc[0, "a"], table.loc[0, "b"]), ("bigram", "unigram"))
        self.assertGreater(table.loc[0, "difference"], 0)


class ReportTest(unittest.TestCase):
    def test_build_report_filters_to_the_requested_evaluation_set(self):
        test = make_predictions(200, {"a": 0.9, "b": 0.7})
        validation = test.assign(evaluation_set="validation")
        intervals, differences = build_report(
            pd.concat([test, validation]), "test", "model_name", []
        )
        self.assertEqual(intervals["reviews"].tolist(), [200, 200])
        self.assertEqual(len(differences), 1)

    def test_build_report_without_matching_rows_raises(self):
        with self.assertRaises(ValueError):
            build_report(make_predictions(20, {"a": 0.9}), "validation", "model_name", [])


if __name__ == "__main__":
    unittest.main()
