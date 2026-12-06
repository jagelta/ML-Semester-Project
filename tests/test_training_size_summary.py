"""The all-model training-size summary."""

import unittest

import pandas as pd

from ml_semester_project.training_size_summary import summarize_training_size


def run_row(model, fraction, rows, seed, accuracy, status="completed"):
    return {
        "evaluation_set": "validation",
        "model_name": model,
        "train_fraction": fraction,
        "training_rows": rows,
        "seed": seed,
        "status": status,
        "accuracy": accuracy,
        "precision_macro": accuracy,
        "recall_macro": accuracy,
        "f1_macro": accuracy,
    }


class TrainingSizeSummaryTest(unittest.TestCase):
    def setUp(self):
        self.results = pd.DataFrame(
            [
                run_row("a", 0.5, 50, 1, 0.70),
                run_row("a", 0.5, 50, 2, 0.74),
                run_row("a", 1.0, 100, 1, 0.80),
                run_row("a", 1.0, 100, 2, 0.80),
                run_row("b", 0.5, 50, 1, 0.60),
                run_row("b", 1.0, 100, 1, 0.65),
                run_row("c", 1.0, None, 1, None, status="not_implemented"),
            ]
        )

    def test_mean_over_seeds_and_change_from_the_same_models_full_data(self):
        summary = summarize_training_size(self.results).set_index(
            ["model_name", "train_fraction"]
        )
        self.assertAlmostEqual(summary.loc[("a", 0.5), "accuracy_mean"], 0.72)
        self.assertEqual(summary.loc[("a", 0.5), "runs"], 2)
        self.assertAlmostEqual(
            summary.loc[("a", 0.5), "accuracy_change_from_full_data"], -0.08
        )
        self.assertAlmostEqual(
            summary.loc[("b", 0.5), "accuracy_change_from_full_data"], -0.05
        )
        self.assertAlmostEqual(
            summary.loc[("a", 1.0), "accuracy_change_from_full_data"], 0.0
        )

    def test_unfinished_models_are_left_out(self):
        summary = summarize_training_size(self.results)
        self.assertNotIn("c", set(summary["model_name"]))


if __name__ == "__main__":
    unittest.main()
