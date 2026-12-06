"""The majority-class control: the simple baseline every other model is compared with."""

import inspect
import unittest

import numpy as np
import pandas as pd

from ml_semester_project.experiment_runner import (
    EXPERIMENT_PLAN,
    MODEL_RUNNERS,
    ExperimentConfig,
    run_experiment,
)
from ml_semester_project.features import UNIGRAM_BIGRAM_FEATURES
from ml_semester_project.models.control import run_model

from synthetic import make_reviews


def reviews_with_labels(labels):
    return pd.DataFrame({"text": ["a review"] * len(labels), "label": labels})


class ControlBaselineTest(unittest.TestCase):
    def setUp(self):
        self.evaluation = make_reviews(30, seed=2)

    def test_it_predicts_the_most_frequent_training_label_for_every_review(self):
        for majority in (0, 1):
            labels = [majority] * 7 + [1 - majority] * 3
            with self.subTest(majority=majority):
                predictions = run_model(reviews_with_labels(labels), self.evaluation, seed=1)
                self.assertEqual(set(predictions), {majority})
                self.assertEqual(len(predictions), len(self.evaluation))

    def test_a_tie_gives_the_same_label_whatever_the_row_order(self):
        answers = {
            run_model(reviews_with_labels(labels), self.evaluation, seed=1)[0].item()
            for labels in ([0, 1] * 5, [1, 0] * 5, [1] * 5 + [0] * 5, [0] * 5 + [1] * 5)
        }
        self.assertEqual(answers, {0})

    def test_the_seed_and_feature_settings_change_nothing(self):
        training = reviews_with_labels([0] * 4 + [1] * 6)
        first = run_model(training, self.evaluation, seed=1)
        np.testing.assert_array_equal(first, run_model(training, self.evaluation, seed=99))
        np.testing.assert_array_equal(
            first,
            run_model(training, self.evaluation, seed=1, features=UNIGRAM_BIGRAM_FEATURES),
        )

    def test_it_declares_a_features_argument_so_the_ablation_includes_it(self):
        self.assertIn("features", inspect.signature(MODEL_RUNNERS["control"]).parameters)

    def test_it_completes_inside_the_ablation_conditions(self):
        training = make_reviews(60, seed=1)
        metrics, _ = run_experiment(
            ExperimentConfig("control", 1.0, EXPERIMENT_PLAN.repeat_seeds[0]),
            EXPERIMENT_PLAN,
            training,
            self.evaluation,
            evaluation_set="validation",
            split_seed=EXPERIMENT_PLAN.split_seed,
            features=UNIGRAM_BIGRAM_FEATURES,
        )
        self.assertEqual(metrics["status"], "completed")
        self.assertEqual(metrics["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
