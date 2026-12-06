"""Logistic regression, Naive Bayes, and their tuning, on small synthetic data."""

import inspect
import unittest

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from ml_semester_project.classical_tuning import (
    CLASSICAL_MODELS,
    run_tuning,
    selected_configuration,
    summarize_tuning,
)
from ml_semester_project.experiment_runner import MODEL_RUNNERS, ExperimentPlan
from ml_semester_project.experiment_support import OUTPUT_DIR
from ml_semester_project.features import UNIGRAM_BIGRAM_FEATURES
from ml_semester_project.models import logistic_regression, naive_bayes

from synthetic import make_reviews

MODULES = (logistic_regression, naive_bayes)


class ClassicalRunnerTest(unittest.TestCase):
    def setUp(self):
        self.training = make_reviews(200, seed=1)
        self.evaluation = make_reviews(60, seed=2)

    def test_each_returns_one_label_per_review_and_learns_the_task(self):
        for module in MODULES:
            with self.subTest(model=module.__name__):
                predictions = module.run_model(self.training, self.evaluation, 420)
                self.assertEqual(len(predictions), len(self.evaluation))
                self.assertGreater(
                    np.mean(predictions == self.evaluation["label"]), 0.95
                )

    def test_the_seed_changes_nothing(self):
        for module in MODULES:
            with self.subTest(model=module.__name__):
                np.testing.assert_array_equal(
                    module.run_model(self.training, self.evaluation, 420),
                    module.run_model(self.training, self.evaluation, 999),
                )

    def test_evaluation_labels_are_never_read(self):
        unlabeled = self.evaluation.drop(columns="label")
        for module in MODULES:
            with self.subTest(model=module.__name__):
                np.testing.assert_array_equal(
                    module.run_model(self.training, unlabeled, 420),
                    module.run_model(self.training, self.evaluation, 420),
                )

    def test_vocabulary_is_fit_on_training_reviews_only(self):
        for module in MODULES:
            with self.subTest(model=module.__name__):
                pipeline = module.fit_model(self.training, 420)
                words = set(pipeline["features"].vocabulary_)
                self.assertTrue(words)
                self.assertNotIn("evaluationonly", words)

    def test_feature_settings_reach_the_vectorizer(self):
        for module in MODULES:
            with self.subTest(model=module.__name__):
                pipeline = module.fit_model(
                    self.training, 420, UNIGRAM_BIGRAM_FEATURES
                )
                self.assertTrue(
                    any(" " in term for term in pipeline["features"].vocabulary_)
                )

    def test_logistic_regression_reads_tfidf_and_naive_bayes_reads_counts(self):
        lr = logistic_regression.fit_model(self.training, 420)["features"]
        nb = naive_bayes.fit_model(self.training, 420)["features"]
        self.assertIsInstance(lr, TfidfVectorizer)
        self.assertIsInstance(nb, CountVectorizer)
        self.assertNotIsInstance(nb, TfidfVectorizer)

    def test_hyperparameters_reach_the_classifier(self):
        lr = logistic_regression.fit_model(self.training, 420, params={"C": 0.25})
        nb = naive_bayes.fit_model(self.training, 420, params={"alpha": 0.25})
        self.assertEqual(lr["classifier"].C, 0.25)
        self.assertEqual(nb["classifier"].alpha, 0.25)

    def test_both_are_registered_and_take_part_in_the_ablation(self):
        for name, module in zip(("logistic_regression", "naive_bayes"), MODULES):
            with self.subTest(model=name):
                self.assertIs(MODEL_RUNNERS[name], module.run_model)
                self.assertIn(
                    "features", inspect.signature(module.run_model).parameters
                )


class TuningBudgetTest(unittest.TestCase):
    def test_budget_is_nine_distinct_configurations_per_model(self):
        for name, (module, hyperparameter) in CLASSICAL_MODELS.items():
            with self.subTest(model=name):
                values = [c[hyperparameter] for c in module.TUNING_CONFIGURATIONS]
                self.assertEqual(len(values), 9)
                self.assertEqual(len(set(values)), 9)

    def test_selected_configuration_is_inside_the_budget(self):
        for module in MODULES:
            with self.subTest(model=module.__name__):
                self.assertIn(module.SELECTED_PARAMS, module.TUNING_CONFIGURATIONS)

    def test_selected_configuration_matches_the_saved_tuning_summary(self):
        for name, (module, _) in CLASSICAL_MODELS.items():
            path = OUTPUT_DIR / f"{name.replace('_', '-')}-tuning-summary.csv"
            with self.subTest(model=name):
                if not path.exists():
                    self.skipTest("the tuning search has not been run yet")
                best = selected_configuration(name, pd.read_csv(path))
                self.assertEqual(best, module.SELECTED_PARAMS)

    def test_search_scores_every_configuration_with_every_seed(self):
        plan = ExperimentPlan(repeat_seeds=(1, 2))
        for name, (module, _) in CLASSICAL_MODELS.items():
            with self.subTest(model=name):
                results = run_tuning(
                    name,
                    make_reviews(200, seed=3),
                    plan,
                    module.TUNING_CONFIGURATIONS[:2],
                )
                self.assertEqual(len(results), 4 * plan.tuning_folds)
                self.assertEqual(set(results["evaluation_set"]), {"validation"})
                self.assertEqual(set(results["training_rows"]), {160})
                self.assertEqual(set(results["validation_rows"]), {40})
                summary = summarize_tuning(results)
                self.assertEqual(summary["runs"].tolist(), [10, 10])

    def test_a_tie_goes_to_the_configuration_listed_first(self):
        results = pd.DataFrame(
            [
                {
                    "model_name": "naive_bayes",
                    "configuration": number,
                    "hyperparameter": "alpha",
                    "value": float(number),
                    "input_features": seed + 10,
                    "seed": seed,
                    "accuracy": accuracy,
                    "f1_macro": accuracy,
                    "training_accuracy": 1.0,
                    "iterations": None,
                    "fit_seconds": 1.0,
                }
                for number, accuracy in ((1, 0.8), (2, 0.9), (3, 0.9))
                for seed in (1, 2, 3)
            ]
        )
        summary = summarize_tuning(results)
        self.assertEqual(list(summary["configuration"]), [2, 3, 1])
        self.assertEqual(list(summary["selected"]), [True, False, False])


if __name__ == "__main__":
    unittest.main()
