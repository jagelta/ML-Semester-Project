"""No model may use the evaluation reviews to build its vocabulary or term weights.

The project guidelines require text preprocessing and the vocabulary to be fitted
on the training partition only and then reused for validation and test. If a
vectorizer were fitted on training plus evaluation reviews, the evaluation
reviews would shape the features the model is scored with, and the accuracy
would be too optimistic.

``test_every_registered_model...`` applies that rule to every runner in
``MODEL_RUNNERS``, so a new model is checked as soon as it is registered. It
records the documents that every scikit-learn vectorizer is fitted on while a
runner trains and predicts.

Limit: a model that builds its vocabulary without a scikit-learn vectorizer is
invisible to this check. Such a model fails the test below until it is added to
``MODELS_WITHOUT_TEXT_FEATURES`` (only for a model that ignores the text) or
gets a dedicated test.
"""

from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import unittest
from unittest import mock

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from ml_semester_project import classical_tuning, mlp_tuning
from ml_semester_project.experiment_runner import (
    EXPERIMENT_PLAN,
    MODEL_RUNNERS,
    _stratified_training_subset,
)
from ml_semester_project.experiment_support import tuning_partitions
from ml_semester_project.features import REFERENCE_FEATURES, build_vectorizer

from synthetic import make_reviews

MODELS_WITHOUT_TEXT_FEATURES = {"control"}
SEED = 420


@contextmanager
def recorded_vectorizer_fits():
    """Collect the documents passed to every CountVectorizer/TfidfVectorizer fit.

    TfidfVectorizer.fit and fit_transform both end in CountVectorizer.fit_transform,
    and so does a Pipeline step, so patching that one method sees all of them.
    """
    fitted: list[list[str]] = []
    original = CountVectorizer.fit_transform

    def spy(self, raw_documents, y=None):
        documents = list(raw_documents)
        fitted.append(documents)
        return original(self, documents, y)

    with mock.patch.object(CountVectorizer, "fit_transform", spy):
        yield fitted


def make_training_and_evaluation():
    training = make_reviews(120, seed=1)
    evaluation = make_reviews(40, seed=2)
    # A unique marker makes every evaluation text recognisable, so a fit that
    # included any of them cannot go unnoticed.
    evaluation["text"] = [
        f"{text} evaluationonly{index}" for index, text in enumerate(evaluation["text"])
    ]
    return training, evaluation


class EvaluationLeakageTest(unittest.TestCase):
    def setUp(self):
        self.training, self.evaluation = make_training_and_evaluation()
        self.training_texts = set(self.training["text"])
        self.evaluation_texts = set(self.evaluation["text"])

    def test_tuning_reuses_training_only_features_across_candidates(self):
        plan = replace(EXPERIMENT_PLAN, repeat_seeds=(421, 420))
        partitions = list(tuning_partitions(self.training, plan))
        expected_fits = [
            _stratified_training_subset(train_pool, 1.0, seed)["text"].tolist()
            for _, train_pool, _ in partitions
            for seed in plan.repeat_seeds
        ]
        searches = {
            name: partial(
                classical_tuning.run_tuning,
                name,
                configurations=module.TUNING_CONFIGURATIONS[:2],
            )
            for name, (module, _) in classical_tuning.CLASSICAL_MODELS.items()
        }
        searches["mlp"] = partial(
            mlp_tuning.run_tuning, configurations=mlp_tuning.TUNING_CONFIGURATIONS[:2]
        )
        for model, search in searches.items():
            with self.subTest(model=model), recorded_vectorizer_fits() as fitted:
                results = search(self.training, plan)
                self.assertEqual(fitted, expected_fits)
                runs = len(expected_fits)
                self.assertEqual(results["configuration"].tolist(), [1] * runs + [2] * runs)
                self.assertEqual(results["seed"].tolist(), [421, 420] * (2 * plan.tuning_folds))

    def test_each_review_validates_once_and_fits_in_every_other_fold(self):
        reviews = self.training.copy()
        duplicate_ids = reviews.index[:12:2]
        reviews.loc[duplicate_ids, "text"] = reviews.loc[0, "text"]

        validation_ids = []
        for _, fitting, validation in tuning_partitions(reviews, EXPERIMENT_PLAN):
            self.assertEqual(validation["label"].value_counts().to_dict(), {0: 12, 1: 12})
            self.assertCountEqual(
                [*fitting["review_id"], *validation["review_id"]], reviews["review_id"]
            )
            validation_ids.extend(validation["review_id"])
        self.assertCountEqual(validation_ids, reviews["review_id"])

    def fitted_documents(self, runner):
        with recorded_vectorizer_fits() as fitted:
            runner(self.training, self.evaluation, SEED)
        return fitted

    def test_every_registered_model_fits_its_vectorizer_on_training_reviews_only(self):
        for name, runner in MODEL_RUNNERS.items():
            with self.subTest(model=name):
                try:
                    fitted = self.fitted_documents(runner)
                except NotImplementedError:
                    self.skipTest(f"{name} is not implemented yet")

                if name not in MODELS_WITHOUT_TEXT_FEATURES:
                    self.assertTrue(
                        fitted,
                        f"{name} fitted no scikit-learn vectorizer, so this check "
                        "cannot see its vocabulary. Build the features with "
                        "features.build_vectorizer, or add a dedicated leakage test.",
                    )
                for documents in fitted:
                    self.assertTrue(
                        set(documents) <= self.training_texts,
                        f"{name} fitted a vectorizer on reviews that are not training reviews",
                    )
                    self.assertFalse(
                        set(documents) & self.evaluation_texts,
                        f"{name} fitted a vectorizer on evaluation reviews",
                    )

    def test_the_text_reading_models_that_exist_are_really_being_checked(self):
        for name in ("logistic_regression", "mlp", "naive_bayes", "nearest_centroid"):
            with self.subTest(model=name):
                fitted = self.fitted_documents(MODEL_RUNNERS[name])
                self.assertEqual(len(fitted), 1)
                self.assertEqual(set(fitted[0]), self.training_texts)

    def test_the_check_catches_a_runner_that_fits_on_evaluation_reviews(self):
        def leaky_runner(training_data, evaluation_data, seed):
            vectorizer = build_vectorizer(REFERENCE_FEATURES)
            vectorizer.fit(list(training_data["text"]) + list(evaluation_data["text"]))
            return np.zeros(len(evaluation_data), dtype=int)

        fitted = self.fitted_documents(leaky_runner)
        self.assertTrue(any(set(d) & self.evaluation_texts for d in fitted))

    def test_the_check_also_sees_fit_transform_on_evaluation_reviews(self):
        def leaky_runner(training_data, evaluation_data, seed):
            build_vectorizer(REFERENCE_FEATURES).fit_transform(evaluation_data["text"])
            return np.zeros(len(evaluation_data), dtype=int)

        fitted = self.fitted_documents(leaky_runner)
        self.assertEqual(set(fitted[0]), self.evaluation_texts)


if __name__ == "__main__":
    unittest.main()
