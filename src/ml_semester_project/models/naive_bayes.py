"""Classical model: multinomial Naive Bayes on word counts.

How a review is classified:

1. Count how often each vocabulary word occurs in it (same tokens and vocabulary
   rules as every other model, see ``features.py``, but raw counts, not TF-IDF).
2. For each class, ask how probable those words are, using word frequencies
   learned from the training reviews of that class.
3. Pick the class with the higher probability (times the share of training
   reviews in that class).

"Naive" refers to the assumption that words occur independently of each other
once the class is known. It is false for real text, but cheap and often useful.

``alpha`` is additive smoothing: it is added to every word count, so that a word
never seen in one class does not give that class a probability of zero.

There is no randomness, so the seed does not change the model. The vectorizer and
the classifier are one pipeline fit on the training reviews only.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ..features import REFERENCE_FEATURES, FeatureConfig, build_vectorizer

# Settings that are the same in every run. They are not tuned. fit_prior learns
# the class shares from the training reviews.
TRAINING_SETTINGS: dict[str, Any] = {"fit_prior": True}

# Tuning budget: nine configurations, the same number as the MLP. Smoothing is the
# one hyperparameter, so all nine go to it, about a factor of three apart. The
# classic value 1 (Laplace smoothing) comes first, so a tie goes to it.
TUNING_CONFIGURATIONS: tuple[dict[str, Any], ...] = tuple(
    {"alpha": value} for value in (1.0, 0.01, 0.03, 0.1, 0.3, 3.0, 10.0, 30.0, 100.0)
)

# The configuration with the best mean validation accuracy in
# output/naive-bayes-tuning-summary.csv. Re-run
# `python -m ml_semester_project.classical_tuning` to reproduce it.
SELECTED_PARAMS: dict[str, Any] = {"alpha": 1.0}


def fit_model(
    training_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Fit the vectorizer and the classifier on the training reviews."""
    del seed  # counting words is deterministic
    model_params = SELECTED_PARAMS if params is None else params
    pipeline = Pipeline(
        [
            ("features", build_vectorizer(features, weighting="count")),
            ("classifier", MultinomialNB(**TRAINING_SETTINGS, **model_params)),
        ]
    )
    pipeline.fit(training_data["text"], training_data["label"].to_numpy())
    return pipeline


def run_model(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    pipeline = fit_model(training_data, seed, features, params)
    return pipeline.predict(evaluation_data["text"])
