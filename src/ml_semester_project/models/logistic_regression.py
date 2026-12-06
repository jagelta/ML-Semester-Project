"""Classical model: L2-regularized logistic regression on the shared TF-IDF features.

How a review is classified:

1. Turn it into the shared TF-IDF vector (see ``features.py``): one number per
   word in the vocabulary.
2. Multiply each number by a learned weight, add them up, and add an intercept.
3. A positive sum means "positive review", a negative sum "negative review".

Training chooses the weights that give the training labels a high probability
(log loss), plus a penalty on large weights (L2). ``C`` sets how strong that
penalty is: **smaller C means a stronger penalty**, so a simpler model.

The solver (L-BFGS) uses no random numbers, so the model ignores the seed. The
harness still uses the seed to order (and, below 100% of the data, to choose) the
training reviews, so results can differ very slightly between seeds. The
vectorizer and the classifier are one pipeline fit on the training reviews only,
so nothing about the evaluation reviews can reach the model.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..features import REFERENCE_FEATURES, FeatureConfig, build_vectorizer

# Settings that are the same in every run. They are not tuned. max_iter is a
# generous ceiling: the optimizer stops as soon as it has converged.
TRAINING_SETTINGS: dict[str, Any] = {
    "solver": "lbfgs",
    "max_iter": 2000,
    "tol": 1e-4,
}

# Tuning budget: nine configurations, the same number as the MLP. Logistic
# regression has one hyperparameter that matters here, C, so all nine go to it,
# about a factor of three apart. The library default comes first, so a tie goes
# to it.
TUNING_CONFIGURATIONS: tuple[dict[str, Any], ...] = tuple(
    {"C": value} for value in (1.0, 0.01, 0.03, 0.1, 0.3, 3.0, 10.0, 30.0, 100.0)
)

# The configuration with the best mean validation accuracy in
# output/logistic-regression-tuning-summary.csv. Re-run
# `python -m ml_semester_project.classical_tuning` to reproduce it.
SELECTED_PARAMS: dict[str, Any] = {"C": 10.0}


def fit_model(
    training_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Fit the vectorizer and the classifier on the training reviews."""
    del seed  # L-BFGS uses no random numbers
    model_params = SELECTED_PARAMS if params is None else params
    pipeline = Pipeline(
        [
            ("features", build_vectorizer(features, weighting="tfidf")),
            ("classifier", LogisticRegression(**TRAINING_SETTINGS, **model_params)),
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
