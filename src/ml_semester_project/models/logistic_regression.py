"""L2-regularized logistic regression on TF-IDF features."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..features import (
    REFERENCE_FEATURES,
    FeatureConfig,
    Weighting,
    build_vectorizer,
    fit_text_pipeline,
)

WEIGHTING: Weighting = "tfidf"
TRAINING_SETTINGS: dict[str, Any] = {
    "solver": "lbfgs",
    "max_iter": 2000,
    "tol": 1e-4,
}

# Put the library default first so it wins validation ties.
TUNING_CONFIGURATIONS: tuple[dict[str, Any], ...] = tuple(
    {"C": value} for value in (1.0, 0.01, 0.03, 0.1, 0.3, 3.0, 10.0, 30.0, 100.0)
)

# Winner in output/logistic-regression-tuning-summary.csv.
SELECTED_PARAMS: dict[str, Any] = {"C": 10.0}


def build_classifier(params: Mapping[str, Any] | None = None) -> LogisticRegression:
    model_params = SELECTED_PARAMS if params is None else params
    return LogisticRegression(**TRAINING_SETTINGS, **model_params)


def fit_model(
    training_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    params: Mapping[str, Any] | None = None,
) -> Pipeline:
    del seed  # L-BFGS uses no random numbers
    return fit_text_pipeline(
        training_data,
        build_vectorizer(features, weighting=WEIGHTING),
        ("classifier", build_classifier(params)),
    )


def run_model(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    pipeline = fit_model(training_data, seed, features, params)
    return pipeline.predict(evaluation_data["text"])
