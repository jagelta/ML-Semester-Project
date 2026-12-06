"""Multinomial Naive Bayes on raw word counts."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ..features import (
    REFERENCE_FEATURES,
    FeatureConfig,
    Weighting,
    build_vectorizer,
    fit_text_pipeline,
)

WEIGHTING: Weighting = "count"
TRAINING_SETTINGS: dict[str, Any] = {"fit_prior": True}

# Put Laplace smoothing first so it wins validation ties.
TUNING_CONFIGURATIONS: tuple[dict[str, Any], ...] = tuple(
    {"alpha": value} for value in (1.0, 0.01, 0.03, 0.1, 0.3, 3.0, 10.0, 30.0, 100.0)
)

# Winner in output/naive-bayes-tuning-summary.csv.
SELECTED_PARAMS: dict[str, Any] = {"alpha": 1.0}


def build_classifier(params: Mapping[str, Any] | None = None) -> MultinomialNB:
    model_params = SELECTED_PARAMS if params is None else params
    return MultinomialNB(**TRAINING_SETTINGS, **model_params)


def fit_model(
    training_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    params: Mapping[str, Any] | None = None,
) -> Pipeline:
    del seed  # counting words is deterministic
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
