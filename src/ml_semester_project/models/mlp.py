"""Multilayer perceptron on TF-IDF features."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from ..features import (
    REFERENCE_FEATURES,
    FeatureConfig,
    build_vectorizer,
    fit_text_pipeline,
)

# Early stopping reserves a separate holdout from the training reviews.
TRAINING_SETTINGS: dict[str, Any] = {
    "activation": "relu",
    "solver": "adam",
    "batch_size": "auto",  # min(200, number of training reviews)
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 3,
    "max_iter": 50,
    "tol": 1e-4,
}

# Each tuning candidate changes one setting from this starting point.
BASE_PARAMS: dict[str, Any] = {
    "hidden_layer_sizes": (64,),
    "learning_rate_init": 1e-3,
    "alpha": 1e-4,
}
TUNING_CONFIGURATIONS: tuple[dict[str, Any], ...] = (
    BASE_PARAMS,
    {**BASE_PARAMS, "hidden_layer_sizes": (64, 64)},
    {**BASE_PARAMS, "hidden_layer_sizes": (64, 64, 64)},
    {**BASE_PARAMS, "hidden_layer_sizes": (32,)},
    {**BASE_PARAMS, "hidden_layer_sizes": (128,)},
    {**BASE_PARAMS, "learning_rate_init": 3e-4},
    {**BASE_PARAMS, "learning_rate_init": 3e-3},
    {**BASE_PARAMS, "alpha": 1e-2},
    {**BASE_PARAMS, "alpha": 1.0},
)

# Winner in output/mlp-tuning-summary.csv.
SELECTED_PARAMS: dict[str, Any] = {
    "hidden_layer_sizes": (32,),
    "learning_rate_init": 1e-3,
    "alpha": 1e-4,
}


def build_classifier(seed: int, params: Mapping[str, Any] | None = None) -> MLPClassifier:
    model_params = SELECTED_PARAMS if params is None else params
    return MLPClassifier(**TRAINING_SETTINGS, **model_params, random_state=seed)


def fit_model(
    training_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    params: Mapping[str, Any] | None = None,
) -> Pipeline:
    return fit_text_pipeline(
        training_data,
        build_vectorizer(features),
        ("mlp", build_classifier(seed, params)),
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
