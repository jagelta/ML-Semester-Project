import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ..features import (
    REFERENCE_FEATURES,
    FeatureConfig,
    build_vectorizer,
    fit_text_pipeline,
)

TRAINING_SETTINGS = {
    "n_estimators": 100,
    "max_features": "sqrt",
    "n_jobs": -1,
}
SELECTED_PARAMS = {"max_depth": 60, "min_samples_leaf": 2}


def build_classifier(
    seed: int, *, max_depth: int, min_samples_leaf: int
) -> RandomForestClassifier:
    return RandomForestClassifier(
        random_state=seed,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        **TRAINING_SETTINGS,
    )


def run_model(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
    *,
    params: dict[str, int] | None = None,
) -> np.ndarray:
    model_params = SELECTED_PARAMS if params is None else params
    pipeline = fit_text_pipeline(
        training_data,
        build_vectorizer(features),
        ("forest", build_classifier(seed, **model_params)),
    )
    return pipeline.predict(evaluation_data["text"])
