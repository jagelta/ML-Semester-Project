"""Nearest class centroid with sparse TF-IDF input.

Compute distances without materializing a dense review-by-feature matrix.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from ..features import (
    REFERENCE_FEATURES,
    FeatureConfig,
    build_vectorizer,
    fit_text_pipeline,
)


class SparseNearestCentroid(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.centroids_ = np.vstack(
            [
                np.asarray(X[y == label].mean(axis=0)).ravel()
                for label in self.classes_
            ]
        )
        self.squared_norms_ = (self.centroids_**2).sum(axis=1)
        return self

    def predict(self, X):
        # ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2. The first term is the same for
        # both centroids, so it cannot change which one is closer and is dropped.
        distances = self.squared_norms_[None, :] - 2.0 * np.asarray(
            X @ self.centroids_.T
        )
        return self.classes_[np.argmin(distances, axis=1)]


def fit_model(
    training_data: pd.DataFrame,
    features: FeatureConfig = REFERENCE_FEATURES,
) -> Pipeline:
    return fit_text_pipeline(
        training_data, build_vectorizer(features), ("centroid", SparseNearestCentroid())
    )


def run_model(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    seed: int,
    features: FeatureConfig = REFERENCE_FEATURES,
) -> np.ndarray:
    del seed  # deterministic: the same training reviews give the same centroids
    return fit_model(training_data, features).predict(evaluation_data["text"])
