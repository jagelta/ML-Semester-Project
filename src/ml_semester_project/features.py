"""Tokenization and vectorizers shared by the text models.

Keep stop words because cues such as "not" and "no" carry sentiment. Fit the
vocabulary and IDF weights on training reviews.
"""

from dataclasses import dataclass
import re
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline

WORD_PATTERN = r"\b\w\w+\b"
TOKEN_PATTERN = r"(?u)" + WORD_PATTERN
HTML_LINE_BREAK_PATTERN = r"<br\s*/?>"
WORD_RE = re.compile(WORD_PATTERN)
HTML_LINE_BREAK_RE = re.compile(HTML_LINE_BREAK_PATTERN, flags=re.IGNORECASE)

Weighting = Literal["tfidf", "count"]


@dataclass(frozen=True)
class FeatureConfig:
    """Feature settings that an experiment is allowed to change.

    ``ngram_range`` (1, 1) uses single words; (1, 2) adds pairs of adjacent words.
    ``min_document_frequency`` is the number of training reviews an n-gram must
    appear in. Five keeps the unigram+bigram vocabulary small enough to train an
    MLP on a laptop CPU in about two minutes.
    """

    ngram_range: tuple[int, int] = (1, 1)
    min_document_frequency: int = 5

    @property
    def name(self) -> str:
        names = {(1, 1): "unigram", (1, 2): "unigram+bigram"}
        return names.get(self.ngram_range, f"ngram{self.ngram_range}")


REFERENCE_FEATURES = FeatureConfig()
UNIGRAM_BIGRAM_FEATURES = FeatureConfig(ngram_range=(1, 2))


def normalize_text(text: str) -> str:
    """Lowercase a review and replace HTML line breaks with spaces."""
    return HTML_LINE_BREAK_RE.sub(" ", text).lower()


def build_vectorizer(
    features: FeatureConfig = REFERENCE_FEATURES,
    weighting: Weighting = "tfidf",
) -> CountVectorizer:
    """Return an unfitted vectorizer that follows the shared feature rules.

    ``weighting="tfidf"`` gives L2-normalized TF-IDF with sublinear term frequency
    (1 + log tf), so a word repeated twenty times in a long review does not count
    twenty times. ``weighting="count"`` gives raw counts, the classic input for
    multinomial Naive Bayes. Tokens, n-grams, and vocabulary are the same in both.
    """
    shared_settings = {
        "preprocessor": normalize_text,
        "token_pattern": TOKEN_PATTERN,
        "ngram_range": features.ngram_range,
        "min_df": features.min_document_frequency,
    }
    if weighting == "tfidf":
        return TfidfVectorizer(
            sublinear_tf=True,
            dtype=np.float32,
            **shared_settings,
        )
    if weighting == "count":
        return CountVectorizer(**shared_settings)
    raise ValueError(f"Unknown weighting: {weighting}")


def fit_text_pipeline(
    training_data: pd.DataFrame,
    vectorizer: CountVectorizer,
    model_step: tuple[str, BaseEstimator],
) -> Pipeline:
    pipeline = Pipeline([("features", vectorizer), model_step])
    return pipeline.fit(training_data["text"], training_data["label"].to_numpy())
