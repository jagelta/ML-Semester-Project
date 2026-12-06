"""Bootstrap evaluation reviews after averaging correctness across training seeds.

Paired comparisons resample the same reviews for both alternatives so their
shared variation cancels in the difference.
"""

from itertools import combinations
from typing import Sequence

import numpy as np
import pandas as pd

N_RESAMPLES = 2000
CONFIDENCE = 0.95
_CHUNK = 100  # resamples drawn at once, so memory stays small


def bootstrap_interval(
    values: np.ndarray,
    n_resamples: int = N_RESAMPLES,
    confidence: float = CONFIDENCE,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for start in range(0, n_resamples, _CHUNK):
        stop = min(start + _CHUNK, n_resamples)
        chosen = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[chosen].mean(axis=1)

    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def _correctness_per_review(
    predictions: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Per review and group, the share of seeds that predicted it correctly."""
    required = {"review_id", "seed", "true_label", "predicted_label", *group_columns}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions are missing columns {sorted(missing)}")
    if (
        "evaluation_set" in predictions.columns
        and predictions["evaluation_set"].nunique() > 1
    ):
        raise ValueError(
            "predictions mix evaluation sets; filter to one before measuring"
        )

    correct = (predictions["true_label"] == predictions["predicted_label"]).astype(
        float
    )
    frame = predictions[[*group_columns, "review_id", "seed"]].assign(correct=correct)
    return (
        frame.groupby([*group_columns, "review_id"], sort=True)
        .agg(correct=("correct", "mean"), seeds=("seed", "nunique"))
        .reset_index()
    )


def accuracy_intervals(
    predictions: pd.DataFrame,
    group_columns: Sequence[str] = ("model_name",),
    n_resamples: int = N_RESAMPLES,
    confidence: float = CONFIDENCE,
    seed: int = 0,
) -> pd.DataFrame:
    """Accuracy and its bootstrap interval for every group of predictions.

    ``group_columns`` says what one row of the answer is, for example
    ``["model_name"]`` or ``["model_name", "train_fraction"]``. Accuracy is the
    average over the training seeds; the interval is the evaluation-set sampling
    error only (the spread across seeds is reported by ``summarize``).
    """
    group_columns = list(group_columns)
    per_review = _correctness_per_review(predictions, group_columns)

    rows = []
    for key, group in per_review.groupby(group_columns, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        low, high = bootstrap_interval(
            group["correct"].to_numpy(), n_resamples, confidence, seed
        )
        rows.append(
            {
                **dict(zip(group_columns, key)),
                "accuracy": float(group["correct"].mean()),
                "ci_low": low,
                "ci_high": high,
                "reviews": len(group),
                "seeds": int(group["seeds"].max()),
            }
        )
    return pd.DataFrame(rows)


def paired_differences(
    predictions: pd.DataFrame,
    compare_column: str = "model_name",
    group_columns: Sequence[str] = (),
    n_resamples: int = N_RESAMPLES,
    confidence: float = CONFIDENCE,
    seed: int = 0,
) -> pd.DataFrame:
    """Accuracy difference, with an interval, for every pair of compared values.

    ``compare_column`` is what is being compared (``"model_name"`` for model
    against model, ``"features"`` for unigram against unigram+bigram) and
    ``group_columns`` is everything that must stay equal inside a comparison
    (for example ``["train_fraction"]``). Each row reports ``a - b`` for the
    two values, so a positive difference means ``a`` is more accurate.
    """
    group_columns = list(group_columns)
    per_review = _correctness_per_review(
        predictions, [*group_columns, compare_column]
    )

    rows = []
    if group_columns:
        groups = per_review.groupby(group_columns, sort=True)
    else:
        groups = [((), per_review)]
    for key, group in groups:
        key = key if isinstance(key, tuple) else (key,)
        condition = dict(zip(group_columns, key))
        wide = group.pivot(index="review_id", columns=compare_column, values="correct")
        for name_a, name_b in combinations(sorted(wide.columns, key=str), 2):
            both = wide[[name_a, name_b]].dropna()
            difference = (both[name_a] - both[name_b]).to_numpy()
            low, high = bootstrap_interval(difference, n_resamples, confidence, seed)
            rows.append(
                {
                    **condition,
                    "a": name_a,
                    "b": name_b,
                    "difference": float(difference.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "reviews": len(both),
                    "different": bool(low > 0 or high < 0),
                }
            )
    return pd.DataFrame(rows)
