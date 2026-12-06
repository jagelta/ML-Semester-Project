"""Checks that the review tables are what the experiments assume they are.

Each review needs text and a binary sentiment label. The checks also report
class balance and exact duplicate texts.
"""

import pandas as pd

LABELS = (0, 1)


def check_reviews(reviews: pd.DataFrame, name: str = "reviews") -> dict[str, object]:
    """Return a summary of a review table and raise ``ValueError`` if it is broken.

    Hard failures (the experiments cannot be trusted): a missing ``text`` or
    ``label`` column, missing values, empty text, labels other than 0 and 1, or a
    class with no reviews. Everything else is only reported.
    """
    missing_columns = {"text", "label"} - set(reviews.columns)
    if missing_columns:
        raise ValueError(f"{name}: missing columns {sorted(missing_columns)}")

    problems = []
    missing_values = int(reviews[["text", "label"]].isna().sum().sum())
    if missing_values:
        problems.append(f"{missing_values} missing values")

    if not missing_values:
        empty_text = int(reviews["text"].str.strip().eq("").sum())
        if empty_text:
            problems.append(f"{empty_text} empty reviews")
        unknown_labels = sorted(set(reviews["label"].unique()) - set(LABELS))
        if unknown_labels:
            problems.append(f"labels other than 0 and 1: {unknown_labels}")

    class_counts = {
        label: int((reviews["label"] == label).sum()) for label in LABELS
    }
    if not all(class_counts.values()):
        problems.append(f"a class has no reviews: {class_counts}")
    if problems:
        raise ValueError(f"{name}: " + "; ".join(problems))

    return {
        "name": name,
        "rows": len(reviews),
        "negative_reviews": class_counts[0],
        "positive_reviews": class_counts[1],
        "balanced": class_counts[0] == class_counts[1],
        "duplicate_texts_within": int(reviews["text"].duplicated().sum()),
    }


def exclude_review_overlaps(
    training_data: pd.DataFrame, evaluation_text: pd.Series
) -> pd.DataFrame:
    return training_data.loc[~training_data["text"].isin(evaluation_text)]


def overlap_with_training(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
) -> dict[str, int]:
    """Count evaluation reviews whose exact text also appears in the training set.

    A model can only memorize such a review, not generalize to it. On the public
    IMDb split a small number of reviews are repeated across train and test; this
    number lets a report say how many instead of guessing.
    """
    in_training = evaluation_data["text"].isin(set(training_data["text"]))
    return {
        "evaluation_reviews": len(evaluation_data),
        "also_in_training": int(in_training.sum()),
    }
