"""Retrain and score models after removing infrequent words from both splits.

Learn document frequencies on the training split. At level 1, use the original
reviews as the reference, including words that appear only in evaluation.
Comparison fields are blank for groups without a reference.
"""

from collections import Counter
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from itertools import combinations
import re

import pandas as pd

from .data_checks import exclude_review_overlaps
from .experiment_runner import EXPERIMENT_PLAN, ExperimentPlan
from .experiment_support import (
    EVALUATION_SETS,
    METRICS,
    PRIMARY_METRIC,
    load_reviews,
    run_text_condition,
    save_table,
    summarize,
    text_condition_tables,
    training_and_evaluation_data,
)
from .features import (
    HTML_LINE_BREAK_PATTERN,
    REFERENCE_FEATURES,
    WORD_PATTERN,
    WORD_RE,
    normalize_text,
)

MIN_DOCUMENT_FREQUENCY_LEVELS = (1, 10, 30, 100, 300, 1000, 3000)
REFERENCE_LEVEL = 1

# Match line breaks first to keep "br" out of the word counts.
_BREAK_OR_WORD = re.compile(
    f"(?P<line_break>{HTML_LINE_BREAK_PATTERN})|{WORD_PATTERN}",
    flags=re.IGNORECASE,
)
CONDITION_COLUMNS = [
    "min_document_frequency",
    "kept_vocabulary_size",
    "shared_feature_count",
    "training_words_removed_share",
    "evaluation_words_removed_share",
]


def word_document_frequencies(texts: Iterable[str]) -> Counter[str]:
    """Count, for every word, the number of reviews that contain it.

    Words are found the same way the shared vectorizer finds them: lowercase
    text, HTML line breaks dropped, runs of two or more word characters.
    """
    frequencies: Counter[str] = Counter()
    for text in texts:
        frequencies.update(set(WORD_RE.findall(normalize_text(text))))
    return frequencies


def remove_words(
    texts: pd.Series,
    kept_words: AbstractSet[str],
) -> tuple[pd.Series, float]:
    """Delete every word that is not in ``kept_words``.

    The rest of each review (kept words, punctuation, spacing) is left untouched.
    Returns the new texts and the share of word occurrences that were deleted.
    """
    total_words = removed_words = 0

    def keep_or_delete(match: re.Match[str]) -> str:
        nonlocal total_words, removed_words
        word = match.group(0)
        if match.group("line_break") is not None:
            return word
        total_words += 1
        if word.lower() in kept_words:
            return word
        removed_words += 1
        return ""

    stressed = pd.Series(
        [_BREAK_OR_WORD.sub(keep_or_delete, text) for text in texts],
        index=texts.index,
        name=texts.name,
    )
    return stressed, removed_words / max(total_words, 1)


def apply_rare_word_removal(
    training_data: pd.DataFrame,
    evaluation_data: pd.DataFrame,
    frequencies: Counter[str],
    min_document_frequency: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Remove rare words from both partitions and describe what was removed.

    ``frequencies`` must come from ``training_data`` so that the evaluation
    reviews never influence which words count as rare.
    """
    kept_words = {
        word
        for word, frequency in frequencies.items()
        if frequency >= min_document_frequency
    }
    if min_document_frequency <= REFERENCE_LEVEL:
        stressed_training, stressed_evaluation = training_data, evaluation_data
        training_removed = evaluation_removed = 0.0
    else:
        training_text, training_removed = remove_words(
            training_data["text"], kept_words
        )
        evaluation_text, evaluation_removed = remove_words(
            evaluation_data["text"], kept_words
        )
        stressed_training = training_data.assign(text=training_text)
        stressed_evaluation = evaluation_data.assign(text=evaluation_text)

    shared_threshold = max(
        min_document_frequency, REFERENCE_FEATURES.min_document_frequency
    )
    shared_feature_count = sum(
        frequency >= shared_threshold for frequency in frequencies.values()
    )
    condition = {
        "min_document_frequency": min_document_frequency,
        "kept_vocabulary_size": len(kept_words),
        "shared_feature_count": shared_feature_count,
        "training_words_removed_share": training_removed,
        "evaluation_words_removed_share": evaluation_removed,
    }
    return stressed_training, stressed_evaluation, condition


def run_vocabulary_stress(
    training_data: pd.DataFrame,
    test_data: pd.DataFrame,
    plan: ExperimentPlan = EXPERIMENT_PLAN,
    levels: tuple[int, ...] = MIN_DOCUMENT_FREQUENCY_LEVELS,
    evaluation_sets: tuple[str, ...] = EVALUATION_SETS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model at every severity level, on validation and then on test."""
    training_data = exclude_review_overlaps(training_data, test_data["text"])
    result_rows = []
    prediction_frames = []
    for evaluation_set in evaluation_sets:
        training_reviews, evaluation_reviews, split_seed = training_and_evaluation_data(
            training_data, test_data, evaluation_set, plan
        )
        frequencies = word_document_frequencies(training_reviews["text"])
        for level in levels:
            stressed_training, stressed_evaluation, condition = apply_rare_word_removal(
                training_reviews, evaluation_reviews, frequencies, level
            )
            rows, frames = run_text_condition(
                plan,
                stressed_training,
                stressed_evaluation,
                evaluation_set,
                split_seed,
                condition=condition,
                condition_column="min_document_frequency",
                condition_label=f"min document frequency {level}",
            )
            result_rows.extend(rows)
            prediction_frames.extend(frames)

    return text_condition_tables(result_rows, prediction_frames, CONDITION_COLUMNS)


def prediction_change_rates(predictions: pd.DataFrame) -> pd.DataFrame:
    """Share of reviews whose predicted label differs from the reference run.

    Compare reviews shared with the reference for the same model, seed, and split.
    Leave the rate missing when there are no paired predictions.
    """
    run_keys = ["evaluation_set", "model_name", "seed"]
    reference = predictions.loc[
        predictions["min_document_frequency"].eq(REFERENCE_LEVEL),
        [*run_keys, "review_id", "predicted_label"],
    ].rename(columns={"predicted_label": "reference_label"})
    merged = predictions.merge(reference, on=[*run_keys, "review_id"], how="left")
    matched = merged["reference_label"].notna() & merged["predicted_label"].notna()
    merged["prediction_changed"] = (
        merged["predicted_label"]
        .ne(merged["reference_label"])
        .astype(float)
        .where(matched)
    )
    return (
        merged.groupby([*run_keys, "min_document_frequency"], sort=False)[
            "prediction_changed"
        ]
        .mean()
        .rename("prediction_change_rate")
        .reset_index()
    )


def seed_disagreement_rates(predictions: pd.DataFrame) -> pd.DataFrame:
    """Share of reviews on which two reference runs with different seeds disagree.

    This is the yardstick for the prediction change rate: a stochastic model
    already changes some predictions when only its seed changes, so a stress level
    is destabilizing only to the extent that it changes more predictions than that.
    Average over seed pairs that have shared reviews. A single reference seed
    has zero disagreement by convention.
    """
    reference = predictions.loc[
        predictions["min_document_frequency"].eq(REFERENCE_LEVEL)
    ]
    rows = []
    for (evaluation_set, model_name), runs in reference.groupby(
        ["evaluation_set", "model_name"], sort=False
    ):
        by_seed = runs.pivot(
            index="review_id", columns="seed", values="predicted_label"
        )
        pair_rates = []
        for first, second in combinations(by_seed.columns, 2):
            paired = by_seed[[first, second]].dropna()
            if not paired.empty:
                pair_rates.append(paired[first].ne(paired[second]).mean())

        disagreement_rate = 0.0 if len(by_seed.columns) == 1 else float("nan")
        if pair_rates:
            disagreement_rate = sum(pair_rates) / len(pair_rates)
        rows.append(
            {
                "evaluation_set": evaluation_set,
                "model_name": model_name,
                "reference_seed_disagreement_rate": disagreement_rate,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["evaluation_set", "model_name", "reference_seed_disagreement_rate"],
    )


def summarize_vocabulary_stress(
    results: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Mean and standard deviation per model and level, plus change from reference."""
    group_columns = ["evaluation_set", "model_name", *CONDITION_COLUMNS]
    summary = summarize(results, group_columns, METRICS)
    if summary.empty or predictions.empty:
        return summary

    model_keys = ["evaluation_set", "model_name"]
    reference = summary.loc[
        summary["min_document_frequency"].eq(REFERENCE_LEVEL),
        [*model_keys, f"{PRIMARY_METRIC}_mean"],
    ].rename(columns={f"{PRIMARY_METRIC}_mean": "reference_mean"})
    summary = summary.merge(reference, on=model_keys, how="left")
    summary[f"{PRIMARY_METRIC}_change_from_reference"] = (
        summary[f"{PRIMARY_METRIC}_mean"] - summary["reference_mean"]
    )
    summary = summary.drop(columns="reference_mean")

    changes = prediction_change_rates(predictions)
    change_summary = (
        changes.groupby([*model_keys, "min_document_frequency"], sort=False)[
            "prediction_change_rate"
        ]
        .agg(prediction_change_rate_mean="mean", prediction_change_rate_std="std")
        .reset_index()
    )
    summary = summary.merge(
        change_summary, on=[*model_keys, "min_document_frequency"], how="left"
    )
    return summary.merge(
        seed_disagreement_rates(predictions), on=model_keys, how="left"
    )


def main() -> None:
    results, predictions = run_vocabulary_stress(
        load_reviews("train"), load_reviews("test")
    )
    summary = summarize_vocabulary_stress(results, predictions)
    paths = [
        save_table(results, "vocabulary-stress-results.csv"),
        save_table(summary, "vocabulary-stress-summary.csv"),
        save_table(predictions, "vocabulary-stress-predictions.parquet"),
    ]
    skipped = results["status"].ne("completed").sum()
    print(f"\nFinished {len(results) - skipped} runs; skipped {skipped}.")
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
