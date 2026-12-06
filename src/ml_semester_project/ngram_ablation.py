"""Compare unigram features with unigram-plus-bigram features.

The minimum document frequency, training data, and model settings match across
both arms.
"""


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
    REFERENCE_FEATURES,
    UNIGRAM_BIGRAM_FEATURES,
    FeatureConfig,
    build_vectorizer,
)

FEATURE_ARMS = (REFERENCE_FEATURES, UNIGRAM_BIGRAM_FEATURES)
CONDITION_COLUMNS = ["features", "min_document_frequency", "shared_feature_count"]


def run_ngram_ablation(
    training_data: pd.DataFrame,
    test_data: pd.DataFrame,
    plan: ExperimentPlan = EXPERIMENT_PLAN,
    arms: tuple[FeatureConfig, ...] = FEATURE_ARMS,
    evaluation_sets: tuple[str, ...] = EVALUATION_SETS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model with every feature arm, on validation and then on test."""
    training_data = exclude_review_overlaps(training_data, test_data["text"])
    result_rows = []
    prediction_frames = []
    for evaluation_set in evaluation_sets:
        training_reviews, evaluation_reviews, split_seed = training_and_evaluation_data(
            training_data, test_data, evaluation_set, plan
        )
        for features in arms:
            vectorizer = build_vectorizer(features)
            vectorizer.fit(training_reviews["text"])
            condition = {
                "features": features.name,
                "min_document_frequency": features.min_document_frequency,
                "shared_feature_count": len(vectorizer.vocabulary_),
            }
            rows, frames = run_text_condition(
                plan,
                training_reviews,
                evaluation_reviews,
                evaluation_set,
                split_seed,
                condition=condition,
                condition_column="features",
                condition_label=features.name,
                features=features,
            )
            result_rows.extend(rows)
            prediction_frames.extend(frames)

    return text_condition_tables(result_rows, prediction_frames, CONDITION_COLUMNS)


def summarize_ngram_ablation(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation per model and arm, plus the gain from bigrams.

    The gain is computed seed by seed (same seed, same data, only the features
    differ) and then averaged, so its standard deviation describes how stable the
    effect of adding bigrams is across runs.
    """
    group_columns = ["evaluation_set", "model_name", *CONDITION_COLUMNS]
    summary = summarize(results, group_columns, METRICS)
    if summary.empty:
        return summary
    seconds = (
        results.loc[results["status"].eq("completed")]
        .groupby(["evaluation_set", "model_name", "features"])["run_seconds"]
        .mean()
        .round(1)
        .rename("run_seconds_mean")
        .reset_index()
    )
    summary = summary.merge(
        seconds, on=["evaluation_set", "model_name", "features"], how="left"
    )

    completed = results.loc[results["status"].eq("completed")]
    per_seed = completed.pivot_table(
        index=["evaluation_set", "model_name", "seed"],
        columns="features",
        values=PRIMARY_METRIC,
    )
    arm_names = [REFERENCE_FEATURES.name, UNIGRAM_BIGRAM_FEATURES.name]
    if all(name in per_seed.columns for name in arm_names):
        gain = (per_seed[arm_names[1]] - per_seed[arm_names[0]]).dropna()
        gain_summary = (
            gain.groupby(["evaluation_set", "model_name"])
            .agg(["mean", "std"])
            .rename(
                columns={
                    "mean": f"{PRIMARY_METRIC}_gain_from_bigrams_mean",
                    "std": f"{PRIMARY_METRIC}_gain_from_bigrams_std",
                }
            )
            .reset_index()
        )
        gain_summary["features"] = arm_names[1]
        summary = summary.merge(
            gain_summary, on=["evaluation_set", "model_name", "features"], how="left"
        )
    return summary


def main() -> None:
    results, predictions = run_ngram_ablation(
        load_reviews("train"), load_reviews("test")
    )
    summary = summarize_ngram_ablation(results)
    paths = [
        save_table(results, "ngram-ablation-results.csv"),
        save_table(summary, "ngram-ablation-summary.csv"),
        save_table(predictions, "ngram-ablation-predictions.parquet"),
    ]
    skipped = results["status"].ne("completed").sum()
    print(f"\nFinished {len(results) - skipped} runs; skipped {skipped}.")
    for path in paths:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
