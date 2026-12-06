"""Compare error rates across quartiles of negation, rarity, and mixed polarity.

Frequency and polarity are learned from the training split. The prediction files
supply both the reference condition and the unigram-plus-bigram comparison.
"""

from collections import Counter
import math
import re

import numpy as np
import pandas as pd

from .data_checks import LABELS, exclude_review_overlaps
from .experiment_runner import EXPERIMENT_PLAN, ExperimentPlan
from .experiment_support import (
    EVALUATION_SETS,
    OUTPUT_DIR,
    load_reviews,
    save_table,
    training_and_evaluation_data,
)
from .features import (
    HTML_LINE_BREAK_RE,
    REFERENCE_FEATURES,
    UNIGRAM_BIGRAM_FEATURES,
    WORD_RE,
    normalize_text,
)
from .vocabulary_stress import REFERENCE_LEVEL, word_document_frequencies

NEGATION_CUES = (
    "not",
    "no",
    "never",
    "none",
    "nothing",
    "nobody",
    "nowhere",
    "neither",
    "nor",
    "cannot",
    "without",
    "hardly",
    "barely",
    "scarcely",
)
POLARITY_MIN_DOCUMENT_FREQUENCY = 100
POLARITY_LEXICON_SIZE = 300

CATEGORIES = {
    "negation": "negation_rate",
    "rare_words": "rare_word_share",
    "mixed_polarity": "mixed_polarity_share",
}
GROUP_LABELS = ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
REFERENCE_CONDITION = "reference"
BIGRAM_CONDITION = UNIGRAM_BIGRAM_FEATURES.name
BASELINE_MODEL = "control"

EXAMPLES_PER_CATEGORY = 5
EXAMPLE_WORD_RANGE = (40, 150)

_NEGATION = re.compile(r"\b(?:" + "|".join(NEGATION_CUES) + r")\b|\b\w+n['’]t\b")


def _polarity_counts(training_data: pd.DataFrame) -> dict[int, tuple[Counter[str], int]]:
    counts = {}
    for label in LABELS:
        texts = training_data.loc[training_data["label"].eq(label), "text"]
        counts[label] = (word_document_frequencies(texts), len(texts))
    return counts


def build_polarity_lexicon(
    training_data: pd.DataFrame,
    size: int | None = None,
    min_document_frequency: int | None = None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Words most typical of positive and of negative training reviews.

    Rank words by the log ratio of positive to negative document frequencies
    after add-one smoothing and normalization by class size.
    """
    return _polarity_lexicon(
        _polarity_counts(training_data), size, min_document_frequency
    )


def _polarity_lexicon(
    counts: dict[int, tuple[Counter[str], int]],
    size: int | None = None,
    min_document_frequency: int | None = None,
) -> tuple[frozenset[str], frozenset[str]]:
    if size is None:
        size = POLARITY_LEXICON_SIZE
    if min_document_frequency is None:
        min_document_frequency = POLARITY_MIN_DOCUMENT_FREQUENCY
    positive_frequency, positive_rows = counts[1]
    negative_frequency, negative_rows = counts[0]

    scores = {}
    for word in positive_frequency.keys() | negative_frequency.keys():
        in_positive = positive_frequency.get(word, 0)
        in_negative = negative_frequency.get(word, 0)
        if in_positive + in_negative < min_document_frequency:
            continue
        scores[word] = math.log((in_positive + 1) / (positive_rows + 2)) - math.log(
            (in_negative + 1) / (negative_rows + 2)
        )
    ranked = sorted(scores, key=lambda word: (scores[word], word))
    size = min(size, len(ranked) // 2)
    return frozenset(ranked[len(ranked) - size :]), frozenset(ranked[:size])


def describe_reviews(
    evaluation_data: pd.DataFrame,
    training_data: pd.DataFrame,
) -> pd.DataFrame:
    """Measure the three properties for every evaluation review.

    The training reviews are used only to decide which words are rare and which
    words signal each class; the evaluation labels are never used.
    """
    counts = _polarity_counts(training_data)
    negative_frequency, _ = counts[0]
    positive_frequency, _ = counts[1]
    frequencies = negative_frequency + positive_frequency
    other_reviews = training_data.loc[~training_data["label"].isin(LABELS), "text"]
    frequencies.update(word_document_frequencies(other_reviews))
    positive_words, negative_words = _polarity_lexicon(counts)
    rare_threshold = REFERENCE_FEATURES.min_document_frequency

    rows = []
    for review_id, text in zip(evaluation_data["review_id"], evaluation_data["text"]):
        normalized = normalize_text(text)
        words = WORD_RE.findall(normalized)
        word_count = len(words)
        denominator = max(word_count, 1)
        negations = _NEGATION.findall(normalized)
        rare = [word for word in words if frequencies.get(word, 0) < rare_threshold]
        positive = [word for word in words if word in positive_words]
        negative = [word for word in words if word in negative_words]
        polarity_words = len(positive) + len(negative)
        rows.append(
            {
                "review_id": review_id,
                "word_count": word_count,
                "negation_cues": len(negations),
                "negation_rate": 100 * len(negations) / denominator,
                "rare_word_share": len(rare) / denominator,
                "positive_cue_words": len(positive),
                "negative_cue_words": len(negative),
                "mixed_polarity_share": (
                    min(len(positive), len(negative)) / polarity_words
                    if polarity_words
                    else np.nan
                ),
                "negation_examples": ", ".join(_most_common(negations)),
                "rare_word_examples": ", ".join(_most_common(rare)),
                "positive_cue_examples": ", ".join(_most_common(positive)),
                "negative_cue_examples": ", ".join(_most_common(negative)),
            }
        )
    described = pd.DataFrame(rows)
    for category, measure in CATEGORIES.items():
        described[f"{category}_group"] = quartile_groups(described[measure])
    return described


def _most_common(words: list[str], limit: int = 8) -> list[str]:
    return [word for word, _ in Counter(words).most_common(limit)]


def quartile_groups(values: pd.Series, seed: int = 0) -> pd.Series:
    """Four groups of equal size, from the lowest values to the highest.

    Ranks are used instead of raw values so that ties cannot produce groups of
    different sizes. Tied reviews are ordered at random with a fixed seed, never
    by their position in the file: the data files are sorted by label, so file
    order would push negative reviews into the lower group. Reviews without a
    value (no polarity words) get no group.
    """
    shuffled = values.sample(frac=1.0, random_state=seed)
    ranks = shuffled.rank(method="first").reindex(values.index)
    if ranks.notna().sum() < len(GROUP_LABELS):
        return pd.Series(np.nan, index=values.index, dtype="object")
    return pd.qcut(ranks, len(GROUP_LABELS), labels=GROUP_LABELS).astype("object")


def collect_predictions(
    stress_predictions: pd.DataFrame,
    ablation_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Predictions of the reference condition and of the unigram+bigram arm.

    The reference predictions come from the unstressed level of the vocabulary
    stress test, which includes every implemented model.
    """
    columns = [
        "evaluation_set",
        "condition",
        "model_name",
        "seed",
        "review_id",
        "true_label",
        "predicted_label",
    ]
    reference = stress_predictions.loc[
        stress_predictions["min_document_frequency"].eq(REFERENCE_LEVEL)
    ].assign(condition=REFERENCE_CONDITION)
    frames = [reference[columns]]
    if not ablation_predictions.empty:
        bigram = ablation_predictions.loc[
            ablation_predictions["features"].eq(BIGRAM_CONDITION)
        ].assign(condition=BIGRAM_CONDITION)
        frames.append(bigram[columns])
    predictions = pd.concat(frames, ignore_index=True)
    predictions["error"] = predictions["predicted_label"].ne(predictions["true_label"])
    return predictions


def error_rates_by_group(
    predictions: pd.DataFrame,
    described: pd.DataFrame,
) -> pd.DataFrame:
    """Error rate of every model in every group, as mean and std over seeds."""
    run_keys = ["evaluation_set", "condition", "model_name"]
    merged = predictions.merge(described, on="review_id", how="left")
    merged["positive"] = merged["true_label"].eq(1)
    tables = []
    group_keys = [*run_keys, "group"]
    for category, measure in [("all", None), *CATEGORIES.items()]:
        if measure is None:
            frame = merged.assign(group="All reviews")
        else:
            column = f"{category}_group"
            frame = merged.dropna(subset=[column]).rename(columns={column: "group"})
        per_seed = (
            frame.groupby([*group_keys, "seed"], sort=False)["error"]
            .mean()
            .reset_index()
        )
        table = (
            per_seed.groupby(group_keys, sort=False)["error"]
            .agg(runs="size", error_rate_mean="mean", error_rate_std="std")
            .reset_index()
        )
        per_review = frame.groupby([*group_keys, "review_id"], sort=False).agg(
            distinct_predictions=("predicted_label", "nunique"),
            positive=("positive", "first"),
            measure=(measure, "first") if measure else ("error", "size"),
        )
        per_review["unstable"] = per_review["distinct_predictions"].gt(1)
        group_facts = per_review.groupby(level=group_keys, sort=False).agg(
            reviews=("unstable", "size"),
            positive_share=("positive", "mean"),
            seed_disagreement_rate=("unstable", "mean"),
            measure_min=("measure", "min"),
            measure_max=("measure", "max"),
        )
        table = table.merge(group_facts.reset_index(), on=group_keys)
        if measure is None:
            table[["measure_min", "measure_max"]] = np.nan
        table.insert(3, "category", category)
        table.insert(4, "measure", measure or "")
        tables.append(table)

    result = pd.concat(tables, ignore_index=True)
    reference = result.loc[
        result["condition"].eq(REFERENCE_CONDITION),
        ["evaluation_set", "model_name", "category", "group", "error_rate_mean"],
    ].rename(columns={"error_rate_mean": "reference_error_rate"})
    result = result.merge(
        reference, on=["evaluation_set", "model_name", "category", "group"], how="left"
    )
    result["error_rate_change_from_reference"] = (
        result["error_rate_mean"] - result["reference_error_rate"]
    )
    result = result.drop(columns="reference_error_rate")
    group_order = {label: position for position, label in enumerate(GROUP_LABELS)}
    result["group_order"] = result["group"].map(group_order).fillna(-1)
    result = result.sort_values(
        ["evaluation_set", "condition", "model_name", "category", "group_order"],
        kind="stable",
    ).drop(columns="group_order")
    column_order = [
        "evaluation_set",
        "condition",
        "model_name",
        "category",
        "measure",
        "group",
        "reviews",
        "measure_min",
        "measure_max",
        "positive_share",
        "runs",
        "error_rate_mean",
        "error_rate_std",
        "error_rate_change_from_reference",
        "seed_disagreement_rate",
    ]
    return result[column_order].reset_index(drop=True)


def representative_errors(
    predictions: pd.DataFrame,
    described: pd.DataFrame,
    evaluation_data: pd.DataFrame,
) -> pd.DataFrame:
    """Short reviews that a model gets wrong with every seed, per category.

    For each model and category: take the reviews in the highest group (Q4) that
    all reference runs misclassify, keep those of readable length, and list the
    ones with the highest value of the category measure, alternating between
    negative and positive reviews so that both kinds of mistake are shown.
    """
    wrong_runs = (
        predictions.groupby(["condition", "model_name", "review_id"])["error"]
        .agg(wrong_runs="sum", runs="size")
        .reset_index()
    )
    reference = wrong_runs.loc[wrong_runs["condition"].eq(REFERENCE_CONDITION)]
    bigram = wrong_runs.loc[
        wrong_runs["condition"].eq(BIGRAM_CONDITION),
        ["model_name", "review_id", "wrong_runs"],
    ].rename(columns={"wrong_runs": "wrong_runs_with_bigrams"})
    always_wrong = reference.loc[reference["wrong_runs"].eq(reference["runs"])]
    always_wrong = always_wrong.loc[always_wrong["model_name"].ne(BASELINE_MODEL)]
    candidates = (
        always_wrong.merge(bigram, on=["model_name", "review_id"], how="left")
        .merge(described, on="review_id")
        .merge(
            evaluation_data[["review_id", "label", "text"]].rename(
                columns={"label": "true_label"}
            ),
            on="review_id",
        )
    )
    shortest, longest = EXAMPLE_WORD_RANGE
    candidates = candidates.loc[candidates["word_count"].between(shortest, longest)]
    # The data contain a few repeated reviews; show each text once per model.
    candidates = candidates.sort_values("review_id").drop_duplicates(
        ["model_name", "text"]
    )

    examples = []
    for category, measure in CATEGORIES.items():
        top_group = candidates.loc[
            candidates[f"{category}_group"].eq(GROUP_LABELS[-1])
        ].sort_values([measure, "review_id"], ascending=[False, True])
        rank_within_label = top_group.groupby(["model_name", "true_label"]).cumcount()
        chosen = (
            top_group.assign(rank_within_label=rank_within_label)
            .sort_values(["rank_within_label", "true_label"], kind="stable")
            .groupby("model_name", sort=False)
            .head(EXAMPLES_PER_CATEGORY)
            .assign(category=category, measure=measure)
        )
        chosen["measure_value"] = chosen[measure]
        examples.append(chosen)
    if not examples:
        return pd.DataFrame()
    table = pd.concat(examples, ignore_index=True)
    table["predicted_label"] = 1 - table["true_label"]
    table["text"] = [
        " ".join(HTML_LINE_BREAK_RE.sub(" ", text).split()) for text in table["text"]
    ]
    return table[
        [
            "model_name",
            "category",
            "measure",
            "measure_value",
            "review_id",
            "true_label",
            "predicted_label",
            "runs",
            "wrong_runs",
            "wrong_runs_with_bigrams",
            "word_count",
            "negation_examples",
            "rare_word_examples",
            "positive_cue_examples",
            "negative_cue_examples",
            "text",
        ]
    ].sort_values(
        ["model_name", "category", "measure_value"], ascending=[True, True, False]
    )


def run_error_analysis(
    training_data: pd.DataFrame,
    test_data: pd.DataFrame,
    stress_predictions: pd.DataFrame,
    ablation_predictions: pd.DataFrame,
    plan: ExperimentPlan = EXPERIMENT_PLAN,
    evaluation_sets: tuple[str, ...] = EVALUATION_SETS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Error rates by group and representative errors for each evaluation set."""
    all_predictions = collect_predictions(stress_predictions, ablation_predictions)
    filtering = {
        applied
        for frame in (stress_predictions, ablation_predictions)
        if not frame.empty
        for applied in frame.get("test_overlaps_filtered", pd.Series([False])).unique()
    }
    if len(filtering) > 1:
        raise ValueError(
            "The prediction files use different training filters. "
            "Use predictions from the same experiment protocol."
        )
    if True in filtering:
        training_data = exclude_review_overlaps(training_data, test_data["text"])
    group_tables = []
    example_tables = []
    for evaluation_set in evaluation_sets:
        predictions = all_predictions.loc[
            all_predictions["evaluation_set"].eq(evaluation_set)
        ]
        if predictions.empty:
            continue
        training_reviews, evaluation_reviews, _ = training_and_evaluation_data(
            training_data, test_data, evaluation_set, plan,
            exclude_validation_overlaps=True in filtering,
        )
        described = describe_reviews(evaluation_reviews, training_reviews)
        group_tables.append(error_rates_by_group(predictions, described))
        examples = representative_errors(predictions, described, evaluation_reviews)
        examples.insert(0, "evaluation_set", evaluation_set)
        example_tables.append(examples)
        print(f"Analyzed {len(described):,} {evaluation_set} reviews.", flush=True)
    return (
        pd.concat(group_tables, ignore_index=True),
        pd.concat(example_tables, ignore_index=True),
    )


def main() -> None:
    stress_path = OUTPUT_DIR / "vocabulary-stress-predictions.parquet"
    ablation_path = OUTPUT_DIR / "ngram-ablation-predictions.parquet"
    if not stress_path.exists() or not ablation_path.exists():
        raise SystemExit(
            "Run ml_semester_project.vocabulary_stress and "
            "ml_semester_project.ngram_ablation first: this analysis reads the "
            "predictions they save."
        )
    groups, examples = run_error_analysis(
        load_reviews("train"),
        load_reviews("test"),
        pd.read_parquet(stress_path),
        pd.read_parquet(ablation_path),
    )
    for path in (
        save_table(groups, "error-analysis-groups.csv"),
        save_table(examples, "error-analysis-examples.csv"),
    ):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
