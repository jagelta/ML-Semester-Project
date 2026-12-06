"""Shared data loading, run bookkeeping, and summaries for the experiments."""

from collections.abc import Iterator, Sequence
from itertools import product
from pathlib import Path
from time import perf_counter

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold

from .data_checks import exclude_review_overlaps
from .experiment_runner import (
    ExperimentConfig,
    ExperimentPlan,
    _split_training_data,
    run_experiment,
)
from .features import FeatureConfig, Weighting, build_vectorizer

PACKAGE_DIR = Path(__file__).parent
DATA_DIR = PACKAGE_DIR / "data"
OUTPUT_DIR = PACKAGE_DIR / "output"

PRIMARY_METRIC = "accuracy"
METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
EVALUATION_SETS = ("validation", "test")

PREDICTION_ID_COLUMNS = [
    "evaluation_set",
    "model_name",
    "seed",
    "review_id",
    "true_label",
    "predicted_label",
]


def load_reviews(split: str) -> pd.DataFrame:
    """Load one raw data file and preserve its row identities.

    ``review_id`` is the row position inside that file, so the same ID means the
    same review in every experiment.
    """
    return (
        pd.read_parquet(DATA_DIR / f"{split}-00000-of-00001.parquet")
        .reset_index()
        .rename(columns={"index": "review_id"})
    )


def load_training_reviews() -> pd.DataFrame:
    training_data = load_reviews("train")
    test_text = pd.read_parquet(
        DATA_DIR / "test-00000-of-00001.parquet", columns=["text"]
    )["text"]
    return exclude_review_overlaps(training_data, test_text)


def tuning_partitions(
    training_data: pd.DataFrame, plan: ExperimentPlan
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    splitter = StratifiedKFold(
        n_splits=plan.tuning_folds, shuffle=True, random_state=plan.split_seed
    )
    splits = splitter.split(training_data, training_data["label"])
    for fold, (fitting_indices, validation_indices) in enumerate(splits, start=1):
        validation = training_data.iloc[validation_indices]
        fitting = exclude_review_overlaps(training_data.iloc[fitting_indices], validation["text"])
        yield fold, fitting, validation


def fit_validation_features(
    training_subset: pd.DataFrame,
    validation_data: pd.DataFrame,
    weighting: Weighting = "tfidf",
) -> tuple[CountVectorizer, csr_matrix, csr_matrix]:
    vectorizer = build_vectorizer(weighting=weighting)
    training_features = vectorizer.fit_transform(
        training_subset["text"], training_subset["label"].to_numpy()
    )
    return vectorizer, training_features, vectorizer.transform(validation_data["text"])


def training_and_evaluation_data(
    training_data: pd.DataFrame,
    test_data: pd.DataFrame,
    evaluation_set: str,
    plan: ExperimentPlan,
    *,
    exclude_validation_overlaps: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, int | None]:
    """Use the plan's validation split or the full training file for test."""
    if evaluation_set == "validation":
        train_pool, validation_data = _split_training_data(
            training_data, plan, exclude_overlaps=exclude_validation_overlaps
        )
        return train_pool, validation_data, plan.split_seed
    if evaluation_set == "test":
        return training_data, test_data, None
    raise ValueError(f"Unknown evaluation set: {evaluation_set}")


def summarize(
    results: pd.DataFrame,
    group_columns: Sequence[str],
    metrics: Sequence[str] = METRICS,
) -> pd.DataFrame:
    """Mean and sample standard deviation of each metric within each group."""
    completed = results
    if "status" in results.columns:
        completed = results.loc[results["status"].eq("completed")]
    grouped = completed.groupby(list(group_columns), sort=False)
    summary = grouped.size().rename("runs").to_frame()
    for metric in metrics:
        summary[f"{metric}_mean"] = grouped[metric].mean()
        summary[f"{metric}_std"] = grouped[metric].std(ddof=1)
    return summary.reset_index()


def rank_configurations(
    summary: pd.DataFrame, *, accuracy_decimals: int | None = None
) -> pd.DataFrame:
    accuracy = f"{PRIMARY_METRIC}_mean"
    if accuracy_decimals is None:
        ranked = summary.sort_values(
            [accuracy, "configuration"], ascending=[False, True]
        )
    else:
        # Round the sort key only so floating-point noise cannot break a tie.
        ranked = (
            summary.assign(sort_key=summary[accuracy].round(accuracy_decimals))
            .sort_values(["sort_key", "configuration"], ascending=[False, True])
            .drop(columns="sort_key")
        )
    ranked = ranked.reset_index(drop=True)
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked.assign(selected=ranked["rank"].eq(1))


def compact_predictions(predictions: pd.DataFrame, **condition: object) -> pd.DataFrame:
    """Keep one small row per review: who predicted what, without the review text.

    The text can be joined back from the data files through ``review_id``, which
    keeps the saved prediction files small enough for the repository.
    """
    compact = predictions[PREDICTION_ID_COLUMNS].copy()
    for position, (name, value) in enumerate(condition.items(), start=1):
        compact.insert(position, name, value)
    return compact


def run_text_condition(
    plan: ExperimentPlan,
    training_reviews: pd.DataFrame,
    evaluation_reviews: pd.DataFrame,
    evaluation_set: str,
    split_seed: int | None,
    *,
    condition: dict[str, object],
    condition_column: str,
    condition_label: str,
    features: FeatureConfig | None = None,
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    rows = []
    prediction_frames = []
    feature_count = condition["shared_feature_count"]
    for model_name, seed in product(plan.model_names, plan.repeat_seeds):
        config = ExperimentConfig(model_name, 1.0, seed)
        started = perf_counter()
        metrics, predictions = run_experiment(
            config,
            plan,
            training_reviews,
            evaluation_reviews,
            evaluation_set,
            split_seed,
            features,
        )
        seconds = perf_counter() - started
        rows.append({**metrics, **condition, "run_seconds": round(seconds, 1)})
        if predictions is not None:
            prediction_frames.append(
                compact_predictions(
                    predictions,
                    **{condition_column: condition[condition_column]},
                    test_overlaps_filtered=True,
                )
            )

        status = metrics["status"]
        outcome = (
            f"{PRIMARY_METRIC} {metrics[PRIMARY_METRIC]:.4f}, {seconds:.0f}s"
            if status == "completed"
            else str(status)
        )
        print(
            f"{evaluation_set} | {condition_label} ({feature_count:,} shared features) | "
            f"{model_name} seed {seed}: {outcome}",
            flush=True,
        )
    return rows, prediction_frames


def text_condition_tables(
    rows: list[dict[str, object]],
    prediction_frames: list[pd.DataFrame],
    condition_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = pd.DataFrame(rows)
    leading = ["model_name", "evaluation_set", *condition_columns, "seed"]
    results = results[leading + [name for name in results if name not in leading]]
    predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        if prediction_frames
        else pd.DataFrame()
    )
    return results, predictions


def save_table(table: pd.DataFrame, filename: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    if path.suffix == ".parquet":
        table.to_parquet(path, index=False)
    else:
        table.to_csv(path, index=False)
    return path
