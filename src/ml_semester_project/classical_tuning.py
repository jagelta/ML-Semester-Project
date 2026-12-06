"""Hyperparameter search for logistic regression and Naive Bayes.

Run with:

    uv run python -m ml_semester_project.classical_tuning

The protocol is the one used for the MLP (``mlp_tuning.py``), so the three models
get a comparable tuning budget:

* nine configurations per model, written down in the model module before any of
  them is scored;
* each is trained on the harness training partition (90% of eligible reviews)
  with every repeat seed and scored on the harness validation partition;
* the highest mean validation accuracy wins, and a tie goes to the configuration
  listed first;
* test text is used only to exclude exact overlaps from the training file.
"""

import time
from types import ModuleType
from typing import Any
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score

from .experiment_runner import (
    EXPERIMENT_PLAN,
    ExperimentPlan,
    _split_training_data,
    _stratified_training_subset,
)
from .experiment_support import PRIMARY_METRIC, load_training_reviews, save_table, summarize
from .features import REFERENCE_FEATURES
from .models import logistic_regression, naive_bayes

# Model name in the harness -> (module, name of its tuned hyperparameter).
CLASSICAL_MODELS: dict[str, tuple[ModuleType, str]] = {
    "logistic_regression": (logistic_regression, "C"),
    "naive_bayes": (naive_bayes, "alpha"),
}


def run_tuning(
    model_name: str,
    training_data: pd.DataFrame,
    plan: ExperimentPlan = EXPERIMENT_PLAN,
    configurations: tuple[dict[str, Any], ...] | None = None,
) -> pd.DataFrame:
    """Train and score every configuration of one model with every repeat seed."""
    module, hyperparameter = CLASSICAL_MODELS[model_name]
    if configurations is None:
        configurations = module.TUNING_CONFIGURATIONS
    train_pool, validation_data = _split_training_data(training_data, plan)
    actual = validation_data["label"].to_numpy()

    rows = []
    for number, params in enumerate(configurations, start=1):
        for seed in plan.repeat_seeds:
            training_subset = _stratified_training_subset(train_pool, 1.0, seed)
            started = time.perf_counter()
            with warnings.catch_warnings():
                # A configuration that has not converged is not a fair result.
                warnings.simplefilter("error", ConvergenceWarning)
                pipeline = module.fit_model(
                    training_subset, seed, REFERENCE_FEATURES, params
                )
            fit_seconds = time.perf_counter() - started
            predictions = pipeline.predict(validation_data["text"])
            iterations = getattr(pipeline["classifier"], "n_iter_", None)
            row = {
                "model_name": model_name,
                "configuration": number,
                "hyperparameter": hyperparameter,
                "value": params[hyperparameter],
                "seed": seed,
                "evaluation_set": "validation",
                "split_seed": plan.split_seed,
                "validation_fraction": plan.validation_fraction,
                "training_rows": len(training_subset),
                "input_features": len(pipeline["features"].vocabulary_),
                "iterations": None if iterations is None else int(iterations[0]),
                "fit_seconds": round(fit_seconds, 1),
                "accuracy": accuracy_score(actual, predictions),
                "training_accuracy": accuracy_score(
                    training_subset["label"],
                    pipeline.predict(training_subset["text"]),
                ),
                "f1_macro": f1_score(actual, predictions, average="macro"),
            }
            rows.append(row)
            print(
                f"{model_name} {number}/{len(configurations)} "
                f"({hyperparameter}={params[hyperparameter]}) seed {seed}: "
                f"accuracy {row['accuracy']:.4f}, {fit_seconds:.0f}s",
                flush=True,
            )
    return pd.DataFrame(rows)


def summarize_tuning(results: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration, ranked by mean validation accuracy.

    A tie goes to the configuration listed first.
    """
    description = [
        "model_name",
        "configuration",
        "hyperparameter",
        "value",
        "input_features",
    ]
    summary = summarize(results, description, ["accuracy", "f1_macro"])
    extras = results.groupby("configuration")[
        ["training_accuracy", "iterations", "fit_seconds"]
    ].mean()
    for column in ("training_accuracy", "iterations", "fit_seconds"):
        summary[f"{column}_mean"] = summary["configuration"].map(extras[column])
    # The mean over seeds of equal accuracies can differ in the last bit, which
    # must not decide a tie.
    ranked = (
        summary.assign(sort_key=summary[f"{PRIMARY_METRIC}_mean"].round(10))
        .sort_values(["sort_key", "configuration"], ascending=[False, True])
        .drop(columns="sort_key")
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", ranked.index + 1)
    ranked["selected"] = ranked["rank"].eq(1)
    return ranked


def selected_configuration(model_name: str, summary: pd.DataFrame) -> dict[str, Any]:
    """The hyperparameters of the best-ranked configuration."""
    module, _ = CLASSICAL_MODELS[model_name]
    best = summary.loc[summary["selected"]].iloc[0]
    return dict(module.TUNING_CONFIGURATIONS[int(best["configuration"]) - 1])


def main() -> None:
    training_data = load_training_reviews()
    for model_name, (module, _) in CLASSICAL_MODELS.items():
        results = run_tuning(model_name, training_data)
        summary = summarize_tuning(results)
        stem = model_name.replace("_", "-")
        results_path = save_table(results, f"{stem}-tuning-results.csv")
        summary_path = save_table(summary, f"{stem}-tuning-summary.csv")

        print()
        print(
            summary[
                [
                    "rank",
                    "value",
                    "accuracy_mean",
                    "accuracy_std",
                    "training_accuracy_mean",
                ]
            ].to_string(index=False)
        )
        best = selected_configuration(model_name, summary)
        print(f"\nBest {model_name} configuration on validation data: {best}")
        if best != module.SELECTED_PARAMS:
            print(
                f"This differs from models.{model_name}.SELECTED_PARAMS. Update it "
                "before running the other experiments."
            )
        print(f"Saved {results_path}")
        print(f"Saved {summary_path}\n")


if __name__ == "__main__":
    main()
