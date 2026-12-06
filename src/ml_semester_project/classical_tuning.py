"""Rank logistic regression and Naive Bayes settings by mean validation accuracy.

Configurations run in their declared order, which breaks accuracy ties.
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
from .experiment_support import (
    fit_validation_features,
    load_training_reviews,
    rank_configurations,
    save_table,
    summarize,
)
from .models import logistic_regression, naive_bayes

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

    rows = [[] for _ in configurations]
    for seed in plan.repeat_seeds if configurations else ():
        training_subset = _stratified_training_subset(train_pool, 1.0, seed)
        train_labels = training_subset["label"].to_numpy()
        vectorizer, train_features, validation_features = fit_validation_features(
            training_subset, validation_data, module.WEIGHTING
        )
        # Predict on the same representation that the fitted pipeline would produce.
        train_for_prediction = vectorizer.transform(training_subset["text"])
        for number, (params, configuration_rows) in enumerate(
            zip(configurations, rows), start=1
        ):
            classifier = module.build_classifier(params)
            started = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                classifier.fit(train_features, train_labels)
            fit_seconds = time.perf_counter() - started
            predictions = classifier.predict(validation_features)
            iterations = getattr(classifier, "n_iter_", None)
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
                "input_features": train_features.shape[1],
                "iterations": None if iterations is None else int(iterations[0]),
                "fit_seconds": round(fit_seconds, 1),
                "accuracy": accuracy_score(actual, predictions),
                "training_accuracy": accuracy_score(
                    train_labels, classifier.predict(train_for_prediction)
                ),
                "f1_macro": f1_score(actual, predictions, average="macro"),
            }
            configuration_rows.append(row)
            print(
                f"{model_name} {number}/{len(configurations)} "
                f"({hyperparameter}={params[hyperparameter]}) seed {seed}: "
                f"accuracy {row['accuracy']:.4f}, {fit_seconds:.0f}s",
                flush=True,
            )
        # Release these sparse matrices before vectorizing the next seed.
        del vectorizer, train_features, validation_features, train_for_prediction
    return pd.DataFrame(row for configuration_rows in rows for row in configuration_rows)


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
    return rank_configurations(summary, accuracy_decimals=10)


def selected_configuration(model_name: str, summary: pd.DataFrame) -> dict[str, Any]:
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
