"""Select an MLP configuration by mean validation accuracy across folds and seeds."""

import time
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .experiment_runner import (
    EXPERIMENT_PLAN,
    ExperimentPlan,
    _stratified_training_subset,
)
from .experiment_support import (
    fit_validation_features,
    load_training_reviews,
    rank_configurations,
    save_table,
    summarize,
    tuning_partitions,
)
from .models.mlp import BASE_PARAMS, SELECTED_PARAMS, TUNING_CONFIGURATIONS, build_classifier

HYPERPARAMETERS = ["hidden_layer_sizes", "learning_rate_init", "alpha"]


def describe_configuration(params: dict[str, Any]) -> dict[str, object]:
    """Flat, CSV-friendly description of one configuration."""
    changed = [name for name in HYPERPARAMETERS if params[name] != BASE_PARAMS[name]]
    hidden_layers = params["hidden_layer_sizes"]
    return {
        "changed_hyperparameter": changed[0] if changed else "none (starting point)",
        "hidden_layers": len(hidden_layers),
        "hidden_layer_sizes": "-".join(str(units) for units in hidden_layers),
        "learning_rate_init": params["learning_rate_init"],
        "alpha": params["alpha"],
    }


def run_tuning(
    training_data: pd.DataFrame,
    plan: ExperimentPlan = EXPERIMENT_PLAN,
    configurations: tuple[dict[str, Any], ...] = TUNING_CONFIGURATIONS,
) -> pd.DataFrame:
    """Train and score every configuration on every fold and seed."""
    rows = [[] for _ in configurations]
    if not configurations:
        return pd.DataFrame()
    for fold, train_pool, validation_data in tuning_partitions(training_data, plan):
        actual = validation_data["label"].to_numpy()
        for seed in plan.repeat_seeds:
            training_subset = _stratified_training_subset(train_pool, 1.0, seed)
            train_labels = training_subset["label"].to_numpy()
            vectorizer, train_features, validation_features = fit_validation_features(
                training_subset, validation_data
            )
            del vectorizer
            for number, (params, configuration_rows) in enumerate(
                zip(configurations, rows), start=1
            ):
                network = build_classifier(seed, params)
                started = time.perf_counter()
                network.fit(train_features, train_labels)
                fit_seconds = time.perf_counter() - started
                predictions = network.predict(validation_features)
                row = {
                    "configuration": number,
                    **describe_configuration(params),
                    "fold": fold,
                    "seed": seed,
                    "evaluation_set": "validation",
                    "split_seed": plan.split_seed,
                    "validation_fraction": len(validation_data) / len(training_data),
                    "validation_rows": len(validation_data),
                    "training_rows": len(training_subset),
                    "input_features": network.coefs_[0].shape[0],
                    "trainable_parameters": sum(
                        weights.size for weights in network.coefs_ + network.intercepts_
                    ),
                    "epochs": network.n_iter_,
                    "fit_seconds": round(fit_seconds, 1),
                    "accuracy": accuracy_score(actual, predictions),
                    "f1_macro": f1_score(actual, predictions, average="macro"),
                }
                configuration_rows.append(row)
                print(
                    f"configuration {number}/{len(configurations)} "
                    f"({row['changed_hyperparameter']}: layers {row['hidden_layer_sizes']}, "
                    f"lr {row['learning_rate_init']}, alpha {row['alpha']}) fold {fold} seed {seed}: "
                    f"accuracy {row['accuracy']:.4f}, {row['epochs']} epochs, "
                    f"{fit_seconds:.0f}s",
                    flush=True,
                )
            # Release these sparse matrices before vectorizing the next seed.
            del train_features, validation_features
    return pd.DataFrame(row for configuration_rows in rows for row in configuration_rows)


def summarize_tuning(results: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration, ranked by mean validation accuracy.

    Ties are broken in favor of the configuration listed first, which is the
    starting point and then the smaller changes.
    """
    description_columns = [
        "configuration",
        "changed_hyperparameter",
        "hidden_layers",
        "hidden_layer_sizes",
        "learning_rate_init",
        "alpha",
    ]
    summary = summarize(results, description_columns, ["accuracy", "f1_macro"])
    effort = results.groupby("configuration")[
        ["input_features", "trainable_parameters", "epochs", "fit_seconds"]
    ].mean()
    for dimension in ("input_features", "trainable_parameters"):
        summary[dimension] = summary["configuration"].map(effort[dimension])
    summary["epochs_mean"] = summary["configuration"].map(effort["epochs"]).round(1)
    summary["fit_seconds_mean"] = (
        summary["configuration"].map(effort["fit_seconds"]).round(1)
    )
    return rank_configurations(summary)


def selected_configuration(summary: pd.DataFrame) -> dict[str, Any]:
    best = summary.loc[summary["selected"]].iloc[0]
    return dict(TUNING_CONFIGURATIONS[int(best["configuration"]) - 1])


def main() -> None:
    results = run_tuning(load_training_reviews())
    summary = summarize_tuning(results)
    results_path = save_table(results, "mlp-tuning-results.csv")
    summary_path = save_table(summary, "mlp-tuning-summary.csv")

    print()
    print(
        summary[
            [
                "rank",
                "configuration",
                "changed_hyperparameter",
                "hidden_layer_sizes",
                "learning_rate_init",
                "alpha",
                "accuracy_mean",
                "accuracy_std",
                "epochs_mean",
                "fit_seconds_mean",
            ]
        ].to_string(index=False)
    )
    best = selected_configuration(summary)
    print(f"\nBest configuration on validation data: {best}")
    if best != SELECTED_PARAMS:
        print(
            "This differs from models.mlp.SELECTED_PARAMS. Update SELECTED_PARAMS "
            "before running the other experiments."
        )
    print(f"Saved per-run results to {results_path}")
    print(f"Saved the ranked summary to {summary_path}")


if __name__ == "__main__":
    main()
