from functools import partial
import time

from . import experiment_support
from .data_checks import check_reviews, exclude_review_overlaps, overlap_with_training
from .experiment_runner import (
    EXPERIMENT_PLAN,
    MODEL_RUNNERS,
    ModelRunner,
    run_final_test_evaluations,
    run_validation_experiments,
)
from .models.logistic_regression import SELECTED_PARAMS as LR_SELECTED_PARAMS
from .models.logistic_regression import TRAINING_SETTINGS as LR_TRAINING_SETTINGS
from .models.mlp import SELECTED_PARAMS as MLP_SELECTED_PARAMS
from .models.mlp import TRAINING_SETTINGS as MLP_TRAINING_SETTINGS
from .models.naive_bayes import SELECTED_PARAMS as NB_SELECTED_PARAMS
from .models.naive_bayes import TRAINING_SETTINGS as NB_TRAINING_SETTINGS
from .models.random_forest import TRAINING_SETTINGS as RANDOM_FOREST_TRAINING_SETTINGS
from .run_manifest import build_manifest, check_datasets, write_manifest
from .visualize_results import save_result_charts


def main() -> None:
    started = time.perf_counter()
    data_dir = experiment_support.DATA_DIR
    training_file = data_dir / "train-00000-of-00001.parquet"
    test_file = data_dir / "test-00000-of-00001.parquet"
    training_data = experiment_support.load_reviews("train")
    test_data = experiment_support.load_reviews("test")
    data_summary = check_datasets(training_data, test_data)
    raw_training_rows = len(training_data)
    training_data = exclude_review_overlaps(training_data, test_data["text"])
    removed = raw_training_rows - len(training_data)
    data_summary["test_reviews_also_in_raw_train"] = data_summary["test_reviews_also_in_train"]
    data_summary["test_reviews_also_in_train"] = overlap_with_training(training_data, test_data)
    data_summary["training_rows_removed_for_test_overlap"] = removed
    data_summary["train_after_filtering"] = check_reviews(training_data, "filtered train")
    print(f"Removed {removed:,} training rows with exact matches in the test file.", flush=True)

    model_settings: dict[str, object] = {
        "logistic_regression": {**LR_TRAINING_SETTINGS, **LR_SELECTED_PARAMS},
        "mlp": {**MLP_TRAINING_SETTINGS, **MLP_SELECTED_PARAMS},
        "naive_bayes": {**NB_TRAINING_SETTINGS, **NB_SELECTED_PARAMS},
    }
    runner_overrides: dict[str, ModelRunner] = {}
    if "random_forest" in EXPERIMENT_PLAN.model_names:
        from .random_forest_tuning import tune_random_forest

        print(f"Tuning the random forest over {EXPERIMENT_PLAN.tuning_folds} folds.", flush=True)
        forest_params = tune_random_forest(training_data, EXPERIMENT_PLAN)
        runner_overrides["random_forest"] = partial(
            MODEL_RUNNERS["random_forest"], params=forest_params
        )
        model_settings["random_forest"] = {
            **RANDOM_FOREST_TRAINING_SETTINGS,
            **forest_params,
        }

    validation_results, validation_predictions = run_validation_experiments(
        training_data,
        EXPERIMENT_PLAN,
        runner_overrides=runner_overrides,
    )

    results_dir = experiment_support.OUTPUT_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    validation_results.to_csv(results_dir / "validation-results.csv", index=False)
    validation_predictions.to_parquet(
        results_dir / "validation-predictions.parquet",
        index=False,
    )

    test_fractions = tuple(dict.fromkeys((*EXPERIMENT_PLAN.training_fractions, 1.0)))
    print("Evaluating all training sizes on the held-out test set.", flush=True)
    test_sweep, test_predictions = run_final_test_evaluations(
        training_data,
        test_data,
        EXPERIMENT_PLAN,
        runner_overrides=runner_overrides,
        training_fractions=test_fractions,
    )
    test_results = test_sweep.loc[test_sweep["train_fraction"].eq(1.0)]
    test_sweep.to_csv(results_dir / "test-training-size-results.csv", index=False)
    test_results.to_csv(results_dir / "test-results.csv", index=False)
    test_predictions.to_parquet(
        results_dir / "test-predictions.parquet",
        index=False,
    )

    chart_paths = save_result_charts(
        validation_results,
        test_results,
        results_dir,
    )

    manifest_path = write_manifest(
        build_manifest(
            EXPERIMENT_PLAN,
            training_data,
            {"train": training_file, "test": test_file},
            data_summary,
            runtime_seconds=time.perf_counter() - started,
            model_settings=model_settings,
            test_training_fractions=test_fractions,
        ),
        results_dir / "run-manifest.json",
    )

    skipped_runs = test_sweep["status"].eq("not_implemented").sum()
    completed_runs = len(test_sweep) - skipped_runs
    print(
        f"Test evaluation finished for {completed_runs} model runs; "
        f"skipped {skipped_runs} unimplemented models."
    )
    print(f"Saved validation results to {results_dir / 'validation-results.csv'}")
    print(f"Saved test results to {results_dir / 'test-results.csv'}")
    print(f"Saved test training-size results to {results_dir / 'test-training-size-results.csv'}")
    print(f"Saved run manifest to {manifest_path}")
    for chart_path in chart_paths:
        print(f"Saved chart to {chart_path}")
