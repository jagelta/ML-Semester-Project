"""Training-size results of every model, as mean and standard deviation over seeds.

Run after the main entry point, which trains every model on every training
fraction and writes one row per run:

    uv run python -m ml_semester_project.training_size_summary

reads ``output/validation-results.csv`` and ``output/test-results.csv`` and writes
``output/training-size-summary.csv``. Nothing is trained here.
"""

import pandas as pd

from .experiment_support import METRICS, OUTPUT_DIR, save_table, summarize


def summarize_training_size(results: pd.DataFrame) -> pd.DataFrame:
    """One row per model and training size, with the change from full data.

    ``accuracy_change_from_full_data`` compares with the same model trained on all
    reviews of the same evaluation set; negative means worse with fewer reviews.
    """
    keys = ["evaluation_set", "model_name"]
    summary = summarize(
        results, [*keys, "train_fraction", "training_rows"], METRICS
    )
    summary["training_rows"] = summary["training_rows"].astype(int)
    full_data = summary.loc[
        summary["train_fraction"].eq(1.0), [*keys, "accuracy_mean"]
    ].rename(columns={"accuracy_mean": "full_data_accuracy"})
    summary = summary.merge(full_data, on=keys, how="left")
    summary["accuracy_change_from_full_data"] = (
        summary["accuracy_mean"] - summary.pop("full_data_accuracy")
    )
    return summary


def main() -> None:
    paths = [
        OUTPUT_DIR / f"{name}-results.csv" for name in ("validation", "test")
    ]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise SystemExit(
            f"{', '.join(missing)} not found. Run `uv run ml-semester-project` first."
        )
    results = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    summary = summarize_training_size(results)
    print(
        summary[
            ["evaluation_set", "model_name", "training_rows", "accuracy_mean"]
            + ["accuracy_std", "accuracy_change_from_full_data"]
        ].to_string(index=False)
    )
    print(f"Saved {save_table(summary, 'training-size-summary.csv')}")


if __name__ == "__main__":
    main()
