"""Confidence intervals and paired comparisons from saved predictions.

    python -m ml_semester_project.uncertainty_report

reads ``output/test-predictions.parquet`` (written by the main run) and writes

* ``output/test-accuracy-intervals.csv``: one row per model, with a 95% interval;
* ``output/test-paired-differences.csv``: one row per pair of models, with the
  accuracy difference, its 95% interval, and whether the interval excludes 0.

Other prediction files work too. For example, the n-gram ablation compares
feature sets inside each model:

    python -m ml_semester_project.uncertainty_report \\
        --predictions ngram-ablation-predictions.parquet \\
        --compare features --group model_name

See ``uncertainty.py`` for what the intervals mean.
"""

import argparse
from pathlib import Path

import pandas as pd

from .experiment_support import OUTPUT_DIR, save_table
from .uncertainty import accuracy_intervals, paired_differences


def build_report(
    predictions: pd.DataFrame,
    evaluation_set: str,
    compare_column: str,
    group_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "evaluation_set" in predictions.columns:
        predictions = predictions.loc[predictions["evaluation_set"] == evaluation_set]
    if predictions.empty:
        raise ValueError(f"no predictions for the {evaluation_set} set")

    intervals = accuracy_intervals(predictions, [*group_columns, compare_column])
    differences = paired_differences(predictions, compare_column, group_columns)
    return intervals, differences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--predictions", default="test-predictions.parquet")
    parser.add_argument("--evaluation-set", default="test")
    parser.add_argument(
        "--compare",
        default="model_name",
        help="column whose values are compared with each other",
    )
    parser.add_argument(
        "--group",
        nargs="*",
        default=[],
        help="columns that must stay equal inside a comparison",
    )
    arguments = parser.parse_args()

    path = OUTPUT_DIR / arguments.predictions
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist. Run `python -m ml_semester_project` first, or "
            "pass --predictions with the name of a file in output/."
        )

    intervals, differences = build_report(
        pd.read_parquet(path),
        arguments.evaluation_set,
        arguments.compare,
        arguments.group,
    )
    stem = Path(arguments.predictions).name.removesuffix("-predictions.parquet")
    paths = [
        save_table(intervals, f"{stem}-accuracy-intervals.csv"),
        save_table(differences, f"{stem}-paired-differences.csv"),
    ]
    print(intervals.to_string(index=False))
    print()
    print(differences.to_string(index=False))
    for saved in paths:
        print(f"Saved {saved}")


if __name__ == "__main__":
    main()
