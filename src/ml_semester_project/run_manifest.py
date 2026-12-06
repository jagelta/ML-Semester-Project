"""A record of exactly what produced a set of results.

``output/*.csv`` says what the accuracy was. It does not say which data, library
versions, seeds, or code produced it, so a number cannot be traced back after the
code or the data changes. ``build_manifest`` collects those facts and
``write_manifest`` saves them as ``output/run-manifest.json``, next to the results
of the same run. Nothing here changes an experiment; it only records.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess

import pandas as pd

from .data_checks import check_reviews, overlap_with_training
from .experiment_runner import (
    ExperimentPlan,
    _split_training_data,
    training_subset_size,
)
from .features import REFERENCE_FEATURES
from .ngram_ablation import FEATURE_ARMS
from .vocabulary_stress import MIN_DOCUMENT_FREQUENCY_LEVELS, REFERENCE_LEVEL

PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "pyarrow", "altair")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(directory: Path) -> dict[str, object]:
    """Commit hash and whether tracked files have uncommitted changes.

    Returns ``{"commit": None, ...}`` when git is not available, for example when
    the project was copied without its ``.git`` folder.
    """
    def run(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "uncommitted_changes": None if status is None else bool(status),
    }


def check_datasets(
    training_data: pd.DataFrame,
    test_data: pd.DataFrame,
) -> dict[str, object]:
    """Validate both review tables (raises if broken) and summarize them."""
    return {
        "train": check_reviews(training_data, "train"),
        "test": check_reviews(test_data, "test"),
        "test_reviews_also_in_train": overlap_with_training(training_data, test_data),
    }


def build_manifest(
    plan: ExperimentPlan,
    training_data: pd.DataFrame,
    data_files: dict[str, Path],
    data_summary: dict[str, object],
    runtime_seconds: float | None = None,
    model_settings: dict[str, object] | None = None,
) -> dict[str, object]:
    """Collect the facts needed to repeat or audit one run of the experiments."""
    train_pool, validation_data = _split_training_data(training_data, plan)
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": None if runtime_seconds is None else round(runtime_seconds),
        "code": git_state(Path(__file__).parent),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {name: metadata.version(name) for name in PACKAGES},
        },
        "data": {
            "files": {
                name: {"sha256": file_sha256(path)} for name, path in data_files.items()
            },
            **data_summary,
        },
        "plan": asdict(plan),
        "partitions": {
            "train_pool_rows": len(train_pool),
            "validation_rows": len(validation_data),
            "train_pool_rows_removed_for_validation_overlap": (
                len(training_data) - len(train_pool) - len(validation_data)
            ),
            "validation_reviews_also_in_train_pool": overlap_with_training(
                train_pool, validation_data
            )["also_in_training"],
            # Rows each training fraction really contains (see training_subset_size).
            "training_rows_by_fraction": {
                str(fraction): training_subset_size(len(train_pool), fraction)
                for fraction in plan.training_fractions
            },
            "final_test_training_rows": len(training_data),
        },
        "features": asdict(REFERENCE_FEATURES),
        # Settings of the other experiments, read from the modules that run them,
        # so this record cannot disagree with what those experiments use.
        "experiments": {
            "vocabulary_stress": {
                "min_document_frequency_levels": list(MIN_DOCUMENT_FREQUENCY_LEVELS),
                "reference_level": REFERENCE_LEVEL,
            },
            "ngram_ablation": {"feature_arms": [asdict(arm) for arm in FEATURE_ARMS]},
        },
        "model_settings": model_settings or {},
    }


def write_manifest(manifest: dict[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return path
