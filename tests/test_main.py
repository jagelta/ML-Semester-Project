import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import ml_semester_project
from ml_semester_project import experiment_support, random_forest_tuning
from ml_semester_project.experiment_runner import EXPERIMENT_PLAN
from ml_semester_project.models import random_forest

from synthetic import make_reviews


class MainRandomForestTest(unittest.TestCase):
    def test_main_uses_the_current_tuning_winner_for_validation_and_test(self):
        plan = replace(
            EXPERIMENT_PLAN,
            model_names=("random_forest",),
            training_fractions=(0.5, 1.0),
            repeat_seeds=(420, 421),
        )
        starting_params = dict(random_forest.SELECTED_PARAMS)
        candidate = {**starting_params, "max_depth": starting_params["max_depth"] + 1}

        with TemporaryDirectory() as directory:
            data_dir = Path(directory) / "data"
            output_dir = Path(directory) / "output"
            data_dir.mkdir()
            training = make_reviews(120, seed=1)
            test_reviews = make_reviews(40, seed=2)
            training.loc[[0, 1], "text"] = test_reviews.loc[0, "text"]
            for split, reviews in (("train", training), ("test", test_reviews)):
                reviews.drop(columns="review_id").to_parquet(
                    data_dir / f"{split}-00000-of-00001.parquet", index=False
                )

            with (
                patch.object(ml_semester_project, "EXPERIMENT_PLAN", plan),
                patch.object(experiment_support, "DATA_DIR", data_dir),
                patch.object(experiment_support, "OUTPUT_DIR", output_dir),
                patch.object(random_forest_tuning, "TUNING_CONFIGURATIONS", (candidate,)),
                patch.object(
                    random_forest, "build_classifier", wraps=random_forest.build_classifier
                ) as build,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ml_semester_project.main()

            runs = pd.read_csv(output_dir / "random-forest-tuning-results.csv")
            self.assertEqual(runs["seed"].tolist(), list(plan.repeat_seeds) * plan.tuning_folds)
            self.assertEqual(runs["fold"].unique().tolist(), [1, 2, 3, 4, 5])
            self.assertTrue((runs["training_rows"] + runs["validation_rows"]).eq(118).all())
            self.assertEqual(runs.drop_duplicates("fold")["validation_rows"].sum(), 118)

            validation = pd.read_csv(output_dir / "validation-results.csv")
            self.assertEqual(validation["training_rows"].tolist(), [53, 53, 106, 106])
            test = pd.read_csv(output_dir / "test-results.csv")
            self.assertEqual(test["training_rows"].tolist(), [118, 118])
            self.assertEqual(test["status"].tolist(), ["completed", "completed"])
            test_sweep = pd.read_csv(output_dir / "test-training-size-results.csv")
            self.assertEqual(test_sweep["training_rows"].tolist(), [59, 59, 118, 118])
            self.assertEqual(test_sweep["train_fraction"].tolist(), [0.5, 0.5, 1.0, 1.0])
            self.assertEqual(test_sweep["evaluation_set"].tolist(), ["test"] * 4)
            for matrix in test_sweep["confusion_matrix"].map(json.loads):
                self.assertEqual(sum(map(sum, matrix)), len(test_reviews))
            pd.testing.assert_frame_equal(
                test, test_sweep.loc[test_sweep["train_fraction"].eq(1.0)].reset_index(drop=True)
            )
            self.assertEqual(build.call_count, len(validation) + len(test_sweep))
            for call in build.call_args_list:
                self.assertEqual(call.kwargs, candidate)

            predictions = pd.read_parquet(output_dir / "test-predictions.parquet")
            self.assertTrue(predictions["train_fraction"].eq(1.0).all())
            for _, run in predictions.groupby("seed"):
                self.assertEqual(run["review_id"].tolist(), test_reviews["review_id"].tolist())
            manifest = json.loads((output_dir / "run-manifest.json").read_text())
            self.assertEqual(manifest["data"]["training_rows_removed_for_test_overlap"], 2)
            self.assertEqual(manifest["data"]["test_reviews_also_in_raw_train"]["also_in_training"], 1)
            self.assertEqual(manifest["data"]["test_reviews_also_in_train"]["also_in_training"], 0)
            self.assertEqual(manifest["plan"]["tuning_folds"], 5)
            self.assertEqual(
                manifest["partitions"]["test_training_rows_by_fraction"], {"0.5": 59, "1.0": 118}
            )
            self.assertEqual(
                manifest["model_settings"]["random_forest"],
                {**random_forest.TRAINING_SETTINGS, **candidate},
            )
            self.assertEqual(random_forest.SELECTED_PARAMS, starting_params)
