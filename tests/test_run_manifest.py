import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from ml_semester_project.experiment_runner import EXPERIMENT_PLAN
from ml_semester_project.run_manifest import (
    build_manifest,
    check_datasets,
    file_sha256,
    git_state,
    write_manifest,
)

from synthetic import make_reviews


class RunManifestTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.training = make_reviews(200, seed=1)
        self.test = make_reviews(60, seed=2)

    def test_file_hash_matches_hashlib(self):
        path = self.root / "data.bin"
        path.write_bytes(b"imdb" * 1000)
        self.assertEqual(file_sha256(path), hashlib.sha256(b"imdb" * 1000).hexdigest())

    def test_git_state_without_a_repository_is_none_not_an_error(self):
        state = git_state(self.root)
        self.assertIsNone(state["commit"])
        self.assertIsNone(state["uncommitted_changes"])

    def test_manifest_records_plan_partitions_data_and_environment(self):
        path = self.root / "train.parquet"
        path.write_bytes(b"x")
        manifest = build_manifest(
            EXPERIMENT_PLAN,
            self.training,
            {"train": path},
            check_datasets(self.training, self.test),
            runtime_seconds=12.4,
            model_settings={"mlp": {"alpha": 1e-4}},
        )
        self.assertEqual(manifest["plan"]["split_seed"], EXPERIMENT_PLAN.split_seed)
        self.assertEqual(manifest["plan"]["repeat_seeds"], (420, 421, 422))
        self.assertEqual(manifest["runtime_seconds"], 12)
        partitions = manifest["partitions"]
        self.assertEqual(partitions["train_pool_rows"], 180)
        self.assertEqual(partitions["validation_rows"], 20)
        self.assertEqual(partitions["training_rows_by_fraction"]["0.1"], 18)
        self.assertEqual(partitions["training_rows_by_fraction"]["1.0"], 180)
        self.assertEqual(partitions["final_test_training_rows"], 200)
        self.assertEqual(
            manifest["data"]["files"]["train"]["sha256"], file_sha256(path)
        )
        self.assertEqual(manifest["data"]["train"]["rows"], 200)
        self.assertIn("scikit-learn", manifest["environment"]["packages"])
        self.assertEqual(manifest["features"]["ngram_range"], (1, 1))
        self.assertEqual(manifest["model_settings"], {"mlp": {"alpha": 1e-4}})

    def test_manifest_records_the_stress_levels_and_ablation_feature_sets(self):
        manifest = build_manifest(EXPERIMENT_PLAN, self.training, {}, {})
        stress = manifest["experiments"]["vocabulary_stress"]
        self.assertEqual(stress["min_document_frequency_levels"][0], stress["reference_level"])
        self.assertEqual(stress["min_document_frequency_levels"], sorted(stress["min_document_frequency_levels"]))
        arms = manifest["experiments"]["ngram_ablation"]["feature_arms"]
        self.assertEqual([arm["ngram_range"] for arm in arms], [(1, 1), (1, 2)])
        self.assertEqual({arm["min_document_frequency"] for arm in arms}, {1})

    def test_manifest_on_the_real_pool_size_records_15750_for_seventy_percent(self):
        reviews = make_reviews(25_000, seed=3)
        manifest = build_manifest(EXPERIMENT_PLAN, reviews, {}, {})
        sizes = manifest["partitions"]["training_rows_by_fraction"]
        self.assertEqual(manifest["partitions"]["train_pool_rows"], 22_500)
        self.assertEqual(sizes["0.7"], 15_750)

    def test_written_manifest_is_valid_json_that_round_trips(self):
        manifest = build_manifest(
            EXPERIMENT_PLAN, self.training, {}, check_datasets(self.training, self.test)
        )
        path = write_manifest(manifest, self.root / "output" / "run-manifest.json")
        loaded = json.loads(path.read_text())
        self.assertEqual(loaded["plan"]["model_names"], list(EXPERIMENT_PLAN.model_names))
        self.assertEqual(loaded["partitions"], json.loads(json.dumps(manifest["partitions"])))

    def test_check_datasets_stops_on_a_broken_table(self):
        with self.assertRaisesRegex(ValueError, "^test"):
            check_datasets(self.training, self.test.assign(label=2))


if __name__ == "__main__":
    unittest.main()
