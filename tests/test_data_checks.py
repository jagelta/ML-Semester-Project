import unittest

import numpy as np
import pandas as pd

from ml_semester_project.data_checks import (
    check_reviews,
    exclude_review_overlaps,
    overlap_with_training,
)

from synthetic import make_reviews


class CheckReviewsTest(unittest.TestCase):
    def test_a_valid_balanced_table_is_summarized(self):
        summary = check_reviews(make_reviews(40, seed=1), "train")
        self.assertEqual(summary["rows"], 40)
        self.assertEqual(summary["negative_reviews"], 20)
        self.assertEqual(summary["positive_reviews"], 20)
        self.assertTrue(summary["balanced"])

    def test_an_unbalanced_table_is_reported_not_rejected(self):
        reviews = make_reviews(40, seed=1)
        reviews.loc[:5, "label"] = 1
        summary = check_reviews(reviews)
        self.assertFalse(summary["balanced"])

    def test_exact_duplicate_texts_are_counted(self):
        reviews = make_reviews(10, seed=1)
        reviews.loc[3, "text"] = reviews.loc[2, "text"]
        reviews.loc[7, "text"] = reviews.loc[2, "text"]
        self.assertEqual(check_reviews(reviews)["duplicate_texts_within"], 2)

    def test_broken_tables_raise_with_the_table_name(self):
        good = make_reviews(10, seed=1)
        broken = {
            "missing column": good.drop(columns="label"),
            "missing text": good.assign(text=[None] + good["text"].tolist()[1:]),
            "missing label": good.assign(label=[np.nan] + good["label"].tolist()[1:]),
            "empty text": good.assign(text=["  "] + good["text"].tolist()[1:]),
            "unknown label": good.assign(label=[2] + good["label"].tolist()[1:]),
            "one class only": good.assign(label=0),
        }
        for problem, frame in broken.items():
            with self.subTest(problem=problem):
                with self.assertRaisesRegex(ValueError, "^test"):
                    check_reviews(frame, "test")


class OverlapTest(unittest.TestCase):
    def test_counts_evaluation_reviews_that_also_occur_in_training(self):
        training = make_reviews(10, seed=1)
        evaluation = make_reviews(4, seed=2)
        evaluation.loc[0, "text"] = training.loc[5, "text"]
        evaluation.loc[1, "text"] = training.loc[6, "text"]
        result = overlap_with_training(training, evaluation)
        self.assertEqual(result["evaluation_reviews"], 4)
        self.assertGreaterEqual(result["also_in_training"], 2)

    def test_excludes_every_training_match_by_text_and_keeps_review_ids(self):
        training = pd.DataFrame({
            "review_id": [6, 7, 8, 9],
            "text": ["shared", "other", "shared", "other"],
            "label": [0, 1, 1, 1],
        })
        test_text = pd.Series(["shared", "shared", "test only"])
        filtered = exclude_review_overlaps(training, test_text)
        pd.testing.assert_frame_equal(filtered, training.loc[[1, 3]])

    def test_no_overlap(self):
        training = pd.DataFrame({"text": ["a one", "b two"], "label": [0, 1]})
        evaluation = pd.DataFrame({"text": ["c three"], "label": [1]})
        self.assertEqual(overlap_with_training(training, evaluation)["also_in_training"], 0)


if __name__ == "__main__":
    unittest.main()
