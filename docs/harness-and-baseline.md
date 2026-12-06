# Experiment harness and simple baseline

> **Update, December 5, 2026:** the random forest is merged and every experiment
> was re-run with the six models. The tables below describe the date this note
> was written; the current tables are in
> [all-models-rerun.md](all-models-rerun.md).

> **Update, December 4, 2026:** logistic regression and Naive Bayes are now
> implemented, and the shared result files include them. Statements below that
> they are missing describe the date this note was written. See
> [classical-models-experiments.md](classical-models-experiments.md).

Design notes for the harness and baseline part of the project. Written on
November 22, 2026 against the team's `main` (commit `46d00a5`).

Numbers below come from files in `src/ml_semester_project/output/` or from the
commands in the [README](../README.md). Accuracy is the mean over the three
repeat seeds (420, 421, 422) unless an interval is shown.

## 1. What this covers

The harness itself (`experiment_runner.py`: validation split, seeds, training
fractions, metrics, result tables, predictions) was already on `main`. This part
checked it against the project requirements and added what was missing. Nothing
here changes how an existing experiment is set up, except the one bug in
section 2.

| Task | Code | What it does |
| --- | --- | --- |
| Training-size subsets | `experiment_runner.py` (`training_subset_size`) | Exact number of reviews for every fraction (bug fix, section 2) |
| Data checks | `data_checks.py` | Tests the labels, balance, missing text, and duplicates in code |
| Run record | `run_manifest.py` | Writes `output/run-manifest.json` with data checksums, versions, git commit, plan, rows per training size |
| Sampling error | `uncertainty.py`, `uncertainty_report.py` | Bootstrap 95% intervals and paired model comparisons from saved predictions |
| Simple baseline that reads text | `models/nearest_centroid.py` | Nearest class centroid on the shared TF-IDF features (section 5) |
| Leakage guard | `tests/test_no_evaluation_leakage.py` | Checks every model in `MODEL_RUNNERS`, including logistic regression and Naive Bayes once implemented, for vectorizers fitted on evaluation reviews |
| Tests | `tests/test_training_subsets.py`, `test_data_checks.py`, `test_run_manifest.py`, `test_uncertainty.py`, `test_nearest_centroid.py`, `test_no_evaluation_leakage.py`, `test_control_baseline.py` | 50 new unit tests on synthetic data |

## 2. What the review found

| Finding | Evidence | Action |
| --- | --- | --- |
| The 70% training size had 15,749 reviews, not 15,750. | `0.7 * 22,500` is `15,749.999...` in floating point and scikit-learn rounds a float `train_size` down. `mlp-training-size-results.csv` shows 15,749. Of the ten planned sizes only 70% is affected. | Fixed: the harness asks for a whole number of reviews (`round(fraction * pool)`). Test: `test_training_subsets.py`. |
| Nothing recorded which data, library versions, or code produced a result file. | The CSVs have the accuracies but no versions, checksums, or commit. | `run-manifest.json`, written by the main entry point. |
| Leakage control was tested for the MLP only. | `test_mlp.py` checks the MLP's vocabulary; the project guidelines require the rule for every model, and logistic regression and Naive Bayes had no check. | `test_no_evaluation_leakage.py` records the documents every scikit-learn vectorizer is fitted on while any registered model trains, and fails if one is an evaluation review. It skips models that are not implemented and picks them up automatically when they are. It cannot see a vocabulary built without a scikit-learn vectorizer (stated in the file). |
| The data assumptions were prose in the README only. | Balance and labels were claimed, never tested by the code. | `check_reviews` runs before the long experiment and stops on broken data. |
| Differences between models had no measure of evaluation-set sampling error. | Only the spread over three seeds was reported. | `uncertainty.py` (section 6). |
| The only baseline ignores the text. | The majority-class control scores 0.5 in every experiment, including every stress level. | Optional nearest-centroid baseline (section 5). |
| The saved main results are out of date. | `validation-results.csv` and `test-results.csv` still list the MLP as `not_implemented`. | Not changed. Re-run `uv run ml-semester-project` once logistic regression and Naive Bayes exist. |

Effect of the fix, measured by re-running the MLP training-size sweep with the
main entry point: the nine other sizes reproduce the saved accuracies exactly
(27 runs compared, difference 0.0). At 70% the subset has one more review and is
a different random draw, so the three seed accuracies move by 0.0008, 0.0004,
and 0.0028. Saved result files that still show 15,749 are replaced the next time
the main entry point or `mlp_training_size` runs.

Data check results (both files, from `check_datasets`): no missing values, no
empty reviews, labels only 0 and 1, 12,500 reviews per class in each file. 96
training and 199 test reviews repeat a text from earlier in the same file, and
123 test reviews also appear in the training file, always with the same label.
These are reported, not removed, as the README already states.

## 3. Training sizes

The ten fractions give 2,250 to 22,500 reviews in steps of 2,250 on the
22,500-review validation pool. The smallest size is therefore 2,250 reviews. The
harness accepts any fraction, so a smaller size is a change to
`ExperimentPlan.training_fractions`, for example `(0.01, 0.02, 0.05, ...)`, which
gives 225, 450, and 1,125 reviews (tested). It is not enabled by default because
it changes every training-size result and needs a team decision (section 7).

## 4. Run record

`build_manifest` stores, for the run that wrote the result files:

- `data`: SHA-256 of both data files, the check summary, the test/train overlap;
- `code`: git commit and whether tracked files had uncommitted changes;
- `environment`: Python, platform, and versions of numpy, pandas, scikit-learn,
  scipy, pyarrow, altair;
- `plan`: split seed, repeat seeds, training fractions, model names;
- `partitions`: validation rows, pool rows, and the rows each training fraction
  really has;
- `features` and `experiments`: the reference feature settings, the
  vocabulary-stress levels, and the two feature sets of the ablation, read from
  the modules that run those experiments;
- `model_settings` (the MLP's settings; the owners of the other models can add
  theirs in `main`), and `runtime_seconds`.

## 5. Nearest-centroid baseline

The majority-class control cannot show how a model reacts to fewer data or fewer
words, because it never reads a review. The nearest-centroid classifier is the
smallest model that does. It averages the TF-IDF vectors of each class and labels
a review with the closer average. It has no hyperparameters and no randomness, so
it needs no tuning budget and its seed-to-seed standard deviation is zero at full
data. scikit-learn's `NearestCentroid` converts the matrix to a dense array
(about 8 GB here), so `SparseNearestCentroid` computes the same distances on the
sparse matrix; a test checks that the predictions are identical.

It is in the default `ExperimentPlan.model_names`, so it appears in every
experiment and figure. Removing `"nearest_centroid"` from that tuple takes it out
again; nothing else depends on it.

Results with the team's own experiment code, full data (test set, mean over
three seeds; interval = bootstrap 95% over the 25,000 test reviews):

| Setting | Majority control | Nearest centroid | MLP (team's saved results) | MLP minus centroid, 95% interval |
| --- | --- | --- | --- | --- |
| Unigram | 0.500 | 0.805 [0.800, 0.810] | 0.885 [0.881, 0.889] | +8.0 points [7.5, 8.5] |
| Unigram + bigram | 0.500 | 0.832 [0.827, 0.836] | 0.906 [0.903, 0.909] | +7.4 points [7.0, 7.9] |

Training size (validation set, unigram): the centroid scores 0.803 with 2,250
reviews and 0.801 with 22,500, so more data does not help it, while the MLP rises
from 0.847 to 0.903 (`mlp-training-size-summary.csv`). A model that is flat
because it cannot learn more is not "reliable" in a useful sense; read stability
together with the accuracy level.

Rare-word removal (test set, `min_document_frequency` k removes words that occur
in fewer than k training reviews):

| k | 1 | 10 | 30 | 100 | 300 | 1000 | 3000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nearest centroid | 0.805 | 0.808 | 0.813 | 0.816 | 0.815 | 0.791 | 0.726 |
| MLP | 0.885 | 0.884 | 0.885 | 0.885 | 0.873 | 0.843 | 0.757 |
| MLP minus centroid (points) | 8.0 | 7.6 | 7.1 | 6.9 | 5.8 | 5.2 | 3.1 |

Every difference in the last row has a 95% interval that excludes zero. The
centroid gains about 1 point when the rarest words are removed and then falls
like the MLP, so the gap between the two models shrinks as the vocabulary is
cut. These numbers describe two models only; logistic regression and Naive Bayes
do not exist yet.

## 6. Reading the intervals

The seed standard deviation (already in the summary files) says how much a model
changes when it is trained again. The bootstrap interval says how much the
accuracy would change with a different set of 25,000 reviews. They answer
different questions and neither includes the other. For a comparison of two
models the same resampled reviews are used for both, so the interval is for the
difference and is much narrower than two separate intervals (tested).

```bash
uv run python -m ml_semester_project.uncertainty_report                  # models, test set
uv run python -m ml_semester_project.uncertainty_report \
    --predictions ngram-ablation-predictions.parquet \
    --compare features --group model_name                                # unigram vs bigram per model
uv run python -m ml_semester_project.uncertainty_report \
    --predictions vocabulary-stress-predictions.parquet \
    --group min_document_frequency                                       # models at each stress level
```

Example from the saved ablation predictions: for the MLP, adding bigrams raises
test accuracy by 2.1 points, 95% interval [1.8, 2.3].

## 7. Decisions the team still has to confirm

- Whether `nearest_centroid` stays in the default model list (it was added by a
  one-line change). It needs no tuning, and running it through the training-size sweep, the stress test, and the
  ablation took 2, 4, and 3 minutes (measured with all three running at once on
  2 cores, together with the control).
- Whether to add training sizes below 10%, which the research question
  ("when training data shrink") may call for.
- Whether to report bootstrap intervals in the final tables next to the seed
  standard deviation.
- The items already listed in `docs/mlp-vocabulary-ngram-experiments.md`
  (section 13): tuning budget, shared features, primary metric, test reporting.

## 8. Limits

- The intervals cover the evaluation reviews only, not the choice of training
  reviews, and they assume the reviews are independent. The duplicated reviews
  in section 2 break that slightly.
- The validation set shares movies with the training pool, so validation
  accuracy is higher than test accuracy (as in the README).
- Only the MLP and the two baselines exist, so no statement here ranks the four
  required models.
- The manifest records `model_settings` for the MLP only until the other models
  are added.

## 9. What was run to check this work

Run:

- All unit tests: 105 pass, 2 skipped (the 55 already on `main` plus 50 new
  ones). The two skips are the leakage check for logistic regression and Naive
  Bayes, which are not implemented yet.
- The main entry point (`uv run ml-semester-project`) in a scratch copy of the
  repository, with the MLP and the control: 193 seconds, `run-manifest.json`
  written, the checksums in it equal the ones in the README, and the results
  described in section 2.
- The nearest-centroid baseline through the training-size sweep, the vocabulary
  stress test, and the n-gram ablation on the full data (outputs were used for
  section 5 and not committed).
- The accuracies that `uncertainty.py` computes from the saved prediction files
  against the team's `*-summary.csv` files: 47 groups (every model and condition
  in the stress, ablation, and training-size files, validation and test), largest
  difference 1e-16.
- The data checks against the two real data files (section 2).

Not run:

- Logistic regression and Naive Bayes, which are not implemented yet. The
  manifest, the checks, the intervals, and the baseline do not depend on them.
- Nothing was run on another machine or operating system.

## 10. Assistance disclosure

The code, the experiment runs, and this document were produced with Claude
(Anthropic), a generative AI assistant, working at the direction of the team
member who owns this part. The project guidelines ask for the use of generative
AI to be disclosed, so this should also be stated in the team report. The team
member should be able to explain each function before presenting it.
