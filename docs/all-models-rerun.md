# All six models: merged code and full re-run

Notes for the merge and the re-run of every experiment (Erik Vera). Written on
December 5, 2026. The tables below describe the original run. The
[current results](../README.md#results) come from the rerun after filtering
exact review overlaps.

## 1. What was merged

`main` had the random forest (commit `135b69c`) and Ritik's branch
`ritik/classical-models` had logistic regression and Naive Bayes (commit
`53da02d`). Both started from `29ad77c` on the same night, so neither contained
the other, and the result files of each lacked the other's models.

- Merge commit `96b08d4`. One conflict, in the main entry point (`__init__.py`):
  both sides added model imports and settings for the run manifest. Both were
  kept.
- No other code was changed. All 121 unit tests pass.

## 2. What was run

Everything, on one machine (2-core Linux, Python 3.13.18, the locked package
versions), from the merge commit:

| Step | Command | Time |
| --- | --- | --- |
| Logistic regression and Naive Bayes search | `classical_tuning` | 6 min |
| MLP search | `mlp_tuning` | 13 min |
| Random forest search, training-size sweep, final test | `ml-semester-project` | 28 min |
| Training-size summary | `training_size_summary` | seconds |
| MLP training-size run | `mlp_training_size` | 4 min |
| Vocabulary stress test | `vocabulary_stress` | 52 min |
| Unigram versus unigram+bigram ablation | `ngram_ablation` | 28 min |
| Error analysis | `error_analysis` | 1 min |
| Intervals and paired comparisons | `uncertainty_report`, four variants | 2 min |
| Figures | `visualize_analysis` | seconds |
| Unit tests | `unittest discover` | seconds |

Two commands ran at the same time, so the times are upper bounds and the
`fit_seconds` and `run_seconds` columns of this run should not be compared with
earlier runs.

## 3. Results with the six models

Accuracy is the mean over seeds 420, 421 and 422. A bracket is a bootstrap 95%
interval over the evaluation reviews.

### 3.1 Final test (trained on all 25,000 training reviews)

| Model | Test accuracy | Std over seeds | 95% interval |
| --- | --- | --- | --- |
| Logistic regression | 0.8901 | 0.0000 | [0.886, 0.894] |
| MLP | 0.8855 | 0.0007 | [0.881, 0.889] |
| Random forest | 0.8367 | 0.0005 | [0.833, 0.841] |
| Naive Bayes | 0.8099 | 0.0000 | [0.805, 0.815] |
| Nearest centroid | 0.8054 | 0.0000 | [0.800, 0.810] |
| Majority class | 0.5000 | 0.0000 | [0.494, 0.506] |

| Paired difference (points) | Difference | 95% interval |
| --- | --- | --- |
| Logistic regression minus MLP | +0.47 | [0.23, 0.69] |
| MLP minus Random forest | +4.87 | [4.49, 5.27] |
| Random forest minus Naive Bayes | +2.68 | [2.22, 3.15] |
| Naive Bayes minus Nearest centroid | +0.46 | [0.01, 0.93] |

Every one of these intervals excludes zero.

### 3.2 Training size (validation set)

| Model | 2,250 reviews (10%) | 11,250 (50%) | 22,500 (100%) | Change at 10% (points) |
| --- | --- | --- | --- | --- |
| Logistic regression | 0.853 ± 0.003 | 0.885 | 0.898 | -4.5 |
| MLP | 0.847 ± 0.006 | 0.886 | 0.903 | -5.6 |
| Random forest | 0.802 ± 0.003 | 0.828 | 0.831 | -2.9 |
| Naive Bayes | 0.817 ± 0.007 | 0.844 | 0.854 | -3.7 |
| Nearest centroid | 0.803 ± 0.005 | 0.805 | 0.801 | +0.3 |

On validation Naive Bayes is above the random forest at every size, and on the
test set it is below it. Naive Bayes reads 4.4 points higher on validation than on
test (validation reviews share movies with the training reviews); the random
forest reads 0.6 points lower.

### 3.3 Vocabulary stress test (test set)

Words seen in fewer than k training reviews are removed from training and test
reviews, and every model is retrained.

| k | 1 | 10 | 30 | 100 | 300 | 1,000 | 3,000 | Change at 1,000 | Change at 3,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Unigram features left | 27,271 | 18,522 | 9,260 | 3,832 | 1,559 | 522 | 175 | | |
| Logistic regression | 0.890 | 0.888 | 0.887 | 0.884 | 0.877 | 0.843 | 0.758 | -4.7 | -13.2 |
| MLP | 0.885 | 0.884 | 0.885 | 0.885 | 0.873 | 0.843 | 0.757 | -4.3 | -12.8 |
| Random forest | 0.837 | 0.837 | 0.837 | 0.837 | 0.835 | 0.814 | 0.740 | -2.3 | -9.6 |
| Naive Bayes | 0.810 | 0.818 | 0.825 | 0.829 | 0.820 | 0.790 | 0.707 | -2.0 | -10.3 |
| Nearest centroid | 0.805 | 0.808 | 0.813 | 0.816 | 0.815 | 0.791 | 0.726 | -1.4 | -7.9 |

Share of test predictions that differ from the model's own run at k = 1, and the
share on which two runs with different seeds already disagree at k = 1:

| k | 10 | 30 | 100 | 300 | 1,000 | 3,000 | Seed disagreement |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.8% | 1.8% | 3.4% | 5.8% | 10.6% | 20.3% | 0.0% |
| MLP | 3.2% | 4.2% | 5.9% | 8.6% | 12.7% | 21.7% | 2.7% |
| Random forest | 8.5% | 8.7% | 9.2% | 9.9% | 12.5% | 20.2% | 8.6% |
| Naive Bayes | 3.4% | 5.8% | 8.5% | 10.7% | 14.2% | 21.3% | 0.0% |
| Nearest centroid | 0.8% | 1.8% | 2.7% | 3.9% | 6.9% | 14.3% | 0.0% |

The random forest changes about as many predictions from seed to seed as from
k = 1 to k = 300, so its changes up to that level are mostly seed noise.

### 3.4 Unigrams versus unigrams plus bigrams (test set)

| Model | Unigram | + bigram | Gain in points [95% interval] |
| --- | --- | --- | --- |
| Logistic regression | 0.8901 | 0.9048 | +1.47 [1.20, 1.76] |
| MLP | 0.8855 | 0.9061 | +2.06 [1.78, 2.34] |
| Random forest | 0.8367 | 0.8471 | +1.03 [0.79, 1.31] |
| Naive Bayes | 0.8099 | 0.8556 | +4.56 [4.22, 4.91] |
| Nearest centroid | 0.8054 | 0.8318 | +2.64 [2.37, 2.92] |

With bigrams, logistic regression minus the MLP is -0.13 points
[-0.35, 0.09]: a tie (computed from
`ngram-ablation-predictions.parquet` with `uncertainty.paired_differences`).

### 3.5 Error analysis (test set, error rate in %)

| Model | All | Mixed Q2 | Mixed Q4 | Mixed Q4, bigrams | Rare words Q1 | Rare words Q4 | Negation, range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 11.0 | 5.3 | 18.3 | 15.8 | 9.9 | 12.9 | 10.6 to 11.3 |
| MLP | 11.5 | 5.4 | 19.4 | 15.2 | 10.0 | 14.0 | 11.0 to 11.9 |
| Random forest | 16.3 | 7.7 | 27.9 | 25.6 | 14.8 | 18.1 | 15.3 to 16.9 |
| Naive Bayes | 19.0 | 7.8 | 34.1 | 25.1 | 18.5 | 21.3 | 17.3 to 20.4 |
| Nearest centroid | 19.5 | 10.3 | 31.8 | 27.5 | 17.4 | 22.4 | 18.3 to 20.6 |

## 4. Are these the numbers we had?

Compared with the result files of `ritik/classical-models` (macOS run of
December 4) and with the MLP files of November 18:

| Model | Result |
| --- | --- |
| MLP | Identical in every validation and test run, and the same nine tuning results |
| Naive Bayes, nearest centroid, majority class | Identical |
| Logistic regression | 6 of 30 validation runs differ by at most 7 of 2,500 reviews, and 2 of 3 test runs by 2 of 25,000 reviews. The model uses no random numbers, but the solver ends at very slightly different weights when the processor or the order of the training rows changes (each seed shuffles the rows), and a few reviews near the decision boundary change side. The selected C is the same (3) and the test mean is 0.8901 in both |
| Random forest | New: it had no saved results before this run |

`mlp-training-size-*` now uses 15,750 reviews at 70% (it was 15,749 before the
subset fix).

## 5. Open points for the team

1. **Tuning budget of the random forest.** It was searched with
   5 configurations; logistic regression, Naive Bayes and the MLP with 9.
   The guidelines define a comparable budget as the same number of
   configurations per model. The five tried ones are the centre and the arms of
   a 3 x 3 grid (depth 20, 40, 60 by leaf size 1, 2, 5). As a side check I scored
   the four missing corners the same way (validation only, nothing saved in
   `output/`):

   | max_depth | min_samples_leaf | Validation accuracy | |
   | --- | --- | --- | --- |
   | 40 | 2 | 0.8311 ± 0.0029 | in the search, selected |
   | 60 | 2 | 0.8305 ± 0.0060 | in the search |
   | 40 | 1 | 0.8305 ± 0.0050 | in the search |
   | 40 | 5 | 0.8297 ± 0.0023 | in the search |
   | 20 | 2 | 0.8191 ± 0.0056 | in the search |
   | 60 | 5 | 0.8336 ± 0.0024 | side check only |
   | 60 | 1 | 0.8305 ± 0.0022 | side check only |
   | 20 | 1 | 0.8223 ± 0.0048 | side check only |
   | 20 | 5 | 0.8196 ± 0.0014 | side check only |

   With all nine, depth 60 and leaf 5 would be selected. Its lead over the
   current choice is 0.25 points (6 of 2,500 reviews), inside the seed spread,
   but the selected setting and so every random forest number would change a
   little. If the team adds the four configurations, the experiments have to be
   run once more.
2. **Run manifest.** `run-manifest.json` records the merge commit `96b08d4` and
   `uncommitted_changes: true`. The code was exactly that commit. The flag is
   true because the main entry point rewrites tracked result files before it
   writes the manifest, and the random forest search stores wall-clock seconds,
   so a second run cannot come out byte-identical.
3. **Older notes.** `classical-models-experiments.md` has the tables for five
   models and `mlp-vocabulary-ngram-experiments.md` for two. This note has the
   six-model tables. There is no design note for the random forest yet.
4. **Old learning-curve pages.** The six `*-learning-curve.html` files in
   `output/` are not written by any command of the current code. They come from
   commit `1607fe2` (November 29) and show the models before tuning (for example
   logistic regression at 0.889 with all the data, against 0.898 now). I left
   them as they are. I suggest deleting them, because the current figure is
   `figures/training-size-all-models.*`.
