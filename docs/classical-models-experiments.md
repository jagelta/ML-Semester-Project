# Logistic regression, Naive Bayes, and the results for all models

> **Update, December 5, 2026:** the random forest is merged and every experiment
> was re-run with the six models. The tables below describe the date this note
> was written; the current tables are in
> [all-models-rerun.md](all-models-rerun.md).

Design notes and results for the classical models (Ritik Nehra). Written on
December 4, 2026 against the team's `main` (commit `29ad77c`).

Numbers come from files in `src/ml_semester_project/output/`. Accuracy is the
mean over the three repeat seeds (420, 421, 422). A bracket is a bootstrap 95%
interval over the evaluation reviews.

## 1. What this covers

| Task | Code |
| --- | --- |
| Logistic regression | `models/logistic_regression.py` |
| Naive Bayes | `models/naive_bayes.py` |
| Hyperparameter search for both | `classical_tuning.py` |
| Training-size results for all models | `training_size_summary.py`, figure `figures/training-size-all-models` |
| Vocabulary tests for all models | the existing `vocabulary_stress.py`, `ngram_ablation.py`, `error_analysis.py` |

The four required models are the majority baseline, logistic regression, the
MLP, and Naive Bayes. The nearest-centroid baseline is shown as an extra.

## 2. The two models

Both are a scikit-learn pipeline of the shared features (`features.py`) and a
classifier, fit on the training reviews only. Neither uses random numbers.

| | Logistic regression | Naive Bayes |
| --- | --- | --- |
| Input | TF-IDF | Word counts |
| Classifier | `LogisticRegression`, L2 penalty, L-BFGS | `MultinomialNB` |
| Tuned | `C` (smaller means a stronger penalty) | `alpha` (additive smoothing) |
| Selected | **C = 3** | **alpha = 0.01** |

Both use the same tokens and vocabulary as the MLP, so a difference in accuracy
comes from the model and, for Naive Bayes, from counting instead of TF-IDF.
Counts are the usual input of multinomial Naive Bayes; this was chosen before
anything was scored and TF-IDF input was not tried.

## 3. Hyperparameter search

The protocol is the MLP's: nine configurations per model, written down before
scoring; trained on the 22,500-review training partition with the three seeds;
scored on the 2,500 validation reviews; highest mean wins, ties go to the one
listed first. The test file is not opened.

| C (logistic regression) | 0.01 | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 | 30 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation accuracy | 0.816 | 0.834 | 0.864 | 0.880 | 0.893 | **0.898** | 0.891 | 0.887 | 0.885 |

| alpha (Naive Bayes) | 0.01 | 0.03 | 0.1 | 0.3 | 1 | 3 | 10 | 30 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation accuracy | **0.854** | 0.853 | 0.852 | 0.853 | 0.852 | 0.850 | 0.845 | 0.839 | 0.827 |

- The best `C` is inside the range, so the range was wide enough.
- The best `alpha` is the smallest value tried. The five values from 0.01 to 1
  are within 0.16 points (4 of 2,500 reviews), so the choice among them is not
  meaningful. The range was not extended, to keep the budget at nine.

## 4. Training size

Validation accuracy (`training-size-summary.csv`, mean ± sample std):

| Training reviews | Logistic regression | MLP | Naive Bayes | Nearest centroid |
| --- | --- | --- | --- | --- |
| 2,250 | 0.853 ± 0.003 | 0.847 ± 0.006 | 0.817 ± 0.007 | 0.803 ± 0.005 |
| 4,500 | 0.876 ± 0.006 | 0.873 ± 0.003 | 0.832 ± 0.005 | 0.807 ± 0.006 |
| 6,750 | 0.882 ± 0.004 | 0.882 ± 0.003 | 0.839 ± 0.002 | 0.806 ± 0.005 |
| 9,000 | 0.884 ± 0.004 | 0.885 ± 0.007 | 0.842 ± 0.006 | 0.805 ± 0.004 |
| 11,250 | 0.886 ± 0.002 | 0.886 ± 0.005 | 0.844 ± 0.004 | 0.805 ± 0.003 |
| 13,500 | 0.894 ± 0.003 | 0.895 ± 0.003 | 0.847 ± 0.004 | 0.804 ± 0.001 |
| 15,750 | 0.892 ± 0.001 | 0.896 ± 0.002 | 0.847 ± 0.003 | 0.802 ± 0.002 |
| 18,000 | 0.894 ± 0.002 | 0.899 ± 0.001 | 0.850 ± 0.002 | 0.802 ± 0.002 |
| 20,250 | 0.897 ± 0.001 | 0.901 ± 0.003 | 0.850 ± 0.003 | 0.802 ± 0.002 |
| 22,500 | 0.898 ± 0.000 | 0.904 ± 0.002 | 0.854 ± 0.000 | 0.801 ± 0.000 |
| Test, 25,000 | **0.890** | 0.885 | 0.810 | 0.805 |

The majority baseline is 0.500 everywhere.

- From all the data down to one tenth, logistic regression loses 4.5 points, the
  MLP 5.6, and Naive Bayes 3.7.
- The MLP loses 1.1 points more than logistic regression [0.2, 2.0]. Naive Bayes
  loses 0.9 points less than logistic regression, but that interval contains zero
  [-0.4, 2.2]. (Both computed from `validation-predictions.parquet`.)
- Naive Bayes is lowest of the three at every size: logistic regression is 3.6 to
  4.7 points ahead of it, and each of those intervals excludes zero.
- Logistic regression and the MLP cannot be told apart on validation at any size:
  every interval of their difference contains zero
  (`validation-paired-differences.csv`).
- The sweep is evaluated on validation only. The test set is used at full size.

## 5. Vocabulary stress test (rare-word removal)

Words that occur in fewer than k training reviews are deleted from training and
evaluation reviews, and every model is retrained. Test set
(`vocabulary-stress-summary.csv`, figure `figures/vocabulary-stress`):

| k | 1 | 10 | 30 | 100 | 300 | 1000 | 3000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Unigram features left | 27,271 | 18,522 | 9,260 | 3,832 | 1,559 | 522 | 175 |
| Logistic regression | 0.890 | 0.888 | 0.887 | 0.884 | 0.877 | 0.843 | 0.759 |
| MLP | 0.885 | 0.884 | 0.885 | 0.885 | 0.873 | 0.843 | 0.757 |
| Naive Bayes | 0.810 | 0.817 | 0.825 | 0.829 | 0.820 | 0.790 | 0.707 |
| Nearest centroid | 0.805 | 0.808 | 0.813 | 0.816 | 0.815 | 0.791 | 0.726 |

Share of test predictions that differ from the model's own run at k = 1:

| k | 10 | 30 | 100 | 300 | 1000 | 3000 |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.9% | 1.8% | 3.4% | 5.8% | 10.6% | 20.3% |
| MLP | 3.2% | 4.2% | 5.9% | 8.6% | 12.8% | 21.7% |
| Naive Bayes | 3.4% | 5.8% | 8.5% | 10.7% | 14.2% | 21.3% |

- Logistic regression and the MLP hardly change until k = 100 and then lose about
  13 points by k = 3000. Logistic regression is ahead of the MLP by up to 0.5
  points at k = 1, 10, 30 and 300 (intervals exclude zero) and tied at k = 100,
  1000 and 3000.
- Naive Bayes **gains** up to 1.9 points on the test set when rare words are
  removed (k = 100), then falls and ends lowest of all text models.
- It stays 5 to 8 points behind logistic regression at every level.
- On validation Naive Bayes does not gain: it falls from the start
  (0.854, 0.845, 0.840, 0.837, 0.818, 0.779, 0.715).

**Why Naive Bayes behaves differently (a likely explanation, not tested).** Its
validation accuracy is 4.4 points above its test accuracy at k = 1, far more
than for logistic regression (0.8) or the MLP (1.8). The gap shrinks as rare
words go (2.8 points at k = 10, 0.9 at k = 100). Validation reviews share movies
with the training reviews and test reviews do not. With very little smoothing,
a rare word such as a name gets a strong weight, which helps on the same movies
and misleads on others. It also means the validation search may favor a smaller
`alpha` than would be best for new movies. We did not check this against the
test set, which is reserved for final reporting.

## 6. Unigrams versus unigrams plus bigrams

(`ngram-ablation-summary.csv`, figure `figures/ngram-ablation`)

| Model | Test, unigram | Test, + bigram | Gain (points) |
| --- | --- | --- | --- |
| Logistic regression | 0.890 | 0.905 | +1.5 [1.2, 1.8] |
| MLP | 0.885 | 0.906 | +2.1 [1.8, 2.3] |
| Naive Bayes | 0.810 | 0.856 | +4.6 [4.2, 4.9] |
| Nearest centroid | 0.805 | 0.832 | +2.6 [2.4, 2.9] |

With bigrams, logistic regression and the MLP are tied on the test set
(difference -0.12 points, interval [-0.35, 0.10]; computed from
`ngram-ablation-predictions.parquet`).

## 7. Error analysis (test set, reference setting)

| Error rate (%) | Logistic regression | MLP | Naive Bayes | Nearest centroid |
| --- | --- | --- | --- | --- |
| All reviews | 11.0 | 11.5 | 19.0 | 19.5 |
| Fewest to most rare words (Q1, Q4) | 9.9, 12.9 | 10.0, 14.0 | 18.5, 21.3 | 17.4, 22.4 |
| Mixed positive and negative words (Q2, Q4) | 5.3, 18.4 | 5.4, 19.4 | 7.8, 34.1 | 10.3, 31.8 |
| Bigram change in the most mixed quarter (points) | -2.6 | -4.2 | -9.0 | -4.3 |

Mixed reviews are the main weakness of every model, and much more so for Naive
Bayes and the nearest centroid than for the other two. Counting negation cues shows little effect for logistic regression
and the MLP.

## 8. Which model is most reliable?

On these results, **logistic regression** is the safest choice:

- highest test accuracy at the reference setting (0.890), 0.5 points ahead of
  the MLP [0.2, 0.7] and 8.0 ahead of Naive Bayes [7.5, 8.5];
- not significantly behind the MLP at any training size (validation) or stress
  level (test);
- loses less than the MLP when training data shrink;
- changes fewer predictions than the MLP or Naive Bayes when words are removed;
- uses no random numbers, and one run takes about as long as Naive Bayes and
  less than the MLP.

The MLP is close to it everywhere, gains more from bigrams, and is ahead on
validation at large training sizes (not significantly). "Reliable" can also be
read as "loses the least": by that reading Naive Bayes and the nearest centroid
drop less under stress, but both start about 8 points lower and stay behind
logistic regression at every level. The team should state which meaning the report uses.

## 9. Checks

| Check | Result |
| --- | --- |
| Naive Bayes written by hand with NumPy, from raw text | Identical predictions on all 25,000 test reviews |
| Logistic regression on TF-IDF computed by hand, same solver | Identical predictions on all 25,000 test reviews |
| The same with a different solver (liblinear) | 99.3% identical; accuracy 0.890 |
| Shuffled training labels (validation) | Naive Bayes: mean 0.499 over 20 shuffles. Logistic regression: 0.494 to 0.506 over 3 |
| Training and validation partitions share reviews? | No |
| Vocabulary fit on training reviews only? | Yes, for every model (`tests/test_no_evaluation_leakage.py`) |
| Reference setting gives the same predictions in the three experiments? | Yes: 0 of 412,500 differ |
| Convergence warnings in the search | None |
| MLP numbers compared with the saved Linux results | Same to within 0.00003, except the 70% training size (15,750 instead of 15,749 reviews since the subset fix) |

## 10. Limits

- Training sizes are 10% to 100%. Smaller sizes were not run (open team
  decision).
- Training-size comparisons rest on 2,500 validation reviews that share movies
  with the training reviews.
- Hyperparameters were tuned once, at full data with unigrams, and reused.
- One hyperparameter per classical model. Penalty type, TF-IDF input for Naive
  Bayes, and binary counts were not tried.
- Earlier result files in the repository listed logistic regression at 0.884 and
  Naive Bayes at 0.832 on the test set. They came from a run whose code was
  never committed; its settings are unknown and its files are now replaced.
- `mlp-training-size-*` files were not re-run and still show 15,749 reviews at
  70%. `training-size-summary.csv` has the current numbers.

## 11. Changes to shared files

- `__init__.py`: records the settings of both models in the run manifest.
- `visualize_analysis.py`: adds the all-model training-size figure; in the bigram
  figure, unigram values now sit below the line so that labels do not overlap.
- `tests/test_no_evaluation_leakage.py`: also requires both models to be seen by
  the check.
- The all-model result files, predictions, and figures were re-run on macOS
  (Apple silicon). The MLP tuning and MLP training-size files were not.

## 12. What was run

On one macOS machine, Python 3.13.18, with the locked package versions:
`classical_tuning`, the main entry point, `training_size_summary`,
`vocabulary_stress`, `ngram_ablation`, `error_analysis`, the four
`uncertainty_report` variants, `visualize_analysis`, and 120 unit tests (all
pass, none skipped). The checks in section 9 were run with separate scripts that
are not part of the repository.

After the code was committed, the main entry point was run again: every result
file and chart came out identical, and `run-manifest.json` records that commit
with no uncommitted changes. The other experiments ran just before the commit
with the same model and experiment code.

## 13. Assistance disclosure

The code, the experiment runs, and this document were produced with Claude
(Anthropic), a generative AI assistant, working at Ritik Nehra's direction. The
project guidelines ask for the use of generative AI to be disclosed, so this
should also be stated in the team report. Be able to explain each function
before presenting it.
