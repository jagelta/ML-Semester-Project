# ML-Semester-Project

Team 1 semester project: sentiment analysis on IMDb movie reviews.

**Research question.** Which text model remains most reliable when training data
shrink or the vocabulary changes?

**Models compared.** Two baselines (majority class and nearest centroid),
logistic regression, an MLP with one to three hidden layers, Naive Bayes, and a
random forest as the optional extension. All of them plug into one experiment
harness, so they share the data split, the seeds, and the metrics.

## Dataset

IMDb Large Movie Review Dataset (Maas et al., 2011), Hugging Face copy
[`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb),
configuration `plain_text`. The two labeled files are stored in
`src/ml_semester_project/data/`, so the experiments run offline.

| File | Reviews | Labels | SHA-256 |
| --- | --- | --- | --- |
| `train-00000-of-00001.parquet` | 25,000 | 12,500 negative, 12,500 positive | `db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c` |
| `test-00000-of-00001.parquet` | 25,000 | 12,500 negative, 12,500 positive | `b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da` |

- Columns: `text` (the review) and `label` (0 = negative, 1 = positive).
- The checksums match the files published in the Hugging Face repository
  (checked on November 18, 2026). The `unsupervised` split is not used.
- Known properties of the data: 96 training reviews and 199 test reviews repeat
  a text that appears earlier in the same file, and 123 test reviews have an
  identical copy in the training file. The runner removes all 123 matching
  training rows before tuning or fitting. It keeps the original test reviews
  and review IDs. After the validation split, 22 rows matching validation text
  are removed from the fitting pool.
- The dataset authors split training and test by movie. The harness splits
  training and validation by review, so those partitions may share movies.

Citation:

```bibtex
@InProceedings{maas-EtAl:2011:ACL-HLT2011,
  author    = {Maas, Andrew L. and Daly, Raymond E. and Pham, Peter T. and Huang, Dan and Ng, Andrew Y. and Potts, Christopher},
  title     = {Learning Word Vectors for Sentiment Analysis},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies},
  year      = {2011},
  address   = {Portland, Oregon, USA},
  publisher = {Association for Computational Linguistics},
  pages     = {142--150},
  url       = {http://www.aclweb.org/anthology/P11-1015}
}
```

## Setup

The project uses Python 3.13 and [uv](https://docs.astral.sh/uv/). The exact
package versions are locked in `uv.lock`.

```bash
uv sync
```

Without uv, the same versions are listed in `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

Versions used for the saved results: Python 3.13.5, scikit-learn 1.9.1,
NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1, PyArrow 26.0.1, Altair 6.3.0.

## Experimental protocol

| Decision | Setting |
| --- | --- |
| Primary metric | Accuracy. The test set is balanced, so chance is 0.5. Macro precision, recall, F1, and the confusion matrix are saved too. |
| Validation set | Stratified 10% of the filtered training file, `split_seed = 420` (22,367 training reviews, 2,488 validation reviews) |
| Test set | The separate test file is used for held-out evaluation. Its text is also used to detect exact overlaps before tuning. |
| Repeat seeds | 420, 421, 422. Results are reported as mean ± sample standard deviation over the three runs. |
| Reference setting | Full training data, unchanged review text, unigram features, each model's selected hyperparameters |
| One factor at a time | Every experiment changes one thing from the reference setting. |
| Tuning | Nine settings per tuned model, ranked by mean validation accuracy over the three seeds. The selected settings are reused across the experiments. |

At full size, validation models train on 22,367 filtered reviews. Final test
models train on all 24,877 eligible training reviews and score all 25,000 test
reviews.

## Running the experiments

Run the commands from the repository root. Times are for a 2-core CPU without a
GPU, with the six models.

| Step | Command | Time | Models |
| --- | --- | --- | --- |
| Logistic regression and Naive Bayes hyperparameter search (validation only) | `uv run python -m ml_semester_project.classical_tuning` | about 6 min (2 min on a 12-core Mac) | logistic regression, Naive Bayes |
| Random forest hyperparameter search, training-size sweep, and final test | `uv run ml-semester-project` | about 30 min | all |
| Training-size summary (reads the main results) | `uv run python -m ml_semester_project.training_size_summary` | seconds | all |
| MLP hyperparameter search (validation only) | `uv run python -m ml_semester_project.mlp_tuning` | about 10 min | MLP |
| MLP training-size run, saved in its own files | `uv run python -m ml_semester_project.mlp_training_size` | about 4 min | MLP |
| Vocabulary stress test (rare-word removal) | `uv run python -m ml_semester_project.vocabulary_stress` | about 50 min | all |
| Unigram versus unigram+bigram ablation | `uv run python -m ml_semester_project.ngram_ablation` | about 30 min | all |
| Error analysis (reads the two previous results) | `uv run python -m ml_semester_project.error_analysis` | under 1 min | all |
| Confidence intervals and paired model comparisons (read saved predictions) | `uv run python -m ml_semester_project.uncertainty_report` | seconds | all |
| Figures | `uv run --with vl-convert-python python -m ml_semester_project.visualize_analysis` | under 1 min | all |
| Unit tests | `uv run python -m unittest discover -s tests -t tests` | seconds | |

A model that is not implemented yet is recorded with status `not_implemented`
and the experiments continue with the others. Re-running a command after a model
is added fills in its rows.

The figures command writes interactive HTML files. With the optional
`vl-convert-python` package (added by `--with` above, without changing the
project dependencies) it also writes PNG and PDF files for slides and LaTeX.

## Results

The archived results in [`src/ml_semester_project/output/`](src/ml_semester_project/output/)
are from the rerun after filtering exact review overlaps. The test accuracies
below are means over seeds 420, 421, and 422.

| Model | Selected setting | Test accuracy |
| --- | --- | ---: |
| MLP | One hidden layer of 32 units, learning rate 0.001, L2 penalty 0.0001 | 88.34% |
| Logistic regression | C = 10 | 88.19% |
| Random forest | Maximum depth 80, minimum 2 samples per leaf, 100 trees | 83.83% |
| Naive Bayes | Alpha = 1 | 81.56% |
| Nearest centroid | No tuning | 80.48% |
| Majority class | No tuning | 50.00% |


| Files | Content |
| --- | --- |
| `validation-results.csv`, `test-results.csv`, `master-*.html`, `<model>-*.html` | Main entry point: training-size sweep and final test evaluation for all models |
| `validation-predictions.parquet`, `test-predictions.parquet` | Main entry point: one row per review and run, with the review text. Written locally, not tracked in git (see the note below). |
| `mlp-tuning-results.csv`, `mlp-tuning-summary.csv` | The nine MLP configurations, per seed and ranked |
| `logistic-regression-tuning-*.csv`, `naive-bayes-tuning-*.csv` | The nine configurations of each classical model, per seed and ranked |
| `random-forest-tuning-*.csv` | The nine random forest configurations, per seed and ranked (written by the main entry point) |
| `training-size-summary.csv` | Every model at the ten training sizes (validation) and at full size (test) |
| `mlp-training-size-results.csv`, `mlp-training-size-summary.csv`, `mlp-training-size-predictions.parquet` | MLP accuracy for ten training fractions (validation) and at full size (test) |
| `vocabulary-stress-results.csv`, `vocabulary-stress-summary.csv`, `vocabulary-stress-predictions.parquet` | Every model at seven levels of rare-word removal |
| `ngram-ablation-results.csv`, `ngram-ablation-summary.csv`, `ngram-ablation-predictions.parquet` | Every model with unigram and with unigram+bigram features |
| `error-analysis-groups.csv`, `error-analysis-examples.csv` | Error rates by negation, rare words, and mixed polarity; representative errors |
| `run-manifest.json` | Data checksums, overlap checks, package versions, source state, plan, model settings, and run time |
| `dataset-audit.json`, `shuffled-label-sanity.csv` | Split and overlap counts, and validation scores from a shuffled-label check |
| `bigram-model-*.csv` | Bootstrap intervals and paired comparisons between models with unigrams plus bigrams |
| `*-accuracy-intervals.csv`, `*-paired-differences.csv` | Bootstrap 95% intervals and paired differences (from `uncertainty_report`): `test`, `validation` (by training size), `vocabulary-stress`, `ngram-ablation` |
| `figures/` | One figure per result, as HTML, PNG, and PDF |

The two prediction files of the main entry point repeat the full review text
in every row. With the six models they are about 390 MB and 360 MB, above GitHub's
limit of 100 MB per file, so they are listed in `.gitignore`. They are regenerated by every run of the main entry point.

`*-results.csv` files have one row per run (model, condition, seed).
`*-summary.csv` files have the mean and standard deviation over seeds. The
prediction files of the analysis experiments store `review_id`, the true label,
and the predicted label; `review_id` is the row position in the data file, so the
text can be joined back.

The design decisions behind the MLP, the vocabulary stress test, the ablation,
and the error analysis, with the result tables, are explained in
[`docs/mlp-vocabulary-ngram-experiments.md`](docs/mlp-vocabulary-ngram-experiments.md).
The harness checks, the run manifest, the confidence intervals, and the
nearest-centroid baseline are explained in
[`docs/harness-and-baseline.md`](docs/harness-and-baseline.md).
Logistic regression, Naive Bayes, and the results of the five models before the
random forest are in
[`docs/classical-models-experiments.md`](docs/classical-models-experiments.md).
Erik's original six-model merge and run are documented in
[`docs/all-models-rerun.md`](docs/all-models-rerun.md). The learning-curve HTML
files directly under `output/` are also historical. The current training-size
chart is in `output/figures/training-size-all-models.html`.

## Repository layout

```
src/ml_semester_project/
  __init__.py              main entry point (training-size sweep, final test, charts)
  experiment_runner.py     experiment plan, split, training subsets, metrics
  features.py              shared text features (tokens, n-grams, vocabulary rule)
  models/                  one run_model function per model
  data_checks.py           checks of the two review tables (labels, balance, duplicates)
  run_manifest.py          record of data, versions, plan, and code behind a run
  uncertainty.py           bootstrap intervals and paired comparisons
  uncertainty_report.py    command-line report built on uncertainty.py
  experiment_support.py    helpers shared by the analysis experiments
  classical_tuning.py      logistic regression and Naive Bayes hyperparameter search
  random_forest_tuning.py  random forest hyperparameter search (run by the main entry point)
  training_size_summary.py training-size results of every model
  mlp_tuning.py            MLP hyperparameter search
  mlp_training_size.py     MLP training-size run
  vocabulary_stress.py     rare-word removal stress test
  ngram_ablation.py        unigram versus unigram+bigram ablation
  error_analysis.py        error categories and representative errors
  visualize_results.py     charts of the main entry point
  visualize_analysis.py    figures of the analysis experiments
  data/                    IMDb train and test files
  output/                  result tables, predictions, and figures
tests/                     unit tests on small synthetic data
docs/                      design notes (MLP; harness and baseline; classical models; six-model re-run)
```

## Adding a model to the experiments

Every model is a function with this interface, registered in `MODEL_RUNNERS` in
`experiment_runner.py`:

```python
def run_model(training_data, evaluation_data, seed) -> np.ndarray:  # predicted labels
```

The training-size sweep and the vocabulary stress test need nothing else. The
stress test edits the review text before the model sees it, so it works with any
model.

To take part in the n-gram ablation, a model also accepts the feature settings
and builds its vectorizer from them. Using the shared vectorizer gives every
model the same tokens and the same vocabulary:

```python
from ..features import REFERENCE_FEATURES, FeatureConfig, build_vectorizer

def run_model(training_data, evaluation_data, seed, features: FeatureConfig = REFERENCE_FEATURES):
    vectorizer = build_vectorizer(features)             # TF-IDF; weighting="count" for raw counts
    train_matrix = vectorizer.fit_transform(training_data["text"])   # fit on training reviews only
    evaluation_matrix = vectorizer.transform(evaluation_data["text"])
    ...
```

## Reproducibility notes

- All randomness comes from the seeds in `ExperimentPlan` (`experiment_runner.py`).
- With the same package versions on the same machine, repeated runs give
  identical numbers. Across machines, floating-point differences can change the
  last digits of the MLP results.
- The `fit_seconds` and `run_seconds` columns record wall-clock time, so they
  change from run to run. Every other column is reproducible.
- Each run of the main entry point writes `output/run-manifest.json` with the
  data checksums, package versions, git commit, plan, and run time, so a result
  file can be traced to the code and data that produced it.
- The current archive was produced on December 5, 2026 (US Eastern time) on
  Apple Silicon. The manifest records `433776e` with uncommitted changes
  because the deduplication code was in the working tree at run time. The
  selected settings used for that run are now recorded in the model modules.
  On another processor, logistic regression predictions can differ on a few
  reviews (see `docs/all-models-rerun.md`, section 4).
