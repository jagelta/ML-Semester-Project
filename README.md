# IMDb Sentiment Analysis

CSCI-B 555, Fall 2026 · Team 1

**Research question.** Which text model remains most reliable when training data
shrink or the vocabulary changes?

**Models compared.** Two baselines (majority class and nearest centroid),
logistic regression, an MLP with one to three hidden layers, Naive Bayes, and a
random forest as the optional extension. All of them plug into one experiment
harness, so they share the data split, the seeds, and the metrics.

## Team responsibilities

| Team member | Responsibilities |
| --- | --- |
| Aakhash | Experiment setup and shared harness, majority-class baseline, random forest |
| Ritik | Logistic regression, multinomial Naive Bayes, nearest-centroid baseline |
| Erik | Multilayer perceptron (MLP), unigram vs. unigram-plus-bigram ablation, vocabulary stress test |

## Dataset

The repository bundles the two labeled Parquet files from the `plain_text`
configuration of the IMDb Large Movie Review Dataset. Each row is one review.
The `text` column holds the review, and `label` is 0 for negative or 1 for
positive. [Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) ·
[Maas et al. (2011)](https://aclanthology.org/P11-1015/)

| File in `src/ml_semester_project/data/` | Reviews | Negative | Positive | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `train-00000-of-00001.parquet` | 25,000 | 12,500 | 12,500 | `db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c` |
| `test-00000-of-00001.parquet` | 25,000 | 12,500 | 12,500 | `b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da` |

Within the original files, 96 training rows and 199 test rows repeat an earlier
text. The experiments retain every row in its assigned split. Across the
original train and test files, 123 test reviews have an exact text match in
training. Those matches can make test accuracy more optimistic.

| Step | Reviews |
| --- | ---: |
| Original training file | 25,000 |
| Full training set for final test evaluation | 25,000 |
| Stratified holdout for the diagnostic validation sweep (10%, seed 420) | 2,500 |
| Fitting pool for validation runs | 22,500 |
| Held-out test reviews scored | 25,000 |

We use five stratified folds to pick hyperparameters. Each fold fits on 20,000
reviews and validates on the remaining 5,000. The original review IDs are
preserved so saved predictions can be matched to their text. IMDb splits its
train and test files by movie. The Parquet files lack movie IDs, so our
review-level validation folds can share movies with their fitting rows.
[Dataset audit](src/ml_semester_project/output/dataset-audit.json)

### Dataset citation

```bibtex
@inproceedings{maas-etal-2011-learning,
  author    = {Maas, Andrew L. and Daly, Raymond E. and Pham, Peter T. and Huang, Dan and Ng, Andrew Y. and Potts, Christopher},
  title     = {Learning Word Vectors for Sentiment Analysis},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies},
  year      = {2011},
  address   = {Portland, Oregon, USA},
  publisher = {Association for Computational Linguistics},
  pages     = {142--150},
  url       = {https://aclanthology.org/P11-1015/}
}
```

## Setup

Use Python 3.13 and [uv](https://docs.astral.sh/uv/) from the repository root.
Package versions are pinned in [uv.lock](uv.lock).

```bash
uv sync
```

### Setup with pip

Create a Python 3.13 virtual environment from the repository root and install
the project with the versions in [requirements.txt](requirements.txt).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
```

On Windows, use `py -3.13 -m venv .venv` to create the environment and
`.\.venv\Scripts\Activate.ps1` to activate it in PowerShell.

In the activated pip environment, run the commands below without the `uv run`
prefix.

The dataset is included, so the experiments can run offline after setup.

## Experimental protocol

| Decision | Setting |
| --- | --- |
| Primary metric | Accuracy. Each class makes up half the test set, so a constant prediction scores 50%. Macro precision, macro recall, macro F1, and confusion matrices are also saved. |
| Shared harness | `ExperimentPlan` fixes the splits, training fractions, and seeds. Each model supplies a `run_model` function. The harness applies the same sampling and scoring rules to each model. |
| Repeat runs | Seeds 420, 421, and 422. Report mean accuracy and sample standard deviation across seeds. |
| Hyperparameter search | Nine configurations per tuned model, ranked by mean accuracy over five shared stratified folds and three seeds per fold. Vocabulary and weights are fitted on each fold's training rows. Experiments reuse the selected settings. The MLP reserves 10% of its fitting subset for early stopping. |
| Reference | The full fitting pool, original review text, unigram features, and the selected hyperparameters. |

The shared vectorizer lowercases reviews and replaces HTML line breaks with
spaces. It keeps sentiment cues such as "not" and retains every n-gram observed
in the fitting reviews, with no minimum beyond one review. The vocabulary stress
test applies its own higher cutoffs. Multinomial
Naive Bayes uses word counts. The other text models use TF-IDF to downweight
common terms. The vectorizer learns vocabulary and IDF weights from training
reviews. [Experiment runner](src/ml_semester_project/experiment_runner.py) ·
[Shared features](src/ml_semester_project/features.py)

| Experiment | Design |
| --- | --- |
| Training set size | Sweep 10% through 100% in 10-point steps. Fit on fractions of the 22,500-row pool for validation and fractions of all 25,000 training reviews for test. Score each run on its entire evaluation set. |
| Vocabulary stress | Remove words found in fewer than 10, 30, 100, 300, 1,000, or 3,000 training reviews. Apply the same cutoff to fitting and evaluation text, then retrain. The original text is the reference at level 1. |
| Feature ablation | Compare unigrams with unigrams plus bigrams at the reference training size and model settings. |
| Error analysis | Compare error rates by negation, rare words, and mixed polarity. Inspect representative errors from those groups. |

The stress tests and ablation change one factor at a time. Their prediction
files store `review_id`, the row position in the original data file, so error
analysis can recover the review text.

## Running the experiments

Run these commands from the repository root. Full training runs can take tens
of minutes on a CPU. Commands that write results replace their previous files
in the [output directory](src/ml_semester_project/output/).

| Task | Command | Inputs or scope |
| --- | --- | --- |
| Tune logistic regression and Naive Bayes | `uv run python -m ml_semester_project.classical_tuning` | Five-fold cross-validation |
| Tune the MLP | `uv run python -m ml_semester_project.mlp_tuning` | Five-fold cross-validation |
| Tune the random forest and sweep training sizes on validation and test | `uv run ml-semester-project` | All models |
| Summarize training sizes | `uv run python -m ml_semester_project.training_size_summary` | Uses both sweeps from the main run |
| Run the MLP-only training-size sweep | `uv run python -m ml_semester_project.mlp_training_size` | Saves separate MLP results |
| Run the vocabulary stress test | `uv run python -m ml_semester_project.vocabulary_stress` | All models |
| Run the unigram and bigram comparison | `uv run python -m ml_semester_project.ngram_ablation` | All models |
| Analyze errors | `uv run python -m ml_semester_project.error_analysis` | Uses the stress and ablation predictions |
| Compute confidence intervals and paired differences | `uv run python -m ml_semester_project.uncertainty_report` | Uses the main run's local test predictions by default |
| Generate HTML figures | `uv run python -m ml_semester_project.visualize_analysis` | Uses saved summaries |
| Run unit tests | `uv run python -m unittest discover -s tests -t tests` | Synthetic data and checks against saved results |

The main run tunes the random forest and uses the saved cross-validation winners
for logistic regression, Naive Bayes, and the MLP. If a standalone search selects a
different winner, update the corresponding model settings before rerunning the
comparison.

For PNG and PDF exports, run
`uv run --with vl-convert-python python -m ml_semester_project.visualize_analysis`.
In a pip environment, install `vl-convert-python` with pip and rerun the figures
command.

## Results

The archived results below used a five-review vocabulary minimum and removed
exact text overlaps from fitting pools. The full-size results come from the
earlier five-fold tuning run recorded in
`src/ml_semester_project/output/run-manifest.json`. Mean accuracy is averaged
over three seeds. SD measures variation across seeds in percentage points. The
bootstrap intervals measure uncertainty across test reviews and use the same
resampled reviews when comparing models.

| Model | Selected settings | Mean accuracy | SD |
| --- | --- | ---: | ---: |
| Logistic regression | `C = 3` | 88.97% | 0.026 |
| Multilayer perceptron | One 64-unit hidden layer, learning rate 0.0003, L2 penalty 0.0001 | 88.30% | 0.262 |
| Random forest (extension) | 100 trees, maximum depth 80, minimum leaf size 2 | 83.83% | 0.161 |
| Naive Bayes | `alpha = 0.3` | 81.33% | 0.000 |
| Nearest centroid (additional baseline) | Nearest class centroid on sparse TF-IDF features | 80.48% | 0.002 |
| Majority-class baseline | Most frequent class in the training subset | 50.00% | 0.000 |

On this test set, logistic regression leads the MLP by 0.67 percentage points.
The paired 95% interval excludes zero. [Paired test comparisons](src/ml_semester_project/output/test-paired-differences.csv)

In that run, at 10% of the filtered training pool (2,488 fitting reviews), logistic
regression led at 85.55% test accuracy and the MLP scored 82.16%. The held-out
sweep scored all 25,000 test reviews at every training fraction. [Test learning curve](src/ml_semester_project/output/figures/training-size-test-all-models.html)

| Output | What it contains |
| --- | --- |
| [Validation sweep](src/ml_semester_project/output/validation-results.csv), [test sweep](src/ml_semester_project/output/test-training-size-results.csv), and [full-size test runs](src/ml_semester_project/output/test-results.csv) | Metrics and confusion matrices for each run |
| [Training-size summary](src/ml_semester_project/output/training-size-summary.csv) and learning curves for [validation](src/ml_semester_project/output/figures/training-size-all-models.html) and [test](src/ml_semester_project/output/figures/training-size-test-all-models.html) | Accuracy as the fitting pool grows |
| [Logistic regression](src/ml_semester_project/output/logistic-regression-tuning-summary.csv), [Naive Bayes](src/ml_semester_project/output/naive-bayes-tuning-summary.csv), [MLP](src/ml_semester_project/output/mlp-tuning-summary.csv), and [random forest](src/ml_semester_project/output/random-forest-tuning-summary.csv) tuning | Validation scores and selected configurations |
| [MLP-only training sizes](src/ml_semester_project/output/mlp-training-size-summary.csv) | The standalone MLP sweep |
| [Vocabulary stress](src/ml_semester_project/output/vocabulary-stress-summary.csv) and [n-gram ablation](src/ml_semester_project/output/ngram-ablation-summary.csv) | Accuracy by condition, prediction change rates under stress, and gains from bigrams |
| [Error groups](src/ml_semester_project/output/error-analysis-groups.csv) and [examples](src/ml_semester_project/output/error-analysis-examples.csv) | Error rates and individual reviews that illustrate failures |
| [Test confidence intervals](src/ml_semester_project/output/test-accuracy-intervals.csv) and [bigram model comparisons](src/ml_semester_project/output/bigram-model-paired-differences.csv) | Bootstrap intervals for scores and differences |
| [Shuffled-label check](src/ml_semester_project/output/shuffled-label-sanity.csv) and [dataset audit](src/ml_semester_project/output/dataset-audit.json) | Sanity checks for label signal, split sizes, and overlap |
| [Run manifest](src/ml_semester_project/output/run-manifest.json) and [figures](src/ml_semester_project/output/figures/) | Settings, environment, data checksums, and exported plots |

`*-results.csv` files contain individual runs. `*-summary.csv` files aggregate
scores across seeds. The output directory also contains bootstrap reports for
validation by training size, vocabulary stress, and n-gram ablation, plus
Parquet predictions from the stress test, ablation, and MLP-only sweep.

The main run writes `validation-predictions.parquet` for the validation sweep
and `test-predictions.parquet` for the full-size test runs. They repeat the
review text for each run and are excluded from Git because of their size.

## Repository layout

```text
src/ml_semester_project/
  __main__.py              Module entry point
  __init__.py              Main experiment and result export
  experiment_runner.py     Splits, training subsets, model registry, metrics
  experiment_support.py    Data loading, experiment loops, result summaries
  data_checks.py           Label balance and exact-text overlap checks
  run_manifest.py          Records the data, environment, and settings
  features.py              Shared tokenization and vectorizers
  models/                  Baselines and classifiers
  *_tuning.py              Validation searches
  vocabulary_stress.py     Rare-word removal
  ngram_ablation.py        Unigram and bigram comparison
  error_analysis.py        Error groups and representative reviews
  uncertainty.py           Bootstrap intervals and paired comparisons
  uncertainty_report.py    Writes bootstrap reports from saved predictions
  visualize_*.py           Learning curves and analysis figures
  data/                    IMDb train and test files
  output/                  Saved results and figures
tests/                     Unit tests
```

## Adding a model to the experiments

Add a `run_model` function under `models/`. It receives training reviews,
evaluation reviews, and a seed, and returns one label per evaluation review.
Accept `features` and pass it to the shared vectorizer to participate in the
n-gram ablation. The following example uses a decision tree.

```python
from sklearn.tree import DecisionTreeClassifier

from ..features import REFERENCE_FEATURES, build_vectorizer, fit_text_pipeline


def run_model(training_data, evaluation_data, seed, features=REFERENCE_FEATURES):
    pipeline = fit_text_pipeline(
        training_data,
        build_vectorizer(features),
        ("classifier", DecisionTreeClassifier(random_state=seed)),
    )
    return pipeline.predict(evaluation_data["text"])
```

Register the function in `MODEL_RUNNERS` and add its name to
`ExperimentPlan.model_names`. [Experiment runner](src/ml_semester_project/experiment_runner.py)

## Reproducibility notes

The [run manifest](src/ml_semester_project/output/run-manifest.json) records
dataset checksums, split sizes, seeds, model settings, and library versions.
The rerun used Python 3.13.5, scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.1.1,
SciPy 1.18.1, PyArrow 26.0.1, and Altair 6.3.0. The manifest records the Git
state after the run wrote its tracked outputs.

Elapsed times vary by machine. In the tuning reports, `fit_seconds` measures
classifier fitting time. The shuffled-label check permutes the fitting labels
with each listed seed and scores predictions against the original validation
labels.

## Assistance disclosure

Claude (Anthropic) assisted with portions of the experiment code, runs, and
documentation. Codex (OpenAI) assisted with refactoring, verification, and
documentation.
