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
text; those within-file duplicates are retained. Before fitting, we remove
training reviews whose exact text appears in the evaluation set. This removes
123 rows from the fitting pool for the official test evaluation. For validation,
we first hold out 2,488 reviews from the eligible training pool, then remove 22
fitting rows whose text matches a validation review. All 25,000 official test
reviews and all 2,488 validation reviews are scored.

| Step | Reviews |
| --- | ---: |
| Original training file | 25,000 |
| Eligible fitting pool for final test evaluation | 24,877 |
| Stratified validation holdout (10%, seed 420) | 2,488 |
| Fitting pool for validation runs after overlap removal | 22,367 |
| Held-out test reviews scored | 25,000 |

We use five stratified folds to pick hyperparameters and remove exact text
matches from each fitting fold when the same text appears in that fold's
validation set. The original review IDs are preserved so saved predictions can
be matched to their text. IMDb splits its train and test files by movie. The
Parquet files lack movie IDs, so our review-level validation folds can share
movies with their fitting rows.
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
| Training set size | Sweep 10% through 100% in 10-point steps. Fit on fractions of the 22,367-row validation fitting pool and the 24,877-row test fitting pool. Score each run on its entire evaluation set. |
| Vocabulary stress | Remove words found in fewer than 10, 30, 100, 300, 1,000, or 3,000 training reviews. Apply the same cutoff to fitting and evaluation text, then retrain. The original text is the reference at level 1. |
| Feature ablation | Compare unigrams with unigrams plus bigrams at the reference training size and model settings. |
| Error analysis | Compare error rates by negation, rare words, and mixed polarity. Inspect representative errors from those groups. |

The stress tests and ablation change one factor at a time. Their prediction
files store `review_id`, the row position in the original data file, so error
analysis can recover the review text.

## Running the experiments

After setup, run the main experiment from the repository root to reproduce the
training, validation, and held-out test evaluation:

```bash
uv run ml-semester-project
```

> **The findings are in the validation-results.csv and test-results.csv in the output of the program.**

The logistic regression, Naive Bayes, MLP, and random forest settings used by
this run were selected in validation runs and are recorded in the model files.
The command uses those fixed settings, runs both the validation and official-test training-size sweeps,
and saves the full-size official-test results. The test results are for
evaluation; they are not used to select hyperparameters. The run saves its
metrics, predictions, figures, and settings in the
[output directory](src/ml_semester_project/output/).
Full training runs can take tens of minutes on a CPU. Commands that write
results replace their previous files in that directory.

The following commands are optional. They rerun the validation searches or
additional analyses; they are not required to reproduce the main run, and
they do not require editing the submitted source code.

| Task | Command | Inputs or scope |
| --- | --- | --- |
| Rerun logistic regression and Naive Bayes validation searches | `uv run python -m ml_semester_project.classical_tuning` | Five-fold cross-validation; reports selected settings |
| Rerun the MLP validation search | `uv run python -m ml_semester_project.mlp_tuning` | Five-fold cross-validation; reports selected settings |
| Rerun the random forest validation search | `uv run python -m ml_semester_project.random_forest_tuning` | Five-fold cross-validation; reports whether the winner differs from the selected setting |
| Summarize training sizes | `uv run python -m ml_semester_project.training_size_summary` | Uses both sweeps from the main run |
| Recheck shuffled fitting labels | `uv run python -m ml_semester_project.shuffled_label_sanity` | Scores the current MLP, logistic regression, and Naive Bayes on the validation holdout |
| Run the MLP-only training-size sweep | `uv run python -m ml_semester_project.mlp_training_size` | Saves separate MLP results |
| Run the vocabulary stress test | `uv run python -m ml_semester_project.vocabulary_stress` | All models |
| Run the unigram and bigram comparison | `uv run python -m ml_semester_project.ngram_ablation` | All models |
| Analyze errors | `uv run python -m ml_semester_project.error_analysis` | Uses the stress and ablation predictions |
| Compute confidence intervals and paired differences | `uv run python -m ml_semester_project.uncertainty_report` | Uses the main run's local test predictions by default |
| Generate HTML figures | `uv run python -m ml_semester_project.visualize_analysis` | Uses saved summaries |
| Run unit tests | `uv run python -m unittest discover -s tests -t tests` | Synthetic data and checks against saved results |

The validation search commands write their selected configurations to the
output directory. The current selected settings are recorded in the model
files; each run manifest records the settings used for that run. Rerunning a
search lets you inspect the validation results; it does not automatically
change the settings used by the main run.

The current selected settings are the winners from the latest five-fold
cross-validation searches on the overlap-filtered training data: logistic
regression `C = 10`, Naive Bayes `alpha = 0.3`, MLP with one 32-unit hidden
layer (`learning_rate_init = 0.001`, `alpha = 0.0001`), and random forest with
maximum depth 80 and minimum leaf size 2. The latest full run used these
settings, removed the 123 exact-text training matches to the official test set,
and scored all 25,000 test reviews. The vocabulary and bigram experiments were
also rerun with these settings and scored the same official test set.

For PNG and PDF exports, run
`uv run --with vl-convert-python python -m ml_semester_project.visualize_analysis`.
In a pip environment, install `vl-convert-python` with pip and rerun the figures
command.

## Building the ACL report

Use the setup and experiment commands above. Run the main experiment, the three
tuning searches, vocabulary stress, and n-gram ablation before rebuilding the
paper from newly fitted results. Then run these commands from the repository root,
with `latexmk`, pdfLaTeX, and PGFPlots installed:

```bash
uv run --with vl-convert-python==1.9.0.post1 python paper/rebuild_evidence.py
uv run python paper/build_latex_data.py
(cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error acl_latex.tex)
```

## Results

The full-size results below come from the latest end-to-end run, using the
selected settings listed above and the one-review unigram minimum. Mean
accuracy and sample SD are reported as percentages over three seeds.

| Model | Selected settings | Mean accuracy | SD |
| --- | --- | ---: | ---: |
| Logistic regression | `C = 10` | 88.27% | 0.02 |
| Multilayer perceptron | One 32-unit hidden layer, learning rate 0.001, L2 penalty 0.0001 | 88.22% | 0.17 |
| Random forest (extension) | 100 trees, maximum depth 80, minimum leaf size 2 | 83.90% | 0.08 |
| Naive Bayes | `alpha = 0.3` | 80.86% | 0.00 |
| Nearest centroid (additional baseline) | Nearest class centroid on sparse TF-IDF features | 80.52% | 0.00 |
| Majority-class baseline | Most frequent class in the training subset | 50.00% | 0.00 |

At 10% of the filtered fitting pool (2,488 reviews), logistic regression scored
85.65% and the MLP 83.62%. At full size, they scored 88.27% and 88.22%.
Every training-size condition scored all 25,000 official test reviews. [Test
learning curve](src/ml_semester_project/output/figures/training-size-test-all-models.html)

Adding bigrams raised test accuracy to 90.57% for logistic regression and 90.53%
for the MLP. The net gains are 2.30% and 2.31% of test reviews, respectively. At the 3,000-review
vocabulary cutoff, they scored 75.84% and 75.35%. The [vocabulary
summary](src/ml_semester_project/output/vocabulary-stress-summary.csv) and
[bigram summary](src/ml_semester_project/output/ngram-ablation-summary.csv)
contain results for all models and conditions.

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
and `test-predictions.parquet` for the full-size test runs. Both files include
review IDs, labels, and run metadata. Use the review ID to look up the text
in the corresponding raw IMDb file (training for validation, test for
official-test predictions).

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
