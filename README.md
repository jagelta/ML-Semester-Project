# IMDb Sentiment Analysis

CSCI-B 555, Fall 2026 · Team 1

Which text model stays reliable when the training set shrinks or the vocabulary
changes? Each observation is an IMDb review with a positive or negative label.
The two labeled splits are included in `src/ml_semester_project/data/`, with
25,000 reviews each. [Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) ·
[Maas et al. (2011)](https://aclanthology.org/P11-1015/)

## Reproduce the experiments

From the repository root, create a Python 3.13 virtual environment and install
the project with the versions pinned in [requirements.txt](requirements.txt).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
```

On Windows, use `py -3.13 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1` in PowerShell to create and activate the environment.

Run the experiments from the activated environment.

```bash
python -m ml_semester_project.classical_tuning
python -m ml_semester_project.mlp_tuning
python -m ml_semester_project
python -m ml_semester_project.training_size_summary
python -m ml_semester_project.vocabulary_stress
python -m ml_semester_project.ngram_ablation
python -m ml_semester_project.error_analysis
```

The main command tunes the random forest and uses the saved validation winners
for logistic regression, Naive Bayes, and the MLP. The standalone tuning
commands reproduce those searches. Runs write to
[`src/ml_semester_project/output/`](src/ml_semester_project/output/), overwriting
the result files they generate.

Run the tests with `python -m unittest discover -s tests -t tests`.

## Data and evaluation

To keep models from training on exact copies of evaluation reviews, we remove
123 training rows whose text appears in the test file. We use test text for
this overlap check and validation scores for tuning. A stratified 10% split
(seed 420) gives 2,488 validation reviews. Removing 22 fitting rows that match
validation leaves 22,367 reviews in the fitting pool.

For the final test, models train on all 24,877 eligible reviews and score the
original 25,000 test reviews. The IMDb train and test files split by movie.
Our validation set comes from the training file, so it may share movies with
the fitting pool. [Dataset audit](src/ml_semester_project/output/dataset-audit.json)

## Experiment decisions and results

The shared harness gives each model the same subsets, seeds, and scoring rules.
Models supply a `run_model` function, so the sweep applies the same evaluation
protocol to every classifier. Vocabulary stress and n-gram ablation save the
original review IDs with predictions so error analysis can join them back to
the review text. [Experiment runner](src/ml_semester_project/experiment_runner.py)

Text models share tokenization. The vectorizer lowercases reviews and replaces
HTML line breaks with spaces. It keeps words like "not" that carry sentiment.
N-grams must appear in at least five training reviews to control vocabulary size.
Naive Bayes uses word counts. The other text models use TF-IDF to downweight
common terms. Vocabulary and IDF weights come from training reviews.
[Shared features](src/ml_semester_project/features.py)

Accuracy is the primary metric because the test set is balanced. Each tuned
model gets nine configurations, ranked by validation accuracy over seeds 420,
421, and 422. The MLP reserves 10% of its training subset for early stopping.
The stress tests and ablation vary one factor at a time from the reference
setting of full eligible training data, original text, unigrams, and the
selected model settings.
[Run manifest](src/ml_semester_project/output/run-manifest.json)

| Experiment | Design | Results |
| --- | --- | --- |
| Training set size | Train on 10% through 100% of the fitting pool in 10-point steps. Compare on validation and evaluate the full-size models on test. | [Learning curves](src/ml_semester_project/output/figures/training-size-all-models.html) |
| Vocabulary stress | Remove words seen in fewer than 10, 30, 100, 300, 1,000, or 3,000 training reviews. Apply each cutoff to fitting and evaluation text, then retrain to measure how each model learns with fewer words. | [Vocabulary results](src/ml_semester_project/output/vocabulary-stress-summary.csv) |
| Feature ablation | Compare unigrams with unigrams plus bigrams using the same split, training size, and model settings. | [Ablation results](src/ml_semester_project/output/ngram-ablation-summary.csv) |
| Error analysis | Compare error rates by negation, rare words, and mixed polarity. Inspect representative errors from those groups. | [Group rates](src/ml_semester_project/output/error-analysis-groups.csv) · [Examples](src/ml_semester_project/output/error-analysis-examples.csv) |

Saved full-size test accuracy is averaged over three seeds. SD measures
variation across seeds in percentage points. The bootstrap intervals estimate
uncertainty from the choice of test reviews.

| Model | Selected settings | Mean accuracy | SD |
| --- | --- | ---: | ---: |
| Multilayer perceptron | One 32-unit hidden layer, learning rate 0.001, L2 penalty 0.0001 | 88.34% | 0.269 |
| Logistic regression | `C = 10` | 88.19% | 0.097 |
| Random forest (extension) | 100 trees, maximum depth 80, minimum leaf size 2 | 83.83% | 0.161 |
| Naive Bayes | `alpha = 1` (add-one smoothing) | 81.56% | 0.000 |
| Nearest centroid (additional baseline) | Nearest class centroid on sparse TF-IDF features | 80.48% | 0.002 |
| Majority-class baseline | Most frequent class in the training subset | 50.00% | 0.000 |

[Per-run scores](src/ml_semester_project/output/test-results.csv) ·
[Confidence intervals](src/ml_semester_project/output/test-accuracy-intervals.csv)

## Assistance disclosure

Claude (Anthropic) assisted with portions of the experiment code, runs, and
documentation. Codex (OpenAI) assisted with refactoring, verification, and
documentation.
